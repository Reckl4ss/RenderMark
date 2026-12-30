"""Source-free split-pilot differential detector for the Object-branch object channel."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import ceil
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.special import ndtri

from .codec import decode_payload_symbols
from .extractors import _extract_ch1_signal
from .packet import MultiBitPacketConfig, PacketLayout, RGB_TO_YCBCR_DELTA, build_packet_layout


NULL_KEYS = tuple(f"rendermark-v6-calibration-{i:05d}" for i in range(8191))
DEFAULT_NULL_TRIALS = 4095


def split_pilots(layout: PacketLayout) -> tuple[np.ndarray, np.ndarray]:
    """Keep three equal-sign and three opposing-sign chroma pairs in each fold."""
    y_first = np.arange(len(layout.y_pilot_idx)) % 2 == 0
    relation = layout.cb_pilot_signs * layout.cr_pilot_signs
    same = np.flatnonzero(relation == 1)
    opposite = np.flatnonzero(relation == -1)
    if len(same) % 2 or len(layout.y_pilot_idx) % 2:
        raise ValueError("The split needs an even Y pilot count and chroma groups divisible by four")
    c_first = np.zeros(len(relation), dtype=bool)
    c_first[np.sort(np.concatenate((same[::2], opposite[::2])))] = True
    return y_first, c_first


def extract_region_traces(frames: np.ndarray, fps: float, *, grid: tuple[int, int] = (24, 14),
                          stride: int | None = None):
    """Aggregate AC RGB per tile and coarse local color from stationary flat interiors.

    Subtract the local temporal baseline before aggregation so that changes in the
    set of contributing pixels do not introduce jumps between their base colors.
    A region is a tile/color pair and has a separate validity trace.
    """
    if frames.ndim != 4 or frames.shape[-1] != 3 or not len(frames) or fps <= 0:
        raise ValueError("Expected at least one decoded RGB frame and a positive frame rate")
    rows, cols = min(grid[1], max(1, frames.shape[1] // 8)), min(grid[0], max(1, frames.shape[2] // 8))
    if stride is None:
        stride = max(1, round(frames.shape[1] / 190))
    if stride < 1:
        raise ValueError("Stride must be positive")
    sampled = frames[:, ::stride, ::stride]
    n, h, w, _ = sampled.shape
    if min(h, w) < 3:
        return np.zeros((n, 0, 3), dtype=np.float32), np.zeros((n, 0), dtype=np.float32)
    center = sampled[:, 1:-1, 1:-1]
    win = max(5, 2 * round(4 * fps / 30) + 1)
    lo = minimum_filter1d(center, win, axis=0, mode="nearest")
    hi = maximum_filter1d(center, win, axis=0, mode="nearest")
    baseline = uniform_filter1d(center.astype(np.float32), win, axis=0, mode="nearest")
    tile_y = (np.arange(1, h - 1) * rows // h)[:, None]
    tile_x = np.arange(1, w - 1) * cols // w
    num_bins = 6 ** 3
    tile_ids = (tile_y * cols + tile_x) * num_bins
    size = rows * cols * num_bins
    mass = np.zeros((n, size), dtype=np.uint16)
    trace = np.zeros((n, size, 3), dtype=np.float32)
    for t, current in enumerate(center):
        mid = current.astype(np.int16)
        neighbors = (sampled[t, :-2, 1:-1], sampled[t, 2:, 1:-1],
                     sampled[t, 1:-1, :-2], sampled[t, 1:-1, 2:])
        flat = np.logical_and.reduce([np.max(np.abs(mid - neighbor), axis=-1) <= 3
                                     for neighbor in neighbors])
        stable = (np.max(hi[t] - lo[t], axis=-1) <= 12)
        safe = (np.min(lo[t], axis=-1) > 2) & (np.max(hi[t], axis=-1) < 253)
        keep = flat & stable & safe
        base = baseline[t, keep]
        # Coarse color indexing preserves contrasting surfaces in the same tile.
        color = np.minimum((base / 44).astype(np.int32), 5)
        ids = tile_ids[keep] + color @ np.array([36, 6, 1])
        mass[t] = np.bincount(ids, minlength=size)
        residual = mid[keep] - base
        for c in range(3):
            trace[t, :, c] = np.bincount(ids, weights=residual[:, c], minlength=size)
    valid = mass >= 3
    useful = np.flatnonzero(valid.sum(axis=0) >= max(5, ceil(0.15 * n)))
    trace, mass, valid = trace[:, useful], mass[:, useful], valid[:, useful]
    trace = np.divide(trace, mass[..., None], out=np.zeros_like(trace), where=valid[..., None])
    # At most one effective vote per spatial sample and a bounded weight for sparse clusters.
    support = np.where(valid, np.minimum(mass / 6, 1), 0).astype(np.float32)
    return trace @ RGB_TO_YCBCR_DELTA.T.astype(np.float32), support


def _fold(values: np.ndarray, support: np.ndarray, positions: np.ndarray, chip: int, period: int):
    """Compute weighted Manchester means and observation mass at every cyclic phase."""
    slots = period // (2 * chip)
    phases = np.arange(period)
    shape = (period, slots, *values.shape[1:])
    means = np.zeros(shape, dtype=np.float32)
    counts = np.zeros((period, slots, values.shape[1]), dtype=np.float32)
    weighted = (values * support[..., None]).reshape(len(values), -1)
    for offset in range(2 * chip):
        source = (positions + offset) % period
        mask = (np.arange(slots)[:, None] == source[None, :] // (2 * chip)).astype(np.float32)
        signs = 1 - 2 * (source // chip % 2)
        m = (mask * signs.astype(np.float32)) @ weighted
        c = mask @ support
        m = m.reshape(slots, *values.shape[1:])
        m = np.divide(m, c[..., None], out=np.zeros_like(m), where=c[..., None] >= 1.5)
        every = phases[offset::2 * chip]
        indexes = (np.arange(slots)[None, :] - np.arange(slots)[:, None]) % slots
        means[every], counts[every] = m[indexes], c[indexes]
    return means, counts


def _standardize(contrasts: np.ndarray, counts: np.ndarray, typical_count: int):
    """Downweight sparse slots and high-variance regions using key-independent scales."""
    observed = counts >= 1.5
    weight = np.sqrt(np.minimum(counts / typical_count, 1)) * observed
    values = contrasts * weight[..., None]
    noise = np.sqrt(np.mean(values ** 2, axis=(0, 1, 3)))
    # A floor limits influence from imperceptible rounding residue in inactive tiles.
    region_scale = 1 / np.maximum(noise, 0.12)
    # Project onto the zero-sum subspace before pilot fitting. Every linear
    # combination used to fit a region weight inherits this exact constraint.
    if values.shape[2]:
        values *= region_scale[None, None, :, None]
        active = observed * region_scale
        mean = values.sum(axis=2, keepdims=True) / np.maximum(active.sum(axis=2, keepdims=True)[..., None], 1e-6)
        values -= mean * active[..., None]
        # Use a fixed projector even when support differs between pilot slots.
        values -= values.mean(axis=2, keepdims=True)
    return values


@dataclass
class ObjectFeatures:
    y: np.ndarray
    c: np.ndarray
    y_counts: np.ndarray
    c_counts: np.ndarray
    y_metric: np.ndarray
    c_metric: np.ndarray
    motion: np.ndarray
    n_regions: int
    motion_active_ratio: float


def extract_object_features(frames: np.ndarray, fps: float, cfg: MultiBitPacketConfig,
                            *, grid: tuple[int, int] = (24, 14),
                            stride: int | None = None) -> ObjectFeatures:
    """Compute all video-dependent features once for true and random keys."""
    trace, support = extract_region_traces(frames, fps, grid=grid, stride=stride)
    position = np.rint(np.arange(len(frames)) * cfg.fps / fps).astype(int)
    y, yc = _fold(trace[..., :1], support, position, cfg.ch2_y_chip_frames, cfg.packet_frames)
    c, cc = _fold(trace[..., 1:], support, position, cfg.ch2_c_chip_frames, cfg.packet_frames)
    ym = _standardize(y, yc, 2 * cfg.ch2_y_chip_frames)[..., 0]
    cm = _standardize(c, cc, 2 * cfg.ch2_c_chip_frames)

    active_ratio = 0.0
    motion = np.zeros((cfg.packet_frames, cfg.num_ch1_slots), dtype=np.float32)
    if cfg.enable_ch1 and len(frames) >= 9:
        stride = max(1, round(frames.shape[1] / 280))
        luma = frames[:, ::stride, ::stride] @ RGB_TO_YCBCR_DELTA[0].astype(np.float32)
        signal, valid = _extract_ch1_signal(luma, max(1, round(cfg.ch1_chip_frames * fps / cfg.fps)))
        active_ratio = float(valid.mean())
        if valid.sum() >= 12:
            rolled, count = _fold(signal[:, None, None].astype(np.float32), valid[:, None].astype(np.float32),
                                  position[:-1], cfg.ch1_chip_frames, cfg.packet_frames)
            motion = rolled[..., 0, 0] * np.sqrt(np.minimum(count[..., 0], 8))
            scale = np.sqrt(np.mean(np.sum(motion ** 2, axis=1)))
            motion /= max(float(scale), 1e-6)
    return ObjectFeatures(y[..., 0], c, yc, cc, ym, cm, motion, trace.shape[1], active_ratio)


@dataclass(frozen=True)
class _PilotBank:
    y: np.ndarray
    a: np.ndarray
    b: np.ndarray
    motion: np.ndarray


@lru_cache(maxsize=16)
def _pilot_bank(cfg: MultiBitPacketConfig, keys: tuple[str, ...]) -> _PilotBank:
    layout = [build_packet_layout(cfg, key) for key in keys]
    splits = [split_pilots(item) for item in layout]
    first_y = np.array([split[0] for split in splits])
    first_c = np.array([split[1] for split in splits])
    ys = np.array([item.y_pilot_signs for item in layout], dtype=np.float32)
    cb = np.array([item.cb_pilot_signs for item in layout], dtype=np.float32)
    cr = np.array([item.cr_pilot_signs for item in layout], dtype=np.float32)
    masks_y, masks_c = np.stack((first_y, ~first_y)), np.stack((first_c, ~first_c))
    a = np.concatenate((cb, cr), axis=1)
    b = np.concatenate((-cr, cb), axis=1)
    masks_cc = np.concatenate((masks_c, masks_c), axis=-1)
    return _PilotBank(masks_y * ys, masks_cc * a, masks_cc * b,
                      np.array([item.ch1_pilot_signs for item in layout], dtype=np.float32))


def _inner(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.einsum("...i,...i->...", left, right)


def _candidate_scores(features: ObjectFeatures, layout: PacketLayout, bank: _PilotBank):
    """Score the two held-out folds at every phase using precomputed spatial Grams."""
    y = features.y_metric[:, layout.y_pilot_idx]
    c = features.c_metric[:, layout.c_pilot_idx]
    c = np.concatenate((c[..., 0], c[..., 1]), axis=1)
    y_gram = y @ y.swapaxes(1, 2)
    c_gram = c @ c.swapaxes(1, 2)
    y_scale = max(float(np.mean(np.trace(y_gram, axis1=1, axis2=2))), 1.)
    c_scale = max(float(np.mean(np.trace(c_gram, axis1=1, axis2=2))), 1.)
    scores = np.empty((len(y), len(bank.motion)), dtype=np.float32)
    for start in range(0, len(bank.motion), 128):
        end = min(start + 128, len(bank.motion))
        y0, y1 = bank.y[:, start:end]
        a0, a1 = bank.a[:, start:end]
        b0, b1 = bank.b[:, start:end]
        y0g, y1g = y0 @ y_gram, y1 @ y_gram
        y01 = _inner(y0g, y1)
        # Clip-wide regularization stabilizes weak fits and preserves phase-peak amplitude.
        ys = .5 * y01 * (1 / np.sqrt(np.maximum(_inner(y0g, y0), 0) + .12 * y_scale)
                         + 1 / np.sqrt(np.maximum(_inner(y1g, y1), 0) + .12 * y_scale)) / np.sqrt(y_scale)
        a0g, a1g = a0 @ c_gram, a1 @ c_gram
        b0g, b1g = b0 @ c_gram, b1 @ c_gram
        a01, b01 = _inner(a0g, a1), _inner(b0g, b1)
        mix01, mix10 = _inner(a0g, b1), _inner(a1g, b0)
        cs = np.zeros_like(ys)
        for a, b, ag, bg in ((a0, b0, a0g, b0g), (a1, b1, a1g, b1g)):
            aa, bb, ab = _inner(ag, a), _inner(bg, b), _inner(ag, b)
            # Fit a proper hue rotation from training pilots alone. The orientation
            # of the two object signs is arbitrary, so choose its angle modulo pi.
            angle = np.clip(.5 * np.arctan2(2 * ab, aa - bb), -np.pi / 3, np.pi / 3)
            cos, sin = np.cos(angle), np.sin(angle)
            fit = cos ** 2 * aa + sin ** 2 * bb + sin * cos * 2 * ab
            held = cos ** 2 * a01 + sin ** 2 * b01 + sin * cos * (mix01 + mix10)
            cs += held / np.sqrt(np.maximum(fit, 0) + .12 * c_scale)
        cs *= .5 / np.sqrt(c_scale)
        # Motion is weak side information, scaled by how often real edges move.
        ch1 = features.motion @ bank.motion[start:end].T
        motion_weight = .20 * min(1., features.motion_active_ratio / .30)
        scores[:, start:end] = ys + cs + motion_weight * ch1
    return scores


@dataclass(frozen=True)
class ObjectDetection:
    joint_z: float
    p_value: float
    best_phase: int
    raw_score: float
    decoded_bits: np.ndarray | None = None
    observed_payload_slots: int | None = None
    estimated_hue_deg: float | None = None
    weight_sums: tuple[float, float] | None = None
    viterbi_metric: float | None = None


def _project(raw: np.ndarray, counts: np.ndarray, weights: np.ndarray):
    """Project with separately balanced signs over the available regions of each slot."""
    good = counts >= 1.5
    positive, negative = np.maximum(weights, 0), np.maximum(-weights, 0)
    mpos, mneg = good @ positive, good @ negative
    observed = (mpos > .02 * positive.sum()) & (mneg > .02 * negative.sum())
    p = (raw * good[..., None]).swapaxes(1, 2) @ positive
    n = (raw * good[..., None]).swapaxes(1, 2) @ negative
    pt = np.divide(p, mpos[:, None], out=np.zeros_like(p), where=observed[:, None])
    nt = np.divide(n, mneg[:, None], out=np.zeros_like(n), where=observed[:, None])
    return pt - nt, observed


def _axis_llr(values: np.ndarray, observed: np.ndarray, pilot: np.ndarray,
              signs: np.ndarray) -> np.ndarray:
    visible = observed[pilot]
    if visible.sum() < 3:
        return np.zeros_like(values)
    measured, expected = values[pilot[visible]], signs[visible]
    gain = float(np.mean(measured * expected))
    if gain <= 0:
        return np.zeros_like(values)
    noise = max(float(np.mean((measured - gain * expected) ** 2)), (.25 * gain) ** 2, .015 ** 2)
    return np.where(observed, (2 * gain / noise) * values, 0)


def _payload(features: ObjectFeatures, layout: PacketLayout, phase: int, key: str):
    ymetrics, cmetrics = features.y_metric[phase], features.c_metric[phase]
    y_weights = layout.y_pilot_signs @ ymetrics[layout.y_pilot_idx]
    cb, cr = cmetrics[layout.c_pilot_idx].transpose(2, 0, 1)
    a = layout.cb_pilot_signs @ cb + layout.cr_pilot_signs @ cr
    b = layout.cb_pilot_signs @ cr - layout.cr_pilot_signs @ cb
    angle = float(np.clip(.5 * np.arctan2(2 * (a @ b), a @ a - b @ b), -np.pi / 3, np.pi / 3))
    c_weights = np.cos(angle) * a + np.sin(angle) * b
    y_weights -= y_weights.sum() / max(len(y_weights), 1)
    c_weights -= c_weights.sum() / max(len(c_weights), 1)
    y, oy = _project(features.y[phase, ..., None], features.y_counts[phase], y_weights)
    c, oc = _project(features.c[phase], features.c_counts[phase], c_weights)
    rotate = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    unmixed = c @ rotate
    sy = _axis_llr(y[:, 0], oy, layout.y_pilot_idx, layout.y_pilot_signs)
    sb = _axis_llr(unmixed[:, 0], oc, layout.c_pilot_idx, layout.cb_pilot_signs)
    sr = _axis_llr(unmixed[:, 1], oc, layout.c_pilot_idx, layout.cr_pilot_signs)
    llrs = np.concatenate((sy[layout.y_payload_idx], sb[layout.c_payload_idx], sr[layout.c_payload_idx]))
    bits, metric = decode_payload_symbols(llrs, key)
    return bits, int(oy[layout.y_payload_idx].sum() + 2 * oc[layout.c_payload_idx].sum()), float(np.degrees(angle)), (
        float(y_weights.sum()), float(c_weights.sum())), float(metric)


def score_object_keys(features: ObjectFeatures, cfg: MultiBitPacketConfig, keys: tuple[str, ...], *,
                      n_null: int = DEFAULT_NULL_TRIALS, decode_first: bool = True) -> list[ObjectDetection]:
    """Rank the maximum over all 160 phases against independently drawn random keys.

    The finite Monte Carlo test uses (1 + #null >= observed)/(M + 1). It includes
    the full selection and fit procedure in every replicate and is conservative
    under exchangeability, including ties. The z transform clips only the lower
    end at the corresponding display resolution when p = 1.
    """
    if not keys:
        return []
    if not 1 <= n_null <= len(NULL_KEYS):
        raise ValueError(f"n_null must be between 1 and {len(NULL_KEYS)}")
    if set(keys).intersection(NULL_KEYS[:n_null]):
        raise ValueError("Test keys must be disjoint from Monte Carlo calibration keys")
    cfg = MultiBitPacketConfig(key=cfg.key, fps=cfg.fps, packet_frames=cfg.packet_frames,
                               ch1_chip_frames=cfg.ch1_chip_frames, ch2_y_chip_frames=cfg.ch2_y_chip_frames,
                               ch2_c_chip_frames=cfg.ch2_c_chip_frames, y_pilot_slots=cfg.y_pilot_slots,
                               c_pilot_slots=cfg.c_pilot_slots)
    layout = build_packet_layout(cfg, keys[0])
    measured = _candidate_scores(features, layout, _pilot_bank(cfg, keys))
    calibrated = _candidate_scores(features, layout, _pilot_bank(cfg, NULL_KEYS[:n_null]))
    if not np.isfinite(measured).all() or not np.isfinite(calibrated).all():
        raise FloatingPointError("Object pilot scores must be finite for Monte Carlo ranking")
    null = np.sort(np.round(calibrated.max(axis=0).astype(np.float64), 6))
    result = []
    for i, key in enumerate(keys):
        phase = int(np.argmax(measured[:, i]))
        raw = float(measured[phase, i])
        rank = int(np.searchsorted(null, round(raw, 6), side="left"))
        p = (1 + n_null - rank) / (1 + n_null)
        z = float(-ndtri(min(p, n_null / (n_null + 1))))
        details = _payload(features, layout, phase, key) if i == 0 and decode_first else ()
        result.append(ObjectDetection(z, p, phase, raw, *details))
    return result


def detect_object_video(path: Path, cfg: MultiBitPacketConfig | None = None, *,
                        key: str | None = None, n_null: int = DEFAULT_NULL_TRIALS) -> ObjectDetection:
    """Decode a video file. Only the shared key and packet geometry are needed."""
    from .renderer import decode_mp4_to_frames

    cfg = cfg or MultiBitPacketConfig()
    frames, fps = decode_mp4_to_frames(path)
    features = extract_object_features(frames, fps, cfg)
    return score_object_keys(features, cfg, (key or cfg.key,), n_null=n_null)[0]
