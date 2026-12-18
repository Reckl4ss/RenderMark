"""Blind pilot-only time-scale synchronization on cached 30 Hz observations."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import ndtri

from experiments.global_features_v8 import global_features
from . import object_extractor_v6 as obj
from .extractors import _extract_ch1_signal
from .hybrid_v7 import GLOBAL_NULL_TRIALS, OBJECT_STRIDE_SCALE, global_key_scores, _global_match
from .multibit_extractor import MultiBitFeatures, decode_extracted_features
from .packet import MultiBitPacketConfig, RGB_TO_YCBCR_DELTA, build_packet_layout

# Only public protocol constants. No per-scene configuration or duration.
CFG = MultiBitPacketConfig(key="__geometry_only__")


@dataclass(frozen=True)
class Traces:
    y: np.ndarray
    cb: np.ndarray
    cr: np.ndarray
    valid: np.ndarray
    motion: np.ndarray
    moving: np.ndarray
    regions: np.ndarray | None = None
    support: np.ndarray | None = None
    local_motion: np.ndarray | None = None
    local_moving: np.ndarray | None = None


def cache_traces(frames, fps=30, *, objects=True):
    """Measure flat interiors, headroom and both motion channels once."""
    if fps != CFG.fps or len(frames) < 2:
        raise ValueError("Expected at least two RGB observations at 30 Hz")
    g = global_features(frames, fps, CFG)
    values = (g.y_res, g.cb_res, g.cr_res, g.ch2_valid, g.ch1_res, g.ch1_valid)
    if not objects:
        return Traces(*values)
    stride = max(1, round(frames.shape[1] / OBJECT_STRIDE_SCALE))
    trace, support = obj.extract_region_traces(frames, fps, stride=stride)
    stride = max(1, round(frames.shape[1] / 280))
    luma = frames[:, ::stride, ::stride] @ RGB_TO_YCBCR_DELTA[0].astype(np.float32)
    motion, valid = _extract_ch1_signal(luma, CFG.ch1_chip_frames)
    return Traces(*values, trace, support, motion, valid)


def ticks(m, scale):
    """Round nominal length from M only. Nearest tick on [0, M), half up."""
    n = max(1, round(m * scale))
    return np.minimum((2 * np.arange(n) * m + n) // (2 * n), m - 1)


def global_at(cache, idx):
    y, cb, cr, valid = (v[idx] for v in (cache.y, cache.cb, cache.cr, cache.valid))
    # Motion observations are indexed by the left endpoint of each interval.
    steps = np.minimum(idx[:-1], len(cache.motion) - 1)
    motion, moving = cache.motion[steps], cache.moving[steps]
    chroma = bool(valid.any() and (np.std(cb) > 1e-3 or np.std(cr) > 1e-3))
    return MultiBitFeatures(len(idx), CFG.fps, motion, moving, float(moving.mean()) if moving.size else 0.,
                            y, cb, cr, valid, chroma)


def object_at(cache, idx):
    """Replay v6 after resampling the measured region and support traces."""
    if cache.regions is None:
        raise ValueError("Unified search requires object traces")
    pos = np.arange(len(idx))
    trace, support = cache.regions[idx], cache.support[idx]
    period, cy, cc = CFG.packet_frames, CFG.ch2_y_chip_frames, CFG.ch2_c_chip_frames
    y, yc = obj._fold(trace[..., :1], support, pos, cy, period)
    c, count = obj._fold(trace[..., 1:], support, pos, cc, period)
    ym = obj._standardize(y, yc, 2 * cy)[..., 0]
    cm = obj._standardize(c, count, 2 * cc)
    motion = np.zeros((period, CFG.num_ch1_slots), dtype=np.float32)
    active = 0.
    if len(idx) >= 9:
        steps = np.minimum(idx[:-1], len(cache.local_motion) - 1)
        signal, valid = cache.local_motion[steps], cache.local_moving[steps]
        active = float(valid.mean())
        if valid.sum() >= 12:
            rolled, mass = obj._fold(signal[:, None, None].astype(np.float32),
                                     valid[:, None].astype(np.float32), pos[:-1], CFG.ch1_chip_frames, period)
            motion = rolled[..., 0, 0] * np.sqrt(np.minimum(mass[..., 0], 8))
            motion /= max(float(np.sqrt(np.mean(np.sum(motion ** 2, axis=1)))), 1e-6)
    return obj.ObjectFeatures(y[..., 0], c, yc, count, ym, cm, motion, trace.shape[1], active)


@dataclass(frozen=True)
class PilotScores:
    z: np.ndarray
    peak: np.ndarray
    use_object: np.ndarray
    phase: np.ndarray


@lru_cache(maxsize=8)
def _signs(keys):
    layouts = [build_packet_layout(CFG, key) for key in keys]
    return [np.stack([getattr(layout, axis + "_pilot_signs") for layout in layouts], axis=1)
            for axis in ("ch1", "y", "cb", "cr")]


def score_at(cache, idx, keys, *, unified=True):
    """Full v7 null banks at each candidate. Raw pilot peaks resolve saturated z ties."""
    fg = global_at(cache, idx)
    pg, phase, zg = global_key_scores(fg, CFG, keys)
    model = _global_match(fg, CFG)
    # Per-phase unit normalization can erase peak amplitude. For equal ranks
    # only, compare the unnormalized matched energy in the color pilot slots.
    layout = build_packet_layout(CFG, keys[0])
    peak = np.zeros(len(keys))
    for axis, slots, signs in zip(("y", "cb", "cr"),
                                  (layout.y_pilot_idx, layout.c_pilot_idx, layout.c_pilot_idx),
                                  _signs(keys)[1:]):
        if getattr(model, axis + "_pilot_w").shape[1]:
            raw = getattr(model, axis + "_raw")[phase][:, slots]
            peak += np.einsum("ij,ji->i", raw, signs)
    result = {"legacy": PilotScores(zg, peak, np.zeros_like(pg, bool), phase)}
    if unified:
        fo = object_at(cache, idx)
        scores = obj.score_object_keys(fo, CFG, keys, decode_first=False)
        po = np.array([s.p_value for s in scores])
        union = np.minimum(1., 2. * np.minimum(pg, po))
        floor = 2. / (GLOBAL_NULL_TRIALS + 1)
        select = po < pg
        result["unified"] = PilotScores(
            -ndtri(np.clip(union, floor, 1. - floor)),
            np.where(select, [s.raw_score for s in scores], peak), select,
            np.where(select, [s.best_phase for s in scores], phase))
    if any(not np.isfinite(x.z).all() for x in result.values()):
        raise FloatingPointError("Non-finite pilot score")
    return result


@dataclass(frozen=True)
class Lock:
    score: float
    speed: float
    n_hat: int
    phase: int
    branch: str
    peak: float
    evaluated: int


def search(cache, keys, *, methods=("unified", "legacy"), coarse=5, top_k=2, refine=True):
    """Blind grid in thousandths. Each method and key has its own refinement set.

    A fixed input length and nominal length determine the complete tick vector.
    Score each distinct resampling once, sharing work but never candidate choices.
    """
    keys = tuple(keys)
    if not keys or not methods or not set(methods) <= {"unified", "legacy"}:
        raise ValueError("Specify keys and valid methods")
    if coarse not in (5, 10) or top_k < 1:
        raise ValueError("Expected 5 or 10 milli-step and positive top_k")
    m = len(cache.y)
    scores = {}

    def evaluate(tick):
        n = max(1, round(m * (tick / 1000)))
        if n not in scores:
            scores[n] = score_at(cache, ticks(m, tick / 1000), keys, unified="unified" in methods)
        return n

    grid = range(900, 1121, coarse)
    initial = {t: evaluate(t) for t in grid}
    result = {}
    for method in methods:
        locks = []
        for k in range(len(keys)):
            def rank(t):
                n = max(1, round(m * (t / 1000)))
                score = scores[n][method]
                return score.z[k], score.peak[k], -abs(t * m - 1000 * n), -abs(t - 1000), -t

            pool = dict(initial)
            if refine:
                selected = set()
                for t in sorted(initial, key=rank, reverse=True):
                    if initial[t] in selected:
                        continue
                    selected.add(initial[t])
                    for u in range(max(t - 5, 900), min(1120, t + 5) + 1):
                        if u not in pool:
                            pool[u] = evaluate(u)
                    if len(selected) == top_k:
                        break
            winner = max(pool, key=rank)
            n = pool[winner]
            s = scores[n][method]
            locks.append(Lock(float(s.z[k]), winner / 1000, n, int(s.phase[k]),
                              "object" if s.use_object[k] else "global", float(s.peak[k]), len(set(pool.values()))))
        result[method] = locks
    return result


def decode(cache, key, lock):
    """Decode once, after the speed, branch and pilot phase have been fixed."""
    idx = ticks(len(cache.y), lock.speed)
    if len(idx) != lock.n_hat:
        raise ValueError("Lock length mismatch")
    if lock.branch == "object":
        bits = obj._payload(object_at(cache, idx), build_packet_layout(CFG, key), lock.phase, key)[0]
        return bits, lock.phase
    decoded = decode_extracted_features(global_at(cache, idx), CFG, key)
    return decoded.decoded_bits, decoded.best_phase
