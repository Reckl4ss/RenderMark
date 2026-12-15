"""Blind cyclic-sync detector and 32-bit soft-decision payload decoder for RenderMark v3."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.special import ndtri

from .extractors import _extract_ch1_signal, rgb_to_luma
from .packet import (
    MultiBitPacketConfig,
    PacketLayout,
    RGB_TO_YCBCR_DELTA,
    build_packet_layout,
)


@dataclass
class MultiBitDecodeResult:
    """Output of blind presence detection, cyclic sync lock, and 32-bit payload decoding."""

    # Calibrated 1-bit presence detection (pilot-only scoring; never reads ground-truth
    # payload, true trim offset, or decoded Viterbi output; calibrated via Monte Carlo null
    # conditioned on the video's key-independent filtered traces)
    ch1_z: float
    ch2_y_z: float
    ch2_cb_z: float
    ch2_cr_z: float
    joint_z: float
    raw_joint_z: float

    # Blind cyclic phase lock in source-frame units: φ ∈ [0, packet_frames - 1]
    best_phase: int
    coarse_phase: int
    ch1_active_ratio: float
    chroma_active: bool
    estimated_hue_deg: float

    # 32-bit payload decoding
    decoded_bits: np.ndarray
    viterbi_metric: float
    observed_payload_slots: int
    total_payload_slots: int


def _extract_ch2_ycc_signals(
    frames_rgb: np.ndarray,
    eff_y_chip: int,
    eff_c_chip: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate the common AC shift from locally flat and stationary RGB interiors."""
    n, h, w, _ = frames_rgb.shape
    residual = np.zeros((n, 3), dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    if n == 0 or min(h, w) < 3:
        return (*residual.T, valid)

    # Keep the original spatial grid. Coarser sampling can lose small flat
    # patches that retain chroma shifts after a 4:2:0 encode.
    stride = 2 if h >= 480 and w >= 640 else 1
    samples = frames_rgb[:, ::stride, ::stride]
    center = samples[:, 1:-1, 1:-1]
    support_min = 100
    win_y = max(2 * eff_y_chip + 1, 9)
    win_c = max(2 * eff_c_chip + 1, 9)
    window = max(win_y, win_c)
    lo = minimum_filter1d(center, window, axis=0, mode="nearest")
    hi = maximum_filter1d(center, window, axis=0, mode="nearest")
    # A local 12-level RGB range allows the few-level scheduled shifts while
    # excluding fades, moving edges and larger color excursions in this window.
    stationary = np.max(hi - lo, axis=-1) <= 12
    away_from_rails = (np.min(lo, axis=-1) > 2) & (np.max(hi, axis=-1) < 253)
    smooth_y = uniform_filter1d(center.astype(np.float32), win_y, axis=0, mode="nearest")
    smooth_c = smooth_y if win_y == win_c else uniform_filter1d(
        center.astype(np.float32), win_c, axis=0, mode="nearest"
    )

    for i in range(n):
        mid = center[i].astype(np.int16)
        flat = (
            (np.max(np.abs(mid - samples[i, 1:-1, :-2]), axis=-1) <= 2)
            & (np.max(np.abs(mid - samples[i, 1:-1, 2:]), axis=-1) <= 2)
            & (np.max(np.abs(mid - samples[i, :-2, 1:-1]), axis=-1) <= 2)
            & (np.max(np.abs(mid - samples[i, 2:, 1:-1]), axis=-1) <= 2)
        )
        support = flat & stationary[i]
        # Retain a fallback for scenes that are almost entirely clipped, since
        # discarding those pixels can remove the only surviving carrier.
        unclipped = support & away_from_rails[i]
        if np.count_nonzero(unclipped) >= support_min:
            support = unclipped
        if np.count_nonzero(support) < support_min:
            continue

        rgb = mid[support]
        values = (rgb - smooth_c[i, support]) @ RGB_TO_YCBCR_DELTA.T
        if win_y != win_c:
            values[:, 0] = (rgb - smooth_y[i, support]) @ RGB_TO_YCBCR_DELTA[0]
        # Winsorize the spatial tails so quantized codec samples still contribute
        # to the estimate while isolated motion and ringing cannot dominate it.
        low, high = np.quantile(values, (0.05, 0.95), axis=0)
        residual[i] = np.mean(np.clip(values, low, high), axis=0)
        valid[i] = True

    return (*residual.T, valid)


def _extract_ch1_from_rgb(frames_rgb: np.ndarray, chip_frames: int) -> Tuple[np.ndarray, np.ndarray]:
    """Run the existing motion extractor in bounded batches with its exact filter halo."""
    num_steps = max(0, len(frames_rgb) - 1)
    residual = np.empty(num_steps, dtype=np.float64)
    valid = np.empty(num_steps, dtype=bool)
    halo = max(chip_frames, 2)
    for start in range(0, num_steps, 16):
        end = min(start + 16, num_steps)
        lo, hi = max(0, start - halo), min(num_steps, end + halo)
        luma = rgb_to_luma(frames_rgb[lo:hi + 1])
        chunk_res, chunk_valid = _extract_ch1_signal(luma, chip_frames)
        center = slice(start - lo, end - lo)
        residual[start:end] = chunk_res[center]
        valid[start:end] = chunk_valid[center]
    return residual, valid


def _cyclic_fold_contrasts(
    residual: np.ndarray,
    valid: np.ndarray,
    base_src: np.ndarray,
    chip_frames: int,
    packet_frames: int,
    num_phases: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fold frame/step residuals modulo `packet_frames` into per-slot signed contrasts.

    Args:
        residual: 1D float64 trace.
        valid: 1D bool validity mask.
        base_src: 2D int array of shape (len(residual), step) mapping each decoded index
                  to covered source-frame indices (for phase = 0).
        chip_frames: Manchester half-symbol width in source frames.
        packet_frames: Cyclic packet period P in source frames.
        num_phases: Number of phases to evaluate (P for full cyclic sync, 1 for phase=0 only).

    Returns:
        raw: float64 array of shape (num_phases, num_slots), summed signed contrasts.
        counts: float64 array of shape (num_phases, num_slots), effective observation weights.
    """
    pair_len = 2 * chip_frames
    num_slots = packet_frames // pair_len
    idx = np.flatnonzero(valid)
    if len(idx) < 8:
        return (
            np.zeros((num_phases, num_slots), dtype=np.float64),
            np.zeros((num_phases, num_slots), dtype=np.float64),
        )

    step = base_src.shape[1]
    x = residual[idx]
    x = (x - float(np.mean(x)))[:, None] / float(step)
    src0 = base_src[idx]
    unit_w = np.full(src0.shape, 1.0 / float(step), dtype=np.float64).ravel()

    raw = np.zeros((num_phases, num_slots), dtype=np.float64)
    counts = np.zeros((num_phases, num_slots), dtype=np.float64)

    for phi in range(num_phases):
        src = (src0 + phi) % packet_frames
        slots = (src // pair_len).ravel()
        half = 1.0 - 2.0 * ((src // chip_frames) % 2).astype(np.float64)
        raw[phi] = np.bincount(slots, weights=(x * half).ravel(), minlength=num_slots)
        counts[phi] = np.bincount(slots, weights=unit_w, minlength=num_slots)

    return raw, counts


def _unit_normalize_rows(mat: np.ndarray) -> np.ndarray:
    if mat.size == 0:
        return mat
    scale = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.divide(mat, scale, out=np.zeros_like(mat), where=scale > 1e-9)


@dataclass
class _CyclicMatchModel:
    num_phases: int
    # Unit-normalized pilot contrast matrices for calibrated 1-bit presence & sync lock
    ch1_pilot_w: np.ndarray
    y_pilot_w: np.ndarray
    cb_pilot_w: np.ndarray
    cr_pilot_w: np.ndarray
    joint_scale: np.ndarray
    null_max: np.ndarray

    # Raw folded contrasts & counts across ALL slots (pilot + payload) for LLR decoding
    ch1_raw: np.ndarray
    y_raw: np.ndarray
    y_cnt: np.ndarray
    cb_raw: np.ndarray
    cb_cnt: np.ndarray
    cr_raw: np.ndarray
    cr_cnt: np.ndarray
    chroma_active: bool


@dataclass
class MultiBitFeatures:
    """Key-independent blind features extracted once per decoded video."""

    n_dec: int
    decoded_fps: float
    ch1_res: np.ndarray
    ch1_valid: np.ndarray
    ch1_active_ratio: float
    y_res: np.ndarray
    cb_res: np.ndarray
    cr_res: np.ndarray
    ch2_valid: np.ndarray
    chroma_active: bool
    _models: dict[tuple, _CyclicMatchModel] = field(default_factory=dict, repr=False)


def extract_multibit_features(
    frames_rgb: np.ndarray,
    decoded_fps: float,
    cfg: MultiBitPacketConfig,
) -> MultiBitFeatures:
    """Precompute blind Ch1 + 3-axis Ch2 (Y, Cb, Cr) residual traces once per video."""
    n_dec = len(frames_rgb)
    fps_ratio = decoded_fps / float(cfg.fps)

    eff_ch1_chip = max(1, int(round(cfg.ch1_chip_frames * fps_ratio)))
    eff_y_chip = max(1, int(round(cfg.ch2_y_chip_frames * fps_ratio)))
    eff_c_chip = max(1, int(round(cfg.ch2_c_chip_frames * fps_ratio)))

    ch1_res, ch1_valid = _extract_ch1_from_rgb(frames_rgb, eff_ch1_chip)
    ch1_active_ratio = float(np.mean(ch1_valid)) if len(ch1_valid) > 0 else 0.0

    y_res, cb_res, cr_res, ch2_valid = _extract_ch2_ycc_signals(
        frames_rgb, eff_y_chip, eff_c_chip
    )
    # Detect pure grayscale videos (Cb = Cr = 0 identically) without biasing clean color videos
    chroma_active = bool(
        np.any(ch2_valid)
        and (float(np.std(cb_res)) > 1e-3 or float(np.std(cr_res)) > 1e-3)
    )

    return MultiBitFeatures(
        n_dec=n_dec,
        decoded_fps=decoded_fps,
        ch1_res=ch1_res,
        ch1_valid=ch1_valid,
        ch1_active_ratio=ch1_active_ratio,
        y_res=y_res,
        cb_res=cb_res,
        cr_res=cr_res,
        ch2_valid=ch2_valid,
        chroma_active=chroma_active,
    )


def _simulate_cyclic_null_max(
    ch1_w: np.ndarray,
    y_w: np.ndarray,
    cb_w: np.ndarray,
    cr_w: np.ndarray,
    joint_scale: np.ndarray,
    n_trials: int = 32768,
) -> np.ndarray:
    """Monte Carlo null distribution of max_{phi} joint_pilot_score matching exact pilot generator.

    Mirrors the exact orthogonality constraint <cb_pilot, cr_pilot> == 0 from build_packet_layout
    so the null tail is exact for wrong-key and clean-video hypotheses across all cyclic phases.
    """
    inv_scale = 1.0 / joint_scale[:, None]
    w_ch1 = ch1_w * inv_scale if ch1_w.shape[1] else None
    w_y = y_w * inv_scale if y_w.shape[1] else None
    w_cb = cb_w * inv_scale if cb_w.shape[1] else None
    w_cr = cr_w * inv_scale if cr_w.shape[1] else None

    rng = np.random.default_rng(9182736)
    null_max = np.empty(n_trials, dtype=np.float64)
    n_phases = len(joint_scale)
    n_c = cb_w.shape[1]
    half_c = n_c // 2

    for start in range(0, n_trials, 1024):
        stop = min(start + 1024, n_trials)
        b = stop - start
        acc = np.zeros((b, n_phases), dtype=np.float64)

        if w_ch1 is not None:
            s1 = 2.0 * rng.integers(0, 2, size=(b, w_ch1.shape[1]), dtype=np.int8) - 1.0
            acc += s1 @ w_ch1.T
        if w_y is not None:
            sy = 2.0 * rng.integers(0, 2, size=(b, w_y.shape[1]), dtype=np.int8) - 1.0
            acc += sy @ w_y.T
        if w_cb is not None and w_cr is not None and n_c > 0:
            scb = 2.0 * rng.integers(0, 2, size=(b, n_c), dtype=np.int8) - 1.0
            # Exact orthogonal cr signs: random balanced {+1, -1} permutation times cb
            # Vectorized random permutation per row via argsort of uniform draws
            order = np.argsort(rng.random((b, n_c)), axis=1)
            rel = np.where(order < half_c, 1.0, -1.0)
            scr = scb * rel
            acc += scb @ w_cb.T + scr @ w_cr.T

        null_max[start:stop] = np.round(np.max(acc, axis=1), 12)

    null_max.sort()
    return null_max


def _build_cyclic_match_model(
    feat: MultiBitFeatures,
    cfg: MultiBitPacketConfig,
    allow_cyclic_sync: bool,
) -> _CyclicMatchModel:
    num_phases = cfg.packet_frames if allow_cyclic_sync else 1
    fps_ratio = cfg.fps / max(feat.decoded_fps, 1.0)

    # Slot indices depend only on geometry, NOT on the secret key
    geo_layout = build_packet_layout(cfg, key="__geometry_only__")

    # Channel 1 cyclic contrasts
    ch1_raw = np.zeros((num_phases, 0), dtype=np.float64)
    ch1_pilot_w = np.zeros((num_phases, 0), dtype=np.float64)
    if cfg.enable_ch1 and feat.ch1_active_ratio >= 0.15:
        step = max(1, round(fps_ratio)) if fps_ratio > 4.0 / 3.0 else 1
        src_ch1 = np.arange(len(feat.ch1_res), dtype=np.int64)[:, None] * step + np.arange(
            step, dtype=np.int64
        )
        ch1_raw, _ = _cyclic_fold_contrasts(
            feat.ch1_res,
            feat.ch1_valid,
            src_ch1,
            cfg.ch1_chip_frames,
            cfg.packet_frames,
            num_phases,
        )
        ch1_pilot_w = _unit_normalize_rows(ch1_raw)

    # Channel 2 (Y, Cb, Cr) cyclic contrasts
    src_ch2 = np.rint(np.arange(len(feat.y_res), dtype=np.float64) * fps_ratio).astype(np.int64)[
        :, None
    ]

    if cfg.enable_ch2 and np.any(feat.ch2_valid):
        y_raw, y_cnt = _cyclic_fold_contrasts(
            feat.y_res, feat.ch2_valid, src_ch2, cfg.ch2_y_chip_frames, cfg.packet_frames, num_phases
        )
        cb_raw, cb_cnt = _cyclic_fold_contrasts(
            feat.cb_res, feat.ch2_valid, src_ch2, cfg.ch2_c_chip_frames, cfg.packet_frames, num_phases
        )
        cr_raw, cr_cnt = _cyclic_fold_contrasts(
            feat.cr_res, feat.ch2_valid, src_ch2, cfg.ch2_c_chip_frames, cfg.packet_frames, num_phases
        )
        y_pilot_w = _unit_normalize_rows(y_raw[:, geo_layout.y_pilot_idx])
        if feat.chroma_active:
            cb_pilot_w = _unit_normalize_rows(cb_raw[:, geo_layout.c_pilot_idx])
            cr_pilot_w = _unit_normalize_rows(cr_raw[:, geo_layout.c_pilot_idx])
        else:
            cb_pilot_w = np.zeros((num_phases, 0), dtype=np.float64)
            cr_pilot_w = np.zeros((num_phases, 0), dtype=np.float64)
    else:
        y_raw = np.zeros((num_phases, cfg.num_y_slots), dtype=np.float64)
        y_cnt = np.zeros_like(y_raw)
        cb_raw = np.zeros((num_phases, cfg.num_c_slots), dtype=np.float64)
        cb_cnt = np.zeros_like(cb_raw)
        cr_raw = np.zeros((num_phases, cfg.num_c_slots), dtype=np.float64)
        cr_cnt = np.zeros_like(cr_raw)
        y_pilot_w = np.zeros((num_phases, 0), dtype=np.float64)
        cb_pilot_w = np.zeros((num_phases, 0), dtype=np.float64)
        cr_pilot_w = np.zeros((num_phases, 0), dtype=np.float64)

    active_channels = (
        np.any(ch1_pilot_w, axis=1).astype(np.int64)
        + np.any(y_pilot_w, axis=1).astype(np.int64)
        + np.any(cb_pilot_w, axis=1).astype(np.int64)
        + np.any(cr_pilot_w, axis=1).astype(np.int64)
    )
    joint_scale = np.sqrt(np.maximum(active_channels, 1).astype(np.float64))

    null_max = np.empty(0, dtype=np.float64)
    if num_phases > 1 and np.any(active_channels):
        null_max = _simulate_cyclic_null_max(
            ch1_pilot_w, y_pilot_w, cb_pilot_w, cr_pilot_w, joint_scale
        )

    return _CyclicMatchModel(
        num_phases=num_phases,
        ch1_pilot_w=ch1_pilot_w,
        y_pilot_w=y_pilot_w,
        cb_pilot_w=cb_pilot_w,
        cr_pilot_w=cr_pilot_w,
        joint_scale=joint_scale,
        null_max=null_max,
        ch1_raw=ch1_raw,
        y_raw=y_raw,
        y_cnt=y_cnt,
        cb_raw=cb_raw,
        cb_cnt=cb_cnt,
        cr_raw=cr_raw,
        cr_cnt=cr_cnt,
        chroma_active=feat.chroma_active,
    )


def _estimate_chroma_rotation(
    cb_raw: np.ndarray,
    cr_raw: np.ndarray,
    c_cnt: np.ndarray,
    layout: PacketLayout,
) -> Tuple[np.ndarray, float]:
    """Estimate proper 2x2 chroma rotation matrix from the 12 orthogonal (Cb, Cr) pilot slots.

    Returns (R_unmix, hue_deg) where R_unmix = R.T un-rotates observed (cb, cr) back to
    original watermark axes. Falls back to identity if insufficient pilot observations or SNR.
    """
    eye = np.eye(2, dtype=np.float64)
    p_idx = layout.c_pilot_idx
    cnt = c_cnt[p_idx]
    obs = cnt > 0.25
    if int(np.count_nonzero(obs)) < 6:
        return eye, 0.0

    y_mat = np.vstack(
        [
            cb_raw[p_idx[obs]] / cnt[obs],
            cr_raw[p_idx[obs]] / cnt[obs],
        ]
    )
    p_mat = np.vstack([layout.cb_pilot_signs[obs], layout.cr_pilot_signs[obs]])
    gram = p_mat @ p_mat.T
    if abs(float(np.linalg.det(gram))) < 1e-6:
        return eye, 0.0

    a_hat = y_mat @ p_mat.T @ np.linalg.inv(gram)
    # Reject reflections (negative determinant) so channel inversion/noise never triggers
    # an invalid 180-deg flip or false rotation.
    if float(np.linalg.det(a_hat)) <= 0.0:
        return eye, 0.0

    # Closest proper rotation via 2x2 SVD (Procrustes)
    u, s, vt = np.linalg.svd(a_hat)
    if float(s[0]) < 0.08:
        return eye, 0.0
    det_sign = 1.0 if float(np.linalg.det(u @ vt)) >= 0.0 else -1.0
    r_mat = u @ np.diag([1.0, det_sign]) @ vt

    # Require strong pilot fit (R^2 >= 2/3) to prevent fitting random noise on clean/wrong-key clips
    pred = a_hat @ p_mat
    sig_pow = float(np.sum(pred ** 2))
    res_pow = float(np.sum((y_mat - pred) ** 2))
    if sig_pow < 2.0 * res_pow:
        return eye, 0.0

    hue_rad = float(np.arctan2(r_mat[1, 0], r_mat[0, 0]))
    hue_deg = float(np.degrees(hue_rad))
    return r_mat.T, hue_deg


def _estimate_channel_llr_scale(
    raw: np.ndarray,
    cnt: np.ndarray,
    pilot_idx: np.ndarray,
    pilot_signs: np.ndarray,
) -> float:
    """Estimate optimal Gaussian LLR scale (mu / sigma^2) blindly from a channel's own pilots."""
    c = cnt[pilot_idx]
    obs = c > 0.25
    if int(np.count_nonzero(obs)) < 3:
        return 0.0
    r = raw[pilot_idx[obs]]
    c_obs = c[obs]
    p = pilot_signs[obs]

    total_c = float(np.sum(c_obs))
    mu = float(np.sum(r * p)) / max(total_c, 1e-9)
    if mu <= 0.0:
        return 0.0

    resid = r - mu * c_obs * p
    var = float(np.mean((resid ** 2) / np.maximum(c_obs, 0.25)))
    # Prevent a nearly noiseless channel from dominating other high-SNR channels infinitely
    var_floor = (0.15 * max(mu, 0.1)) ** 2
    return mu / max(var, var_floor)


def decode_extracted_features(
    feat: MultiBitFeatures,
    cfg: MultiBitPacketConfig,
    test_key: str,
    allow_cyclic_sync: bool = True,
) -> MultiBitDecodeResult:
    """Blindly detect presence, lock cyclic phase φ, and decode the 32-bit payload."""
    from .codec import decode_payload_symbols

    cache_key = (
        cfg.fps,
        cfg.packet_frames,
        cfg.ch1_chip_frames,
        cfg.ch2_y_chip_frames,
        cfg.ch2_c_chip_frames,
        cfg.y_pilot_slots,
        cfg.c_pilot_slots,
        cfg.enable_ch1,
        cfg.enable_ch2,
        allow_cyclic_sync,
    )
    if cache_key not in feat._models:
        feat._models[cache_key] = _build_cyclic_match_model(feat, cfg, allow_cyclic_sync)
    model = feat._models[cache_key]
    layout = build_packet_layout(cfg, key=test_key)

    n_p = model.num_phases
    s_ch1 = (
        model.ch1_pilot_w @ layout.ch1_pilot_signs
        if model.ch1_pilot_w.shape[1]
        else np.zeros(n_p, dtype=np.float64)
    )
    s_y = (
        model.y_pilot_w @ layout.y_pilot_signs
        if model.y_pilot_w.shape[1]
        else np.zeros(n_p, dtype=np.float64)
    )
    s_cb = (
        model.cb_pilot_w @ layout.cb_pilot_signs
        if model.cb_pilot_w.shape[1]
        else np.zeros(n_p, dtype=np.float64)
    )
    s_cr = (
        model.cr_pilot_w @ layout.cr_pilot_signs
        if model.cr_pilot_w.shape[1]
        else np.zeros(n_p, dtype=np.float64)
    )

    joint = (s_ch1 + s_y + s_cb + s_cr) / model.joint_scale
    coarse_phi = int(np.argmax(joint))
    raw_joint_z = float(joint[coarse_phi])
    joint_z = raw_joint_z

    # Sub-chip phase refinement: per-phase L2 normalization flattens the triangular
    # autocorrelation peak of wide chips (e.g., Y with chip=4 when chroma/Ch1 are absent).
    # Within ±2 source frames of the unit-norm peak, break near-ties by scale-preserving
    # matched-filter energy normalized by each channel's global max norm.
    best_phi = coarse_phi
    if n_p > 1:
        candidates = [(coarse_phi + d) % n_p for d in range(-2, 3)]
        near_peak = [p for p in candidates if joint[p] >= raw_joint_z - 0.35]
        if len(near_peak) > 1:
            def _peak_energy(phi: int) -> float:
                e = 0.0
                if model.ch1_raw.shape[1]:
                    denom = float(np.max(np.linalg.norm(model.ch1_raw, axis=1)))
                    if denom > 1e-9:
                        e += float(model.ch1_raw[phi] @ layout.ch1_pilot_signs) / denom
                if model.y_pilot_w.shape[1]:
                    yp = model.y_raw[:, layout.y_pilot_idx]
                    denom = float(np.max(np.linalg.norm(yp, axis=1)))
                    if denom > 1e-9:
                        e += float(yp[phi] @ layout.y_pilot_signs) / denom
                if model.cb_pilot_w.shape[1]:
                    cbp = model.cb_raw[:, layout.c_pilot_idx]
                    denom = float(np.max(np.linalg.norm(cbp, axis=1)))
                    if denom > 1e-9:
                        e += float(cbp[phi] @ layout.cb_pilot_signs) / denom
                if model.cr_pilot_w.shape[1]:
                    crp = model.cr_raw[:, layout.c_pilot_idx]
                    denom = float(np.max(np.linalg.norm(crp, axis=1)))
                    if denom > 1e-9:
                        e += float(crp[phi] @ layout.cr_pilot_signs) / denom
                return e

            best_phi = max(near_peak, key=_peak_energy)

    if len(model.null_max):
        rounded = np.round(raw_joint_z, 12)
        if model.null_max[0] == rounded == model.null_max[-1]:
            joint_z = 0.0
        else:
            below = int(np.searchsorted(model.null_max, rounded, side="left"))
            n_null = len(model.null_max)
            tail = (1 + n_null - below) / (n_null + 1)
            joint_z = float(-ndtri(min(tail, n_null / (n_null + 1))))

    # Extract folded raw contrasts at the locked phase
    y_r = model.y_raw[best_phi].copy()
    y_c = model.y_cnt[best_phi]
    cb_r = model.cb_raw[best_phi].copy()
    cr_r = model.cr_raw[best_phi].copy()
    c_c = model.cb_cnt[best_phi]

    # Pilot-aided 2x2 chroma un-rotation (neutralizes hue shifts, identity when unrotated)
    hue_deg = 0.0
    if model.chroma_active:
        r_unmix, hue_deg = _estimate_chroma_rotation(cb_r, cr_r, c_c, layout)
        if not np.allclose(r_unmix, np.eye(2), atol=1e-3):
            stacked = np.vstack([cb_r, cr_r])
            unmixed = r_unmix @ stacked
            cb_r, cr_r = unmixed[0], unmixed[1]

    # Estimate per-channel LLR weights blindly from each channel's own Sync Pilots
    w_y = _estimate_channel_llr_scale(y_r, y_c, layout.y_pilot_idx, layout.y_pilot_signs)
    w_cb = (
        _estimate_channel_llr_scale(cb_r, c_c, layout.c_pilot_idx, layout.cb_pilot_signs)
        if model.chroma_active
        else 0.0
    )
    w_cr = (
        _estimate_channel_llr_scale(cr_r, c_c, layout.c_pilot_idx, layout.cr_pilot_signs)
        if model.chroma_active
        else 0.0
    )

    soft_y = w_y * y_r[layout.y_payload_idx]
    soft_cb = w_cb * cb_r[layout.c_payload_idx]
    soft_cr = w_cr * cr_r[layout.c_payload_idx]
    soft_64 = np.concatenate([soft_y, soft_cb, soft_cr])

    # Explicitly zero out unobserved slots (exact erasures)
    obs_mask = np.concatenate(
        [
            y_c[layout.y_payload_idx] > 0.25,
            (c_c[layout.c_payload_idx] > 0.25) & model.chroma_active,
            (c_c[layout.c_payload_idx] > 0.25) & model.chroma_active,
        ]
    )
    soft_64 = np.where(obs_mask, soft_64, 0.0)

    # Normalize RMS scale for numerical cleanliness (strictly preserves sign & relative LLR)
    nz = soft_64[soft_64 != 0.0]
    if len(nz) > 0:
        rms = float(np.sqrt(np.mean(nz ** 2)))
        if rms > 1e-12:
            soft_64 = soft_64 / rms

    decoded_bits, viterbi_metric = decode_payload_symbols(soft_64, test_key)

    return MultiBitDecodeResult(
        ch1_z=float(s_ch1[best_phi]),
        ch2_y_z=float(s_y[best_phi]),
        ch2_cb_z=float(s_cb[best_phi]),
        ch2_cr_z=float(s_cr[best_phi]),
        joint_z=joint_z,
        raw_joint_z=raw_joint_z,
        best_phase=best_phi,
        coarse_phase=coarse_phi,
        ch1_active_ratio=feat.ch1_active_ratio,
        chroma_active=model.chroma_active,
        estimated_hue_deg=hue_deg,
        decoded_bits=decoded_bits,
        viterbi_metric=float(viterbi_metric),
        observed_payload_slots=int(np.count_nonzero(obs_mask)),
        total_payload_slots=len(soft_64),
    )


def detect_and_decode_multibit(
    frames_rgb: np.ndarray,
    decoded_fps: float,
    cfg: MultiBitPacketConfig,
    test_key: str,
    allow_cyclic_sync: bool = True,
) -> MultiBitDecodeResult:
    """End-to-end blind detector and 32-bit payload decoder for decoded RGB video frames."""
    feat = extract_multibit_features(frames_rgb, decoded_fps, cfg)
    return decode_extracted_features(
        feat, cfg, test_key=test_key, allow_cyclic_sync=allow_cyclic_sync
    )
