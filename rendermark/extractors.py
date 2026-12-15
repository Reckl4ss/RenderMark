"""Blind pixel-domain extractors for RenderMark (zero reference video, zero source code)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.special import ndtri

from .schedule import WatermarkConfig, generate_balanced_chips


@dataclass
class DetectionResult:
    ch1_z: float
    ch2_z: float
    joint_z: float
    ch1_active_ratio: float
    ch1_best_lag: int
    ch2_best_lag: int


def rgb_to_luma(frames_rgb: np.ndarray) -> np.ndarray:
    """Convert (N, H, W, 3) uint8 RGB frames to float64 BT.601 luminance Y in [0, 255]."""
    # Keep the original float64 arithmetic order without copying three full
    # float64 color planes at once.
    luma = np.multiply(frames_rgb[..., 0], 0.299, dtype=np.float64)
    luma += np.multiply(frames_rgb[..., 1], 0.587, dtype=np.float64)
    luma += np.multiply(frames_rgb[..., 2], 0.114, dtype=np.float64)
    return luma


def _extract_ch1_signal(luma: np.ndarray, chip_frames: int) -> Tuple[np.ndarray, np.ndarray]:
    """Extract blind log-motion-energy residual signal for Channel 1.

    Uses edge-motion swept area (|diff| > 10.0) so Channel 2's tiny flat-region
    DC modulation (<= 4 gray levels on transition) causes ZERO crosstalk into Ch1!
    For moving vector shapes, swept edge area = Perimeter * speed(t) * dt_n, so
    log(E_n) - MovingAvg(log(E_n)) cancels both unknown speed(t) and spatial scale c.
    """
    diffs = luma[1:] - luma[:-1]
    np.abs(diffs, out=diffs)
    # Threshold at 10.0 cleanly isolates true moving vector edges from flat-DC shifts & H.264 jitter
    moving_energy = np.mean(diffs > 10.0, axis=(1, 2), dtype=np.float64)
    eps = 1e-6
    valid = moving_energy > 0.0008  # Require >= 0.08% pixels actively sweeping edges

    log_e = np.log(moving_energy + eps)
    win = max(2 * chip_frames + 1, 5)
    smooth = uniform_filter1d(log_e, size=win, mode="nearest")
    residual = log_e - smooth
    return residual, valid


def _extract_ch2_signal(luma: np.ndarray, chip_frames: int) -> Tuple[np.ndarray, np.ndarray]:
    """Measure a single DC trace on fixed, temporally stable flat interiors.

    The mask uses spatial contrast and temporal range, independent of the key
    and the absolute brightness. A crop can reweight the surviving surfaces,
    while their luminance changes retain their original sign.
    """
    n, h, w = luma.shape
    if n == 0:
        return np.zeros(n), np.zeros(n, dtype=bool)

    stride = 2 if (h >= 480 and w >= 640) else 1
    sub = luma[:, ::stride, ::stride]
    mid = sub[n // 2]
    center = mid[1:-1, 1:-1]
    flat = (
        (np.abs(center - mid[1:-1, :-2]) < 2)
        & (np.abs(center - mid[1:-1, 2:]) < 2)
        & (np.abs(center - mid[:-2, 1:-1]) < 2)
        & (np.abs(center - mid[2:, 1:-1]) < 2)
    )
    interior = sub[:, 1:-1, 1:-1]
    # Leave headroom for a four-level symbol transition and codec variation.
    stable_flat = flat & (np.ptp(interior, axis=0) <= 12)
    if np.count_nonzero(stable_flat) < 100:
        return np.zeros(n), np.zeros(n, dtype=bool)

    series = np.mean(interior, axis=(1, 2), where=stable_flat)
    win = max(2 * chip_frames + 1, 9)
    smooth = uniform_filter1d(series, size=win, mode="nearest")
    return series - smooth, np.ones(n, dtype=bool)


def _pair_contrasts(
    residual: np.ndarray,
    valid: np.ndarray,
    source_indices: np.ndarray,
    chip_frames: int,
    max_lag: int,
) -> np.ndarray:
    """Collapse frame products into one coefficient per independent Manchester bit."""
    idx = np.flatnonzero(valid)
    if len(idx) < 8:
        return np.zeros((max_lag + 1, 0))
    x = residual[idx]
    x = (x - x.mean())[:, None] / source_indices.shape[1]
    pair_len = 2 * chip_frames
    num_pairs = 1 + source_indices[idx[-1] + max_lag, -1] // pair_len
    contrasts = np.zeros((max_lag + 1, num_pairs))
    for lag in range(max_lag + 1):
        source = source_indices[idx + lag]
        half = 1 - 2 * (source // chip_frames % 2)
        contrasts[lag] = np.bincount(
            (source // pair_len).ravel(), weights=(x * half).ravel(), minlength=num_pairs,
        )
    # A dot product with independent fair signs has variance ||contrasts||².
    scale = np.linalg.norm(contrasts, axis=1, keepdims=True)
    return np.divide(contrasts, scale, out=np.zeros_like(contrasts), where=scale > 1e-9)


@dataclass
class _MatchModel:
    ch1: np.ndarray
    ch2: np.ndarray
    joint_scale: np.ndarray
    null_max: np.ndarray


@dataclass
class ExtractedFeatures:
    n_dec: int
    decoded_fps: float
    eff_ch1_chip: int
    eff_ch2_chip: int
    ch1_res: np.ndarray
    ch1_valid: np.ndarray
    ch1_active_ratio: float
    ch2_res: np.ndarray
    ch2_valid: np.ndarray
    _match_models: dict[tuple, _MatchModel] = field(default_factory=dict, repr=False)


def extract_blind_features(
    frames_rgb: np.ndarray,
    decoded_fps: float,
    cfg: WatermarkConfig,
) -> ExtractedFeatures:
    """Precompute blind Channel 1 + Channel 2 residual signals once per video."""
    luma = rgb_to_luma(frames_rgb)
    n_dec = len(luma)
    fps_ratio = decoded_fps / float(cfg.fps)
    eff_ch1_chip = max(1, int(round(cfg.ch1_chip_frames * fps_ratio)))
    eff_ch2_chip = max(1, int(round(cfg.ch2_chip_frames * fps_ratio)))

    ch1_res, ch1_valid = _extract_ch1_signal(luma, eff_ch1_chip)
    ch1_active_ratio = float(np.mean(ch1_valid)) if len(ch1_valid) > 0 else 0.0
    ch2_res, ch2_valid = _extract_ch2_signal(luma, eff_ch2_chip)

    return ExtractedFeatures(
        n_dec=n_dec,
        decoded_fps=decoded_fps,
        eff_ch1_chip=eff_ch1_chip,
        eff_ch2_chip=eff_ch2_chip,
        ch1_res=ch1_res,
        ch1_valid=ch1_valid,
        ch1_active_ratio=ch1_active_ratio,
        ch2_res=ch2_res,
        ch2_valid=ch2_valid,
    )


def _build_match_model(feat: ExtractedFeatures, cfg: WatermarkConfig, max_lag: int) -> _MatchModel:
    rows = max_lag + 1
    ch1 = np.zeros((rows, 0))
    ch2 = np.zeros((rows, 0))
    fps_ratio = cfg.fps / max(feat.decoded_fps, 1.0)
    if cfg.enable_ch1 and feat.ch1_active_ratio >= 0.15:
        step = max(1, round(fps_ratio)) if fps_ratio > 4 / 3 else 1
        src = np.arange(len(feat.ch1_res) + max_lag)[:, None] * step + np.arange(step)
        ch1 = _pair_contrasts(feat.ch1_res, feat.ch1_valid, src, cfg.ch1_chip_frames, max_lag)
    if cfg.enable_ch2:
        src = np.rint(np.arange(len(feat.ch2_res) + max_lag) * fps_ratio).astype(int)
        ch2 = _pair_contrasts(feat.ch2_res, feat.ch2_valid, src[:, None], cfg.ch2_chip_frames, max_lag)

    active_channels = np.any(ch1, axis=1).astype(int) + np.any(ch2, axis=1)
    joint_scale = np.sqrt(np.maximum(active_channels, 1))
    null_max = np.empty(0)
    if max_lag and np.any(active_channels):
        # Condition on the key-independent features and simulate the same lag
        # maximum with independent fair signs, preserving correlation across lags.
        weights = np.concatenate((ch1, ch2), axis=1) / joint_scale[:, None]
        rng = np.random.default_rng(741290)
        null_max = np.empty(32768)
        for start in range(0, len(null_max), 1024):
            stop = min(start + 1024, len(null_max))
            signs = 2.0 * rng.integers(0, 2, size=(stop - start, weights.shape[1]), dtype=np.int8) - 1.0
            null_max[start:stop] = np.round(np.max(signs @ weights.T, axis=1), 12)
        null_max.sort()
    return _MatchModel(ch1, ch2, joint_scale, null_max)


def _score_pairs(weights: np.ndarray, key: str, salt: str, chip_frames: int) -> np.ndarray:
    pair_len = 2 * chip_frames
    carrier = generate_balanced_chips(key, salt, weights.shape[1] * pair_len, chip_frames)
    return weights @ carrier[::pair_len]


def score_extracted_features(
    feat: ExtractedFeatures,
    cfg: WatermarkConfig,
    test_key: str,
    allow_lag_search: bool = True,
) -> DetectionResult:
    """Score a key blind, with one common lag for both channels."""
    max_lag = int(round(feat.decoded_fps)) if allow_lag_search else 0
    cache_key = (cfg.fps, cfg.ch1_chip_frames, cfg.ch2_chip_frames, cfg.enable_ch1, cfg.enable_ch2, max_lag)
    if cache_key not in feat._match_models:
        feat._match_models[cache_key] = _build_match_model(feat, cfg, max_lag)
    model = feat._match_models[cache_key]
    ch1 = _score_pairs(model.ch1, test_key, "ch1_motion_phase", cfg.ch1_chip_frames)
    ch2 = _score_pairs(model.ch2, test_key, "ch2_flat_dc", cfg.ch2_chip_frames)
    joint = (ch1 + ch2) / model.joint_scale
    lag = int(np.argmax(joint))
    joint_z = float(joint[lag])
    if len(model.null_max):
        rounded = np.round(joint_z, 12)
        if model.null_max[0] == rounded == model.null_max[-1]:
            joint_z = 0.0
        else:
            # Conservative one-sided Monte Carlo tail: ties count against
            # detection. Bound the low score so the JSON stays finite.
            below = np.searchsorted(model.null_max, rounded, side="left")
            n_null = len(model.null_max)
            tail = (1 + n_null - below) / (n_null + 1)
            joint_z = float(-ndtri(min(tail, n_null / (n_null + 1))))

    return DetectionResult(
        ch1_z=float(ch1[lag]),
        ch2_z=float(ch2[lag]),
        joint_z=joint_z,
        ch1_active_ratio=feat.ch1_active_ratio,
        ch1_best_lag=lag if np.any(model.ch1[lag]) else 0,
        ch2_best_lag=lag if np.any(model.ch2[lag]) else 0,
    )


def detect_watermark(
    frames_rgb: np.ndarray,
    decoded_fps: float,
    cfg: WatermarkConfig,
    test_key: str,
    allow_lag_search: bool = True,
) -> DetectionResult:
    """Blindly detect RenderMark dual-channel watermark from decoded RGB video frames."""
    feat = extract_blind_features(frames_rgb, decoded_fps, cfg)
    return score_extracted_features(feat, cfg, test_key=test_key, allow_lag_search=allow_lag_search)
