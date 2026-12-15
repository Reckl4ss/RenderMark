"""Memory-bounded equivalent of the v7 global Ch2 trace at 30 fps."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from rendermark.extractors import rgb_to_luma
from rendermark.multibit_extractor import MultiBitFeatures, _extract_ch2_ycc_signals
from rendermark.packet import RGB_TO_YCBCR_DELTA


def global_color_trace(frames, y_chip, c_chip):
    """Compute the same 9-frame support and sums without clip-sized float arrays."""
    if (max(2 * y_chip + 1, 9), max(2 * c_chip + 1, 9)) != (9, 9):
        return _extract_ch2_ycc_signals(frames, y_chip, c_chip)
    try:
        import cv2
    except ImportError:
        return _extract_ch2_ycc_signals(frames, y_chip, c_chip)

    n, h, w, _ = frames.shape
    stride = 2 if h >= 480 and w >= 640 else 1
    sampled = np.ascontiguousarray(frames[:, ::stride, ::stride])
    interior = np.ascontiguousarray(sampled[:, 1:-1, 1:-1])
    if n == 0 or not interior.size:
        return _extract_ch2_ycc_signals(frames, y_chip, c_chip)

    residual = np.zeros((n, 3), dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    total = 5 * interior[0].astype(np.uint16)
    for i in range(1, 5):
        cv2.add(total, interior[min(i, n - 1)], dst=total, dtype=cv2.CV_16U)
    for i, mid in enumerate(interior):
        lo = mid.copy()
        hi = mid.copy()
        for offset in (-4, -3, -2, -1, 1, 2, 3, 4):
            neighbor = interior[min(n - 1, max(0, i + offset))]
            cv2.min(lo, neighbor, dst=lo)
            cv2.max(hi, neighbor, dst=hi)
        support = cv2.inRange(cv2.absdiff(hi, lo), (0, 0, 0), (12, 12, 12))
        for neighbor in (sampled[i, 1:-1, :-2], sampled[i, 1:-1, 2:],
                         sampled[i, :-2, 1:-1], sampled[i, 2:, 1:-1]):
            flat = cv2.inRange(cv2.absdiff(mid, neighbor), (0, 0, 0), (2, 2, 2))
            cv2.bitwise_and(support, flat, dst=support)
        unclipped = cv2.bitwise_and(cv2.inRange(lo, (3, 3, 3), (255, 255, 255)),
                                    cv2.inRange(hi, (0, 0, 0), (252, 252, 252)))
        cv2.bitwise_and(unclipped, support, dst=unclipped)
        if cv2.countNonZero(unclipped) >= 100:
            support = unclipped
        if cv2.countNonZero(support) >= 100:
            mask = support != 0
            rgb = mid[mask].astype(np.int16)
            baseline = total[mask].astype(np.float32) / 9.
            values = (rgb - baseline) @ RGB_TO_YCBCR_DELTA.T
            low, high = np.quantile(values, (.05, .95), axis=0)
            residual[i] = np.mean(np.clip(values, low, high), axis=0)
            valid[i] = True
        cv2.subtract(total, interior[max(0, i - 4)], dst=total, dtype=cv2.CV_16U)
        cv2.add(total, interior[min(n - 1, i + 5)], dst=total, dtype=cv2.CV_16U)
    return (*residual.T, valid)


def global_motion_trace(frames, chip):
    """Keep only adjacent luminance frames and reproduce the v7 filter halos."""
    energy = np.empty(max(0, len(frames) - 1), dtype=np.float64)
    if not len(energy):
        return energy, np.empty(0, dtype=bool)
    previous = rgb_to_luma(frames[0])
    for i, rgb in enumerate(frames[1:]):
        current = rgb_to_luma(rgb)
        energy[i] = np.count_nonzero(np.abs(current - previous) > 10.) / current.size
        previous = current
    log_energy = np.log(energy + 1e-6)
    win = max(2 * chip + 1, 5)
    halo = max(chip, 2)
    residual = np.empty_like(energy)
    for start in range(0, len(energy), 16):
        end = min(start + 16, len(energy))
        lo, hi = max(0, start - halo), min(len(energy), end + halo)
        local = log_energy[lo:hi]
        residual[start:end] = (local - uniform_filter1d(local, size=win, mode="nearest"))[start - lo:end - lo]
    return residual, energy > .0008


def global_features(frames, fps, cfg):
    ratio = fps / cfg.fps
    y, cb, cr, valid = global_color_trace(frames, max(1, round(cfg.ch2_y_chip_frames * ratio)),
                                         max(1, round(cfg.ch2_c_chip_frames * ratio)))
    if cfg.enable_ch1:
        motion, motion_valid = global_motion_trace(frames, max(1, round(cfg.ch1_chip_frames * ratio)))
    else:
        motion, motion_valid = np.empty(0), np.empty(0, dtype=bool)
    chroma = bool(valid.any() and (np.std(cb) > 1e-3 or np.std(cr) > 1e-3))
    return MultiBitFeatures(n_dec=len(frames), decoded_fps=fps, ch1_res=motion, ch1_valid=motion_valid,
                            ch1_active_ratio=float(motion_valid.mean()) if len(motion_valid) else 0.,
                            y_res=y, cb_res=cb, cr_res=cr, ch2_valid=valid, chroma_active=chroma)
