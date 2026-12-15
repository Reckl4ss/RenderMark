"""Global RGB correction and score summaries."""

import numpy as np
from scipy.ndimage import uniform_filter1d


def global_deflicker_offsets(means: np.ndarray) -> np.ndarray:
    """One symmetric nine-frame box filter on each full-frame RGB mean trace."""
    return uniform_filter1d(means.astype(np.float64), 9, mode="nearest", axis=0) - means


def apply_global_offset(frame: np.ndarray, offset: np.ndarray):
    # Translation rounds once back onto the source RGB grid before H.264 encoding.
    return np.clip(frame.astype(np.int16) + np.rint(offset).astype(np.int16), 0, 255).astype(np.uint8)


def adaptive_global_deflicker(frames: np.ndarray) -> np.ndarray:
    """White-box global-carrier attack with a frame-wide DC correction in RGB."""
    offsets = global_deflicker_offsets(frames.mean(axis=(1, 2)))
    return np.stack([apply_global_offset(frame, offset) for frame, offset in zip(frames, offsets)])


def score_summary(scores):
    z = np.asarray(scores, dtype=np.float64)
    return {"n": len(z), "mean_z": float(z.mean()), "std_z": float(z.std()), "max_z": float(z.max()),
            **{f"fpr_{t}": float(np.mean(z > t)) for t in (2.33, 3.09)},
            **{f"above_{t}": int(np.count_nonzero(z > t)) for t in (2.33, 3.09)}}
