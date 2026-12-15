"""Classic pixel-domain DCT spread-spectrum watermark baseline.

Used to demonstrate the key physical mismatch on flat code-rendered vector graphics:
pixel-domain watermarking injects visible grain/ringing into uniform flat regions
and degrades rapidly under heavy H.264 compression unless strength is pushed visibly high.
"""

from __future__ import annotations

import hashlib

import numpy as np
from scipy.fft import dctn, idctn


def _midfreq_mask() -> np.ndarray:
    mask = np.zeros((8, 8), dtype=bool)
    # Standard mid-frequency zigzag band in 8x8 DCT
    coords = [(1, 2), (2, 1), (2, 2), (1, 3), (3, 1), (2, 3), (3, 2), (3, 3)]
    for r, c in coords:
        mask[r, c] = True
    return mask


_MID_MASK = _midfreq_mask()


def _keyed_pattern(key: str, n_blocks_h: int, n_blocks_w: int) -> np.ndarray:
    digest = hashlib.sha256(f"{key}::pixel_dct".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    return rng.choice([-1.0, 1.0], size=(n_blocks_h, n_blocks_w, int(_MID_MASK.sum())))


def embed_pixel_dct_watermark(frames_rgb: np.ndarray, key: str, strength: float = 8.0) -> np.ndarray:
    """Embed a standard 8x8 block mid-frequency DCT spread-spectrum watermark into luminance."""
    n, h, w, _ = frames_rgb.shape
    bh, bw = h // 8, w // 8
    h8, w8 = bh * 8, bw * 8
    pat = _keyed_pattern(key, bh, bw)

    out = frames_rgb.copy()
    for i in range(n):
        f = out[i, :h8, :w8].astype(np.float64)
        y = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
        blocks = y.reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3)
        coeff = dctn(blocks, axes=(2, 3), norm="ortho")
        coeff[:, :, _MID_MASK] += strength * pat
        y_mod = idctn(coeff, axes=(2, 3), norm="ortho").transpose(0, 2, 1, 3).reshape(h8, w8)
        delta = y_mod - y
        f_mod = np.clip(f + delta[..., None], 0, 255).astype(np.uint8)
        out[i, :h8, :w8] = f_mod
    return out


def detect_pixel_dct_watermark(frames_rgb: np.ndarray, key: str, sample_frames: int = 12) -> float:
    """Blindly detect the 8x8 DCT mid-frequency watermark (returns correlation z-score).

    Note: assumes uncropped, unscaled geometry (classic spatial-grid fragility!).
    """
    n, h, w, _ = frames_rgb.shape
    bh, bw = h // 8, w // 8
    h8, w8 = bh * 8, bw * 8
    pat = _keyed_pattern(key, bh, bw)

    idxs = np.linspace(0, n - 1, min(sample_frames, n), dtype=int)
    acc = np.zeros_like(pat)
    for i in idxs:
        f = frames_rgb[i, :h8, :w8].astype(np.float64)
        y = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
        blocks = y.reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3)
        coeff = dctn(blocks, axes=(2, 3), norm="ortho")
        acc += coeff[:, :, _MID_MASK]
    acc /= max(len(idxs), 1)

    x = acc.ravel()
    c = pat.ravel()
    x = x - np.mean(x)
    c = c - np.mean(c)
    denom = np.linalg.norm(x) * np.linalg.norm(c)
    if denom < 1e-9:
        return 0.0
    r = float(np.dot(x, c) / denom)
    return r * np.sqrt(len(x))
