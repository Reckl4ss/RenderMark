"""Visual quality and detection statistics metrics."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.ndimage import binary_erosion, uniform_filter


def compute_psnr(clean_rgb: np.ndarray, test_rgb: np.ndarray) -> float:
    """Mean PSNR (dB) across frames."""
    n = min(len(clean_rgb), len(test_rgb))
    diff = clean_rgb[:n].astype(np.float64) - test_rgb[:n].astype(np.float64)
    mse = float(np.mean(diff ** 2))
    if mse < 1e-12:
        return 99.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def compute_ssim(clean_rgb: np.ndarray, test_rgb: np.ndarray, sample_frames: int = 15) -> float:
    """Fast mean luminance SSIM across sampled frames."""
    n = min(len(clean_rgb), len(test_rgb))
    idxs = np.linspace(0, n - 1, min(sample_frames, n), dtype=int)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    scores = []
    for i in idxs:
        a = clean_rgb[i].astype(np.float64)
        b = test_rgb[i].astype(np.float64)
        ya = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
        yb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
        mu_a = uniform_filter(ya, size=11)
        mu_b = uniform_filter(yb, size=11)
        sig_a2 = np.maximum(uniform_filter(ya * ya, size=11) - mu_a * mu_a, 0.0)
        sig_b2 = np.maximum(uniform_filter(yb * yb, size=11) - mu_b * mu_b, 0.0)
        sig_ab = uniform_filter(ya * yb, size=11) - mu_a * mu_b
        num = (2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)
        den = (mu_a * mu_a + mu_b * mu_b + c1) * (sig_a2 + sig_b2 + c2)
        scores.append(float(np.mean(num / den)))
    return float(np.mean(scores))


def compute_flat_region_noise_stats(
    clean_rgb: np.ndarray,
    test_rgb: np.ndarray,
    sample_frames: int = 15,
) -> dict[str, float]:
    """Measure local spatial variance inside clean flat vector interiors with coverage metadata.

    Distinguishes true zero variance from unmeasurable frames (num_valid_frames == 0).
    """
    n = min(len(clean_rgb), len(test_rgb))
    idxs = np.linspace(0, n - 1, min(sample_frames, n), dtype=int)
    vars_list: list[float] = []
    pixel_counts: list[int] = []
    for i in idxs:
        a = clean_rgb[i].astype(np.float64)
        b = test_rgb[i].astype(np.float64)
        ya = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
        yb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
        # Erode by 9px so sub-frame motion shifts of sharp edges do not count as flat grain.
        mu_a = uniform_filter(ya, size=5)
        var_a = np.maximum(uniform_filter(ya * ya, size=5) - mu_a * mu_a, 0.0)
        flat_mask = binary_erosion(var_a < 0.05, iterations=9)
        cnt = int(np.sum(flat_mask))
        if cnt < 100:
            continue
        mu_b = uniform_filter(yb, size=5)
        var_b = np.maximum(uniform_filter(yb * yb, size=5) - mu_b * mu_b, 0.0)
        vars_list.append(float(np.mean(var_b[flat_mask])))
        pixel_counts.append(cnt)
    return {
        "flat_noise_var": float(np.mean(vars_list)) if vars_list else float("nan"),
        "valid_frames": float(len(vars_list)),
        "mean_flat_pixels": float(np.mean(pixel_counts)) if pixel_counts else 0.0,
    }


def compute_flat_region_noise_variance(
    clean_rgb: np.ndarray,
    test_rgb: np.ndarray,
    sample_frames: int = 15,
) -> float:
    """Measure local spatial variance injected INSIDE flat vector regions of the clean video."""
    stats = compute_flat_region_noise_stats(clean_rgb, test_rgb, sample_frames=sample_frames)
    val = stats["flat_noise_var"]
    return 0.0 if np.isnan(val) else val


def _srgb_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert (..., 3) uint8 sRGB values to CIE L*a*b* (D65 illuminant) in pure NumPy."""
    c = rgb_u8.astype(np.float64) / 255.0
    # sRGB gamma expansion -> linear RGB
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    r = lin[..., 0]
    g = lin[..., 1]
    b = lin[..., 2]
    # Linear sRGB -> CIE XYZ (D65), normalized by D65 reference white
    xn = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    yn = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    zn = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    delta = 6.0 / 29.0
    t0 = delta ** 3
    inv_3d2 = 1.0 / (3.0 * delta * delta)
    c4_29 = 4.0 / 29.0
    fx = np.where(xn > t0, np.cbrt(np.maximum(xn, 0.0)), xn * inv_3d2 + c4_29)
    fy = np.where(yn > t0, np.cbrt(np.maximum(yn, 0.0)), yn * inv_3d2 + c4_29)
    fz = np.where(zn > t0, np.cbrt(np.maximum(zn, 0.0)), zn * inv_3d2 + c4_29)
    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return np.stack([l_star, a_star, b_star], axis=-1)


def compute_chroma_and_lab_metrics(
    clean_rgb: np.ndarray,
    test_rgb: np.ndarray,
    sample_frames: int = 20,
) -> dict[str, float]:
    """Compute perceptual CIE76 Delta-E (whole frame & flat interior) and Cb/Cr PSNR.

    Reference scale for CIE76 Delta-E:
      < 1.0: imperceptible; 1.0-2.0: barely noticeable in close side-by-side; > 3.5: clear shift.
    """
    n = min(len(clean_rgb), len(test_rgb))
    idxs = np.linspace(0, n - 1, min(sample_frames, n), dtype=int)
    de_all: list[float] = []
    de_flat: list[float] = []
    cb_mse_list: list[float] = []
    cr_mse_list: list[float] = []

    for i in idxs:
        a_u8 = clean_rgb[i]
        b_u8 = test_rgb[i]
        lab_a = _srgb_to_lab(a_u8)
        lab_b = _srgb_to_lab(b_u8)
        de_map = np.linalg.norm(lab_a - lab_b, axis=-1)
        de_all.append(float(np.mean(de_map)))

        a = a_u8.astype(np.float64)
        b = b_u8.astype(np.float64)
        ya = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
        mu_a = uniform_filter(ya, size=5)
        var_a = np.maximum(uniform_filter(ya * ya, size=5) - mu_a * mu_a, 0.0)
        flat_mask = binary_erosion(var_a < 0.05, iterations=9)
        if int(np.sum(flat_mask)) >= 100:
            de_flat.append(float(np.mean(de_map[flat_mask])))

        cba = -0.168736 * a[..., 0] - 0.331264 * a[..., 1] + 0.5 * a[..., 2]
        cbb = -0.168736 * b[..., 0] - 0.331264 * b[..., 1] + 0.5 * b[..., 2]
        cra = 0.5 * a[..., 0] - 0.418688 * a[..., 1] - 0.081312 * a[..., 2]
        crb = 0.5 * b[..., 0] - 0.418688 * b[..., 1] - 0.081312 * b[..., 2]
        cb_mse_list.append(float(np.mean((cba - cbb) ** 2)))
        cr_mse_list.append(float(np.mean((cra - crb) ** 2)))

    cb_mse = float(np.mean(cb_mse_list)) if cb_mse_list else 0.0
    cr_mse = float(np.mean(cr_mse_list)) if cr_mse_list else 0.0
    psnr_cb = 99.0 if cb_mse < 1e-12 else float(10.0 * np.log10((255.0 ** 2) / cb_mse))
    psnr_cr = 99.0 if cr_mse < 1e-12 else float(10.0 * np.log10((255.0 ** 2) / cr_mse))

    return {
        "mean_delta_e": float(np.mean(de_all)) if de_all else 0.0,
        "flat_delta_e": float(np.mean(de_flat)) if de_flat else float("nan"),
        "psnr_cb": psnr_cb,
        "psnr_cr": psnr_cr,
    }


def compute_temporal_flicker_metrics(
    clean_rgb: np.ndarray,
    test_rgb: np.ndarray,
) -> dict[str, float]:
    """Quantify temporal flicker injected by watermarking across full frames and static flat regions.

    Measures:
      - full_dt_luma_mae: mean |(Y_w[t]-Y_w[t-1]) - (Y_c[t]-Y_c[t-1])| across all pixels (0..255).
      - flat_dt_luma_mae: same temporal luma jump error restricted to temporally stable flat pixels.
      - flat_dt_chroma_mae: mean chroma temporal jump error sqrt(dCb^2 + dCr^2) on stable flat pixels.
      - flat_dt_lab_de: mean frame-to-frame perceptual CIE76 Delta-E jump on stable flat pixels
        (direct measure of visible flicker on uniform backgrounds; < 1.0 is below JND).
    """
    n = min(len(clean_rgb), len(test_rgb))
    if n < 2:
        return {
            "full_dt_luma_mae": 0.0,
            "flat_dt_luma_mae": float("nan"),
            "flat_dt_chroma_mae": float("nan"),
            "flat_dt_lab_de": float("nan"),
            "stable_flat_ratio": 0.0,
        }

    h, w = clean_rgb.shape[1], clean_rgb.shape[2]
    stride = 2 if (h >= 480 and w >= 640) else 1
    c_sub = clean_rgb[:n, ::stride, ::stride].astype(np.float64)
    t_sub = test_rgb[:n, ::stride, ::stride].astype(np.float64)

    yc = 0.299 * c_sub[..., 0] + 0.587 * c_sub[..., 1] + 0.114 * c_sub[..., 2]
    yt = 0.299 * t_sub[..., 0] + 0.587 * t_sub[..., 1] + 0.114 * t_sub[..., 2]
    dyc = yc[1:] - yc[:-1]
    dyt = yt[1:] - yt[:-1]
    full_dt_luma_mae = float(np.mean(np.abs(dyt - dyc)))

    # Identify temporally static flat pixels from the CLEAN video (key-independent ground truth)
    mid = yc[n // 2]
    center = mid[1:-1, 1:-1]
    flat = (
        (np.abs(center - mid[1:-1, :-2]) < 1.5)
        & (np.abs(center - mid[1:-1, 2:]) < 1.5)
        & (np.abs(center - mid[:-2, 1:-1]) < 1.5)
        & (np.abs(center - mid[2:, 1:-1]) < 1.5)
    )
    yc_int = yc[:, 1:-1, 1:-1]
    stable_flat = flat & (np.ptp(yc_int, axis=0) <= 1.0)
    flat_count = int(np.count_nonzero(stable_flat))
    total_px = int(stable_flat.size)
    if flat_count < 100:
        return {
            "full_dt_luma_mae": full_dt_luma_mae,
            "flat_dt_luma_mae": float("nan"),
            "flat_dt_chroma_mae": float("nan"),
            "flat_dt_lab_de": float("nan"),
            "stable_flat_ratio": float(flat_count) / max(total_px, 1),
        }

    # Measure temporal differences strictly on the static flat pixels
    dyt_flat = (yt[1:, 1:-1, 1:-1] - yt[:-1, 1:-1, 1:-1])[:, stable_flat]
    dyc_flat = (yc[1:, 1:-1, 1:-1] - yc[:-1, 1:-1, 1:-1])[:, stable_flat]
    flat_dt_luma_mae = float(np.mean(np.abs(dyt_flat - dyc_flat)))

    cbc = -0.168736 * c_sub[..., 0] - 0.331264 * c_sub[..., 1] + 0.5 * c_sub[..., 2]
    cbt = -0.168736 * t_sub[..., 0] - 0.331264 * t_sub[..., 1] + 0.5 * t_sub[..., 2]
    crc = 0.5 * c_sub[..., 0] - 0.418688 * c_sub[..., 1] - 0.081312 * c_sub[..., 2]
    crt = 0.5 * t_sub[..., 0] - 0.418688 * t_sub[..., 1] - 0.081312 * t_sub[..., 2]

    dcb_diff = ((cbt[1:, 1:-1, 1:-1] - cbt[:-1, 1:-1, 1:-1]) - (cbc[1:, 1:-1, 1:-1] - cbc[:-1, 1:-1, 1:-1]))[:, stable_flat]
    dcr_diff = ((crt[1:, 1:-1, 1:-1] - crt[:-1, 1:-1, 1:-1]) - (crc[1:, 1:-1, 1:-1] - crc[:-1, 1:-1, 1:-1]))[:, stable_flat]
    flat_dt_chroma_mae = float(np.mean(np.sqrt(dcb_diff ** 2 + dcr_diff ** 2)))

    # Compute mean frame-to-frame CIE76 Delta-E jump on sampled flat pixels (max 4096 pixels for speed)
    flat_rgb_t = t_sub[:, 1:-1, 1:-1, :][:, stable_flat, :]
    if flat_rgb_t.shape[1] > 4096:
        pick = np.linspace(0, flat_rgb_t.shape[1] - 1, 4096, dtype=int)
        flat_rgb_t = flat_rgb_t[:, pick, :]
    lab_t = _srgb_to_lab(np.clip(np.rint(flat_rgb_t), 0, 255).astype(np.uint8))
    dt_de = np.linalg.norm(lab_t[1:] - lab_t[:-1], axis=-1)
    flat_dt_lab_de = float(np.mean(dt_de))

    return {
        "full_dt_luma_mae": full_dt_luma_mae,
        "flat_dt_luma_mae": flat_dt_luma_mae,
        "flat_dt_chroma_mae": flat_dt_chroma_mae,
        "flat_dt_lab_de": flat_dt_lab_de,
        "stable_flat_ratio": float(flat_count) / max(total_px, 1),
    }


def compute_roc_auc_and_tpr_at_fpr(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    target_fpr: float = 0.01,
) -> tuple[float, float]:
    """Compute ROC AUC and TPR @ target_fpr from positive and negative score arrays."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return 0.0, 0.0
    # Mann-Whitney U statistic for exact ROC AUC
    comparisons = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :])
    auc = float(np.mean(comparisons))
    thresh = float(np.quantile(neg, 1.0 - target_fpr))
    tpr = float(np.mean(pos > thresh))
    return auc, tpr
