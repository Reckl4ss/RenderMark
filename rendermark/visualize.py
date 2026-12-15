"""Lightweight Pillow + NumPy visual comparison sheets and Markdown summary reports.

Generates side-by-side comparison PNGs (original crop, watermarked crop, and 20x amplified
residual heatmap) so visual grain / JND haloing on flat vector regions is immediately visible
without needing matplotlib.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def make_residual_heatmap(
    clean_frame: np.ndarray,
    test_frame: np.ndarray,
    gain: float = 20.0,
) -> np.ndarray:
    """Amplify |test - clean| by `gain` and map to a high-contrast RGB heatmap.

    Dark navy = 0 residual (clean flat surface); cyan/yellow/red = injected pixel distortion.
    """
    diff = np.abs(test_frame.astype(np.float32) - clean_frame.astype(np.float32))
    mag = np.clip(np.mean(diff, axis=-1) * gain, 0.0, 255.0) / 255.0

    # Simple perceptually clear 4-stop palette: navy -> blue -> amber -> red
    r = np.clip(np.where(mag < 0.5, mag * 2.0 * 60.0, 60.0 + (mag - 0.5) * 2.0 * 195.0), 0, 255)
    g = np.clip(np.where(mag < 0.5, 18.0 + mag * 2.0 * 180.0, 198.0 - (mag - 0.5) * 2.0 * 140.0), 0, 255)
    b = np.clip(np.where(mag < 0.35, 36.0 + mag / 0.35 * 190.0, 226.0 * np.maximum(0.0, 1.0 - (mag - 0.35) / 0.65)), 0, 255)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _center_crop(frame: np.ndarray, crop_w: int = 384, crop_h: int = 240) -> np.ndarray:
    h, w = frame.shape[:2]
    cw = min(crop_w, w)
    ch = min(crop_h, h)
    y0 = max(0, (h - ch) // 2)
    x0 = max(0, (w - cw) // 2)
    return frame[y0 : y0 + ch, x0 : x0 + cw]


def save_visual_comparison_sheet(
    shot_name: str,
    clean_frame: np.ndarray,
    method_frames: Mapping[str, np.ndarray],
    method_captions: Mapping[str, str],
    out_png: Path,
    residual_gain: float = 20.0,
) -> Path:
    """Create a 2-row comparison grid: Row 1 = watermarked crop, Row 2 = 20x residual heatmap."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    clean_crop = _center_crop(clean_frame)
    ch, cw = clean_crop.shape[:2]

    columns: List[Tuple[str, np.ndarray, np.ndarray, str]] = [
        (
            "Clean Reference",
            clean_crop,
            make_residual_heatmap(clean_crop, clean_crop, gain=residual_gain),
            "Ground truth (0 distortion)",
        )
    ]
    for name, frame in method_frames.items():
        crop = _center_crop(frame, crop_w=cw, crop_h=ch)
        heat = make_residual_heatmap(clean_crop, crop, gain=residual_gain)
        columns.append((name, crop, heat, method_captions.get(name, "")))

    pad = 16
    header_h = 64
    col_title_h = 44
    row_gap = 28
    footer_h = 26
    total_w = pad + len(columns) * (cw + pad)
    total_h = header_h + col_title_h + ch + row_gap + ch + footer_h + pad

    canvas = Image.new("RGB", (total_w, total_h), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(20)
    f_sub = _load_font(13)
    f_lbl = _load_font(15)

    draw.text((pad, 14), f"RenderMark v2 Visual & Residual Comparison — {shot_name}", fill=(15, 23, 42), font=f_title)
    draw.text(
        (pad, 40),
        f"Top: center crop ({cw}x{ch}) | Bottom: {int(residual_gain)}x amplified |wm - clean| residual (dark navy = zero spatial grain)",
        fill=(71, 85, 105),
        font=f_sub,
    )

    y_top = header_h + col_title_h
    y_bot = y_top + ch + row_gap

    for idx, (label, img_arr, heat_arr, caption) in enumerate(columns):
        x = pad + idx * (cw + pad)
        draw.text((x, header_h + 2), label, fill=(15, 23, 42), font=f_lbl)
        draw.text((x, header_h + 22), caption[:54], fill=(71, 85, 105), font=f_sub)

        canvas.paste(Image.fromarray(img_arr), (x, y_top))
        draw.rectangle([x, y_top, x + cw - 1, y_top + ch - 1], outline=(203, 213, 225), width=1)

        draw.text((x, y_top + ch + 7), f"{int(residual_gain)}x Residual Map", fill=(51, 65, 85), font=f_sub)
        canvas.paste(Image.fromarray(heat_arr), (x, y_bot))
        draw.rectangle([x, y_bot, x + cw - 1, y_bot + ch - 1], outline=(203, 213, 225), width=1)

    canvas.save(out_png)
    return out_png


def build_markdown_summary(report: Dict[str, object]) -> str:
    """Render a compact Markdown report suitable for sharing results quickly."""
    shots: Dict[str, dict] = report.get("shots", {})  # type: ignore[assignment]
    agg: Dict[str, dict] = report.get("aggregate", {})  # type: ignore[assignment]
    methods: List[str] = report.get("methods", ["rendermark", "pixel_dct"])  # type: ignore[assignment]

    lines = [
        "# RenderMark v2 Comparison Summary",
        "",
        f"- Shots evaluated: **{len(shots)}** (`{', '.join(shots.keys())}`)",
        f"- Methods: **{', '.join(methods)}**",
        f"- Elapsed: `{report.get('elapsed_sec', 0)}s`",
        "",
        "## 1. Visual Fidelity (Mean Across Shots)",
        "",
        "| Method | Mean PSNR (dB) | Mean SSIM | Flat-Region Noise Var (lower = cleaner) |",
        "| :--- | ---: | ---: | ---: |",
    ]

    for m in methods:
        psnrs, ssims, fvars = [], [], []
        for sdata in shots.values():
            q = sdata.get("quality", {}).get(m)
            if q:
                psnrs.append(q["psnr"])
                ssims.append(q["ssim"])
                fvars.append(q["flat_noise_var"])
        if psnrs:
            lines.append(
                f"| **{m}** | {np.mean(psnrs):.2f} | {np.mean(ssims):.4f} | `{np.mean(fvars):.6f}` |"
            )

    lines.extend([
        "",
        "## 2. Blind Detection Across Attacks",
        "",
    ])

    header = "| Attack | RenderMark Joint_z | RenderMark AUC | RenderMark TPR@1%FPR |"
    sep = "| :--- | ---: | ---: | ---: |"
    if "pixel_dct" in methods:
        header += " Pixel-DCT z |"
        sep += " ---: |"
    for nm in ("videoseal", "pixelseal"):
        if nm in methods:
            header += f" {nm} BitAcc | {nm} z |"
            sep += " ---: | ---: |"
    lines.extend([header, sep])

    for atk, adata in agg.items():
        row = (
            f"| `{atk}` | {adata['rendermark_mean_joint_z']:.2f} | "
            f"{adata['rendermark_auc']:.3f} | {adata['rendermark_tpr_at_1pct_fpr']*100:.1f}% |"
        )
        if "pixel_dct" in methods:
            row += f" {adata.get('pixel_dct_mean_z', 0.0):.2f} |"
        for nm in ("videoseal", "pixelseal"):
            if nm in methods:
                ba = adata.get(f"{nm}_mean_bit_acc", 0.5) * 100.0
                bz = adata.get(f"{nm}_mean_z", 0.0)
                row += f" {ba:.1f}% | {bz:.2f} |"
        lines.append(row)

    lines.append("")
    return "\n".join(lines)
