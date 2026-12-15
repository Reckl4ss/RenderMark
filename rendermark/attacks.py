"""FFmpeg media distortion / attack suite for RenderMark sanity checks."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict


def _run_ffmpeg(args: list[str]) -> None:
    cmd = ["ffmpeg", "-y", "-loglevel", "error"] + args
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg attack failed: {proc.stderr.strip()}")


def run_attack_suite(master_mp4: Path, out_dir: Path) -> Dict[str, Path]:
    """Generate attacked MP4 variants from a lossless master MP4."""
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: Dict[str, Path] = {}

    # 1. Clean H.264 high-quality web delivery (CRF 18)
    p_crf18 = out_dir / "crf18.mp4"
    _run_ffmpeg([
        "-i", str(master_mp4),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", str(p_crf18),
    ])
    outputs["crf18"] = p_crf18

    # 2. Standard web re-encoding (H.264 CRF 28)
    p_crf28 = out_dir / "crf28.mp4"
    _run_ffmpeg([
        "-i", str(master_mp4),
        "-c:v", "libx264", "-preset", "medium", "-crf", "28",
        "-pix_fmt", "yuv420p", str(p_crf28),
    ])
    outputs["crf28"] = p_crf28

    # 3. Heavy compression (H.264 CRF 32)
    p_crf32 = out_dir / "crf32.mp4"
    _run_ffmpeg([
        "-i", str(master_mp4),
        "-c:v", "libx264", "-preset", "medium", "-crf", "32",
        "-pix_fmt", "yuv420p", str(p_crf32),
    ])
    outputs["crf32"] = p_crf32

    # 4. Compound spatial attack: CRF 28 + 10% border crop + downscale to 480p
    p_crop_scale = out_dir / "crf28_crop10_480p.mp4"
    _run_ffmpeg([
        "-i", str(master_mp4),
        "-vf", "crop=iw*0.9:ih*0.9:iw*0.05:ih*0.05,scale=-2:480",
        "-c:v", "libx264", "-preset", "medium", "-crf", "28",
        "-pix_fmt", "yuv420p", str(p_crop_scale),
    ])
    outputs["crf28_crop10_480p"] = p_crop_scale

    # 5. Temporal attack A: CRF 28 + frame-rate halving (30fps -> 15fps)
    p_fps15 = out_dir / "crf28_fps15.mp4"
    _run_ffmpeg([
        "-i", str(master_mp4),
        "-vf", "fps=15",
        "-c:v", "libx264", "-preset", "medium", "-crf", "28",
        "-pix_fmt", "yuv420p", str(p_fps15),
    ])
    outputs["crf28_fps15"] = p_fps15

    # 6. Temporal attack B: CRF 28 + head trim (drop first 0.50s -> tests blind sync!)
    p_trim = out_dir / "crf28_trim05s.mp4"
    _run_ffmpeg([
        "-ss", "0.50",
        "-i", str(master_mp4),
        "-c:v", "libx264", "-preset", "medium", "-crf", "28",
        "-pix_fmt", "yuv420p", str(p_trim),
    ])
    outputs["crf28_trim05s"] = p_trim

    return outputs
