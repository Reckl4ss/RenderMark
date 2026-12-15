"""Frame-accurate Playwright headless Chromium renderer for HTML/SVG/JS shots."""

from __future__ import annotations

from dataclasses import replace
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

from .hooks import VIRTUAL_CLOCK_INIT_JS
from .packet import (
    MultiBitPacketConfig,
    build_multibit_schedule,
    select_adaptive_ch2_betas,
)
from .schedule import (
    WatermarkConfig,
    build_flat_luminance_shifts,
    build_virtual_timestamps_ms,
)


def encode_frames_to_mp4(
    frames_rgb: np.ndarray,
    out_mp4: Path,
    fps: int = 30,
    crf: int = 0,
    preset: str = "ultrafast",
) -> Path:
    """Encode an (N, H, W, 3) uint8 RGB array to MP4 via FFmpeg rawvideo pipe.

    When crf == 0, uses yuv444p lossless (libx264 -crf 0) as the exact reference master.
    Otherwise uses standard web delivery yuv420p.
    """
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    n, h, w, c = frames_rgb.shape
    assert c == 3 and frames_rgb.dtype == np.uint8

    pix_fmt = "yuv444p" if crf == 0 else "yuv420p"
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        pix_fmt,
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    proc.stdin.write(frames_rgb.tobytes())
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg encoding failed with exit code {ret}")
    return out_mp4


def decode_mp4_to_frames(mp4_path: Path) -> tuple[np.ndarray, float]:
    """Decode any MP4 to (N, H, W, 3) uint8 RGB array and return (frames, fps)."""
    probe_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate",
        "-of",
        "csv=p=0",
        str(mp4_path),
    ]
    probe_out = subprocess.check_output(probe_cmd, text=True).strip().split(",")
    w, h = int(probe_out[0]), int(probe_out[1])
    num, den = probe_out[2].split("/")
    fps = float(num) / float(den)

    decode_cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(mp4_path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    raw = subprocess.check_output(decode_cmd)
    frame_bytes = w * h * 3
    n = len(raw) // frame_bytes
    frames = np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8).reshape((n, h, w, 3)).copy()
    return frames, fps


def _render_html_with_schedule(
    html_path: Path,
    timestamps_ms: np.ndarray,
    delta_payload: list,
    width: int,
    height: int,
    fps: int,
    out_mp4: Optional[Path] = None,
) -> np.ndarray:
    """Shared deterministic headless-Chromium renderer given per-frame timestamps and Ch2 deltas."""
    from io import BytesIO
    from PIL import Image
    from playwright.sync_api import sync_playwright

    n = len(timestamps_ms)
    frames = np.empty((n, height, width, 3), dtype=np.uint8)
    url = html_path.resolve().as_uri()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": width, "height": height},
            device_scale_factor=1,
        )
        page = context.new_page()
        page.add_init_script(VIRTUAL_CLOCK_INIT_JS)
        page.goto(url, wait_until="load")

        # Initial settle tick at t=0
        page.evaluate("([t, d]) => window.__rmSetFrame(t, d)", [0.0, delta_payload[0]])

        for i in range(n):
            page.evaluate(
                "([t, d]) => window.__rmSetFrame(t, d)",
                [float(timestamps_ms[i]), delta_payload[i]],
            )
            png_bytes = page.screenshot(type="png")
            img = Image.open(BytesIO(png_bytes)).convert("RGB")
            frames[i] = np.asarray(img, dtype=np.uint8)

        browser.close()

    if out_mp4 is not None:
        encode_frames_to_mp4(frames, out_mp4, fps=fps, crf=0)
    return frames


def render_html_shot(
    html_path: Path,
    cfg: WatermarkConfig,
    watermarked: bool = True,
    out_mp4: Optional[Path] = None,
) -> np.ndarray:
    """Render an HTML/SVG/JS animation deterministically into (N, H, W, 3) uint8 RGB frames."""
    n = cfg.num_frames
    timestamps_ms, _ = build_virtual_timestamps_ms(
        key=cfg.key,
        num_frames=n,
        fps=cfg.fps,
        alpha=cfg.ch1_alpha,
        chip_frames=cfg.ch1_chip_frames,
        enabled=(watermarked and cfg.enable_ch1),
    )
    delta_y, _ = build_flat_luminance_shifts(
        key=cfg.key,
        num_frames=n,
        beta=cfg.ch2_beta,
        chip_frames=cfg.ch2_chip_frames,
        enabled=(watermarked and cfg.enable_ch2),
    )
    return _render_html_with_schedule(
        html_path=html_path,
        timestamps_ms=timestamps_ms,
        delta_payload=[float(v) for v in delta_y],
        width=cfg.width,
        height=cfg.height,
        fps=cfg.fps,
        out_mp4=out_mp4,
    )


def render_html_shot_multibit(
    html_path: Path,
    cfg: MultiBitPacketConfig,
    payload_bits: np.ndarray,
    watermarked: bool = True,
    out_mp4: Optional[Path] = None,
) -> np.ndarray:
    """Render an HTML/SVG/JS shot with RenderMark v3 32-bit cyclic packet modulation.

    When `watermarked=True` and `cfg.adaptive_luminance=True`, probes the settled initial frame
    (t=0, zero shift) inside the same Chromium session to measure scene mean luminance and
    smoothly adapt `(ch2_beta_y, ch2_beta_c)` via `select_adaptive_ch2_betas`.
    """
    if not (watermarked and cfg.enable_ch2 and cfg.adaptive_luminance):
        timestamps_ms, delta_rgb, _ = build_multibit_schedule(
            cfg=cfg,
            payload_bits=payload_bits,
            watermarked=watermarked,
        )
        delta_list = [[float(r), float(g), float(b)] for r, g, b in delta_rgb]
        return _render_html_with_schedule(
            html_path=html_path,
            timestamps_ms=timestamps_ms,
            delta_payload=delta_list,
            width=cfg.width,
            height=cfg.height,
            fps=cfg.fps,
            out_mp4=out_mp4,
        )

    from io import BytesIO
    from PIL import Image
    from playwright.sync_api import sync_playwright

    n = cfg.num_frames
    frames = np.empty((n, cfg.height, cfg.width, 3), dtype=np.uint8)
    url = html_path.resolve().as_uri()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": cfg.width, "height": cfg.height},
            device_scale_factor=1,
        )
        page = context.new_page()
        page.add_init_script(VIRTUAL_CLOCK_INIT_JS)
        page.goto(url, wait_until="load")

        # Probe clean settled frame at t=0 to measure scene luminance for Weber adaptation
        page.evaluate("([t, d]) => window.__rmSetFrame(t, d)", [0.0, [0.0, 0.0, 0.0]])
        probe_rgb = np.asarray(
            Image.open(BytesIO(page.screenshot(type="png"))).convert("RGB"),
            dtype=np.float64,
        )
        mean_luma = float(
            np.mean(0.299 * probe_rgb[..., 0] + 0.587 * probe_rgb[..., 1] + 0.114 * probe_rgb[..., 2])
        )
        eff_by, eff_bc = select_adaptive_ch2_betas(mean_luma, cfg.ch2_beta_y, cfg.ch2_beta_c)
        eff_cfg = replace(cfg, ch2_beta_y=eff_by, ch2_beta_c=eff_bc)

        timestamps_ms, delta_rgb, _ = build_multibit_schedule(
            cfg=eff_cfg,
            payload_bits=payload_bits,
            watermarked=True,
        )
        delta_list = [[float(r), float(g), float(b)] for r, g, b in delta_rgb]

        for i in range(n):
            page.evaluate(
                "([t, d]) => window.__rmSetFrame(t, d)",
                [float(timestamps_ms[i]), delta_list[i]],
            )
            png_bytes = page.screenshot(type="png")
            img = Image.open(BytesIO(png_bytes)).convert("RGB")
            frames[i] = np.asarray(img, dtype=np.uint8)

        browser.close()

    if out_mp4 is not None:
        encode_frames_to_mp4(frames, out_mp4, fps=cfg.fps, crf=0)
    return frames
