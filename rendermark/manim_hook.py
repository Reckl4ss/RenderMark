"""Capture and mark Cairo Scene frames without editing their construct methods."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import subprocess
from uuid import uuid4

import numpy as np

from .packet import MultiBitPacketConfig, build_multibit_schedule, select_adaptive_ch2_betas


def segment_timestamp(t: float, frame: int, timestamps_ms: np.ndarray, fps: int, run_time: float) -> float:
    """Apply the global clock offset to Manim's local play time."""
    offset = timestamps_ms[frame] / 1000 - frame / fps
    return min(run_time, max(0.0, t + offset))


class FrameSchedule:
    """One unchanged packet schedule, calibrated on the unmodified first Cairo frame."""

    def __init__(self, cfg: MultiBitPacketConfig, payload: np.ndarray, watermarked: bool,
                 black_headroom: int = 0):
        if not isinstance(black_headroom, int) or not 0 <= black_headroom <= 255:
            raise ValueError("black_headroom must be an integer in [0, 255]")
        self.cfg = cfg
        self.payload = payload
        self.watermarked = watermarked
        self.black_headroom = black_headroom if watermarked else 0
        self.timestamps_ms, self.delta_rgb, _ = build_multibit_schedule(cfg, payload, watermarked)
        self.mean_luma = None
        self.betas = (cfg.ch2_beta_y, cfg.ch2_beta_c)
        self._lookup = self._build_lookup()

    def _build_lookup(self) -> np.ndarray:
        palette = np.arange(256, dtype=np.float64)[None, :, None]
        return np.clip(np.rint(palette + self.delta_rgb[:, None, :]), 0, 255).astype(np.uint8)

    def probe(self, rgb: np.ndarray) -> None:
        self.mean_luma = float(rgb.mean(axis=(0, 1)) @ [0.299, 0.587, 0.114])
        if self.cfg.adaptive_luminance:
            self.betas = select_adaptive_ch2_betas(self.mean_luma, self.cfg.ch2_beta_y, self.cfg.ch2_beta_c)
            calibrated = replace(self.cfg, ch2_beta_y=self.betas[0], ch2_beta_c=self.betas[1])
            _, self.delta_rgb, _ = build_multibit_schedule(calibrated, self.payload, self.watermarked)
            self._lookup = self._build_lookup()

    def composite(self, rgb: np.ndarray, frame: int) -> np.ndarray:
        if frame == 0:
            self.probe(rgb)
        if not self.watermarked or (not self.cfg.enable_ch2 and not self.black_headroom):
            return np.ascontiguousarray(rgb)
        table = self._lookup[frame]
        marked = np.empty(rgb.shape, dtype=np.uint8)
        for channel in range(3):
            marked[..., channel] = table[rgb[..., channel], channel]
        if self.black_headroom:
            marked[np.all(rgb == 0, axis=-1)] = table[self.black_headroom]
        return marked


@dataclass(frozen=True)
class RenderCapture:
    frames: int
    rgb_sha256: str
    frame0_mean_luma: float
    ch2_betas: tuple[float, float]


def capture_scene(scene_class, cfg: MultiBitPacketConfig, payload: np.ndarray,
                  sink: Callable[[np.ndarray], None], *, watermarked: bool = True,
                  black_headroom: int = 0, background_color=None, media_dir: Path = Path("media"),
                  seed: int = 0) -> RenderCapture:
    """Wrap a normal Cairo Scene and stream compositor RGB to a caller-supplied sink.

    Frame zero has time zero in both variants. Its unmodified Cairo buffer is
    the clean luminance probe, taken before any headroom or packet color shift.
    Manim still owns play boundaries, animation completion and the camera.
    """
    from manim import Scene, tempconfig
    from manim.renderer.cairo_renderer import CairoRenderer

    if not issubclass(scene_class, Scene):
        raise TypeError("scene_class must be a Manim Scene subclass")
    if cfg.num_frames <= 0:
        raise ValueError("Rendering requires at least one configured frame")
    schedule = FrameSchedule(cfg, payload, watermarked, black_headroom)
    frame_index = 0
    digest = sha256()

    class WatermarkScene(scene_class):
        def update_to_time(self, t):
            if not watermarked or not cfg.enable_ch1 or cfg.ch1_alpha <= 0 or self.renderer.skip_animations:
                return super().update_to_time(t)
            if frame_index >= cfg.num_frames:
                raise ValueError(f"{scene_class.__name__} exceeded {cfg.num_frames} configured frames")
            adjusted = segment_timestamp(t, frame_index, schedule.timestamps_ms, cfg.fps, self.duration)
            # Scene.time is used by some updaters. Keep the nominal write clock
            # outside the evaluation so Manim still writes at a fixed frame rate.
            write_time = self.renderer.time
            self.renderer.time += adjusted - t
            try:
                return super().update_to_time(adjusted)
            finally:
                self.renderer.time = write_time

    settings = {
        "renderer": "cairo", "pixel_width": cfg.width, "pixel_height": cfg.height,
        "frame_rate": cfg.fps, "dry_run": True, "disable_caching": True,
        "progress_bar": "none", "verbosity": "ERROR", "seed": seed,
        "media_dir": str(media_dir), "transparent": False,
        "from_animation_number": 0, "upto_animation_number": -1,
    }
    if background_color is not None:
        settings["background_color"] = background_color
    with tempconfig(settings):
        scene = WatermarkScene()
        renderer = scene.renderer
        if not isinstance(renderer, CairoRenderer):
            raise TypeError("The RenderMark Manim hook requires a Cairo renderer")

        def add_frame(frame, num_frames=1):
            nonlocal frame_index
            if renderer.skip_animations:
                return
            for _ in range(num_frames):
                if frame_index >= cfg.num_frames:
                    raise ValueError(f"{scene_class.__name__} exceeded {cfg.num_frames} configured frames")
                rgb = schedule.composite(frame[..., :3], frame_index)
                digest.update(rgb)
                sink(rgb)
                frame_index += 1
            renderer.time += num_frames / cfg.fps

        renderer.add_frame = add_frame
        scene.render()
        if renderer.num_plays == 0:
            add_frame(renderer.get_frame(), cfg.num_frames)

    if frame_index != cfg.num_frames:
        raise ValueError(f"{scene_class.__name__} emitted {frame_index} frames, expected {cfg.num_frames}")
    return RenderCapture(frame_index, digest.hexdigest(), schedule.mean_luma, schedule.betas)


def render_scene(scene_class, cfg: MultiBitPacketConfig, payload: np.ndarray, output: Path, *,
                 rgb_master: Path | None = None, **capture_options) -> RenderCapture:
    """Write CRF-0 yuv444p H.264 plus an optional exact RGB benchmark master.

    YUV samples are losslessly encoded but RGB-to-YUV conversion can round.
    libx264rgb preserves the exact compositor samples for the RGB master.
    """
    destinations = [(Path(output), "libx264", "yuv444p")]
    if rgb_master is not None:
        destinations.append((Path(rgb_master), "libx264rgb", "rgb24"))
    if len({path.resolve() for path, _, _ in destinations}) != len(destinations):
        raise ValueError("YUV and RGB output paths must be different")
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
               "-filter_threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{cfg.width}x{cfg.height}", "-r", str(cfg.fps), "-i", "-"]
    pending = []
    for path, codec, pixel_format in destinations:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f"{path.stem}.{uuid4().hex}.pending.mp4")
        pending.append((temp, path))
        command.extend(["-map", "0:v:0", "-an", "-c:v", codec, "-pix_fmt", pixel_format,
                        "-preset", "ultrafast", "-crf", "0", "-threads", "2", str(temp)])
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            capture = capture_scene(scene_class, cfg, payload, encoder.stdin.write, **capture_options)
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("FFmpeg failed to encode the Manim capture")
        except BaseException:
            if encoder.poll() is None:
                encoder.terminate()
            raise
    for temp, path in pending:
        temp.replace(path)
    return capture
