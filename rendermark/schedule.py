"""Keyed spread-spectrum carrier schedules for RenderMark."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class WatermarkConfig:
    """Configuration for dual-channel rendering-aware watermarking."""

    key: str = "rendermark-demo-key-v1"
    fps: int = 30
    duration_sec: float = 5.0
    width: int = 1280
    height: int = 720

    # Channel 1: Virtual-clock / motion-phase carrier
    # alpha=0.22 with Manchester-balanced chip width=2 frames -> max drift ~14.7 ms (<0.45 frame)
    enable_ch1: bool = True
    ch1_alpha: float = 0.22
    ch1_chip_frames: int = 2

    # Channel 2: Flat-region luminance DC carrier
    # beta=2.0 gray levels out of 255 (~0.78% luminance), zero spatial noise, crisp edges
    enable_ch2: bool = True
    ch2_beta: float = 2.0
    ch2_chip_frames: int = 4

    @property
    def num_frames(self) -> int:
        return int(round(self.fps * self.duration_sec))


def _keyed_rng(key: str, salt: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{key}::{salt}".encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    return np.random.default_rng(seed)


def generate_balanced_chips(key: str, salt: str, num_frames: int, chip_frames: int) -> np.ndarray:
    """Generate a Manchester-balanced {-1, +1} sequence of length num_frames.

    Every random bit b in {-1, +1} emits a balanced pair [b, -b] repeated over
    `chip_frames` frames. This guarantees zero cumulative time/brightness drift
    over every 2*chip_frames window, keeping audio sync exact and flicker invisible.
    """
    pair_len = 2 * chip_frames
    num_pairs = (num_frames + pair_len - 1) // pair_len
    rng = _keyed_rng(key, salt)
    bits = rng.choice([-1.0, 1.0], size=num_pairs)

    seq = np.empty(num_pairs * pair_len, dtype=np.float64)
    for i, b in enumerate(bits):
        start = i * pair_len
        seq[start : start + chip_frames] = b
        seq[start + chip_frames : start + pair_len] = -b
    return seq[:num_frames]


def build_virtual_timestamps_ms(
    key: str,
    num_frames: int,
    fps: int,
    alpha: float,
    chip_frames: int,
    enabled: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (timestamps_ms, step_chips) for Channel 1 virtual-clock rendering.

    timestamps_ms[0] = 0.0; for n >= 1,
      dt_n = (1000 / fps) * (1 + alpha * step_chips[n - 1]).
    """
    base_dt = 1000.0 / float(fps)
    num_steps = max(num_frames - 1, 1)
    chips = generate_balanced_chips(key, "ch1_motion_phase", num_steps, chip_frames)

    if not enabled or alpha <= 0.0:
        ts = np.arange(num_frames, dtype=np.float64) * base_dt
        return ts, np.zeros(num_steps, dtype=np.float64)

    dts = base_dt * (1.0 + alpha * chips)
    ts = np.zeros(num_frames, dtype=np.float64)
    ts[1:] = np.cumsum(dts)
    return ts, chips


def build_flat_luminance_shifts(
    key: str,
    num_frames: int,
    beta: float,
    chip_frames: int,
    enabled: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (delta_y_per_frame, dc_chips) for Channel 2 flat-region DC modulation."""
    chips = generate_balanced_chips(key, "ch2_flat_dc", num_frames, chip_frames)
    if not enabled or beta <= 0.0:
        return np.zeros(num_frames, dtype=np.float64), np.zeros(num_frames, dtype=np.float64)
    return beta * chips, chips
