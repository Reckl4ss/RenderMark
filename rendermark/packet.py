"""Perceptually asymmetric 3-axis cyclic packet scheduling for RenderMark v3 (32-bit payload).

Design overview (Option A — Perceptually Asymmetric 3-Axis Cyclic Packet):
- Packet period: P = 160 source frames (5.333s @ 30fps), tiled cyclically across the video so
  any contiguous clip cut from an arbitrary starting timestamp wraps modulo P into one bounded
  phase search φ ∈ {0, ..., P-1}.
- Perceptual asymmetry in the universal sRGB compositor (zero spatial grain, FlatVar = 0):
    * Luminance Y:    chip_frames = 4 (pair = 8 frames, 3.75 Hz, v2-identical low-flicker rate)
                      -> 20 Manchester slots/packet (12 Sync Pilot + 8 Payload).
    * Chrominance Cb: chip_frames = 2 (pair = 4 frames, 7.50 Hz, above human chromatic flicker
                      cutoff, survives fps=15) -> 40 Manchester slots/packet (12 Sync + 28 Payload).
    * Chrominance Cr: chip_frames = 2 (pair = 4 frames, 7.50 Hz, survives fps=15)
                      -> 40 Manchester slots/packet (12 Sync + 28 Payload).
  Total Ch2 capacity per 5.33s packet = 100 symbols = 36 Sync Pilot + 64 Coded Payload.
- Channel 1 (virtual-clock motion phase, chip_frames = 2, pair = 4 frames):
    * 40 Manchester slots/packet, all carrying keyed Sync Pilot symbols so dynamic shots get
      76 total Sync Pilot symbols and remain sync-locked even under severe color clipping.
- The 12 Cb and 12 Cr pilot slots share exact slot indices and use mutually orthogonal keyed
  sign sequences (inner product = 0), enabling well-conditioned 2x2 chroma phase recovery
  against hue rotation attacks.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Tuple

import numpy as np

# BT.601 full-range linear perturbation matrices (zero-mean delta form);
# YCBCR_TO_RGB_DELTA is computed as the exact machine-precision inverse.
RGB_TO_YCBCR_DELTA = np.array(
    [
        [0.299000, 0.587000, 0.114000],
        [-0.168736, -0.331264, 0.500000],
        [0.500000, -0.418688, -0.081312],
    ],
    dtype=np.float64,
)

YCBCR_TO_RGB_DELTA = np.linalg.inv(RGB_TO_YCBCR_DELTA)


@dataclass(frozen=True)
class MultiBitPacketConfig:
    """Configuration for RenderMark v3 multi-bit cyclic packet watermarking."""

    key: str = "rendermark-demo-key-v3"
    fps: int = 30
    duration_sec: float = 10.0
    width: int = 1280
    height: int = 720

    # Cyclic packet geometry (160 frames = 5.333s @ 30fps)
    packet_frames: int = 160

    # Channel 1: Virtual-clock / motion-phase carrier (40 sync slots per 160-frame packet)
    enable_ch1: bool = True
    ch1_alpha: float = 0.22
    ch1_chip_frames: int = 2

    # Channel 2: 3-axis Y/Cb/Cr compositor carrier
    # Default tuned to the Stage-4 perceptual Pareto sweet spot (PSNR ~46-48 dB, FlatVar = 0):
    # Bright scenes use (1.0, 0.65); dark scenes use (0.50, 0.65).
    enable_ch2: bool = True
    ch2_beta_y: float = 1.0
    ch2_beta_c: float = 0.65
    adaptive_luminance: bool = True
    ch2_y_chip_frames: int = 4
    ch2_c_chip_frames: int = 2

    # Pilot counts per packet (total payload slots = 20-12 + 40-12 + 40-12 = 64 coded bits)
    y_pilot_slots: int = 12
    c_pilot_slots: int = 12

    def __post_init__(self) -> None:
        if self.packet_frames <= 0:
            raise ValueError("packet_frames must be positive")
        for name, chip in (
            ("ch1_chip_frames", self.ch1_chip_frames),
            ("ch2_y_chip_frames", self.ch2_y_chip_frames),
            ("ch2_c_chip_frames", self.ch2_c_chip_frames),
        ):
            if chip <= 0 or self.packet_frames % (2 * chip) != 0:
                raise ValueError(
                    f"packet_frames={self.packet_frames} must be divisible by 2*{name}={2 * chip}"
                )
        if self.y_pilot_slots < 0 or self.y_pilot_slots > self.num_y_slots:
            raise ValueError("Invalid y_pilot_slots")
        if self.c_pilot_slots < 0 or self.c_pilot_slots > self.num_c_slots:
            raise ValueError("Invalid c_pilot_slots")
        if self.c_pilot_slots % 2 != 0:
            raise ValueError("c_pilot_slots must be even for orthogonal Cb/Cr pilots")
        if self.num_payload_slots != 64:
            raise ValueError(
                f"Expected exactly 64 coded payload slots for 32-bit Rate-1/2 TBCC, got {self.num_payload_slots}"
            )

    @property
    def num_frames(self) -> int:
        return int(round(self.fps * self.duration_sec))

    @property
    def num_ch1_slots(self) -> int:
        return self.packet_frames // (2 * self.ch1_chip_frames)

    @property
    def num_y_slots(self) -> int:
        return self.packet_frames // (2 * self.ch2_y_chip_frames)

    @property
    def num_c_slots(self) -> int:
        return self.packet_frames // (2 * self.ch2_c_chip_frames)

    @property
    def num_payload_slots(self) -> int:
        return (
            (self.num_y_slots - self.y_pilot_slots)
            + 2 * (self.num_c_slots - self.c_pilot_slots)
        )


@dataclass(frozen=True)
class PacketLayout:
    """Deterministic pilot/payload slot indices and keyed pilot signs for one packet cycle."""

    y_pilot_idx: np.ndarray
    y_payload_idx: np.ndarray
    c_pilot_idx: np.ndarray
    c_payload_idx: np.ndarray

    ch1_pilot_signs: np.ndarray  # shape (num_ch1_slots,) in {-1, +1}
    y_pilot_signs: np.ndarray    # shape (y_pilot_slots,) in {-1, +1}
    cb_pilot_signs: np.ndarray   # shape (c_pilot_slots,) in {-1, +1}
    cr_pilot_signs: np.ndarray   # shape (c_pilot_slots,) in {-1, +1}, orthogonal to cb_pilot_signs


def _keyed_rng(key: str, salt: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{key}::{salt}".encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    return np.random.default_rng(seed)


def _even_spaced_indices(total: int, count: int) -> Tuple[np.ndarray, np.ndarray]:
    """Select `count` uniformly spaced indices in [0, total) and return (selected, remaining)."""
    if count == 0:
        return np.empty(0, dtype=np.int64), np.arange(total, dtype=np.int64)
    if count == total:
        return np.arange(total, dtype=np.int64), np.empty(0, dtype=np.int64)
    # Bresenham-like uniform spreading so every sub-interval gets proportional pilot density
    selected = np.floor((np.arange(count, dtype=np.float64) + 0.5) * total / count).astype(np.int64)
    mask = np.ones(total, dtype=bool)
    mask[selected] = False
    remaining = np.flatnonzero(mask).astype(np.int64)
    return selected, remaining


def build_packet_layout(cfg: MultiBitPacketConfig, key: str | None = None) -> PacketLayout:
    """Build deterministic slot placement and keyed pilot signs for a packet cycle."""
    k = cfg.key if key is None else key

    y_pilot_idx, y_payload_idx = _even_spaced_indices(cfg.num_y_slots, cfg.y_pilot_slots)
    c_pilot_idx, c_payload_idx = _even_spaced_indices(cfg.num_c_slots, cfg.c_pilot_slots)

    ch1_pilot_signs = _keyed_rng(k, "v3_ch1_pilot").choice([-1.0, 1.0], size=cfg.num_ch1_slots)
    y_pilot_signs = _keyed_rng(k, "v3_y_pilot").choice([-1.0, 1.0], size=cfg.y_pilot_slots)
    cb_pilot_signs = _keyed_rng(k, "v3_cb_pilot").choice([-1.0, 1.0], size=cfg.c_pilot_slots)

    # Guarantee exact orthogonality <cb_pilot, cr_pilot> == 0 for well-conditioned 2x2 chroma recovery
    half = cfg.c_pilot_slots // 2
    rel = np.concatenate([np.ones(half, dtype=np.float64), -np.ones(half, dtype=np.float64)])
    _keyed_rng(k, "v3_cr_pilot_orth").shuffle(rel)
    cr_pilot_signs = cb_pilot_signs * rel

    return PacketLayout(
        y_pilot_idx=y_pilot_idx,
        y_payload_idx=y_payload_idx,
        c_pilot_idx=c_pilot_idx,
        c_payload_idx=c_payload_idx,
        ch1_pilot_signs=ch1_pilot_signs,
        y_pilot_signs=y_pilot_signs,
        cb_pilot_signs=cb_pilot_signs,
        cr_pilot_signs=cr_pilot_signs,
    )


def _expand_cyclic_manchester(
    slot_symbols: np.ndarray,
    num_samples: int,
    chip_frames: int,
    packet_frames: int,
) -> np.ndarray:
    """Expand per-packet Manchester slot symbols into a frame/step sequence of length num_samples."""
    pair_len = 2 * chip_frames
    u = np.arange(num_samples, dtype=np.int64) % packet_frames
    slot_idx = u // pair_len
    half_sign = 1.0 - 2.0 * ((u // chip_frames) % 2).astype(np.float64)
    return slot_symbols[slot_idx] * half_sign


def select_adaptive_ch2_betas(
    mean_luma: float,
    base_beta_y: float = 1.0,
    base_beta_c: float = 0.65,
) -> Tuple[float, float]:
    """Adapt Ch2 luminance while preserving the configured chroma amplitude.

    The Y scale is 0.50 up to luma 64, interpolates linearly to 1.00 at
    luma 128, and stays at 1.00 above that. Limited-range 8-bit YUV scales
    chroma by 224/255 before rounding, so a full-range chroma step below
    0.50 / (224/255) ≈ 0.57 can round away on flat backgrounds. Keep the
    default Cb/Cr amplitude at 0.65 across all luminances.
    """
    t = float(np.clip((mean_luma - 64.0) / (128.0 - 64.0), 0.0, 1.0))
    scale_y = 0.50 + 0.50 * t
    return round(base_beta_y * scale_y, 4), base_beta_c


def build_multibit_schedule(
    cfg: MultiBitPacketConfig,
    payload_bits: np.ndarray,
    watermarked: bool = True,
) -> Tuple[np.ndarray, np.ndarray, PacketLayout]:
    """Generate per-frame virtual timestamps (ms) and RGB compositor deltas for RenderMark v3.

    Args:
        cfg: MultiBitPacketConfig specifying packet geometry, amplitudes, and key.
        payload_bits: 1D {0, 1} array of length 32.
        watermarked: If False, emits uniform timestamps and zero RGB shifts (clean reference).

    Returns:
        timestamps_ms: float64 array of shape (num_frames,).
        delta_rgb: float64 array of shape (num_frames, 3) with per-frame (dR, dG, dB) in [0..255] scale.
        layout: PacketLayout used for this key.
    """
    from .codec import encode_payload_symbols

    n = cfg.num_frames
    base_dt = 1000.0 / float(cfg.fps)
    layout = build_packet_layout(cfg, cfg.key)

    if not watermarked:
        ts = np.arange(n, dtype=np.float64) * base_dt
        return ts, np.zeros((n, 3), dtype=np.float64), layout

    # 1. Channel 1 cyclic timestamps
    num_steps = max(n - 1, 1)
    if cfg.enable_ch1 and cfg.ch1_alpha > 0.0:
        ch1_chips = _expand_cyclic_manchester(
            layout.ch1_pilot_signs, num_steps, cfg.ch1_chip_frames, cfg.packet_frames
        )
        dts = base_dt * (1.0 + cfg.ch1_alpha * ch1_chips)
        ts = np.zeros(n, dtype=np.float64)
        ts[1:] = np.cumsum(dts)
    else:
        ts = np.arange(n, dtype=np.float64) * base_dt

    # 2. Channel 2 cyclic 3-axis Y/Cb/Cr compositor schedule
    if not cfg.enable_ch2 or (cfg.ch2_beta_y <= 0.0 and cfg.ch2_beta_c <= 0.0):
        return ts, np.zeros((n, 3), dtype=np.float64), layout

    coded_symbols = encode_payload_symbols(payload_bits, cfg.key)
    if len(coded_symbols) != cfg.num_payload_slots:
        raise ValueError(
            f"Codec produced {len(coded_symbols)} symbols, expected {cfg.num_payload_slots}"
        )

    n_y_pay = len(layout.y_payload_idx)
    n_c_pay = len(layout.c_payload_idx)

    y_slots = np.zeros(cfg.num_y_slots, dtype=np.float64)
    y_slots[layout.y_pilot_idx] = layout.y_pilot_signs
    y_slots[layout.y_payload_idx] = coded_symbols[:n_y_pay]

    cb_slots = np.zeros(cfg.num_c_slots, dtype=np.float64)
    cb_slots[layout.c_pilot_idx] = layout.cb_pilot_signs
    cb_slots[layout.c_payload_idx] = coded_symbols[n_y_pay : n_y_pay + n_c_pay]

    cr_slots = np.zeros(cfg.num_c_slots, dtype=np.float64)
    cr_slots[layout.c_pilot_idx] = layout.cr_pilot_signs
    cr_slots[layout.c_payload_idx] = coded_symbols[n_y_pay + n_c_pay :]

    dy = cfg.ch2_beta_y * _expand_cyclic_manchester(
        y_slots, n, cfg.ch2_y_chip_frames, cfg.packet_frames
    )
    dcb = cfg.ch2_beta_c * _expand_cyclic_manchester(
        cb_slots, n, cfg.ch2_c_chip_frames, cfg.packet_frames
    )
    dcr = cfg.ch2_beta_c * _expand_cyclic_manchester(
        cr_slots, n, cfg.ch2_c_chip_frames, cfg.packet_frames
    )

    delta_ycc = np.stack([dy, dcb, dcr], axis=1)  # (N, 3)
    delta_rgb = delta_ycc @ YCBCR_TO_RGB_DELTA.T  # (N, 3)
    return ts, delta_rgb, layout
