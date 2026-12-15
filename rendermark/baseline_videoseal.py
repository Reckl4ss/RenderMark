"""Optional neural video watermarking baselines: Meta VideoSeal & PixelSeal.

Third-party library source:
    Meta AI / FAIR `facebookresearch/videoseal` (MIT License)
    - VideoSeal v1.0 (Dec 2024 / Mar 2025): 256-bit temporal propagation watermark
    - PixelSeal (Dec 2025, arXiv:2512.16874): adversarial-only + JND attenuation
    Install on GPU server (Katana / AutoDL): `pip install videoseal`

This module is intentionally lazy-imported so RenderMark itself stays pure CPU / zero-torch.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from scipy.special import erfc


@dataclass
class NeuralDetectionStats:
    """Standardized blind detection statistics for multi-bit neural baselines."""

    bit_accuracy: float
    num_bits: int
    detection_prob: float
    binomial_z: float
    p_value: float


def is_videoseal_available() -> bool:
    """Return True if both torch and videoseal are importable in the current environment."""
    try:
        import torch  # noqa: F401
        import videoseal  # noqa: F401

        return True
    except ImportError:
        return False


def derive_binary_message(key: str, num_bits: int) -> np.ndarray:
    """Deterministically map a string key into a binary {0, 1} payload of length `num_bits`."""
    out = np.empty(num_bits, dtype=np.float32)
    counter = 0
    idx = 0
    while idx < num_bits:
        digest = hashlib.sha256(f"{key}::videoseal_msg::{counter}".encode("utf-8")).digest()
        for byte in digest:
            for bit_pos in range(8):
                if idx >= num_bits:
                    break
                out[idx] = float((byte >> bit_pos) & 1)
                idx += 1
        counter += 1
    return out


def compute_bit_accuracy_stats(
    pred_bits: np.ndarray,
    target_bits: np.ndarray,
    detection_prob: float = 0.0,
) -> NeuralDetectionStats:
    """Compute Bit Accuracy, exact normal-approx binomial z-score, and one-sided p-value."""
    pred = np.asarray(pred_bits, dtype=np.float64).ravel()
    target = np.asarray(target_bits, dtype=np.float64).ravel()
    n = min(len(pred), len(target))
    if n == 0:
        return NeuralDetectionStats(0.5, 0, float(detection_prob), 0.0, 0.5)

    matches = float(np.sum((pred[:n] >= 0.5) == (target[:n] >= 0.5)))
    bit_acc = matches / n
    # Under H0 (random bits, p = 0.5), matches ~ Binomial(n, 0.5) -> mean n/2, std sqrt(n)/2
    z = (matches - 0.5 * n) / (0.5 * math.sqrt(n))
    p_val = float(0.5 * erfc(z / math.sqrt(2.0)))
    return NeuralDetectionStats(
        bit_accuracy=float(bit_acc),
        num_bits=int(n),
        detection_prob=float(detection_prob),
        binomial_z=float(z),
        p_value=p_val,
    )


def _split_detector_preds(preds_np: np.ndarray, num_bits: int) -> tuple[float, np.ndarray]:
    """Parse VideoSeal/PixelSeal detector output into (detection_prob, bit_logits).

    In Meta's VideoSeal family, `preds` typically has shape (T, 1 + K) or (1, 1 + K)
    where channel 0 is the detection logit and channels 1..K are message bit logits.
    Some configs output (T, K) directly (no separate detection channel).
    """
    arr = np.asarray(preds_np, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    # Temporal average across frames (standard VideoSeal video aggregation)
    mean_vec = np.mean(arr, axis=0)
    if len(mean_vec) == num_bits + 1:
        det_logit = float(mean_vec[0])
        det_prob = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, det_logit)))))
        bit_logits = mean_vec[1:]
    elif len(mean_vec) >= num_bits:
        det_prob = 0.5
        bit_logits = mean_vec[-num_bits:]
    else:
        det_prob = 0.5
        bit_logits = mean_vec
    return det_prob, (bit_logits > 0.0).astype(np.float32)


class VideoSealBaseline:
    """Thin wrapper around Meta `videoseal` (`videoseal` or `pixelseal`) with chunked inference."""

    def __init__(
        self,
        model_name: str = "videoseal",
        device: Optional[str] = None,
        chunk_size: int = 32,
        lowres_attenuation: bool = False,
        _injected_model: Optional[Any] = None,
    ) -> None:
        self.model_name = model_name
        self.chunk_size = max(1, int(chunk_size))
        self.lowres_attenuation = lowres_attenuation
        self._injected_model = _injected_model

        if _injected_model is not None:
            self.model = _injected_model
            self.device = device or "cpu"
            self.num_bits = int(getattr(_injected_model, "num_bits", 256))
            return

        if not is_videoseal_available():
            raise ImportError(
                f"Cannot load '{model_name}': PyTorch / videoseal not installed. "
                "Run `pip install videoseal` on your GPU environment (e.g. UNSW Katana or AutoDL)."
            )

        import torch
        import videoseal

        if device is None or device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        model = videoseal.load(model_name)
        model = model.to(self.device)
        model.eval()
        self.model = model
        # Infer payload bit-length safely across VideoSeal v1.0 (256) / PixelSeal / legacy (96)
        self.num_bits = int(
            getattr(getattr(model, "embedder", None), "nbits", None)
            or getattr(model, "nbits", None)
            or getattr(model, "num_bits", 256)
        )

    def embed(self, frames_rgb: np.ndarray, key: str) -> tuple[np.ndarray, np.ndarray]:
        """Embed a key-derived binary message into (N, H, W, 3) uint8 frames.

        Returns:
            (watermarked_frames_uint8, target_msg_bits)
        """
        n, h, w, c = frames_rgb.shape
        assert c == 3 and frames_rgb.dtype == np.uint8
        target_msg = derive_binary_message(key, self.num_bits)

        if self._injected_model is not None:
            out_chunks = []
            for start in range(0, n, self.chunk_size):
                chunk = frames_rgb[start : start + self.chunk_size].astype(np.float32) / 255.0
                chunk_tchw = np.transpose(chunk, (0, 3, 1, 2))
                res = self.model.embed(
                    chunk_tchw,
                    msgs=target_msg[None, :],
                    is_video=True,
                    lowres_attenuation=self.lowres_attenuation,
                )
                wm_tchw = np.clip(res["imgs_w"], 0.0, 1.0)
                out_chunks.append(np.round(np.transpose(wm_tchw, (0, 2, 3, 1)) * 255.0).astype(np.uint8))
            return np.concatenate(out_chunks, axis=0), target_msg

        import torch

        msg_t = torch.from_numpy(target_msg).unsqueeze(0).to(self.device)
        out_chunks = []
        with torch.no_grad():
            for start in range(0, n, self.chunk_size):
                chunk = frames_rgb[start : start + self.chunk_size]
                vid_t = torch.from_numpy(chunk).permute(0, 3, 1, 2).float().to(self.device) / 255.0
                # Pass message tiled or broadcast depending on model signature
                try:
                    res = self.model.embed(
                        vid_t,
                        msgs=msg_t,
                        is_video=True,
                        lowres_attenuation=self.lowres_attenuation,
                    )
                except TypeError:
                    res = self.model.embed(vid_t, msgs=msg_t, is_video=True)
                wm_t = res["imgs_w"].clamp(0.0, 1.0)
                wm_np = (wm_t.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                out_chunks.append(wm_np)
        return np.concatenate(out_chunks, axis=0), target_msg

    def detect(self, frames_rgb: np.ndarray, target_msg: np.ndarray) -> NeuralDetectionStats:
        """Blindly detect and decode `target_msg` from decoded (N, H, W, 3) uint8 frames."""
        n = len(frames_rgb)
        num_bits = len(target_msg)
        if n == 0:
            return NeuralDetectionStats(0.5, num_bits, 0.0, 0.0, 0.5)

        if self._injected_model is not None:
            preds_list = []
            for start in range(0, n, self.chunk_size):
                chunk = frames_rgb[start : start + self.chunk_size].astype(np.float32) / 255.0
                chunk_tchw = np.transpose(chunk, (0, 3, 1, 2))
                res = self.model.detect(chunk_tchw, is_video=True)
                preds_list.append(np.asarray(res["preds"], dtype=np.float64))
            all_preds = np.concatenate(preds_list, axis=0)
            det_prob, pred_bits = _split_detector_preds(all_preds, num_bits)
            return compute_bit_accuracy_stats(pred_bits, target_msg, detection_prob=det_prob)

        import torch

        preds_list = []
        with torch.no_grad():
            for start in range(0, n, self.chunk_size):
                chunk = frames_rgb[start : start + self.chunk_size]
                vid_t = torch.from_numpy(chunk).permute(0, 3, 1, 2).float().to(self.device) / 255.0
                try:
                    res = self.model.detect(vid_t, is_video=True)
                except TypeError:
                    res = self.model.detect(vid_t)
                preds_list.append(res["preds"].detach().cpu().numpy())
        all_preds = np.concatenate(preds_list, axis=0)
        det_prob, pred_bits = _split_detector_preds(all_preds, num_bits)
        return compute_bit_accuracy_stats(pred_bits, target_msg, detection_prob=det_prob)
