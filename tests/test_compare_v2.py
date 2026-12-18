"""Lightweight unit tests for RenderMark v2 comparison, neural baseline wrapper, and visualization."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_EXP_DIR = str(Path(__file__).resolve().parents[1] / "experiments")
if _EXP_DIR not in sys.path:
    sys.path.insert(0, _EXP_DIR)

import numpy as np
from PIL import Image

from rendermark.baseline_videoseal import (
    VideoSealBaseline,
    compute_bit_accuracy_stats,
    derive_binary_message,
)
from rendermark.visualize import (
    build_markdown_summary,
    make_residual_heatmap,
    save_visual_comparison_sheet,
)
from run_compare_v2 import (
    collect_html_shots,
    parse_baselines,
    shot_label_from_path,
)


class _MockVideoSealModel:
    """Deterministic in-memory mock matching Meta VideoSeal/PixelSeal tensor conventions."""

    num_bits = 64

    def __init__(self) -> None:
        self._last_msg = None

    def embed(self, vid_tchw: np.ndarray, msgs: np.ndarray, is_video: bool = True, lowres_attenuation: bool = True):
        assert is_video is True
        self._last_msg = msgs[0].copy()
        # Add subtle deterministic perturbation (+1/255)
        wm = np.clip(vid_tchw + 1.0 / 255.0, 0.0, 1.0)
        return {"imgs_w": wm, "msgs": msgs}

    def detect(self, vid_tchw: np.ndarray, is_video: bool = True):
        assert is_video is True
        t = vid_tchw.shape[0]
        # Build (T, 1 + K) logits: channel 0 = detection logit, channels 1..K = signed bit logits
        bit_logits = np.where(self._last_msg >= 0.5, 4.0, -4.0)
        row = np.concatenate([[6.0], bit_logits])
        return {"preds": np.tile(row, (t, 1))}


class CompareV2Tests(unittest.TestCase):
    def test_derive_binary_message_is_deterministic_and_balanced(self) -> None:
        m1 = derive_binary_message("key-a", 256)
        m2 = derive_binary_message("key-a", 256)
        m3 = derive_binary_message("key-b", 256)
        np.testing.assert_array_equal(m1, m2)
        self.assertFalse(np.array_equal(m1, m3))
        self.assertTrue(set(np.unique(m1)).issubset({0.0, 1.0}))

    def test_bit_accuracy_stats_math(self) -> None:
        target = np.array([1, 0, 1, 0] * 16, dtype=np.float32)
        perfect = compute_bit_accuracy_stats(target, target, detection_prob=0.99)
        self.assertAlmostEqual(perfect.bit_accuracy, 1.0)
        self.assertAlmostEqual(perfect.binomial_z, 8.0)  # (64 - 32) / (0.5 * sqrt(64)) = 8.0
        self.assertLess(perfect.p_value, 1e-10)

        chance = compute_bit_accuracy_stats(np.zeros_like(target), target)
        self.assertAlmostEqual(chance.bit_accuracy, 0.5)
        self.assertAlmostEqual(chance.binomial_z, 0.0)

    def test_videoseal_wrapper_chunking_with_mock(self) -> None:
        wrapper = VideoSealBaseline(
            model_name="pixelseal",
            chunk_size=4,
            _injected_model=_MockVideoSealModel(),
        )
        frames = np.full((10, 64, 96, 3), 120, dtype=np.uint8)
        wm_frames, msg = wrapper.embed(frames, key="rendermark-test")
        self.assertEqual(wm_frames.shape, frames.shape)
        self.assertEqual(wm_frames.dtype, np.uint8)
        self.assertEqual(len(msg), 64)

        stats = wrapper.detect(wm_frames, msg)
        self.assertAlmostEqual(stats.bit_accuracy, 1.0)
        self.assertGreater(stats.detection_prob, 0.99)
        self.assertAlmostEqual(stats.binomial_z, 8.0)

    def test_visual_comparison_sheet_and_markdown(self) -> None:
        clean = np.full((300, 440, 3), 240, dtype=np.uint8)
        wm_clean = clean.copy()
        wm_noisy = np.clip(clean.astype(int) + np.random.default_rng(0).integers(-6, 7, clean.shape), 0, 255).astype(np.uint8)

        heat = make_residual_heatmap(clean, wm_noisy, gain=20.0)
        self.assertEqual(heat.shape, clean.shape)
        self.assertEqual(heat.dtype, np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "compare.png"
            save_visual_comparison_sheet(
                shot_name="unit_test_shot",
                clean_frame=clean,
                method_frames={"RenderMark": wm_clean, "Pixel-DCT": wm_noisy},
                method_captions={"RenderMark": "FlatVar=0.0000", "Pixel-DCT": "FlatVar=6.50"},
                out_png=out_png,
            )
            self.assertTrue(out_png.exists())
            with Image.open(out_png) as im:
                self.assertGreater(im.width, 800)
                self.assertGreater(im.height, 450)

        md = build_markdown_summary({
            "methods": ["rendermark", "pixel_dct", "pixelseal"],
            "elapsed_sec": 12.3,
            "shots": {
                "demo": {
                    "quality": {
                        "rendermark": {"psnr": 43.3, "ssim": 0.999, "flat_noise_var": 0.0},
                        "pixel_dct": {"psnr": 39.6, "ssim": 0.919, "flat_noise_var": 5.9},
                        "pixelseal": {"psnr": 44.0, "ssim": 0.998, "flat_noise_var": 0.12},
                    }
                }
            },
            "aggregate": {
                "crf28_crop10_480p": {
                    "rendermark_mean_joint_z": 5.47,
                    "rendermark_auc": 1.0,
                    "rendermark_tpr_at_1pct_fpr": 1.0,
                    "pixel_dct_mean_z": 0.45,
                    "pixelseal_mean_bit_acc": 0.62,
                    "pixelseal_mean_z": 3.84,
                }
            },
        })
        self.assertIn("pixelseal BitAcc", md)
        self.assertIn("5.47", md)
        self.assertIn("62.0%", md)

    def test_shot_collection_and_baseline_parser(self) -> None:
        self.assertEqual(parse_baselines("dct, videoseal, pixelseal"), ["dct", "videoseal", "pixelseal"])
        with self.assertRaises(ValueError):
            parse_baselines("dct,unknown")

        stress_dir = Path(__file__).resolve().parents[1] / "samples_stress"
        shots = collect_html_shots(stress_dir)
        self.assertEqual(len(shots), 3)
        self.assertEqual(shot_label_from_path(Path("/a/shot_01/index.html")), "shot_01")
        self.assertEqual(shot_label_from_path(Path("/a/foo_demo.html")), "foo_demo")


if __name__ == "__main__":
    unittest.main()
