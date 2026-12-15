"""Unit tests for Stage 4 perceptual chroma (CIE76 Delta-E) and temporal flicker metrics."""

from __future__ import annotations

import math
import unittest

import numpy as np

from rendermark.metrics import (
    _srgb_to_lab,
    compute_chroma_and_lab_metrics,
    compute_flat_region_noise_stats,
    compute_temporal_flicker_metrics,
)
from rendermark.packet import select_adaptive_ch2_betas


class PerceptualMetricsV4Tests(unittest.TestCase):
    def test_srgb_to_lab_reference_points(self) -> None:
        ref = np.array([[0, 0, 0], [255, 255, 255], [128, 128, 128]], dtype=np.uint8)
        lab = _srgb_to_lab(ref)
        # Black -> L*=0, White -> L*=100, neutral gray -> a* ≈ 0, b* ≈ 0
        self.assertAlmostEqual(float(lab[0, 0]), 0.0, places=3)
        self.assertAlmostEqual(float(lab[1, 0]), 100.0, places=2)
        self.assertAlmostEqual(float(lab[1, 1]), 0.0, places=2)
        self.assertAlmostEqual(float(lab[1, 2]), 0.0, places=2)
        self.assertAlmostEqual(float(lab[2, 1]), 0.0, places=2)
        self.assertAlmostEqual(float(lab[2, 2]), 0.0, places=2)
        self.assertGreater(float(lab[2, 0]), 52.0)
        self.assertLess(float(lab[2, 0]), 55.0)

    def test_identical_video_has_zero_delta_e_and_zero_flicker(self) -> None:
        vid = np.full((16, 80, 100, 3), 150, dtype=np.uint8)
        chroma = compute_chroma_and_lab_metrics(vid, vid)
        self.assertAlmostEqual(chroma["mean_delta_e"], 0.0, places=6)
        self.assertAlmostEqual(chroma["flat_delta_e"], 0.0, places=6)
        self.assertEqual(chroma["psnr_cb"], 99.0)
        self.assertEqual(chroma["psnr_cr"], 99.0)

        flicker = compute_temporal_flicker_metrics(vid, vid)
        self.assertAlmostEqual(flicker["full_dt_luma_mae"], 0.0, places=6)
        self.assertAlmostEqual(flicker["flat_dt_luma_mae"], 0.0, places=6)
        self.assertAlmostEqual(flicker["flat_dt_chroma_mae"], 0.0, places=6)
        self.assertAlmostEqual(flicker["flat_dt_lab_de"], 0.0, places=6)
        self.assertGreater(flicker["stable_flat_ratio"], 0.9)

    def test_detects_temporal_luma_and_chroma_flicker(self) -> None:
        clean = np.full((20, 80, 100, 3), 140, dtype=np.uint8)
        wm = clean.copy().astype(np.int16)
        # Alternate +2 / -2 luma every 2 frames
        for t in range(20):
            shift = 2 if (t // 2) % 2 == 0 else -2
            wm[t] += shift
        wm_u8 = np.clip(wm, 0, 255).astype(np.uint8)

        flicker = compute_temporal_flicker_metrics(clean, wm_u8)
        # Transition happens on 9 out of 19 frame steps with jump magnitude 4 -> mean ~ 36/19 = 1.895
        self.assertAlmostEqual(flicker["flat_dt_luma_mae"], 36.0 / 19.0, delta=0.05)
        self.assertAlmostEqual(flicker["flat_dt_chroma_mae"], 0.0, delta=0.05)
        self.assertGreater(flicker["flat_dt_lab_de"], 0.5)
        self.assertLess(flicker["flat_dt_lab_de"], 1.5)

    def test_flat_region_stats_distinguishes_unmeasurable_textured_video(self) -> None:
        rng = np.random.default_rng(7)
        noisy = rng.integers(0, 256, size=(6, 60, 80, 3), dtype=np.uint8)
        stats = compute_flat_region_noise_stats(noisy, noisy)
        self.assertEqual(stats["valid_frames"], 0.0)
        self.assertTrue(math.isnan(stats["flat_noise_var"]))

    def test_adaptive_luminance_scales_down_monotonically_for_dark_scenes(self) -> None:
        by_dark, bc_dark = select_adaptive_ch2_betas(25.0, 1.0, 0.65)
        by_mid, bc_mid = select_adaptive_ch2_betas(96.0, 1.0, 0.65)
        by_bright, bc_bright = select_adaptive_ch2_betas(240.0, 1.0, 0.65)

        self.assertAlmostEqual(by_dark, 0.50, places=4)
        self.assertAlmostEqual(bc_dark, 0.65, places=4)
        self.assertAlmostEqual(by_bright, 1.00, places=4)
        self.assertAlmostEqual(bc_bright, 0.65, places=4)
        self.assertLess(by_dark, by_mid)
        self.assertLess(by_mid, by_bright)
        self.assertEqual(bc_dark, bc_mid)
        self.assertEqual(bc_mid, bc_bright)
        self.assertEqual(select_adaptive_ch2_betas(64.0), (0.50, 0.65))
        self.assertEqual(select_adaptive_ch2_betas(96.0), (0.75, 0.65))
        self.assertEqual(select_adaptive_ch2_betas(128.0), (1.00, 0.65))
        self.assertEqual(select_adaptive_ch2_betas(32.0, 0.8, 0.61234), (0.40, 0.61234))


if __name__ == "__main__":
    unittest.main()
