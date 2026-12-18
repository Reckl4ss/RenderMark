"""Stage 7 routing, exact-tail detection and objective metric regressions."""

from __future__ import annotations

from pathlib import Path
from io import BytesIO
import shutil
import sys
import tempfile
import unittest

_EXP_DIR = str(Path(__file__).resolve().parents[1] / "experiments")
if _EXP_DIR not in sys.path:
    sys.path.insert(0, _EXP_DIR)

import numpy as np

from eval_visual_suite_v7 import sample_indices, temporal_lpips, vbench_flicker, vmaf_score
from rendermark.codec import derive_payload_bits
from rendermark.hybrid_v7 import GLOBAL, OBJECT, extract_and_decode_hybrid_v7, measure_paint_coverage
from rendermark.hybrid_v7 import score_hybrid_keys, select_render_route
from rendermark.object_modulator_v6 import rgb_master_writer
from rendermark.object_modulator_v6 import OBJECT_FILTER_INIT_JS
from rendermark.packet import MultiBitPacketConfig, build_multibit_schedule
from run_stage7_full_v7 import local_temporal_frame


class HybridV7Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = MultiBitPacketConfig(enable_ch1=False, duration_sec=6, width=128, height=96)
        cls.bits = derive_payload_bits("stage7 synthetic object and global modes", 32)
        cls.clean = np.full((cls.cfg.num_frames, cls.cfg.height, cls.cfg.width, 3), (15, 26, 36), dtype=np.uint8)
        cls.a, cls.b = np.s_[:, 8:88, 8:56], np.s_[:, 8:88, 72:120]
        cls.clean[cls.a] = [103, 157, 183]
        cls.clean[cls.b] = [196, 112, 92]
        delta = np.rint(build_multibit_schedule(cls.cfg, cls.bits)[1]).astype(np.int16)[:, None, None]
        cls.global_mark = (cls.clean.astype(np.int16) + delta).astype(np.uint8)
        cls.object_mark = cls.clean.copy()
        cls.object_mark[cls.a] = cls.clean[cls.a] + delta
        cls.object_mark[cls.b] = cls.clean[cls.b] - delta

    def test_routing_uses_visible_balanced_foreground(self):
        self.assertEqual(select_render_route({0: (.012, .019), 100: (.051, .009)}).mode, GLOBAL)
        route = select_render_route({0: (0., .08), 90: (.03, .03)})
        self.assertEqual((route.mode, route.probe_frame), (OBJECT, 90))
        clean = np.zeros((16, 16, 3), dtype=np.uint8)
        a, b = clean.copy(), clean.copy()
        a[:8] = 255
        b[4:12] = 255
        self.assertEqual(measure_paint_coverage(clean, a, b), (.375, .375))

    def test_blind_decodes_both_modes_and_corrects_union(self):
        for expected, marked in (("global", self.global_mark), ("object", self.object_mark)):
            with self.subTest(branch=expected):
                result = extract_and_decode_hybrid_v7(marked, 30, self.cfg, test_key=self.cfg.key)
                self.assertEqual(result.selected_branch, expected)
                np.testing.assert_array_equal(result.decoded_bits, self.bits)
                self.assertGreater(result.z_unified, 3.09)
                self.assertAlmostEqual(result.p_unified, min(1., 2. * min(result.p_global, result.p_object)))

    def test_html_recolors_only_eligible_foreground_paint(self):
        from PIL import Image
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 100, "height": 60})
            page.set_content("""
                <style>body{margin:0}</style>
                <svg width="100" height="60">
                  <rect width="100" height="60" fill="#aabbcc"/>
                  <rect x="12" y="12" width="25" height="30" fill="#8899aa" stroke="#161616" stroke-width="6"/>
                  <rect x="60" y="12" width="25" height="30" fill="#6688aa"/>
                  <rect x="0" y="55" width="100" height="5" fill="#bbbbbb"/>
                </svg>
            """)
            page.evaluate(OBJECT_FILTER_INIT_JS)
            with Image.open(BytesIO(page.screenshot())) as frame:
                clean = np.asarray(frame.convert("RGB"))
            page.evaluate("window.__rmObjectApplyPaint([1,2,3])")
            with Image.open(BytesIO(page.screenshot())) as frame:
                marked = np.asarray(frame.convert("RGB"))
            browser.close()
        np.testing.assert_array_equal(clean[6], marked[6])
        np.testing.assert_array_equal(clean[57], marked[57])
        np.testing.assert_array_equal(clean[13, 24], marked[13, 24])
        a = marked[25, 24].astype(int) - clean[25, 24]
        b = marked[25, 73].astype(int) - clean[25, 73]
        np.testing.assert_array_equal(a, -b)
        np.testing.assert_array_equal(np.abs(a), [1, 2, 3])

    def test_random_keys_calibrate_clean_and_marked_inputs(self):
        rng = np.random.default_rng(712)
        jitter = rng.integers(-3, 4, size=(len(self.clean), 1, 1, 3))
        clean = (self.clean.astype(np.int16) + jitter).astype(np.uint8)
        keys = tuple(f"stage7-independent-test-key-{i:04d}" for i in range(1200))
        for frames in (clean, self.object_mark):
            p = np.array([r.p_unified for r in score_hybrid_keys(frames, 30, self.cfg, keys, decode_first=False)])
            self.assertLessEqual(np.count_nonzero(p < .01), 24)
            self.assertLessEqual(np.count_nonzero(p < .001), 5)
            self.assertTrue(np.all(p >= 2. / 32769))

    def test_local_temporal_filter_preserves_motion_and_smooths_small_changes(self):
        clean = np.full((5, 2, 2, 3), 60, dtype=np.uint8)
        noisy = clean.copy()
        noisy[2, 0, 0] = 65
        noisy[2, 1, 1] = 70
        self.assertEqual(local_temporal_frame(noisy, 2)[0, 0].tolist(), [61] * 3)
        self.assertEqual(local_temporal_frame(noisy, 2)[1, 1].tolist(), [70] * 3)


class VisualSuiteV7Test(unittest.TestCase):
    def test_flicker_and_tlp_match_formula(self):
        clean = np.full((4, 16, 16, 3), 80, dtype=np.uint8)
        marked = clean.copy()
        marked[1::2, :8] = 90
        diff = np.mean(np.abs(np.diff(marked.astype(float), axis=0)), axis=(1, 2, 3))
        self.assertAlmostEqual(vbench_flicker(clean), 1.)
        self.assertAlmostEqual(vbench_flicker(marked), 1. - 5. / 255.)
        mask = np.zeros((16, 16), dtype=bool)
        mask[:8] = True
        self.assertAlmostEqual(vbench_flicker(marked, mask), 1. - 10. / 255.)
        self.assertEqual(temporal_lpips(diff, diff), 0.)
        self.assertEqual(temporal_lpips(diff, np.zeros(3)), 5.)
        spatial, temporal = sample_indices(180)
        self.assertEqual(len(spatial), 16)
        self.assertEqual(len(temporal), 31)
        np.testing.assert_array_equal(np.diff(temporal), 1)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_vmaf_decreases_for_a_perturbed_clip(self):
        rng = np.random.default_rng(317)
        one_frame = rng.integers(30, 220, size=(96, 160, 3), dtype=np.uint8)
        clean = np.repeat(one_frame[None], 8, axis=0)
        damaged = clean.copy()
        damaged[:, :, 28:118] = 128
        folder = Path(tempfile.mkdtemp(prefix="rendermark-v7-vmaf-"))
        a, b = folder / "clean.mp4", folder / "marked.mp4"
        cfg = MultiBitPacketConfig(width=160, height=96, duration_sec=8 / 30)
        for output, frames in ((a, clean), (b, damaged)):
            with rgb_master_writer(output, cfg) as (write, _):
                for frame in frames:
                    write(frame)
        identity, _ = vmaf_score(a, a, folder / "vmaf_identity.json")
        perturbed, _ = vmaf_score(b, a, folder / "vmaf_damaged.json")
        self.assertGreater(identity, 95.)
        self.assertLess(perturbed, identity - 5.)


if __name__ == "__main__":
    unittest.main()
