"""Regression checks for the rendering-time differential carrier and its blind detector."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys
from types import SimpleNamespace
from urllib.parse import quote
import unittest

_EXP_DIR = str(Path(__file__).resolve().parents[1] / "experiments")
if _EXP_DIR not in sys.path:
    sys.path.insert(0, _EXP_DIR)

import numpy as np
from PIL import Image

from rendermark.codec import derive_payload_bits
from rendermark.multibit_extractor import decode_extracted_features, extract_multibit_features
from rendermark.object_extractor_v6 import extract_object_features, score_object_keys, split_pilots
from rendermark.object_modulator_v6 import OBJECT_FILTER_INIT_JS, shifted_styles
from rendermark.packet import (MultiBitPacketConfig, RGB_TO_YCBCR_DELTA, YCBCR_TO_RGB_DELTA,
                              build_multibit_schedule, build_packet_layout)
from run_object_poc_v6 import adaptive_global_deflicker


class ObjectPacketTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = MultiBitPacketConfig(enable_ch1=False, duration_sec=6, width=96, height=64)
        cls.payload = derive_payload_bits("synthetic two groups", 32)
        cls.clean = np.empty((cls.cfg.num_frames, cls.cfg.height, cls.cfg.width, 3), dtype=np.uint8)
        cls.clean[:] = [15, 22, 38]
        cls.a, cls.b = np.s_[:, 8:56, 8:40], np.s_[:, 8:56, 56:88]
        cls.clean[cls.a] = [93, 153, 183]
        cls.clean[cls.b] = [192, 110, 88]
        delta = build_multibit_schedule(cls.cfg, cls.payload, True)[1]
        rgb_shift = np.rint(delta).astype(np.int16)[:, None, None, :]
        cls.marked = cls.clean.copy()
        cls.marked[cls.a] = cls.clean[cls.a] + rgb_shift
        cls.marked[cls.b] = cls.clean[cls.b] - rgb_shift

    def test_global_deflicker_cancels_legacy_dark_carrier_and_preserves_two_groups(self):
        legacy_cfg = MultiBitPacketConfig(enable_ch1=False, duration_sec=6, ch2_beta_y=.5, ch2_beta_c=.65)
        legacy_shift = build_multibit_schedule(legacy_cfg, self.payload, True)[1]
        legacy = (self.clean.astype(np.int16) + np.rint(legacy_shift)[:, None, None, :]).astype(np.uint8)
        direct = decode_extracted_features(extract_multibit_features(legacy, 30, legacy_cfg), legacy_cfg, legacy_cfg.key)
        attacked = adaptive_global_deflicker(legacy)
        attacked_global = decode_extracted_features(extract_multibit_features(attacked, 30, legacy_cfg),
                                                     legacy_cfg, legacy_cfg.key)
        attacked_objects = adaptive_global_deflicker(self.marked)
        tested = score_object_keys(extract_object_features(attacked_objects, 30, self.cfg), self.cfg, (self.cfg.key,))[0]

        np.testing.assert_array_equal(direct.decoded_bits, self.payload)
        np.testing.assert_array_equal(attacked_objects, self.marked)
        self.assertLess(attacked_global.joint_z, 3.09)
        self.assertFalse(np.array_equal(attacked_global.decoded_bits, self.payload))
        self.assertGreater(tested.joint_z, 3.09)
        np.testing.assert_array_equal(tested.decoded_bits, self.payload)
        np.testing.assert_allclose(tested.weight_sums, 0, atol=1e-9)

    def test_pilot_halves_are_disjoint_and_orthogonal(self):
        for key in (self.cfg.key, "independent test key", "another test key"):
            layout = build_packet_layout(self.cfg, key)
            y_first, c_first = split_pilots(layout)
            for y_fold, c_fold in ((y_first, c_first), (~y_first, ~c_first)):
                self.assertEqual(y_fold.sum(), 6)
                self.assertEqual(c_fold.sum(), 6)
                self.assertEqual(layout.cb_pilot_signs[c_fold] @ layout.cr_pilot_signs[c_fold], 0)

    def test_random_keys_calibrate_clean_and_marked_synthetic_nulls(self):
        rng = np.random.default_rng(879)
        clean = self.clean.copy()
        for panel in (self.a, self.b):
            clean[panel] = clean[panel].astype(np.int16) + rng.integers(-3, 4, size=(len(clean), 1, 1, 3))
        keys = tuple(f"test-object-wrong-key-{i}" for i in range(1000))
        for name, frames in (("clean", clean), ("wrong key on marked", self.marked)):
            with self.subTest(null=name):
                features = extract_object_features(frames, 30, self.cfg)
                scores = score_object_keys(features, self.cfg, keys, decode_first=False)
                z = np.array([s.joint_z for s in scores])
                self.assertLess(abs(z.mean()), .35)
                self.assertTrue(.7 < z.std() < 1.3, z.std())
                # The calibrated tail is approximately 0.1%. At N=1000 an
                # exact-zero assertion would reject a sound detector about 63% of the time.
                tail = int(np.count_nonzero(z > 3.09))
                self.assertLessEqual(tail, 4, f"{tail}/{len(z)} scores exceeded z=3.09")

    def test_held_out_pilots_lock_and_unmix_a_hue_rotation(self):
        color = self.marked @ RGB_TO_YCBCR_DELTA.T
        theta = np.radians(25)
        color[..., 1:] = color[..., 1:] @ np.array([[np.cos(theta), np.sin(theta)],
                                                    [-np.sin(theta), np.cos(theta)]])
        rgb = np.clip(np.rint(color @ YCBCR_TO_RGB_DELTA.T), 0, 255).astype(np.uint8)
        result = score_object_keys(extract_object_features(rgb, 30, self.cfg), self.cfg, (self.cfg.key,))[0]
        self.assertGreater(result.joint_z, 3.09)
        self.assertEqual(result.best_phase, 0)
        self.assertAlmostEqual(result.estimated_hue_deg, 25., delta=12.)
        np.testing.assert_array_equal(result.decoded_bits, self.payload)

    def test_browser_filter_preserves_dark_background_exactly(self):
        from playwright.sync_api import sync_playwright

        source = '<body style="margin:0;background:#0F1626"><svg width="96" height="64">' \
                 '<rect x="8" y="8" width="32" height="48" fill="#5D99B7"/>' \
                 '<rect x="56" y="8" width="32" height="48" fill="#C06E58"/></svg></body>'
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 96, "height": 64})
            page.add_init_script(OBJECT_FILTER_INIT_JS)
            page.goto("data:text/html," + quote(source))
            clean = np.asarray(Image.open(BytesIO(page.screenshot())).convert("RGB"))
            stats = page.evaluate("() => __rmObjectApply([2, 1, -2])")
            marked = np.asarray(Image.open(BytesIO(page.screenshot())).convert("RGB"))
            page.evaluate("() => __rmObjectRestore()")
            restored = np.asarray(Image.open(BytesIO(page.screenshot())).convert("RGB"))
            browser.close()

        np.testing.assert_allclose(stats, [1, 1, .25, .25])
        background = np.all(clean == [15, 22, 38], axis=-1)
        np.testing.assert_array_equal(marked[background], clean[background])
        np.testing.assert_array_equal(restored, clean)
        np.testing.assert_array_equal(marked[25, 20].astype(int) - clean[25, 20], [2, 1, -2])
        np.testing.assert_array_equal(marked[25, 68].astype(int) - clean[25, 68], [-2, -1, 2])

    def test_vector_styles_recover_exact_array_after_render_failure(self):
        base = np.array([[.42, .7, .999, 1.], [.01, .02, .03, .5]])
        vector = SimpleNamespace(fill_rgbas=base)
        styles = [(vector, "fill_rgbas", 1, base, np.array([True, False]))]
        with self.assertRaisesRegex(RuntimeError, "rasterizer interrupted"):
            with shifted_styles(styles, np.array([1., -2., 2.])):
                self.assertIsNot(vector.fill_rgbas, base)
                self.assertEqual(vector.fill_rgbas[0, 2], 1.)
                np.testing.assert_array_equal(vector.fill_rgbas[1], base[1])
                raise RuntimeError("rasterizer interrupted")
        self.assertIs(vector.fill_rgbas, base)


if __name__ == "__main__":
    unittest.main()
