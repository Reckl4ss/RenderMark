"""Run with `.venv_manim/bin/python -m unittest tests/test_manim_hook_v5.py -v`."""

import importlib.util
from pathlib import Path
import sys
import unittest
from dataclasses import replace

import numpy as np

from rendermark.codec import derive_payload_bits
from rendermark.manim_hook import FrameSchedule, capture_scene, segment_timestamp
from rendermark.multibit_extractor import detect_and_decode_multibit, extract_multibit_features
from rendermark.packet import MultiBitPacketConfig, build_multibit_schedule


@unittest.skipUnless(Path(sys.prefix).name == ".venv_manim" and importlib.util.find_spec("manim"),
                     "Manim integration tests require .venv_manim")
class ManimHookTest(unittest.TestCase):
    def setUp(self):
        self.cfg = MultiBitPacketConfig(width=320, height=180, duration_sec=7)
        self.payload = derive_payload_bits("stage-5-manim-hook-test", 32)

    def test_packet_clock_is_exact_monotone_and_clamped(self):
        timestamps, _, _ = build_multibit_schedule(self.cfg, self.payload)
        self.assertTrue(np.all(np.diff(timestamps) > 0))
        fps = self.cfg.fps
        for start, stop in ((0, 61), (61, 101), (101, 210)):
            end = (stop - start) / fps
            actual = np.array([segment_timestamp((k - start) / fps, k, timestamps, fps, end)
                               for k in range(start, stop)])
            expected = np.clip(timestamps[start:stop] / 1000 - start / fps, 0, end)
            np.testing.assert_allclose(actual, expected, atol=1e-15, rtol=0)
            self.assertTrue(np.all(np.diff(actual) >= 0))
        self.assertEqual(segment_timestamp(-1, 0, timestamps, fps, 1), 0)
        self.assertEqual(segment_timestamp(2, 0, timestamps, fps, 1), 1)

    def test_calibration_and_rgb_shift_match_packet(self):
        palette = np.array([[[0, 0, 0], [130, 248, 255], [255, 0, 10], [1, 1, 1]]], dtype=np.uint8)
        for level, expected in ((16, (0.50, 0.65)), (96, (0.75, 0.65)), (230, (1, 0.65))):
            probe = np.full((4, 4, 3), level, dtype=np.uint8)
            schedule = FrameSchedule(self.cfg, self.payload, True)
            schedule.composite(probe, 0)
            self.assertEqual(schedule.betas, expected)
            cfg = replace(self.cfg, ch2_beta_y=expected[0], ch2_beta_c=expected[1])
            _, deltas, _ = build_multibit_schedule(cfg, self.payload)
            for i in range(1, 20):
                want = np.clip(np.rint(palette.astype(float) + deltas[i]), 0, 255).astype(np.uint8)
                np.testing.assert_array_equal(schedule.composite(palette, i), want)
        clean = FrameSchedule(self.cfg, self.payload, False, black_headroom=5)
        np.testing.assert_array_equal(clean.composite(palette, 0), palette)

    def test_headroom_is_opt_in_and_changes_only_pure_black(self):
        frame = np.array([[[0, 0, 0], [105, 0, 26], [1, 1, 1], [4, 5, 6]]], dtype=np.uint8)
        standard = FrameSchedule(self.cfg, self.payload, True)
        experimental = FrameSchedule(self.cfg, self.payload, True, black_headroom=5)
        base, lifted = standard.composite(frame, 0), experimental.composite(frame, 0)
        delta = standard.delta_rgb[0]
        np.testing.assert_array_equal(base[:, 1:], lifted[:, 1:])
        np.testing.assert_array_equal(lifted[0, 0], np.rint(5 + delta).clip(0, 255))
        self.assertEqual(standard.mean_luma, experimental.mean_luma)
        for headroom, minimum in ((4, 2), (5, 3)):
            schedule = FrameSchedule(self.cfg, self.payload, True, black_headroom=headroom)
            black = np.zeros((1, 1, 3), dtype=np.uint8)
            self.assertEqual(min(schedule.composite(black, k).min() for k in range(self.cfg.num_frames)), minimum)
        with self.assertRaises(ValueError):
            FrameSchedule(self.cfg, self.payload, True, black_headroom=-1)

    def test_cairo_full_payload_and_isolated_motion(self):
        from manim import LEFT, RIGHT, Scene, Square, linear

        class Sample(Scene):
            def construct(self):
                square = Square(side_length=2.8, color="#DECF9F", fill_opacity=1).shift(4 * LEFT)
                self.add(square)
                self.play(square.animate.shift(8 * RIGHT), rate_func=linear, run_time=6)
                self.wait(1)

        def capture(cfg, watermarked):
            frames = []
            metadata = capture_scene(Sample, cfg, self.payload, frames.append, watermarked=watermarked,
                                     background_color="#172138", media_dir=Path(".venv_manim") / "test_media")
            return np.stack(frames), metadata

        clean, clean_meta = capture(self.cfg, False)
        _, repeat_meta = capture(self.cfg, False)
        self.assertEqual(clean_meta.rgb_sha256, repeat_meta.rgb_sha256)
        marked, marked_meta = capture(self.cfg, True)
        self.assertEqual(clean_meta.frame0_mean_luma, marked_meta.frame0_mean_luma)
        self.assertEqual(marked_meta.ch2_betas, (0.50, 0.65))
        self.assertEqual(marked_meta.frames, self.cfg.num_frames)
        decoded = detect_and_decode_multibit(marked, self.cfg.fps, self.cfg, test_key=self.cfg.key)
        np.testing.assert_array_equal(decoded.decoded_bits, self.payload)
        self.assertGreater(decoded.joint_z, 3.09)

        motion, _ = capture(replace(self.cfg, enable_ch2=False), True)
        np.testing.assert_array_equal(motion[-1], clean[-1])
        clean_features = extract_multibit_features(clean, self.cfg.fps, self.cfg)
        motion_features = extract_multibit_features(motion, self.cfg.fps, self.cfg)
        timestamps, _, _ = build_multibit_schedule(self.cfg, self.payload)
        keep = clean_features.ch1_valid & motion_features.ch1_valid
        self.assertGreater(int(np.sum(keep)), 50)
        expected = np.diff(timestamps)[keep]
        clean_r = np.corrcoef(clean_features.ch1_res[keep], expected)[0, 1]
        marked_r = np.corrcoef(motion_features.ch1_res[keep], expected)[0, 1]
        self.assertGreater(marked_r, clean_r + 0.3)
