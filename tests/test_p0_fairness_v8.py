"""Protocol tests for the Stage 8B matched payload and factorial design."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

_EXP_DIR = str(Path(__file__).resolve().parents[1] / "experiments")
if _EXP_DIR not in sys.path:
    sys.path.insert(0, _EXP_DIR)

import numpy as np

from global_features_v8 import global_color_trace, global_motion_trace
from rendermark.codec import derive_payload_bits
from rendermark.multibit_extractor import _extract_ch1_from_rgb, _extract_ch2_ycc_signals
from rendermark.packet import MultiBitPacketConfig, build_multibit_schedule
from run_p0_fairness_v8 import (
    CELLS, CODE_BITS, KEYS, combine_repetition, encode_repetition, factorial_config,
    keyed_repetition_params, repetition_score,
)
from score_rendermark_v8 import object_key_scores
from summarize_p0_fairness_v8 import empirical_threshold


class KeyedRepetitionTest(unittest.TestCase):
    def setUp(self):
        self.key = "test-v8-key"
        self.payload = derive_payload_bits("test-v8-message")

    def test_round_trip_and_stable_keyed_vector(self):
        encoded = encode_repetition(self.payload, self.key)
        self.assertEqual(len(encoded), CODE_BITS)
        np.testing.assert_array_equal(combine_repetition(2. * encoded - 1., self.key) > 0, self.payload)
        perm, pad = keyed_repetition_params(self.key)
        np.testing.assert_array_equal(np.sort(perm), np.arange(CODE_BITS))
        self.assertGreater(np.count_nonzero(pad), 80)
        self.assertLess(np.count_nonzero(pad), 176)
        self.assertEqual(np.packbits(encoded).tobytes().hex(),
                         "ce6b093bebb67f3592ec2c68a9392de2b6126486b12bcf3616659ad92bce7835")

    def test_distinct_keys_scramble_and_disrupt_detection(self):
        first = encode_repetition(self.payload, self.key)
        second = encode_repetition(self.payload, "different-key")
        self.assertGreater(np.count_nonzero(first != second), 80)
        logits = 2. * first - 1.
        self.assertEqual(repetition_score(logits, self.key), 1.)
        self.assertLess(abs(repetition_score(logits, "different-key")), .2)
        self.assertFalse(np.array_equal(combine_repetition(logits, "different-key") > 0, self.payload))

    def test_soft_combining_recovers_where_majority_fails(self):
        perm, pad = keyed_repetition_params(self.key)
        # Five low-confidence flips per bit and three strong correct estimates.
        gains = np.tile([-0.15] * 5 + [2.] * 3, len(self.payload))
        natural = np.repeat(2. * self.payload - 1., 8) * gains
        logits = natural[perm] * (1. - 2. * pad)
        np.testing.assert_array_equal(combine_repetition(logits, self.key) > 0, self.payload)
        self.assertTrue(np.all(((natural.reshape(-1, 8) > 0).sum(axis=1) > 4) != self.payload))
        rng = np.random.default_rng(173)
        noisy = (2. * encode_repetition(self.payload, self.key) - 1.) + rng.normal(0, .7, CODE_BITS)
        np.testing.assert_array_equal(combine_repetition(noisy, self.key) > 0, self.payload)

    def test_bad_shapes_and_zero_energy(self):
        with self.assertRaises(ValueError):
            encode_repetition(np.zeros(31), self.key)
        with self.assertRaises(ValueError):
            combine_repetition(np.full(256, np.nan), self.key)
        self.assertEqual(repetition_score(np.zeros(256), self.key), 0.)


class FactorialTest(unittest.TestCase):
    def test_cell_configs_change_only_intended_treatments(self):
        config = MultiBitPacketConfig(duration_sec=3, ch1_alpha=.16, ch2_beta_y=.8)
        payload = derive_payload_bits("v8-factorial-test")
        configs = {cell: factorial_config(config, cell) for cell in CELLS}
        self.assertEqual(replace(configs["global_ch1_on"], enable_ch1=False), configs["global_ch1_off"])
        self.assertEqual(replace(configs["object_ch1_on"], enable_ch1=False), configs["object_ch1_off"])
        self.assertEqual(replace(configs["global_ch1_on"], adaptive_luminance=False), configs["object_ch1_on"])
        self.assertEqual(configs["object_ch1_on"].ch1_alpha, .16)
        self.assertEqual(configs["global_ch1_off"].duration_sec, config.duration_sec)
        for cell in CELLS:
            cfg = configs[cell]
            clock = "clean_ch1_only" if cfg.enable_ch1 else "clean_nominal"
            ts, delta, _ = build_multibit_schedule(cfg, payload)
            c_ts, c_delta, _ = build_multibit_schedule(factorial_config(config, clock), payload)
            np.testing.assert_array_equal(ts, c_ts)
            self.assertTrue(np.any(delta))
            self.assertFalse(np.any(c_delta))
        with self.assertRaises(ValueError):
            factorial_config(config, "invalid")

    def test_object_score_bank_preserves_ch1_flag(self):
        cfg = factorial_config(MultiBitPacketConfig(ch1_alpha=.13, duration_sec=1), "object_ch1_off")
        frames = np.full((30, 48, 64, 3), 100, dtype=np.uint8)
        bank_flags = []

        def bank(config, keys):
            bank_flags.append((config.enable_ch1, config.enable_ch2, config.ch1_alpha))
            return len(keys)

        with patch("score_rendermark_v8._pilot_bank", side_effect=bank), patch(
            "score_rendermark_v8._candidate_scores", side_effect=lambda f, l, n: np.zeros((160, n))
        ):
            features, _, _, p = object_key_scores(frames, 30, cfg)
        self.assertEqual(bank_flags, [(False, True, .13), (False, True, .13)])
        self.assertEqual(features.motion_active_ratio, 0.)
        self.assertFalse(np.any(features.motion))
        np.testing.assert_array_equal(p, np.ones(len(KEYS)))

    def test_calibration_strict_rule_preserves_ties(self):
        result = empirical_threshold([{"wrong_scores": list(range(98)) + [99, 99]}])
        self.assertEqual(result["threshold"], 99)
        self.assertEqual(result["ties_at_threshold"], 2)
        self.assertEqual(result["wrong_fpr"], 0.)
        with self.assertRaises(ValueError):
            empirical_threshold([{"wrong_scores": [0.]}])

    def test_bounded_render_mark_traces_match_frozen_extractor(self):
        frames = np.full((34, 160, 240, 3), 27, dtype=np.uint8)
        for i, frame in enumerate(frames):
            frame[8:80, 8:140] = [170 + i % 4, 95 + i % 2, 153]
            frame[88:150, i:i + 130] = [234, 241, 244 - i % 3]
        expected_color = _extract_ch2_ycc_signals(frames, 4, 2)
        expected_motion = _extract_ch1_from_rgb(frames, 2)
        self.assertTrue(expected_color[-1].all())
        self.assertTrue(expected_motion[-1].all())
        for actual, expected in zip(global_color_trace(frames, 4, 2), expected_color):
            np.testing.assert_array_equal(actual, expected)
        for actual, expected in zip(global_motion_trace(frames, 2), expected_motion):
            np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
