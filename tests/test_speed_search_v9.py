"""Blind speed sync, frozen-detector parity and selection isolation tests."""

from __future__ import annotations

import inspect
import unittest
from unittest.mock import PropertyMock, patch

import numpy as np

from rendermark import speed_search_v9 as sync
from rendermark.codec import derive_payload_bits
from rendermark.hybrid_v7 import score_hybrid_keys
from rendermark.multibit_extractor import extract_multibit_features, decode_extracted_features
from rendermark.object_extractor_v6 import extract_object_features
from rendermark.packet import MultiBitPacketConfig, build_multibit_schedule


class BlindSyncTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = MultiBitPacketConfig(key="sync test", duration_sec=6, width=80, height=64)
        cls.keys = (cls.cfg.key, "test-key-b", "test-key-c")
        cls.bits = derive_payload_bits("independent message", 32)
        delta = np.rint(build_multibit_schedule(cls.cfg, cls.bits)[1]).astype(np.int16)[:, None, None]
        base = np.full((cls.cfg.num_frames, 64, 80, 3), [80, 110, 152], dtype=np.uint8)
        cls.global_mark = (base + delta).astype(np.uint8)
        cls.object_mark = base.copy()
        cls.object_mark[:, :, :40] = base[:, :, :40] + delta
        cls.object_mark[:, :, 40:] = base[:, :, 40:] - delta
        for t in range(len(base)):
            cls.object_mark[t, 5:10, t % 60:t % 60 + 6] = [220, 30, 10]

    def test_identity_parity(self):
        for frames in (self.global_mark, self.object_mark):
            expected = score_hybrid_keys(frames, 30, self.cfg, self.keys)
            legacy = extract_multibit_features(frames, 30, self.cfg)
            original = extract_object_features(frames, 30, self.cfg)
            cache = sync.cache_traces(frames)
            idx = sync.ticks(len(frames), 1)
            np.testing.assert_array_equal(idx, np.arange(len(frames)))
            replay = sync.object_at(cache, idx)
            for field, value in vars(original).items():
                np.testing.assert_array_equal(value, getattr(replay, field), err_msg=field)
            scores = sync.score_at(cache, idx, self.keys)
            for j, ref in enumerate(expected):
                g = decode_extracted_features(legacy, self.cfg, self.keys[j])
                self.assertAlmostEqual(g.joint_z, scores["legacy"].z[j], delta=1e-12)
                self.assertAlmostEqual(ref.z_unified, scores["unified"].z[j], delta=1e-12)
                self.assertEqual(ref.selected_branch == "object", scores["unified"].use_object[j])
                if j == 0:
                    for name, bits, phase, branch in (
                        ("legacy", g.decoded_bits, g.best_phase, "global"),
                        ("unified", ref.decoded_bits, ref.best_phase, ref.selected_branch)
                    ):
                        row = scores[name]
                        lock = sync.Lock(row.z[j], 1., len(idx), row.phase[j], branch, row.peak[j], 1)
                        decoded, chosen = sync.decode(cache, self.keys[j], lock)
                        np.testing.assert_array_equal(decoded, bits)
                        self.assertEqual(chosen, phase)

    def test_synthetic_resync_without_metadata_or_decoder(self):
        rate = 1.074
        obs = self.global_mark[np.rint(np.arange(round(len(self.global_mark) / rate)) * rate).astype(int)]
        fail = AssertionError("Selection must not inspect length or payload")
        with patch.object(MultiBitPacketConfig, "num_frames", new_callable=PropertyMock, side_effect=fail), \
                patch.object(sync, "decode_extracted_features", side_effect=fail), \
                patch.object(sync.obj, "_payload", side_effect=fail), \
                patch("rendermark.codec.decode_payload_symbols", side_effect=fail):
            cache = sync.cache_traces(obs, objects=False)
            result = sync.search(cache, self.keys, methods=("legacy",))["legacy"]
        lock = result[0]
        self.assertAlmostEqual(lock.speed, rate, delta=.008)
        self.assertEqual(lock.n_hat, round(len(obs) * lock.speed))
        decoded, _ = sync.decode(cache, self.cfg.key, lock)
        np.testing.assert_array_equal(decoded, self.bits)
        self.assertEqual(list(inspect.signature(sync.search).parameters),
                         ["cache", "keys", "methods", "coarse", "top_k", "refine"])

    def test_wrong_key_gets_independent_refinement(self):
        # Distinct optima between coarse grid points, one for each key.
        cache = sync.Traces(*(np.zeros(1000) for _ in range(6)))
        def measured(cache, idx, keys, unified):
            scores = -np.abs(len(idx) - np.array([953, 1107]))
            return {"legacy": sync.PilotScores(scores, scores, scores == 1, scores * 0)}

        with patch.object(sync, "score_at", side_effect=measured):
            locks = sync.search(cache, self.keys[:2], methods=("legacy",))["legacy"]
        self.assertEqual([x.n_hat for x in locks], [953, 1107])
        self.assertEqual([x.score for x in locks], [0., 0.])

    def test_ticks_only_use_observed_count(self):
        for m in (2, 87, 199, 222):
            for s in (.9, .963, 1., 1.119, 1.12):
                idx = sync.ticks(m, s)
                self.assertEqual(len(idx), max(1, round(m * s)))
                self.assertTrue(np.all((idx >= 0) & (idx < m)))
                self.assertTrue(np.all(np.diff(idx) >= 0))


if __name__ == "__main__":
    unittest.main()
