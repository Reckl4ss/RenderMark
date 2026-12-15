"""Full-bank equivalence and leakage regressions for v9b."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import ndtri

from rendermark import speed_search_v9 as v9
from rendermark import speed_search_v9b as upgraded
from rendermark import object_extractor_v6 as frozen
from rendermark.hybrid_v7 import global_key_scores
from rendermark.packet import build_packet_layout


class SymmetricBankTests(unittest.TestCase):
    def test_bank_is_fixed_disjoint_and_extends_frozen_prefix(self):
        self.assertEqual(upgraded.NULL_KEYS[:8191], frozen.NULL_KEYS)
        self.assertEqual(len(upgraded.BANK_SET), 32768)
        self.assertEqual(upgraded.DRAWS, v9.GLOBAL_NULL_TRIALS)
        self.assertIs(upgraded.null_bank(), upgraded.null_bank())
        self.assertAlmostEqual(-ndtri(2 / 32769), 3.841938174091, delta=1e-12)
        with self.assertRaises(ValueError):
            upgraded.score_pair(None, None, (upgraded.NULL_KEYS[-1],))

    def test_blas_maxima_and_both_ranks_are_identical(self):
        rng = np.random.default_rng(4404)
        m, regions = 185, 37
        keys = ("first", "second", "third")
        trace = v9.Traces(*rng.normal(size=(3, m)), rng.random(m) > .1,
                          rng.normal(size=m - 1), rng.random(m - 1) > .3,
                          rng.normal(size=(m, regions, 3)).astype("f"),
                          rng.choice([0, .5, 1.], size=(m, regions)).astype("f"),
                          rng.normal(size=m - 1), rng.random(m - 1) > .1)
        idx = v9.ticks(m, 1.)
        layout = build_packet_layout(v9.CFG, keys[0])
        features = v9.object_at(trace, idx)
        reference = frozen._candidate_scores(features, layout, upgraded.null_bank()).max(axis=0)
        fast = upgraded.null_maxima(features, layout)
        np.testing.assert_array_equal(fast, reference)
        old = v9.score_at(trace, idx, keys)["unified"]
        pg = global_key_scores(v9.global_at(trace, idx), v9.CFG, keys)[0]
        measured = frozen._candidate_scores(features, layout, frozen._pilot_bank(v9.CFG, keys))
        rounded = np.round(reference.astype(np.float64), 6)
        po = [(1 + np.sum(rounded >= round(float(x), 6))) / 32769 for x in measured.max(axis=0)]
        expected = -ndtri(np.clip(2 * np.minimum(pg, po), 2 / 32769, 1 - 2 / 32769))
        with patch.object(upgraded, "null_maxima", wraps=upgraded.null_maxima) as compute, \
                patch.object(frozen, "_payload", side_effect=AssertionError("early decode")), \
                patch.object(v9, "decode_extracted_features", side_effect=AssertionError("early decode")):
            pair = upgraded.score_pair(trace, idx, keys)
        compute.assert_called_once()
        for field, value in vars(old).items():
            np.testing.assert_array_equal(getattr(pair[4095], field), value)
        np.testing.assert_array_equal(pair[32768].z, expected)
        np.testing.assert_array_equal(pair[32768].use_object, np.asarray(po) < pg)

    def test_resolutions_and_keys_refine_independently(self):
        trace = v9.Traces(*(np.zeros(1000) for _ in range(6)))
        targets = {4095: [953, 1107], 32768: [1082, 928]}

        def scored(cache, idx, keys):
            out = {}
            for draws, optimum in targets.items():
                z = -np.abs(len(idx) - np.array(optimum))
                out[draws] = v9.PilotScores(z, z, z > 0, z * 0)
            return out

        with patch.object(upgraded, "score_pair", side_effect=scored) as measure:
            pair, calls = upgraded.search(trace, ("a", "b"))
        self.assertEqual(measure.call_count, calls)
        for draws, expected in targets.items():
            self.assertEqual([lock.n_hat for lock in pair[draws]], expected)
            self.assertTrue(all(lock.score == 0 for lock in pair[draws]))


if __name__ == "__main__":
    unittest.main()
