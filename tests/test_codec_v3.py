"""Verify RenderMark v3 bit conversions, exact coding, and channel robustness."""

from __future__ import annotations

import heapq
import unittest
from time import perf_counter

import numpy as np

from rendermark.codec import (
    CODED_BITS,
    G0,
    G1,
    INFO_BITS,
    bits_to_bytes,
    bits_to_int,
    bytes_to_bits,
    decode_payload_symbols,
    derive_payload_bits,
    encode_payload_symbols,
    int_to_bits,
    keyed_deinterleave_and_descramble,
    keyed_interleave_and_scramble,
    tbcc_decode_soft,
    tbcc_encode,
)


class BitConversionTests(unittest.TestCase):
    def test_bytes_round_trip_and_big_endian_prefix(self) -> None:
        raw = b"\x80\x53\x00\xff"
        bits = bytes_to_bits(raw)
        self.assertEqual(bits.shape, (INFO_BITS,))
        self.assertEqual(bits.dtype, np.uint8)
        np.testing.assert_array_equal(bits[:12], [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1])
        np.testing.assert_array_equal(bytes_to_bits(raw, 12), bits[:12])
        self.assertEqual(bits_to_bytes(bits), raw)
        self.assertEqual(bytes_to_bits(b"", 0).size, 0)

    def test_int_round_trip_and_big_endian_order(self) -> None:
        for width, value in ((0, 0), (1, 1), (5, 19), (32, 0), (32, 2**32 - 1), (81, 2**80 + 7)):
            with self.subTest(width=width, value=value):
                bits = int_to_bits(value, width)
                self.assertEqual(bits.shape, (width,))
                self.assertEqual(bits.dtype, np.uint8)
                self.assertEqual(bits_to_int(bits), value)
        np.testing.assert_array_equal(int_to_bits(19, 5), [1, 0, 0, 1, 1])
        self.assertEqual(bits_to_bytes(int_to_bits(0x805300FF)), b"\x80\x53\x00\xff")

    def test_invalid_lengths_and_values(self) -> None:
        for width in (-1, 9):
            with self.subTest(width=width), self.assertRaises(ValueError):
                bytes_to_bits(b"\x00", width)
        for value, width in ((-1, 32), (2**32, 32), (1, 0), (0, -1)):
            with self.subTest(value=value, width=width), self.assertRaises(ValueError):
                int_to_bits(value, width)
        for bits in (np.zeros(0), np.zeros(7), np.zeros((1, 8))):
            with self.subTest(shape=bits.shape), self.assertRaises(ValueError):
                bits_to_bytes(bits)
        for invalid in (-1, 2, 0.5, np.nan):
            bits = np.zeros(8, dtype=np.float64)
            bits[0] = invalid
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    bits_to_bytes(bits)
                with self.assertRaises(ValueError):
                    bits_to_int(bits)
        with self.assertRaises(ValueError):
            bits_to_int(np.zeros((2, 2)))

    def test_keyed_derivation_and_expansion(self) -> None:
        bits = derive_payload_bits("payload key 🔑", 301)
        self.assertEqual(bits.shape, (301,))
        self.assertEqual(bits.dtype, np.uint8)
        self.assertTrue(np.all((bits == 0) | (bits == 1)))
        self.assertGreater(np.count_nonzero(bits[256:]), 0)
        np.testing.assert_array_equal(bits, derive_payload_bits("payload key 🔑", 301))
        np.testing.assert_array_equal(bits[:INFO_BITS], derive_payload_bits("payload key 🔑"))
        self.assertFalse(np.array_equal(bits, derive_payload_bits("other key", 301)))
        self.assertFalse(np.array_equal(bits, derive_payload_bits("payload key 🔑", 301, "other salt")))
        self.assertEqual(derive_payload_bits("payload key", 0).size, 0)
        with self.assertRaises(ValueError):
            derive_payload_bits("payload key", -1)


class TailBitingCodeTests(unittest.TestCase):
    def test_encoder_orientation_and_output_order(self) -> None:
        self.assertEqual((INFO_BITS, CODED_BITS, G0, G1), (32, 64, 0o133, 0o171))
        impulse = np.zeros(INFO_BITS, dtype=np.uint8)
        impulse[0] = 1
        expected = np.array([int(bit) for bit in "11100011110111"], dtype=np.uint8)
        np.testing.assert_array_equal(tbcc_encode(impulse), np.pad(expected, (0, CODED_BITS - 14)))

        # This payload begins with a nonzero tail state of binary 101011.
        expected = np.array([int(bit) for bit in "1010000001100011"], dtype=np.uint8)
        np.testing.assert_array_equal(tbcc_encode(int_to_bits(43, 8)), expected)

    def test_free_distance_is_ten(self) -> None:
        # Dijkstra's algorithm finds the lowest-weight nonzero path that leaves
        # the zero state and returns. Its first input is necessarily one.
        weights = [sum(bin(register & g).count("1") % 2 for g in (G0, G1)) for register in range(128)]
        queue = [(weights[1], 1)]
        distances = {1: weights[1]}
        while queue:
            weight, state = heapq.heappop(queue)
            if state == 0:
                self.assertEqual(weight, 10)
                return
            if weight != distances[state]:
                continue
            for bit in (0, 1):
                register = (state << 1) | bit
                next_state = register & 0b111111
                candidate = weight + weights[register]
                if candidate < distances.get(next_state, float("inf")):
                    distances[next_state] = candidate
                    heapq.heappush(queue, (candidate, next_state))
        self.fail("No nonzero path returns to the zero state")

    def test_zero_noise_round_trips(self) -> None:
        rng = np.random.default_rng(107)
        patterns = np.array(
            [np.zeros(INFO_BITS), np.ones(INFO_BITS), np.arange(INFO_BITS) % 2], dtype=np.uint8
        )
        random_bits = rng.integers(0, 2, (50, INFO_BITS), dtype=np.uint8)
        for case, bits in enumerate(np.concatenate((patterns, random_bits))):
            with self.subTest(case=case):
                coded = tbcc_encode(bits)
                self.assertEqual(coded.shape, (CODED_BITS,))
                self.assertEqual(coded.dtype, np.uint8)
                self.assertTrue(np.all((coded == 0) | (coded == 1)))
                decoded, metric = tbcc_decode_soft(2.0 * coded - 1.0)
                np.testing.assert_array_equal(decoded, bits)
                self.assertEqual(decoded.dtype, np.uint8)
                self.assertIsInstance(metric, float)
                self.assertEqual(metric, float(CODED_BITS))

                symbols = encode_payload_symbols(bits, "round-trip", "custom-salt")
                decoded, metric = decode_payload_symbols(symbols, "round-trip", "custom-salt")
                np.testing.assert_array_equal(decoded, bits)
                self.assertEqual(metric, float(CODED_BITS))

    def test_general_lengths_and_invalid_inputs(self) -> None:
        rng = np.random.default_rng(179)
        for length in (6, 7, 13, 65):
            with self.subTest(length=length):
                bits = rng.integers(0, 2, length, dtype=np.uint8)
                coded = tbcc_encode(bits)
                self.assertEqual(coded.shape, (2 * length,))
                decoded, metric = tbcc_decode_soft(2.0 * coded - 1.0)
                np.testing.assert_array_equal(decoded, bits)
                self.assertEqual(metric, float(2 * length))

        for invalid_bits in (np.zeros(5), np.zeros((4, 8)), np.full(32, 2), np.full(32, 0.5)):
            with self.subTest(invalid_bits=invalid_bits), self.assertRaises(ValueError):
                tbcc_encode(invalid_bits)
        for invalid_symbols in (np.zeros(10), np.zeros(13), np.zeros((32, 2)), np.full(64, np.nan), np.full(64, np.inf)):
            with self.subTest(shape=invalid_symbols.shape), self.assertRaises(ValueError):
                tbcc_decode_soft(invalid_symbols)

    def test_exact_soft_metric_matches_exhaustive_search(self) -> None:
        length = 8
        payloads = np.array([int_to_bits(i, length) for i in range(2**length)])
        codebook = 2.0 * np.array([tbcc_encode(bits) for bits in payloads]) - 1.0
        rng = np.random.default_rng(207)
        soft_trials = rng.normal(size=(24, 2 * length))
        soft_trials[:, 3:8] = 0.0
        soft_trials[0] = 0.0
        for case, soft in enumerate(soft_trials):
            with self.subTest(case=case):
                decoded, metric = tbcc_decode_soft(soft)
                scores = codebook @ soft
                self.assertAlmostEqual(metric, float(scores.max()), places=12)
                self.assertAlmostEqual(metric, float(scores[bits_to_int(decoded)]), places=12)

    def test_corrects_up_to_four_hard_bit_errors(self) -> None:
        rng = np.random.default_rng(307)
        packet_count = 0
        for errors in range(5):
            for case in range(64):
                with self.subTest(errors=errors, case=case):
                    bits = rng.integers(0, 2, INFO_BITS, dtype=np.uint8)
                    soft = 2.0 * tbcc_encode(bits) - 1.0
                    positions = rng.choice(CODED_BITS, errors, replace=False)
                    soft[positions] *= -1.0
                    decoded, metric = tbcc_decode_soft(soft)
                    np.testing.assert_array_equal(decoded, bits)
                    self.assertEqual(metric, float(CODED_BITS - 2 * errors))
                    packet_count += 1
        print(f"Hard errors (0–4 flips): {packet_count}/320 packets correct")

    def test_average_decoder_latency(self) -> None:
        rng = np.random.default_rng(317)
        soft_trials = rng.normal(size=(128, CODED_BITS))
        tbcc_decode_soft(soft_trials[0])
        start = perf_counter()
        for soft in soft_trials:
            tbcc_decode_soft(soft)
        mean_ms = (perf_counter() - start) * 1000 / len(soft_trials)
        print(f"Mean TBCC decode latency: {mean_ms:.3f} ms over {len(soft_trials)} codewords")
        self.assertLess(mean_ms, 20.0)

    def test_large_finite_soft_values_and_non_numeric_dtypes(self) -> None:
        bits = np.array([1, 0, 1, 1] * 8, dtype=np.uint8)
        huge_soft = (2.0 * tbcc_encode(bits) - 1.0) * 1e308
        decoded, metric = tbcc_decode_soft(huge_soft)
        np.testing.assert_array_equal(decoded, bits)
        self.assertFalse(np.isnan(metric))

        with self.assertRaises(ValueError):
            tbcc_decode_soft(np.array([1 + 0j] * 12))
        with self.assertRaises(ValueError):
            tbcc_decode_soft(np.array(["1.0"] * 12))


class KeyedChannelTests(unittest.TestCase):
    def test_key_and_salt_select_reversible_soft_transforms(self) -> None:
        rng = np.random.default_rng(387)
        coded = rng.integers(0, 2, 71, dtype=np.uint8)
        key, salt = "symbols key", "custom salt"
        sent = keyed_interleave_and_scramble(coded, key, salt)
        self.assertEqual(sent.shape, coded.shape)
        self.assertEqual(sent.dtype, np.float64)
        self.assertTrue(np.all((sent == -1.0) | (sent == 1.0)))
        np.testing.assert_array_equal(sent, keyed_interleave_and_scramble(coded, key, salt))
        self.assertFalse(np.array_equal(sent, keyed_interleave_and_scramble(coded, "other key", salt)))
        self.assertFalse(np.array_equal(sent, keyed_interleave_and_scramble(coded, key, "other salt")))

        amplitudes = np.linspace(0.1, 2.3, coded.size)
        amplitudes[12:21] = 0.0
        recovered = keyed_deinterleave_and_descramble(sent * amplitudes, key, salt)
        self.assertEqual(recovered.dtype, np.float64)
        np.testing.assert_array_equal(np.sort(np.abs(recovered)), np.sort(amplitudes))
        np.testing.assert_array_equal(recovered, np.abs(recovered) * (2.0 * coded - 1.0))

        with self.assertRaises(ValueError):
            keyed_interleave_and_scramble(np.array([0, 2]), key, salt)
        with self.assertRaises(ValueError):
            keyed_deinterleave_and_descramble(np.array([[1.0, -1.0]]), key, salt)

    def test_contiguous_quarter_packet_erasure(self) -> None:
        rng = np.random.default_rng(397)
        burst_size = 16
        correct_bits = correct_packets = trials = 0
        for key in ("burst-key-0", "burst-key-1", "burst-key-2"):
            for offset in range(CODED_BITS - burst_size + 1):
                bits = rng.integers(0, 2, INFO_BITS, dtype=np.uint8)
                symbols = encode_payload_symbols(bits, key)
                symbols[offset : offset + burst_size] = 0.0
                decoded, _ = decode_payload_symbols(symbols, key)
                correct = np.count_nonzero(decoded == bits)
                correct_bits += correct
                correct_packets += correct == INFO_BITS
                trials += 1

        total_bits = trials * INFO_BITS
        accuracy = correct_bits / total_bits
        print(f"16-symbol burst: {accuracy:.2%} ({correct_bits}/{total_bits} bits, {correct_packets}/{trials} packets)")
        self.assertGreaterEqual(accuracy, 0.98)

    def test_awgn_soft_decoding_beats_hard_sign(self) -> None:
        rng = np.random.default_rng(407)
        snr_values = (0.0, 3.0)
        trials = 192
        soft_hits = np.zeros(len(snr_values), dtype=int)
        hard_hits = np.zeros_like(soft_hits)
        for _ in range(trials):
            bits = rng.integers(0, 2, INFO_BITS, dtype=np.uint8)
            sent = encode_payload_symbols(bits, "awgn-key")
            noise = rng.standard_normal(sent.size)
            for index, snr_db in enumerate(snr_values):
                # Unit BPSK power and SNR = signal power / noise variance.
                received = sent + 10.0 ** (-snr_db / 20.0) * noise
                soft, _ = decode_payload_symbols(received, "awgn-key")
                hard, _ = decode_payload_symbols(np.sign(received), "awgn-key")
                soft_hits[index] += np.count_nonzero(soft == bits)
                hard_hits[index] += np.count_nonzero(hard == bits)

        soft_accuracy = soft_hits / (trials * INFO_BITS)
        hard_accuracy = hard_hits / (trials * INFO_BITS)
        for snr_db, soft, hard in zip(snr_values, soft_accuracy, hard_accuracy):
            print(f"AWGN at {snr_db:g} dB: {soft:.2%} soft vs {hard:.2%} hard bit accuracy")
        self.assertGreater(soft_accuracy[0] - hard_accuracy[0], 0.10)
        self.assertGreater(soft_accuracy[1], 0.99)

    def test_wrong_key_is_independent_of_payload(self) -> None:
        rng = np.random.default_rng(457)
        correct = 0
        trials = 192
        for _ in range(trials):
            bits = rng.integers(0, 2, INFO_BITS, dtype=np.uint8)
            sent = encode_payload_symbols(bits, "right key")
            decoded, _ = decode_payload_symbols(sent, "wrong key")
            correct += np.count_nonzero(decoded == bits)
        total_bits = trials * INFO_BITS
        accuracy = correct / total_bits
        print(f"Wrong-key bit accuracy: {accuracy:.2%} ({correct}/{total_bits})")
        self.assertLess(abs(accuracy - 0.5), 0.04)


if __name__ == "__main__":
    unittest.main()
