"""Rate-1/2, K=7 tail-biting convolutional coding for RenderMark payloads.

The encoder and decoder must use the same bit position convention. The newest
bit occupies the least significant bit of the seven-bit register. The other
six bits are the previous state, with the oldest bit highest. Each step emits
the parity selected by G0, then the parity selected by G1.
"""

from __future__ import annotations

import hashlib
import hmac
from operator import index

import numpy as np

INFO_BITS: int = 32
CODED_BITS: int = 64
G0: int = 0o133
G1: int = 0o171

_MEMORY_BITS = 6
_STATE_COUNT = 1 << _MEMORY_BITS
_STATE_MASK = _STATE_COUNT - 1
_HALF_STATES = _STATE_COUNT // 2

_NEXT_STATES = (np.arange(2 * _STATE_COUNT) & _STATE_MASK).reshape(_STATE_COUNT, 2)
# Count ones with bin for compatibility with the project's Python 3.9 runtime.
_OUTPUT_BITS = np.array(
    [
        [bin(register & generator).count("1") % 2 for generator in (G0, G1)]
        for register in range(2 * _STATE_COUNT)
    ],
    dtype=np.uint8,
).reshape(_STATE_COUNT, 2, 2)
_OUTPUT_SYMBOLS = 2.0 * _OUTPUT_BITS.reshape(-1, 2) - 1.0


def _as_bits(bits: np.ndarray) -> np.ndarray:
    values = np.asarray(bits)
    if values.ndim != 1 or values.dtype.kind not in "buif" or not np.all(
        (values == 0) | (values == 1)
    ):
        raise ValueError("bits must be a one-dimensional array of zeros and ones")
    return values.astype(np.uint8, copy=False)


def _as_soft_symbols(symbols: np.ndarray) -> np.ndarray:
    raw = np.asarray(symbols)
    if raw.ndim != 1 or raw.dtype.kind not in "buif":
        raise ValueError("soft symbols must be a one-dimensional numeric array")
    values = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(values)):
        raise ValueError("soft symbols must be a one-dimensional array of finite values")
    return values


def bytes_to_bits(data: bytes, n_bits: int = INFO_BITS) -> np.ndarray:
    """Unpack the first n_bits bits in big-endian order."""
    n_bits = index(n_bits)
    if not 0 <= n_bits <= len(data) * 8:
        raise ValueError("n_bits must be between zero and the number of input bits")
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8), count=n_bits, bitorder="big")


def bits_to_bytes(bits: np.ndarray) -> bytes:
    """Pack a positive whole number of bytes in big-endian order."""
    values = _as_bits(bits)
    if values.size == 0 or values.size % 8:
        raise ValueError("bit count must be a positive multiple of eight")
    return np.packbits(values, bitorder="big").tobytes()


def int_to_bits(value: int, n_bits: int = INFO_BITS) -> np.ndarray:
    """Represent an unsigned integer in exactly n_bits bits, most significant first."""
    n_bits = index(n_bits)
    value = index(value)
    if n_bits < 0 or value < 0 or value.bit_length() > n_bits:
        raise ValueError("value must fit in the requested unsigned bit width")
    padding = -n_bits % 8
    data = (value << padding).to_bytes((n_bits + padding) // 8, "big")
    return bytes_to_bits(data, n_bits)


def bits_to_int(bits: np.ndarray) -> int:
    """Read a big-endian unsigned integer from a one-dimensional bit array."""
    values = _as_bits(bits)
    packed = np.packbits(values, bitorder="big")
    return int.from_bytes(packed.tobytes(), "big") >> (-values.size % 8)


def _keyed_bytes(key: str, salt: str, purpose: bytes, size: int) -> bytes:
    """Expand domain-separated HMAC-SHA256 blocks into a deterministic byte stream."""
    secret = hashlib.sha256(key.encode("utf-8")).digest()
    message = purpose + b"\0" + salt.encode("utf-8")
    return b"".join(
        hmac.digest(secret, counter.to_bytes(8, "big") + message, "sha256")
        for counter in range((size + 31) // 32)
    )[:size]


def derive_payload_bits(key: str, n_bits: int = INFO_BITS, salt: str = "payload_v3") -> np.ndarray:
    """Derive n_bits deterministic payload bits using the key and salt."""
    n_bits = index(n_bits)
    if n_bits < 0:
        raise ValueError("n_bits must be nonnegative")
    data = _keyed_bytes(key, salt, b"payload", (n_bits + 7) // 8)
    return bytes_to_bits(data, n_bits)


def tbcc_encode(info_bits: np.ndarray) -> np.ndarray:
    """Encode at least six information bits with the last six as the initial state."""
    bits = _as_bits(info_bits)
    if bits.size < _MEMORY_BITS:
        raise ValueError("tail-biting requires at least six information bits")

    state = bits_to_int(bits[-_MEMORY_BITS:])
    coded = np.empty((bits.size, 2), dtype=np.uint8)
    for step, bit in enumerate(bits):
        coded[step] = _OUTPUT_BITS[state, bit]
        state = _NEXT_STATES[state, bit]
    return coded.ravel()


def tbcc_decode_soft(soft_bpsk: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the exact maximum-likelihood bits and inner-product path metric.

    Bit one maps to +1.0, bit zero maps to -1.0, and a received 0.0 contributes
    zero to either branch. Tail-biting requires the winning path to close at
    its start state.
    """
    symbols = _as_soft_symbols(soft_bpsk)
    if symbols.size < 2 * _MEMORY_BITS or symbols.size % 2:
        raise ValueError("tail-biting requires an even number of at least twelve symbols")

    length = symbols.size // 2
    max_abs = float(np.max(np.abs(symbols)))
    scale = max_abs if max_abs > 1.0 else 1.0
    work = symbols / scale if scale > 1.0 else symbols
    metrics = work.reshape(length, 2) @ _OUTPUT_SYMBOLS.T
    metrics = metrics.reshape(length, 2, _HALF_STATES, 2)

    # Rows retain the starting state while columns track the current state.
    scores = np.full((_STATE_COUNT, _STATE_COUNT), -np.inf)
    np.fill_diagonal(scores, 0.0)
    traceback = np.empty((length, _STATE_COUNT, _HALF_STATES, 2), dtype=bool)
    incoming_low = np.empty_like(traceback[0], dtype=np.float64)
    incoming_high = np.empty_like(incoming_low)
    scores_by_destination = scores.reshape(incoming_low.shape)

    # For each destination 2*p + bit, the two predecessors are p and p + 32.
    for step, (branch_low, branch_high) in enumerate(metrics):
        np.add(scores[:, :_HALF_STATES, None], branch_low, out=incoming_low)
        np.add(scores[:, _HALF_STATES:, None], branch_high, out=incoming_high)
        np.greater(incoming_high, incoming_low, out=traceback[step])
        np.maximum(incoming_low, incoming_high, out=scores_by_destination)

    start = int(scores.diagonal().argmax())
    state = start
    decoded = np.empty(length, dtype=np.uint8)
    for step in range(length - 1, -1, -1):
        predecessor, bit = divmod(state, 2)
        decoded[step] = bit
        used_high = int(traceback[step, start, predecessor, bit])
        state = predecessor + _HALF_STATES * used_high
    with np.errstate(over="ignore"):
        metric = float(scores[start, start] * scale)
    return decoded, metric


def _keyed_interleaver(size: int, key: str, salt: str) -> tuple[np.ndarray, np.ndarray]:
    # Sorting keyed ranks keeps the permutation reproducible across RNG versions.
    ranks = np.frombuffer(_keyed_bytes(key, salt, b"permutation", 8 * size), dtype=">u8")
    permutation = ranks.argsort(kind="stable")
    mask_data = _keyed_bytes(key, salt, b"sign mask", (size + 7) // 8)
    mask = 2.0 * bytes_to_bits(mask_data, size) - 1.0
    return permutation, mask


def keyed_interleave_and_scramble(
    coded_bits: np.ndarray, key: str, salt: str = "payload_interleave_v3"
) -> np.ndarray:
    """Map coded bits to BPSK, apply keyed signs, and permute into transmit order."""
    bits = _as_bits(coded_bits)
    permutation, mask = _keyed_interleaver(bits.size, key, salt)
    return ((2.0 * bits - 1.0) * mask)[permutation]


def keyed_deinterleave_and_descramble(
    soft_symbols: np.ndarray, key: str, salt: str = "payload_interleave_v3"
) -> np.ndarray:
    """Undo the transmit permutation and signs while preserving soft values and erasures."""
    symbols = _as_soft_symbols(soft_symbols)
    permutation, mask = _keyed_interleaver(symbols.size, key, salt)
    ordered = np.empty_like(symbols)
    ordered[permutation] = symbols
    return ordered * mask


def encode_payload_symbols(
    info_bits: np.ndarray, key: str, salt: str = "payload_interleave_v3"
) -> np.ndarray:
    """Encode and scramble a payload into transmit-order BPSK symbols."""
    return keyed_interleave_and_scramble(tbcc_encode(info_bits), key, salt)


def decode_payload_symbols(
    soft_symbols: np.ndarray, key: str, salt: str = "payload_interleave_v3"
) -> tuple[np.ndarray, float]:
    """Descramble received symbols and perform exact soft-decision decoding."""
    return tbcc_decode_soft(keyed_deinterleave_and_descramble(soft_symbols, key, salt))
