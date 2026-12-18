"""Blind v9b synchronization from cached traces, with resident PyTorch banks.

The search does not receive any scene labels. CUDA uses a small optional Triton
kernel to preserve the reference Mac's float32 Gram reduction order. CPU and
MPS use native matrix products. Payload decoding stays in the frozen modules.
"""
from __future__ import annotations

from functools import lru_cache
import sys
from types import ModuleType

import numpy as np
import torch

from .packet import build_packet_layout


def _load_reference():
    # Cached inference never calls the frame-domain SciPy filters. The stock
    # CUDA image has torch.special but no SciPy. Limit the import adapters to
    # the frozen modules, fail explicitly if anyone requests frame extraction.
    try:
        import scipy.special
    except ModuleNotFoundError as exc:
        if exc.name != "scipy":
            raise
    else:
        from . import speed_search_v9b
        return speed_search_v9b

    def unavailable(*args, **kwargs):
        raise ImportError("Frame extraction requires SciPy. Supply cached traces.")

    def ndtri(x):
        return torch.special.ndtri(torch.as_tensor(x, dtype=torch.float64)).numpy()

    filters, special = ModuleType("scipy.ndimage"), ModuleType("scipy.special")
    filters.minimum_filter1d = filters.maximum_filter1d = filters.uniform_filter1d = unavailable
    special.ndtri = ndtri
    sys.modules.update({"scipy.ndimage": filters, "scipy.special": special})
    try:
        from . import speed_search_v9b
        return speed_search_v9b
    finally:
        sys.modules.pop("scipy.ndimage")
        sys.modules.pop("scipy.special")


ref = _load_reference()
from .multibit_extractor import _cyclic_fold_contrasts, _unit_normalize_rows
v9, obj, CFG = ref.v9, ref.obj, ref.CFG
DRAWS, PREFIX = ref.DRAWS, ref.PREFIX
Traces, Lock = v9.Traces, v9.Lock
P = CFG.packet_frames

if torch.cuda.is_available():
    try:
        import triton
        import triton.language as tl
    except ImportError:
        triton = None
else:
    triton = None


if triton is not None:
    @triton.jit
    def _gram_kernel(X, Rows, G, R, N: tl.constexpr):
        # Each thread computes one phase/slot pair. Match the Accelerate
        # symmetric rank-k kernel: 128-wide panels, 8x8 diagonal tiles,
        # two interleaved FMA sums on full tiles above the small-k threshold.
        index = tl.program_id(0) * 128 + tl.arange(0, 128)
        i, j = index // N % N, index % N
        offset = index // (N * N) * N
        a = tl.load(Rows + offset + i) * R
        b = tl.load(Rows + offset + j) * R
        diag = (i // 8) == (j // 8)
        dual = (R >= 86) & (i < (N // 8) * 8) & (j < (N // 8) * 8)
        total = tl.full((128,), 0., tl.float32)
        for start in range(0, R, 128):
            end = tl.minimum(start + 128, R)
            x = tl.where(diag, 0., total)
            y = tl.full((128,), 0., tl.float32)
            if (end - start) % 2 == 1:
                x = tl.fma(tl.load(X + a + start), tl.load(X + b + start), x)
            for k in range(start + (end - start) % 2, end, 2):
                x = tl.fma(tl.load(X + a + k), tl.load(X + b + k), x)
                u, v = tl.load(X + a + k + 1), tl.load(X + b + k + 1)
                z = tl.fma(u, v, tl.where(dual, y, x))
                x, y = tl.where(dual, x, z), tl.where(dual, z, y)
            total = tl.where(diag, total, 0.) + (x + y)
        tl.store(G + index, total)


@lru_cache(None)
def _geometry(width):
    slots = P // width
    roll = (np.arange(slots)[None, :] - np.arange(P)[:, None] // width) % slots
    return roll + np.arange(P)[:, None] % width * slots


def _fold(length, width):
    src = (np.arange(length)[None, :] + np.arange(width)[:, None]) % P
    slots = P // width
    mask = (np.arange(slots)[None, :, None] == src[:, None, :] // width).reshape(P, -1)
    signs = 1 - 2 * (src // (width // 2) % 2)
    return mask.astype('f'), (mask.reshape(width, slots, -1) * signs[:, None]).reshape(P, -1).astype('f')


def _global(cache, idx, layout, signs):
    """Only the first chip pair needs folding. All other phases rotate it."""
    f = v9.global_at(cache, idx)
    weights, raw = [], []
    active = np.zeros(P, int)
    joint = np.zeros((P, signs[0].shape[1]))
    color = bool(f.ch2_valid.any())
    for values, mask, chip, slots, enabled, bank in (
        (f.ch1_res, f.ch1_valid, CFG.ch1_chip_frames, slice(None), f.ch1_active_ratio >= .15, signs[0]),
        (f.y_res, f.ch2_valid, CFG.ch2_y_chip_frames, layout.y_pilot_idx, color, signs[1]),
        (f.cb_res, f.ch2_valid, CFG.ch2_c_chip_frames, layout.c_pilot_idx, color and f.chroma_active, signs[2]),
        (f.cr_res, f.ch2_valid, CFG.ch2_c_chip_frames, layout.c_pilot_idx, color and f.chroma_active, signs[3]),
    ):
        if not enabled:
            weights.append(np.empty((P, 0)))
            raw.append(None)
            continue
        width = 2 * chip
        data, _ = _cyclic_fold_contrasts(values, mask, np.arange(len(values))[:, None], chip, P, width)
        x = data.ravel()[_geometry(width)[:, slots]]
        w = _unit_normalize_rows(x)
        active += np.any(w, axis=1)
        joint += w @ bank
        weights.append(w)
        raw.append(x)
    scale = np.sqrt(np.maximum(active, 1))
    joint /= scale[:, None]
    phase = joint.argmax(0)
    peak = np.zeros(len(phase))
    for x, bank in zip(raw[1:], signs[1:]):
        if x is not None:
            # Match the strided multi-key reduction used by the frozen audit.
            peak += sum((x[phase] * bank.T).T)
    return weights, scale, joint.max(0), phase, peak


def _global_bank(dims):
    """Replicate v7 random-number consumption including inactive channels."""
    rng = np.random.default_rng(9182736)
    chunks = []
    for _ in range(DRAWS // 1024):
        rows = [2. * rng.integers(0, 2, (1024, n), dtype=np.int8) - 1. for n in dims[:3] if n]
        if dims[2]:
            order = np.argsort(rng.random((1024, dims[2])), axis=1)
            rows.append(rows[-1] * np.where(order < dims[2] // 2, 1., -1.))
        chunks.append(np.concatenate(rows, axis=1))
    return np.concatenate(chunks)


def _metrics(trace, support, width):
    """Compact v6 fold. Keep the full phase order for float32 noise sums."""
    mask, signed = _fold(len(trace), width)
    count = mask @ support
    observed = count >= 1.5
    x = (signed @ (trace * support[..., None]).reshape(len(trace), -1)).reshape(P, *trace.shape[1:])
    x = np.divide(x, count[..., None], out=np.zeros_like(x), where=observed[..., None])
    values = x * (np.sqrt(np.minimum(count / width, 1)) * observed)[..., None]
    if not support.shape[1]:
        return values, x, count
    power = (values * values).sum(-1)
    order = _geometry(width).ravel()
    noise = np.sqrt(power[order].sum(0) / (float(len(order)) * trace.shape[-1]))
    scale = 1 / np.maximum(noise, .12)
    values *= scale[None, :, None]
    active = observed * scale
    mean = values.sum(axis=1, keepdims=True) / np.maximum(active.sum(1, keepdims=True)[..., None], 1e-6)
    values -= mean * active[..., None]
    values -= values.mean(axis=1, keepdims=True)
    return values, x, count


def _motion(cache, idx):
    out = np.zeros((P, CFG.num_ch1_slots), dtype='f')
    if len(idx) < 9:
        return out, 0.
    steps = np.minimum(idx[:-1], len(cache.local_motion) - 1)
    valid = cache.local_moving[steps]
    if valid.sum() >= 12:
        signal = cache.local_motion[steps]
        width = 2 * CFG.ch1_chip_frames
        mask, signed = _fold(len(steps), width)
        c = mask @ valid.astype('f')
        # Preserve the two interleaved accumulators of the Mac matrix-vector fold.
        terms = signed * (signal.astype('f') * valid)[None, :]
        x = np.cumsum(terms[:, ::2], axis=1)[:, -1] + np.cumsum(terms[:, 1::2], axis=1)[:, -1]
        x = np.divide(x, c, out=np.zeros_like(x), where=c >= 1.5)
        out = (x * np.sqrt(np.minimum(c, 8)))[_geometry(width)]
        out /= max(float(np.sqrt(np.mean(np.sum(out ** 2, axis=1)))), 1e-6)
    return out, .20 * min(1., float(valid.mean()) / .30)


def _scale(g):
    return max(float(np.mean(np.trace(g, axis1=1, axis2=2))), 1.)


def _measured(yg, cg, motion, weight, bank):
    """Host-side v6 scoring on the small set of observed or borderline rows."""
    inner = obj._inner
    ys, cs = _scale(yg), _scale(cg)
    y0, y1 = bank.y
    yg0, yg1 = y0 @ yg, y1 @ yg
    y = .5 * inner(yg0, y1) * (
        1 / np.sqrt(np.maximum(inner(yg0, y0), 0) + .12 * ys) +
        1 / np.sqrt(np.maximum(inner(yg1, y1), 0) + .12 * ys))
    y = y.astype('d') / np.sqrt(ys)
    a0, a1 = bank.a
    b0, b1 = bank.b
    ag0, ag1, bg0, bg1 = (s @ cg for s in (a0, a1, b0, b1))
    cross_a, cross_b = inner(ag0, a1), inner(bg0, b1)
    mixed = inner(ag0, b1) + inner(ag1, b0)
    c = np.zeros_like(y)
    for a, b, ag, bg in ((a0, b0, ag0, bg0), (a1, b1, ag1, bg1)):
        aa, bb, ab = inner(ag, a), inner(bg, b), inner(ag, b)
        angle = np.clip(.5 * np.arctan2(2 * ab, aa - bb), -np.pi / 3, np.pi / 3)
        cos, sin = np.cos(angle), np.sin(angle)
        fit = cos ** 2 * aa + sin ** 2 * bb + sin * cos * 2 * ab
        held = cos ** 2 * cross_a + sin ** 2 * cross_b + sin * cos * mixed
        c += held / np.sqrt(np.maximum(fit, 0) + .12 * cs)
    ch1 = (sum((motion * bank.motion[0]).T)[:, None] if len(bank.motion) == 1
           else motion @ bank.motion.T)
    return (y + c * (.5 / np.sqrt(cs)) + weight * ch1).astype('f')


def _subset(bank, indices):
    return obj._PilotBank(bank.y[:, indices], bank.a[:, indices], bank.b[:, indices], bank.motion[indices])

def _ranks(null, observed):
    # Strictly smaller is the left insertion rank. Ties count against the key.
    if len(observed) == 1:
        return np.array([np.count_nonzero(null < observed[0])])
    return np.searchsorted(np.sort(null), observed, side="left")


def _products(rows):
    """Pack symmetric outer products so one GEMM evaluates nine bilinear forms."""
    i, j = torch.triu_indices(rows.shape[-1], rows.shape[-1], device=rows.device)

    def packed(a, b):
        value = a[:, i] * b[:, j] + a[:, j] * b[:, i]
        return value * torch.where(i == j, .5, 1.)

    if len(rows) == 2:
        y0, y1 = rows
        return torch.stack((packed(y0, y0), packed(y1, y1), packed(y0, y1)))
    a0, a1, b0, b1 = rows
    return torch.stack((packed(a0, a1), packed(b0, b1), packed(a0, b1) + packed(a1, b0),
                        packed(a0, a0), packed(b0, b0), packed(a0, b0),
                        packed(a1, a1), packed(b1, b1), packed(a1, b1)))


class Synchronizer:
    """Reusable banks. Keep one instance for all videos on the same device."""
    def __init__(self, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.global_device = torch.device("cpu") if self.device.type == "mps" else self.device
        self.global_banks = {}
        self.layout = build_packet_layout(CFG)
        self.rows = {}
        for chip, slots in [(CFG.ch2_y_chip_frames, self.layout.y_pilot_idx),
                            (CFG.ch2_c_chip_frames, self.layout.c_pilot_idx)]:
            rows = _geometry(2 * chip)[:, slots]
            if chip == CFG.ch2_c_chip_frames:
                rows = np.concatenate((rows, rows + P), axis=1)
            self.rows[rows.shape[1]] = self.tensor(np.ascontiguousarray(rows, dtype="i"))
        bank = ref.null_bank()
        y, inverse = ref._y_codes()
        self.inverse = self.tensor(inverse.astype("int64"))
        self.motion = self.tensor(bank.motion)
        self.y = _products(self.tensor(y))
        self.chroma = self.tensor(np.concatenate((bank.a, bank.b)))
        self.c = _products(self.chroma) if self.device.type == "cuda" else None
        self.tri = {n: torch.triu_indices(n, n, device=self.device) for n in self.rows}

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device)

    def gram(self, values):
        channels = values.shape[-1]
        n = 12 * channels
        data = self.tensor(np.ascontiguousarray(values.transpose(2, 0, 1))).flatten(0, 1)
        rows = self.rows[n]
        if self.device.type == "cpu":
            x = data.numpy()[rows.numpy()]
            return torch.from_numpy(x @ x.swapaxes(1, 2))
        if self.device.type == "cuda" and triton is not None:
            g = torch.empty((P, n, n), device=self.device)
            _gram_kernel[(g.numel() // 128,)](data, rows, g, data.shape[1], n, num_warps=4)
            return g
        x = data[rows.long()]
        return x @ x.transpose(1, 2)

    def global_null(self, weights, scale):
        if not any(np.any(w) for w in weights):
            return None
        dims = tuple(w.shape[1] for w in weights)
        if dims not in self.global_banks:
            self.global_banks[dims] = torch.as_tensor(_global_bank(dims), device=self.global_device)
        w = np.concatenate(weights, axis=1) * (1. / scale[:, None])
        return (self.global_banks[dims] @ torch.as_tensor(w.T, device=self.global_device)).amax(1)

    def object_null(self, yg, cg, motion, weight, ys, cs):
        def pack(g):
            i, j = self.tri[g.shape[1]]
            return g[:, i, j].T.contiguous()

        yy0, yy1, yy01 = self.y @ pack(yg)
        y = .5 * yy01 * (torch.rsqrt(yy0.clamp_min(0) + .12 * ys) +
                          torch.rsqrt(yy1.clamp_min(0) + .12 * ys)) / np.sqrt(ys).item()
        cgram = pack(cg)
        signal = self.tensor(motion).T
        maxima = []
        step = DRAWS if self.c is not None else 1024
        for start in range(0, DRAWS, step):
            sl = slice(start, start + step)
            forms = self.c if self.c is not None else _products(self.chroma[:, sl])
            a01, b01, mixed, *folds = forms @ cgram
            c = 0.
            for aa, bb, ab in (folds[:3], folds[3:]):
                angle = (.5 * torch.atan2(2 * ab, aa - bb)).clamp(-np.pi / 3, np.pi / 3)
                co, si = angle.cos(), angle.sin()
                cc, ss, sc = co.square(), si.square(), si * co
                fit = cc * aa + ss * bb + sc * 2 * ab
                held = cc * a01 + ss * b01 + sc * mixed
                c = c + held * torch.rsqrt(fit.clamp_min(0) + .12 * cs)
            score = y[self.inverse[sl]] + c * (.5 / np.sqrt(cs).item()) + weight * (self.motion[sl] @ signal)
            maxima.append(score.amax(1))
        return torch.cat(maxima)

    @torch.inference_mode()
    def score_pair(self, cache, idx, keys):
        keys = tuple(keys)
        if not keys or ref.BANK_SET.intersection(keys):
            raise ValueError("Test keys must be nonempty and disjoint from the null bank")
        weights, scale, raw, phase, peak = _global(cache, idx, self.layout, v9._signs(keys))
        gn = self.global_null(weights, scale)
        trace, support = cache.regions[idx], cache.support[idx]
        yg = self.gram(_metrics(trace[..., :1], support, 2 * CFG.ch2_y_chip_frames)[0])
        cg = self.gram(_metrics(trace[..., 1:], support, 2 * CFG.ch2_c_chip_frames)[0])
        motion, weight = _motion(cache, idx)
        y, c = yg.cpu().numpy(), cg.cpu().numpy()
        on = self.object_null(yg, cg, motion, weight, _scale(y), _scale(c))
        measured = _measured(y, c, motion, weight, obj._pilot_bank(CFG, keys))
        obj_phase = measured.argmax(0)
        obj_peak = measured.max(0).astype('d')
        observed = np.array([round(float(x), 6) for x in obj_peak])
        pg = np.ones(len(keys))
        if gn is not None:
            null = np.round(gn.cpu().numpy(), 12)
            ranks = _ranks(null, np.round(raw, 12))
            pg = (DRAWS + 1 - ranks) / (DRAWS + 1)
        null = on.cpu().numpy().astype('d')
        # Packed float32 forms reorder the sums. Re-evaluate rows close to
        # the decision boundary using the original two-stage products.
        near = (np.flatnonzero(np.logical_or.reduce([np.abs(null - v) < 1e-4 for v in observed]))
                if null.any() else [])
        for start in range(0, len(near), 128):
            rows = near[start:start + 128]
            bank = _subset(ref.null_bank(), rows)
            null[rows] = _measured(y, c, motion, weight, bank).max(0)
        if not np.isfinite(null).all() or not np.isfinite(measured).all():
            raise FloatingPointError("Invalid pilot scores")
        null = np.round(null, 6)
        out = {}
        for draws in (DRAWS, PREFIX):
            rank = _ranks(null[:draws], observed)
            po = (1 + draws - rank) / (1 + draws)
            select = po < pg
            floor = 2. / (DRAWS + 1)
            z = -ref.ndtri(np.clip(2 * np.minimum(pg, po), floor, 1 - floor))
            out[draws] = v9.PilotScores(z, np.where(select, obj_peak, peak), select,
                                        np.where(select, obj_phase, phase))
        return out

    @torch.inference_mode()
    def search(self, cache, keys):
        """Both resolutions and all keys refine their own coarse winners."""
        keys = tuple(keys)
        m = len(cache.y)
        scores = {}

        def evaluate(tick):
            n = max(1, round(m * (tick / 1000)))
            if n not in scores:
                scores[n] = self.score_pair(cache, v9.ticks(m, tick / 1000), keys)
            return n

        initial = {t: evaluate(t) for t in range(900, 1121, 5)}
        results = {}
        for draws in (DRAWS, PREFIX):
            locks = []
            for k in range(len(keys)):
                pool = dict(initial)

                def rank(t):
                    n = pool[t]
                    s = scores[n][draws]
                    return s.z[k], s.peak[k], -abs(t * m - 1000 * n), -abs(t - 1000), -t

                selected = set()
                for t in sorted(initial, key=rank, reverse=True):
                    if initial[t] in selected:
                        continue
                    selected.add(initial[t])
                    for u in range(max(t - 5, 900), min(1120, t + 5) + 1):
                        if u not in pool:
                            pool[u] = evaluate(u)
                    if len(selected) == 2:
                        break
                winner = max(pool, key=rank)
                n = pool[winner]
                s = scores[n][draws]
                locks.append(Lock(float(s.z[k]), winner / 1000, n, int(s.phase[k]),
                                  "object" if s.use_object[k] else "global",
                                  float(s.peak[k]), len(set(pool.values()))))
            results[draws] = locks
        return results, len(scores)


@lru_cache(maxsize=2)
def engine(device=None):
    return Synchronizer(device)


def search(cache, keys, device=None):
    return engine(device).search(cache, keys)


def decode(cache, key, lock):
    if lock.branch == "global":
        return v9.decode(cache, key, lock)
    idx = v9.ticks(len(cache.y), lock.speed)
    if len(idx) != lock.n_hat:
        raise ValueError("Lock length mismatch")
    trace, support = cache.regions[idx], cache.support[idx]

    def folded(x, width):
        rows = _geometry(width)[lock.phase:lock.phase + 1]
        metric, raw, count = _metrics(x, support, width)
        return metric[rows], raw[rows], count[rows]

    ym, y, yc = folded(trace[..., :1], 2 * CFG.ch2_y_chip_frames)
    cm, c, cc = folded(trace[..., 1:], 2 * CFG.ch2_c_chip_frames)
    # Only the locked phase is consumed by the unchanged v6 payload decoder.
    f = obj.ObjectFeatures(y[..., 0], c, yc, cc, ym[..., 0], cm, None, trace.shape[1], 0.)
    return obj._payload(f, build_packet_layout(CFG, key), 0, key)[0], lock.phase
