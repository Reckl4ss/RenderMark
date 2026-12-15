"""Symmetric blind sync. Frozen v9 observations, 32,768 draws on each branch."""

from __future__ import annotations

from functools import lru_cache
import hashlib

import numpy as np
from scipy.special import ndtri

from . import object_extractor_v6 as obj
from . import speed_search_v9 as v9
from .hybrid_v7 import GLOBAL_NULL_TRIALS, _global_match, global_key_scores
from .packet import build_packet_layout

CFG = v9.CFG
DRAWS = GLOBAL_NULL_TRIALS
NULL_KEYS = tuple(f"rendermark-v6-calibration-{i:05d}" for i in range(DRAWS))
BANK_SHA256 = hashlib.sha256("\n".join(NULL_KEYS).encode()).hexdigest()
if DRAWS != 32768 or NULL_KEYS[:len(obj.NULL_KEYS)] != obj.NULL_KEYS:
    raise RuntimeError("Frozen object key prefix mismatch")


@lru_cache(maxsize=1)
def null_bank():
    return obj._pilot_bank(CFG, NULL_KEYS)


@lru_cache(maxsize=1)
def _y_codes():
    # Only 2^12 different Y sign patterns. The split indices are constant.
    y = null_bank().y
    _, indices, inverse = np.unique((y[0] + y[1]), axis=0, return_index=True, return_inverse=True)
    return y[:, indices], inverse.ravel()


def _flatten(gram):
    """Concatenate all phase matrices along columns for one BLAS product."""
    return np.ascontiguousarray(gram.transpose(1, 0, 2)).reshape(gram.shape[1], -1)


def null_maxima(features, layout):
    """All 160 phases of every draw, equivalent to v6 _candidate_scores.

    Keep the same float32 inner-product order. Only independent matrix columns
    are packed together. No tail approximation, early exit or selective draws.
    """
    bank = null_bank()
    y = features.y_metric[:, layout.y_pilot_idx]
    c = features.c_metric[:, layout.c_pilot_idx]
    c = np.concatenate((c[..., 0], c[..., 1]), axis=1)
    yg, cg = y @ y.swapaxes(1, 2), c @ c.swapaxes(1, 2)
    ys = max(float(np.mean(np.trace(yg, axis1=1, axis2=2))), 1.)
    cs = max(float(np.mean(np.trace(cg, axis1=1, axis2=2))), 1.)
    yg, cg = _flatten(yg), _flatten(cg)
    phases = len(y)
    dot = obj._inner

    signs, inverse = _y_codes()
    # In v6, division by np.sqrt(Python float) promotes Y and zeros_like(Y)
    # to float64. Preserve that promotion until the final float32 score.
    y_term = np.empty((signs.shape[1], phases), dtype=np.float64)
    for start in range(0, len(y_term), 128):
        sl = slice(start, start + 128)
        pair = signs[:, sl]
        yg0, yg1 = (pair.reshape(-1, 12) @ yg).reshape(2, -1, phases, 12)
        y0, y1 = pair[:, :, None, :]
        y_term[sl] = (.5 * dot(yg0, y1) * (
            1 / np.sqrt(np.maximum(dot(yg0, y0), 0) + .12 * ys) +
            1 / np.sqrt(np.maximum(dot(yg1, y1), 0) + .12 * ys)) / np.sqrt(ys))

    maxima = np.empty(len(bank.motion), dtype=np.float32)
    motion_weight = .20 * min(1., features.motion_active_ratio / .30)
    for start in range(0, len(bank.motion), 64):
        sl = slice(start, start + 64)
        signs = np.concatenate((bank.a[:, sl], bank.b[:, sl]), axis=0)
        ag0, ag1, bg0, bg1 = (signs.reshape(-1, 24) @ cg).reshape(4, -1, phases, 24)
        a0, a1, b0, b1 = signs[:, :, None, :]
        a01, b01 = dot(ag0, a1), dot(bg0, b1)
        mixed = dot(ag0, b1) + dot(ag1, b0)
        y_score = y_term[inverse[sl]]
        c_score = np.zeros_like(y_score)
        # Same proper hue fit on one pilot fold and evaluation on the other.
        for a, b, ag, bg in ((a0, b0, ag0, bg0), (a1, b1, ag1, bg1)):
            aa, bb, ab = dot(ag, a), dot(bg, b), dot(ag, b)
            angle = np.clip(.5 * np.arctan2(2 * ab, aa - bb), -np.pi / 3, np.pi / 3)
            cos, sin = np.cos(angle), np.sin(angle)
            cc, ss, sc = cos ** 2, sin ** 2, sin * cos
            fit = cc * aa + ss * bb + sc * 2 * ab
            held = cc * a01 + ss * b01 + sc * mixed
            c_score += held / np.sqrt(np.maximum(fit, 0) + .12 * cs)
        c_score *= .5 / np.sqrt(cs)
        motion = features.motion @ bank.motion[sl].T
        maxima[sl] = np.max(y_score + c_score + motion_weight * motion.T, axis=1)
    if not np.isfinite(maxima).all():
        raise FloatingPointError("Invalid null maxima")
    return maxima


PREFIX = obj.DEFAULT_NULL_TRIALS
BANK_SET = frozenset(NULL_KEYS)


def score_pair(cache, idx, keys):
    """One full bank per observed scale. Its prefix is an audit channel only."""
    if not keys or BANK_SET.intersection(keys):
        raise ValueError("Test keys must be nonempty and disjoint from the null bank")
    fg = v9.global_at(cache, idx)
    pg, phase, _ = global_key_scores(fg, CFG, keys)
    model = _global_match(fg, CFG)
    layout = build_packet_layout(CFG, keys[0])
    peak = np.zeros(len(keys))
    for axis, slots, signs in zip(("y", "cb", "cr"),
                                  (layout.y_pilot_idx, layout.c_pilot_idx, layout.c_pilot_idx),
                                  v9._signs(keys)[1:]):
        if getattr(model, axis + "_pilot_w").shape[1]:
            raw = getattr(model, axis + "_raw")[phase][:, slots]
            peak += np.einsum("ij,ji->i", raw, signs)

    fo = v9.object_at(cache, idx)
    measured = obj._candidate_scores(fo, layout, obj._pilot_bank(CFG, keys))
    if not np.isfinite(measured).all():
        raise FloatingPointError("Invalid test scores")
    obj_phase = measured.argmax(axis=0)
    obj_peak = measured[obj_phase, np.arange(len(keys))].astype(np.float64)
    # v6 applies Python round to measurements and NumPy round to the null.
    observed = np.array([round(float(x), 6) for x in obj_peak])
    null = np.round(null_maxima(fo, layout).astype(np.float64), 6)
    if null.shape != (DRAWS,):
        raise ValueError("Incomplete null bank")
    out = {}
    for draws in (DRAWS, PREFIX):
        rank = np.searchsorted(np.sort(null[:draws]), observed, side="left")
        po = (1 + draws - rank) / (1 + draws)
        union = np.minimum(1., 2. * np.minimum(pg, po))
        floor = 2. / (GLOBAL_NULL_TRIALS + 1)
        select = po < pg
        out[draws] = v9.PilotScores(-ndtri(np.clip(union, floor, 1. - floor)),
                                   np.where(select, obj_peak, peak), select,
                                   np.where(select, obj_phase, phase))
        if not np.isfinite(out[draws].z).all():
            raise FloatingPointError("Invalid unified score")
    return out


def search(cache, keys):
    """v9 search with independent per-key and per-resolution refinement.

    The full bank is always computed, even if only the prefix audit needs
    a particular length. Neither lock can use the other lock's candidates.
    """
    keys = tuple(keys)
    m = len(cache.y)
    scores = {}

    def evaluate(tick):
        n = max(1, round(m * (tick / 1000)))
        if n not in scores:
            scores[n] = score_pair(cache, v9.ticks(m, tick / 1000), keys)
        return n

    initial = {t: evaluate(t) for t in range(900, 1121, 5)}
    results = {}
    for draws in (DRAWS, PREFIX):
        locks = []
        for k in range(len(keys)):
            pool = dict(initial)

            def rank(t):
                n = pool[t]
                score = scores[n][draws]
                return score.z[k], score.peak[k], -abs(t * m - 1000 * n), -abs(t - 1000), -t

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
            locks.append(v9.Lock(float(s.z[k]), winner / 1000, n, int(s.phase[k]),
                                  "object" if s.use_object[k] else "global", float(s.peak[k]),
                                  len(set(pool.values()))))
        results[draws] = locks
    return results, len(scores)
