"""Stage 8 score adapter retaining Stage 7 blind detectors and codeword diagnostics."""

from dataclasses import replace
from functools import lru_cache
import time

import numpy as np
from scipy.special import ndtri

from global_features_v8 import global_color_trace, global_features
from rendermark.codec import decode_payload_symbols, encode_payload_symbols
from rendermark.hybrid_v7 import GLOBAL_NULL_TRIALS, OBJECT_STRIDE_SCALE, _global_match, _z, global_key_scores
from rendermark.multibit_extractor import (
    _cyclic_fold_contrasts, _estimate_channel_llr_scale, _estimate_chroma_rotation, decode_extracted_features,
)
from rendermark.object_extractor_v6 import (
    DEFAULT_NULL_TRIALS, NULL_KEYS, _axis_llr, _candidate_scores, _pilot_bank, _project, extract_object_features,
)
from rendermark.packet import build_packet_layout
from run_p0_fairness_v8 import (
    ATTACKS, CELLS, FACTOR_ATTACKS, KEYS, attacked, clean_master, factorial_config, factorial_output, fingerprint,
    frozen_master, local_master, payload_record, v7,
)
from benchmark_io import KEY, decode_video, log, video_info, write_json


def global_logits(features, cfg, phase):
    """Expose the Stage 7 global decoder's 64 blind codeword LLR signs."""
    model = _global_match(features, cfg)
    layout = build_packet_layout(cfg, KEY)
    return global_channel_soft(model.y_raw[phase], model.cb_raw[phase], model.cr_raw[phase],
                               model.y_cnt[phase], model.cb_cnt[phase], model.chroma_active, layout)


def global_channel_soft(y, cb, cr, yc, cc, chroma_active, layout):
    if chroma_active:
        unmix, _ = _estimate_chroma_rotation(cb, cr, cc, layout)
        if not np.allclose(unmix, np.eye(2), atol=1e-3):
            cb, cr = unmix @ np.vstack([cb, cr])
    axes = (
        (y, yc, layout.y_pilot_idx, layout.y_pilot_signs, layout.y_payload_idx, True),
        (cb, cc, layout.c_pilot_idx, layout.cb_pilot_signs, layout.c_payload_idx, chroma_active),
        (cr, cc, layout.c_pilot_idx, layout.cr_pilot_signs, layout.c_payload_idx, chroma_active),
    )
    return np.concatenate([np.where(count[slots] > .25,
                                    _estimate_channel_llr_scale(raw, count, pilots, signs) * raw[slots], 0.)
                           if active else np.zeros(len(slots))
                           for raw, count, pilots, signs, slots, active in axes])


def global_logits_at_phase(frames, fps, cfg, phase):
    """Re-extract codeword evidence at an already recorded blind phase."""
    y_chip = max(1, round(cfg.ch2_y_chip_frames * fps / cfg.fps))
    c_chip = max(1, round(cfg.ch2_c_chip_frames * fps / cfg.fps))
    y, cb, cr, valid = global_color_trace(frames, y_chip, c_chip)
    chroma = bool(valid.any() and (np.std(cb) > 1e-3 or np.std(cr) > 1e-3))
    src = (np.rint(np.arange(len(y)) * (cfg.fps / max(fps, 1.))).astype(np.int64) + phase)[:, None]
    folded = [_cyclic_fold_contrasts(trace, valid, src, chip, cfg.packet_frames, 1)
              for trace, chip in ((y, cfg.ch2_y_chip_frames), (cb, cfg.ch2_c_chip_frames),
                                  (cr, cfg.ch2_c_chip_frames))]
    return global_channel_soft(*(axis[0][0] for axis in folded), folded[0][1][0], folded[1][1][0],
                               chroma, build_packet_layout(cfg, KEY))


def normalized_global_llrs(channel):
    """Match the frozen decoder's TBCC input scale, including near-tied paths."""
    observed = channel[channel != 0.]
    rms = float(np.sqrt(np.mean(observed ** 2))) if len(observed) else 0.
    return channel / rms if rms > 1e-12 else channel


def object_logits(features, layout, phase):
    """Expose the Stage 7 held-out object's payload projection before TBCC."""
    y_metrics, c_metrics = features.y_metric[phase], features.c_metric[phase]
    y_weights = layout.y_pilot_signs @ y_metrics[layout.y_pilot_idx]
    cb, cr = c_metrics[layout.c_pilot_idx].transpose(2, 0, 1)
    a = layout.cb_pilot_signs @ cb + layout.cr_pilot_signs @ cr
    b = layout.cb_pilot_signs @ cr - layout.cr_pilot_signs @ cb
    angle = float(np.clip(.5 * np.arctan2(2 * (a @ b), a @ a - b @ b), -np.pi / 3, np.pi / 3))
    cos, sin = np.cos(angle), np.sin(angle)
    c_weights = cos * a + sin * b
    y_weights -= y_weights.sum() / max(len(y_weights), 1)
    c_weights -= c_weights.sum() / max(len(c_weights), 1)
    y, oy = _project(features.y[phase, ..., None], features.y_counts[phase], y_weights)
    c, oc = _project(features.c[phase], features.c_counts[phase], c_weights)
    unmixed = c @ np.array([[cos, -sin], [sin, cos]])
    sy = _axis_llr(y[:, 0], oy, layout.y_pilot_idx, layout.y_pilot_signs)
    sb = _axis_llr(unmixed[:, 0], oc, layout.c_pilot_idx, layout.cb_pilot_signs)
    sr = _axis_llr(unmixed[:, 1], oc, layout.c_pilot_idx, layout.cr_pilot_signs)
    return np.concatenate((sy[layout.y_payload_idx], sb[layout.c_payload_idx], sr[layout.c_payload_idx]))


def object_key_scores(frames, fps, cfg):
    """Use the existing scorer's internals with a single flag-preserving configuration."""
    if not cfg.enable_ch2:
        raise ValueError("Object detector scores require Ch2")
    stride = max(1, round(frames.shape[1] / OBJECT_STRIDE_SCALE))
    features = extract_object_features(frames, fps, cfg, stride=stride)
    if not cfg.enable_ch1 and (features.motion_active_ratio or np.any(features.motion)):
        raise ValueError("Motion leaked into the Ch1-off detector")
    # Preserve signal settings. Only strip clip-specific geometry for the cache key.
    bank_cfg = replace(cfg, duration_sec=10., width=1280, height=720)
    layout = build_packet_layout(bank_cfg, KEY)
    measured = _candidate_scores(features, layout, _pilot_bank(bank_cfg, KEYS))
    calibrated = _candidate_scores(features, layout, _pilot_bank(bank_cfg, NULL_KEYS[:DEFAULT_NULL_TRIALS]))
    if not np.isfinite(measured).all() or not np.isfinite(calibrated).all():
        raise FloatingPointError("Object pilot scores must be finite")
    null = np.sort(np.round(calibrated.max(axis=0).astype(np.float64), 6))
    maxima = np.round(measured.max(axis=0).astype(np.float64), 6)
    p = (1 + len(null) - np.searchsorted(null, maxima, side="left")) / (1 + len(null))
    return features, layout, int(measured[:, 0].argmax()), p


def rm_rows(frames, fps, cfg, payload, requested=("unified", "legacy"), clean=False):
    features = global_features(frames, fps, cfg)
    global_p, _, global_z = global_key_scores(features, cfg, KEYS)
    rows = {}

    def record(scores, channel, decoded=None):
        if clean:
            return {"score": float(scores[0]), "wrong_scores": scores[1:].tolist()}
        if decoded is None:
            decoded, _ = decode_payload_symbols(channel, KEY)
        expected = encode_payload_symbols(payload, KEY)
        # An erasure contributes half credit so loss of support cannot increase accuracy.
        erasure = channel == 0
        row = payload_record(decoded, payload, scores[0], scores[1:])
        row.update(raw_channel_accuracy=float((np.sum(np.sign(channel) == expected) + .5 * erasure.sum())
                                              / len(expected)), raw_channel_bits=len(expected),
                   raw_channel_erasures=int(erasure.sum()), raw_channel_llrs=channel.tolist())
        return row

    if set(requested) & {"unified", "object"}:
        obj_features, layout, obj_phase, obj_p = object_key_scores(frames, fps, cfg)
        obj_z = -ndtri(np.minimum(obj_p, DEFAULT_NULL_TRIALS / (DEFAULT_NULL_TRIALS + 1)))
        object_llrs = None if clean else object_logits(obj_features, layout, obj_phase)
        if "object" in requested:
            rows["object"] = dict(record(obj_z, object_llrs), best_phase=obj_phase,
                                  motion_active_ratio=obj_features.motion_active_ratio)
    use_global = "unified" in requested and global_p[0] <= obj_p[0]
    if "legacy" in requested or use_global:
        global_result = None if clean else decode_extracted_features(features, cfg, KEY)
        global_llrs = None if clean else global_logits(features, cfg, global_result.best_phase)
        if not clean:
            decoded, _ = decode_payload_symbols(normalized_global_llrs(global_llrs), KEY)
            if not np.array_equal(decoded, global_result.decoded_bits):
                raise ValueError("Global LLR diagnostics disagree with the frozen blind decoder")
        if "legacy" in requested:
            rows["legacy"] = record(global_z, global_llrs, None if clean else global_result.decoded_bits)
    if "unified" in requested:
        union = np.minimum(1., 2. * np.minimum(global_p, obj_p))
        zs = np.array([_z(p, 2. / (GLOBAL_NULL_TRIALS + 1)) for p in union])
        rows["unified"] = dict(record(zs, global_llrs if use_global else object_llrs,
                                      global_result.decoded_bits if use_global and not clean else None),
                               selected_branch="global" if use_global else "object",
                               global_p=float(global_p[0]), object_p=float(obj_p[0]))
    return rows


def frozen_attack(scene, method, attack):
    if attack == "native":
        path = frozen_master(scene, method)
    elif method == "legacy" and attack in v7.STANDARD_ATTACKS:
        path = scene.legacy_folder / "attacks/rendermark_v3" / f"{attack}.mp4"
    elif method == "unified" and attack in v7.STANDARD_ATTACKS and frozen_master(scene, method).is_symlink():
        path = scene.legacy_folder / "attacks/rendermark_v3" / f"{attack}.mp4"
    else:
        path = scene.folder(v7.OUTPUT) / "attacks" / method / f"{attack}.mp4"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def render_mark_tasks(output, scenes):
    for scene in scenes:
        folder = scene.folder(output)
        yield scene, "clean", "native", folder / "clean_scores" / "unified.json"
        for method in ("unified", "legacy"):
            for attack in ATTACKS:
                yield scene, method, attack, folder / "scores" / method / f"{attack}.json"


@lru_cache(maxsize=1)
def frozen_scores():
    return {row["scene"]: row["methods"] for row in v7.read_json(v7.OUTPUT / "robustness_v7.json")["scenes"]}


def reconstructed_row(frames, fps, scene, method, attack):
    """Reuse only pilot scores from the identical Stage 7 100-key protocol."""
    row = frozen_scores()[scene.id][method][attack]
    phase = row["best_phase"]
    if row.get("selected_branch") == "object":
        stride = max(1, round(frames.shape[1] / OBJECT_STRIDE_SCALE))
        features = extract_object_features(frames, fps, replace(scene.config, enable_ch1=False), stride=stride)
        channel = object_logits(features, build_packet_layout(scene.config, KEY), phase)
        decoder_input = channel
    else:
        channel = global_logits_at_phase(frames, fps, scene.config, phase)
        decoder_input = normalized_global_llrs(channel)
    decoded, _ = decode_payload_symbols(decoder_input, KEY)
    result = payload_record(decoded, scene.payload, row["z"], row["wrong_z"])
    if result["decoded_hex"] != row["payload_hex"] or result["exact"] != row["exact"]:
        return None
    expected = encode_payload_symbols(scene.payload, KEY)
    erasures = int(np.count_nonzero(channel == 0))
    result.update(raw_channel_accuracy=float((np.sum(np.sign(channel) == expected) + .5 * erasures)
                                             / len(expected)), raw_channel_bits=len(expected),
                  raw_channel_erasures=erasures, raw_channel_llrs=channel.tolist(),
                  selected_branch=row.get("selected_branch", "global"),
                  best_phase=phase, pilot_score_source="Stage 7 same 100 wrong keys; v8 codeword re-decoded",
                  pilot_score_report=fingerprint(v7.OUTPUT / "robustness_v7.json"))
    return result


def score_render_mark(task, *, reuse_frozen=False):
    scene, method, attack, dest = task
    if dest.is_file():
        return
    start = time.perf_counter()
    path = clean_master(scene) if method == "clean" else frozen_attack(scene, method, attack)
    frames, fps = decode_video(path)
    can_reuse = reuse_frozen and attack != "native" and (method == "unified" or attack in v7.NEW_ATTACKS)
    reused = reconstructed_row(frames, fps, scene, method, attack) if can_reuse else None
    try:
        scores = {method: reused} if reused is not None else rm_rows(
            frames, fps, scene.config, scene.payload,
            requested=("unified", "legacy") if method == "clean" else (method,), clean=method == "clean",
        )
    except ValueError as exc:
        raise ValueError(f"Scoring failed for {scene.id}/{method}/{attack}") from exc
    source = fingerprint(path)
    if method == "clean":
        for name, row in scores.items():
            write_json(dest.with_name(f"{name}.json"), dict(row, source=source))
    else:
        write_json(dest, dict(scores[method], input=source, master=fingerprint(frozen_master(scene, method)),
                              attack={"video": video_info(path)}, wall_seconds=time.perf_counter() - start))
    log(f"{scene.id} {method}/{attack} scored")


def factorial_tasks(output, scenes):
    for scene in scenes:
        for cell in CELLS:
            for attack in FACTOR_ATTACKS:
                yield factorial_output(output, scene), scene, cell, attack


def score_factor(task):
    output, scene, cell, attack = task
    dest = scene.folder(output) / "factorial_scores" / cell / f"{attack}.json"
    if dest.is_file():
        return
    path, spec = attacked(output, scene, cell, attack)
    frames, fps = decode_video(path)
    cfg = factorial_config(scene.config, cell)
    scores = rm_rows(frames, fps, cfg, scene.payload, requested=("unified", "legacy", "object"))
    write_json(dest, dict(scores, input=fingerprint(path), master=fingerprint(local_master(output, scene, cell)),
                          attack=spec, detector_ch1_enabled=cfg.enable_ch1))
    log(f"{scene.id} {cell}/{attack} scored")
