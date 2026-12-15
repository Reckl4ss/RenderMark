"""Stage 8B matched-payload benchmark. Run heavy phases with caffeinate -i."""

from __future__ import annotations

import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(variable, "1")

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from functools import lru_cache, partial
import hashlib
import hmac
from pathlib import Path
import time
from types import MethodType

import numpy as np

import run_stage7_full_v7 as v7
from rendermark.codec import bits_to_bytes
from benchmark_io import (
    KEY, MODEL_CHECKPOINTS, decode_video, embed_neural, encode_master, load_neural_model,
    log, neural_input, validate_master, video_info, write_json,
)

ROOT = v7.ROOT
OUTPUT = ROOT / "outputs_v8_fairness"
ATTACKS = (
    "native", "crf28", "crf28_crop10_480p", "crf28_crop10_color_480p",
    "adaptive_global_deflicker", "crf28_deflicker_crop10_480p",
    "local_temporal_smooth", "crf28_speed_105",
)
FACTOR_ATTACKS = (ATTACKS[1], ATTACKS[3], ATTACKS[4], ATTACKS[6])
FACTOR_SCENES = (
    "qwen_nothink/vvb_W0052/shot_04", "glm_low/vvb_W0052/shot_02",
    "qwen_nothink/vvb_D0088/shot_05", "glm_low/vvb_D0171/shot_04",
    "black_pythagorean_proof", "black_sorting_bars", "light_binary_search",
    "light_static_architecture",
)
CELLS = ("global_ch1_on", "global_ch1_off", "object_ch1_on", "object_ch1_off")
METHODS = v7.METHODS
LABELS = dict(zip(METHODS, (
    "RenderMark Unified v7", "RenderMark Legacy Global", "VideoSeal 32b-ECC", "PixelSeal 32b-ECC",
)))
KEYS = (KEY, *v7.WRONG_KEYS)
NET_BITS = 32
REPETITIONS = 8
CODE_BITS = NET_BITS * REPETITIONS


@lru_cache(maxsize=256)
def keyed_repetition_params(key: str) -> tuple[np.ndarray, np.ndarray]:
    """Derive a codeword-independent permutation and XOR mask with separate HMAC domains."""
    def digest(label):
        return hmac.digest(key.encode(), b"rendermark-v8/repetition/" + label, "sha256")

    order = sorted(range(CODE_BITS), key=lambda i: digest(b"order/" + i.to_bytes(2, "big")))
    perm = np.asarray(order, dtype=np.intp)
    pad = np.unpackbits(np.frombuffer(digest(b"mask"), dtype=np.uint8))
    perm.setflags(write=False)
    pad.setflags(write=False)
    return perm, pad


def encode_repetition(payload: np.ndarray, key: str) -> np.ndarray:
    payload = np.asarray(payload)
    if payload.shape != (NET_BITS,) or not np.isin(payload, (0, 1)).all():
        raise ValueError("Expected exactly 32 binary payload bits")
    perm, pad = keyed_repetition_params(key)
    return np.repeat(payload.astype(np.uint8), REPETITIONS)[perm] ^ pad


def combine_repetition(logits: np.ndarray, key: str) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    if logits.shape != (CODE_BITS,) or not np.isfinite(logits).all():
        raise ValueError("Expected 256 finite raw logits")
    perm, pad = keyed_repetition_params(key)
    inverted = np.empty_like(logits)
    inverted[perm] = logits * (1. - 2. * pad)
    return inverted.reshape(NET_BITS, REPETITIONS).sum(axis=1)


def repetition_score(logits: np.ndarray, key: str) -> float:
    """Key-only within-group soft agreement, normalized by total logit energy.

    Expand each squared group sum and remove the diagonal self-products. This
    tests the repetition constraints without knowing or guessing the payload.
    """
    combined = combine_repetition(logits, key)
    energy = float(logits @ logits)
    return float((combined @ combined - energy) / ((REPETITIONS - 1) * energy)) if energy else 0.


def factorial_config(config, cell):
    if cell not in (*CELLS, "clean_ch1_only", "clean_nominal"):
        raise ValueError(f"Unknown factorial cell: {cell}")
    return replace(
        config, enable_ch1=cell.endswith("_on") or cell == "clean_ch1_only",
        enable_ch2=cell in CELLS, adaptive_luminance=cell.startswith("global_"),
        ch2_beta_y=1., ch2_beta_c=.65,
    )


def clean_master(scene):
    return scene.master(v7.OUTPUT, "clean")


def local_master(output, scene, method):
    return scene.folder(output) / f"{method}_master.mp4"


def factorial_output(output, scene):
    # The paired HTML rerender has a new cache namespace after the path-control audit.
    return output / "shots" / "factorial_html_paired_v8" if scene.engine == "Probe 2 HTML" else output


def frozen_master(scene, method):
    return scene.master(v7.OUTPUT, method)


class LocalScene:
    """Use the Stage 7 attack definitions with only v8 clip destinations."""

    def __init__(self, scene):
        self.scene = scene

    def __getattr__(self, name):
        return getattr(self.scene, name)

    def master(self, output, method):
        return local_master(output, self.scene, method)


def attacked(output, scene, method, attack):
    if attack == "native":
        path = local_master(output, scene, method)
        return path, {"video": video_info(path)}
    if method in v7.NEURAL_METHODS and attack == "local_temporal_smooth":
        dest = scene.folder(output) / "attacks" / method / f"{attack}_rgb_master.mp4"
        if not dest.is_file():
            frames, fps = decode_video(local_master(output, scene, method))
            if fps != scene.config.fps or len(frames) != scene.config.num_frames:
                raise ValueError("Unexpected source timing for local smoothing")
            with v7.rgb_master_writer(dest, scene.config) as (write, _):
                for i in range(len(frames)):
                    write(local_temporal_frame(frames, i))
    return v7.attack_video(output, LocalScene(scene), method, attack)


def local_temporal_frame(frames, index):
    """Stage 7's exact integer smoothing rule using OpenCV array operations."""
    import cv2

    center = frames[index]
    mask = np.full(center.shape[:2], 255, dtype=np.uint8)
    total = center.astype(np.uint16)
    for offset in (-2, -1, 1, 2):
        neighbor = frames[min(len(frames) - 1, max(0, index + offset))]
        similar = cv2.inRange(cv2.absdiff(neighbor, center), (0, 0, 0), (6, 6, 6))
        cv2.bitwise_and(mask, similar, dst=mask)
        cv2.add(total, neighbor, dst=total, dtype=cv2.CV_16U)
    # Integer sums divided by five cannot land on a half-integer.
    rounded = cv2.convertScaleAbs(total, alpha=.2)
    return cv2.copyTo(rounded, mask, center.copy())


def jnd_luminance_without_indexing(attenuation, x, alpha=1., eps=1e-5):
    """Evaluate the upstream JND piecewise equations without MPS boolean scatter."""
    import torch

    luma = attenuation.conv_lum(x) / 32
    return alpha * torch.where(
        luma <= 127, 17 * (1 - torch.sqrt(luma / 127 + eps)), 3 / 128 * (luma - 127) + 3,
    )


@lru_cache(maxsize=2048)
def _digest(path: Path, size: int, mtime: int) -> str:
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path.name),
            "sha256": _digest(path.resolve(), stat.st_size, stat.st_mtime_ns)}


def neural_logits(model, frames, device):
    """Deduplicate exact RGB duplicates while preserving temporal multiplicities."""
    _, first, counts = np.unique([hashlib.sha256(frame).hexdigest() for frame in frames],
                                 return_index=True, return_counts=True)
    chunks = []
    for start in range(0, len(first), 16):
        batch = neural_input(frames[first[start:start + 16]], device)
        preds = model.detect(batch, is_video=True)["preds"].detach().cpu().numpy()
        if preds.ndim != 2 or preds.shape[1] != CODE_BITS + 1:
            raise ValueError(f"Unexpected detector prediction shape: {preds.shape}")
        chunks.append(preds[:, 1:])
    return np.average(np.concatenate(chunks), axis=0, weights=counts), len(first)


def payload_record(decoded, expected, true_score, wrong):
    return {
        "score": float(true_score), "wrong_scores": [float(value) for value in wrong],
        "bit_accuracy": float(np.mean(decoded == expected)), "exact": bool(np.array_equal(decoded, expected)),
        "decoded_hex": bits_to_bytes(decoded).hex(),
    }


def neural_phase(output, scenes, device, selected_methods):
    import torch

    torch.set_num_threads(2)
    for method in selected_methods:
        model, active_device = load_neural_model(method, ROOT / "ckpts", device)
        dense_jnd = active_device == "mps"
        if dense_jnd:
            # Either checkpoint can hit an inconsistent MPS boolean scatter at 720p.
            model.attenuation.jnd_la = MethodType(jnd_luminance_without_indexing, model.attenuation)
        checkpoint = fingerprint(ROOT / "ckpts" / MODEL_CHECKPOINTS[method])
        with torch.inference_mode(), ThreadPoolExecutor(max_workers=1) as preparation:
            for scene in scenes:
                folder = scene.folder(output)
                master = local_master(output, scene, method)
                coded = encode_repetition(scene.payload, KEY)
                embed_path = folder / "embedding" / f"{method}.json"
                embed_inputs = {"clean": fingerprint(clean_master(scene)), "checkpoint": checkpoint,
                                "coded_hex": bits_to_bytes(coded).hex(), "protocol": "hmac-repetition-v8"}
                if not embed_path.is_file():
                    start = time.perf_counter()
                    clean, _ = decode_video(clean_master(scene))
                    marked = embed_neural(model, clean, coded.astype(np.float32), active_device)
                    encode_master(master, marked)
                    del clean, marked
                    write_json(embed_path, dict(embed_inputs, master=fingerprint(master),
                                                embed_wall_seconds=time.perf_counter() - start,
                                                device=active_device, jnd_dense_piecewise_mps=dense_jnd))
                    log(f"{scene.id} {method} embedded")
                else:
                    old = v7.read_json(embed_path)
                    if any(old[key] != value for key, value in embed_inputs.items()) or old["master"] != fingerprint(master):
                        raise ValueError(f"Stale embedding provenance: {embed_path}")
                clean_score = folder / "clean_scores" / f"{method}.json"
                inference_cache = {}
                tasks = [attack for attack in ATTACKS if not (folder / "scores" / method / f"{attack}.json").is_file()]
                pending = preparation.submit(attacked, output, scene, method, tasks[0]) if tasks else None
                if not clean_score.is_file():
                    frames, _ = decode_video(clean_master(scene))
                    logits, distinct = neural_logits(model, frames, active_device)
                    del frames
                    write_json(clean_score, {"score": repetition_score(logits, KEY),
                                             "wrong_scores": [repetition_score(logits, k) for k in v7.WRONG_KEYS],
                                             "source": embed_inputs["clean"], "unique_frames": distinct,
                                             "raw_logits": logits.tolist()})
                for i, attack in enumerate(tasks):
                    path, spec = pending.result()
                    pending = preparation.submit(attacked, output, scene, method, tasks[i + 1]) if i + 1 < len(tasks) else None
                    clip = fingerprint(path)
                    if clip["sha256"] not in inference_cache:
                        frames, _ = decode_video(path)
                        inference_cache[clip["sha256"]] = neural_logits(model, frames, active_device)
                        del frames
                    logits, distinct = inference_cache[clip["sha256"]]
                    scores = [repetition_score(logits, k) for k in KEYS]
                    soft = combine_repetition(logits, KEY)
                    row = payload_record(soft > 0, scene.payload, scores[0], scores[1:])
                    row.update(raw_channel_accuracy=float(np.mean((logits > 0) == coded)),
                               raw_channel_bits=CODE_BITS, raw_logits=logits.tolist(), soft_scores=soft.tolist(),
                               unique_frames=distinct, input=clip, master=embed_inputs | {"master": fingerprint(master)},
                               attack=spec, device=active_device)
                    write_json(folder / "scores" / method / f"{attack}.json", row)
                    log(f"{scene.id} {method}/{attack} exact={row['exact']} bits={row['bit_accuracy']:.3f}")
        del model
        if active_device == "mps":
            torch.mps.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("neural", "rendermark", "factor-render", "factor-score",
                                            "visual", "factor-visual", "summarize"), required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--scene", action="append")
    parser.add_argument("--engine", choices=("Probe 2 HTML", "Manim"))
    parser.add_argument("--method", choices=v7.NEURAL_METHODS, action="append")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--reuse-frozen-render-mark-scores", action="store_true",
                        help="use matching Stage 7 pilot scores and re-decode the frozen blind-phase codewords")
    args = parser.parse_args()
    catalog = v7.scene_catalog()
    scenes = [scene for scene in catalog if (not args.scene or scene.id in args.scene)
              and (not args.engine or scene.engine == args.engine)]
    if not scenes or (args.scene and set(args.scene) != {scene.id for scene in scenes}):
        parser.error("Unknown or excluded scene ID")
    if args.phase.startswith("factor-"):
        scenes = [scene for scene in scenes if scene.id in FACTOR_SCENES]
    if args.phase == "neural":
        neural_phase(args.output, scenes, args.device, args.method or v7.NEURAL_METHODS)
    elif args.phase in ("visual", "factor-visual"):
        from measure_visual_v8 import visual_phase

        visual_phase(args.output, scenes, args.device, factorial=args.phase == "factor-visual")
    elif args.phase == "summarize":
        from summarize_p0_fairness_v8 import summarize

        summarize(args.output, catalog)
    elif args.phase == "factor-render":
        from render_factorial_v8 import render_factorial

        if any(s.engine == "Manim" for s in scenes) and args.jobs != 1:
            parser.error("Run Manim serially per process because tempconfig is global")
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(lambda scene: render_factorial(factorial_output(args.output, scene), scene), scenes))
    else:
        from score_rendermark_v8 import factorial_tasks, render_mark_tasks, score_factor, score_render_mark

        if args.phase == "rendermark":
            tasks = render_mark_tasks(args.output, scenes)
            scorer = partial(score_render_mark, reuse_frozen=args.reuse_frozen_render_mark_scores)
        else:
            tasks, scorer = factorial_tasks(args.output, scenes), score_factor
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(scorer, tasks))


if __name__ == "__main__":
    main()
