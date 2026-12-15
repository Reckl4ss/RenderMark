"""Measure realized temporal editing against a same-codec baseline."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import subprocess

import numpy as np

from run_p0_fairness_v8 import METHODS, OUTPUT, fingerprint, v7
from benchmark_io import ffmpeg, log, video_info, write_json
from score_rendermark_v8 import frozen_attack

PAIRS = (
    ("adaptive_global_deflicker", "crf28"),
    ("crf28_deflicker_crop10_480p", "crf28_crop10_480p"),
    ("local_temporal_smooth", "crf28"),
)


def sample_frames(path, info, indices):
    select = "+".join(f"eq(n\\,{i})" for i in indices)
    buffer = ffmpeg(["-threads", "2", "-i", str(path), "-vf", f"select={select}",
                     "-fps_mode", "passthrough", "-an", "-c:v", "rawvideo", "-threads", "2",
                     "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"], stdout=subprocess.PIPE).stdout
    return np.frombuffer(buffer, dtype=np.uint8).reshape(len(indices), info["height"], info["width"], 3)


def score_pair(path, control):
    a_info, b_info = video_info(path), video_info(control)
    if a_info != b_info:
        raise ValueError(f"Temporal effect needs a same-format delivery control: {path}")
    indices = np.rint(np.linspace(0, a_info["nb_frames"] - 1, min(16, a_info["nb_frames"]))).astype(int)
    a_sig, b_sig = fingerprint(path), fingerprint(control)
    if a_sig["sha256"] == b_sig["sha256"]:
        mae, peak = 0., 0
    else:
        a, b = sample_frames(path, a_info, indices), sample_frames(control, b_info, indices)
        residual = np.abs(a.astype(np.int16) - b)
        mae, peak = float(residual.mean()), int(residual.max())
    return {"samples": indices.tolist(), "rgb_mae": mae, "rgb_max": peak,
            "attack": a_sig, "same_codec_control": b_sig}


def process(task):
    output, scene, method = task
    dest = scene.folder(output) / "attack_strength" / f"{method}.json"
    if dest.is_file():
        return

    def path(condition):
        if method in v7.NEURAL_METHODS:
            return scene.folder(output) / "attacks" / method / f"{condition}.mp4"
        return frozen_attack(scene, method, condition)

    if all(path(condition).is_file() for pair in PAIRS for condition in pair):
        write_json(dest, {attack: score_pair(path(attack), path(control)) for attack, control in PAIRS})
        log(f"{scene.id} {method} temporal editing evaluated")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(process, ((OUTPUT, scene, method) for scene in v7.scene_catalog() for method in METHODS)))
