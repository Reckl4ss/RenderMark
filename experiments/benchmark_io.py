"""Scene definitions, video I/O and neural adapters shared by the experiments."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np

from rendermark.codec import derive_payload_bits
from rendermark.packet import MultiBitPacketConfig
from samples.manim.catalog import Example

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "data/vibevideobench-probe2-assets"
FPS, WIDTH, HEIGHT = 30, 1280, 720
KEY = MultiBitPacketConfig().key
MODEL_CHECKPOINTS = {
    "videoseal": "videoseal_y_256b_img.pth",
    "pixelseal": "pixelseal_checkpoint.pth",
}


COHORTS = {
    "Dark": ("glm_low/vvb_D0032/shot_01", "qwen_nothink/vvb_D0032/shot_02",
             "glm_low/vvb_W0052/shot_02", "qwen_nothink/vvb_W0052/shot_04"),
    "Bright-Flat": ("glm_low/vvb_D0049/shot_02", "qwen_nothink/vvb_D0049/shot_05",
                    "glm_low/vvb_D0088/shot_03", "qwen_nothink/vvb_D0088/shot_05",
                    "glm_low/vvb_D0309/shot_04"),
    "Warm-Complex": ("qwen_nothink/vvb_D0072/shot_02", "glm_low/vvb_D0171/shot_04",
                     "qwen_nothink/vvb_D0171/shot_08", "glm_low/vvb_W0049/shot_04",
                     "qwen_nothink/vvb_W0441/shot_02"),
    "Ultra-Short": ("glm_low/vvb_W0448/shot_05", "qwen_nothink/vvb_W0448/shot_01"),
}


@dataclass(frozen=True)
class Shot:
    coder: str
    story_id: str
    shot_name: str
    status: str
    duration_s: float
    fps: int
    html_path: str
    mp4_path: str

    @property
    def id(self) -> str:
        return f"{self.coder}/{self.story_id}/{self.shot_name}"

    @property
    def slug(self) -> str:
        return self.id.replace("/", "__")

    @property
    def config(self) -> MultiBitPacketConfig:
        return MultiBitPacketConfig(key=KEY, fps=FPS, width=WIDTH, height=HEIGHT,
                                    duration_sec=self.duration_s, adaptive_luminance=True)


def load_index(assets: Path) -> dict[str, Shot]:
    with (assets / "shots_index.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [Shot(**dict(row, duration_s=float(row["duration_s"]), fps=int(row["fps"])))
                for row in csv.DictReader(stream)]
    index = {shot.id: shot for shot in rows}
    if len(index) != 120 or sum(shot.status == "ok" for shot in rows) != 115 or len(rows) != 120:
        raise ValueError("Expected 120 distinct shots and 115 successful Probe 2 renders.")
    return index


def selection(index: dict[str, Shot]) -> list[tuple[str, Shot]]:
    selected = [(bucket, index[shot_id]) for bucket, ids in COHORTS.items() for shot_id in ids]
    shots = [shot for _, shot in selected]
    if (len(shots) != 16 or any(shot.status != "ok" for shot in shots)
            or len({shot.story_id for shot in shots}) != 10
            or Counter(s.coder for s in shots) != {"glm_low": 8, "qwen_nothink": 8}):
        raise ValueError("Invalid Probe 2 stratified selection.")
    return selected


def nonfinite_to_null(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: nonfinite_to_null(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [nonfinite_to_null(item) for item in value]
    return value


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending.json")
    pending.write_text(json.dumps(nonfinite_to_null(data), indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def log(message: str) -> None:
    print(message, flush=True)


def ffmpeg(args: list[str], **kwargs):
    return subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
         "-filter_threads", "2", *args], check=True, **kwargs,
    )


def video_info(path: Path) -> dict:
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
               "stream=width,height,avg_frame_rate,nb_frames,pix_fmt", "-of", "json", str(path)]
    info = json.loads(subprocess.check_output(command))["streams"][0]
    num, den = map(int, info["avg_frame_rate"].split("/"))
    return dict(info, fps=num / den, nb_frames=int(info["nb_frames"]))


def decode_video(path: Path, target_fps: int | None = None) -> tuple[np.ndarray, float]:
    info = video_info(path)
    filters = ["-vf", f"fps={target_fps}"] if target_fps is not None else []
    raw = ffmpeg(["-threads", "2", "-i", str(path), "-an", *filters, "-c:v", "rawvideo",
                  "-threads", "2", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                 stdout=subprocess.PIPE).stdout
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, info["height"], info["width"], 3)
    return frames, float(target_fps or info["fps"])


def encode_master(path: Path, frames: np.ndarray) -> None:
    n, h, w, _ = frames.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending.mp4")
    ffmpeg(["-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{w}x{h}",
            "-framerate", str(FPS), "-i", "-", "-an", "-c:v", "libx264rgb",
            "-preset", "ultrafast", "-crf", "0", "-threads", "3", str(pending)],
           input=memoryview(np.ascontiguousarray(frames)).cast("B"))
    validate_master(pending, n)
    pending.replace(path)


def validate_master(path: Path, count: int) -> None:
    info = video_info(path)
    actual = (info["width"], info["height"], info["fps"], info["nb_frames"])
    if actual != (WIDTH, HEIGHT, FPS, count) or info["pix_fmt"] != "gbrp":
        raise ValueError(f"Unexpected RGB master format for {path}: {actual}, {info['pix_fmt']}")


ATTACKS = {
    "crf18": (18, ""),
    "crf28": (28, ""),
    "crf32": (32, ""),
    "crf28_crop10_480p": (28, "crop=iw*0.9:ih*0.9:iw*0.05:ih*0.05,scale=-2:480"),
    "crf28_fps15": (28, "fps=15"),
    "crf28_trim05s": (28, ""),
    "crf28_color_jitter": (28, "eq=brightness=0.04:contrast=1.08:saturation=1.15"),
    "crf28_hue25": (28, "hue=h=25"),
    "crf28_crop10_color_480p": (
        28, "crop=iw*0.9:ih*0.9:iw*0.05:ih*0.05,scale=-2:480,"
        "eq=brightness=0.03:contrast=1.06:saturation=1.12"
    ),
    "crf28_midclip": (28, ""),
}


def attack_spec(shot: Shot, attack: str) -> dict:
    n_frames = shot.config.num_frames
    start, n = 0, n_frames
    if attack == "crf28_trim05s":
        start, n = 15, n_frames - 15
    elif attack == "crf28_midclip":
        start = round(0.22 * n_frames)
        n = round(3.5 * FPS) if shot.duration_s >= 4.5 else max(round(2.3 * FPS), n_frames - start)
        if start + n > n_frames:
            raise ValueError(f"Midclip for {shot.id} exceeds its native shot duration.")
    crf, effects = ATTACKS[attack]
    filters = ["format=yuv444p"]
    if start:
        filters.extend([f"trim=start_frame={start}:end_frame={start + n}", "setpts=PTS-STARTPTS"])
    if effects:
        filters.append(effects)
    return {
        "crf": crf, "filter": ",".join(filters), "start_frame": start,
        "source_frames": n, "duration_s": n / FPS,
        "output_fps": 15 if attack == "crf28_fps15" else FPS,
    }


def make_attack(output: Path, shot: Shot, method: str, attack: str) -> tuple[Path, dict]:
    folder = output / "shots" / shot.slug
    dest = folder / "attacks" / method / f"{attack}.mp4"
    spec = attack_spec(shot, attack)
    width, height = (854, 480) if "_480p" in attack else (WIDTH, HEIGHT)
    expected_count = math.ceil(spec["source_frames"] * spec["output_fps"] / FPS)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        pending = dest.with_suffix(f".{os.getpid()}.pending.mp4")
        ffmpeg(["-threads", "2", "-i", str(folder / f"{method}_master.mp4"),
                "-an", "-vf", spec["filter"], "-c:v", "libx264", "-preset", "medium",
                "-crf", str(spec["crf"]), "-pix_fmt", "yuv420p", "-threads", "3", str(pending)])
        pending.replace(dest)
    info = video_info(dest)
    if (info["width"], info["height"], info["fps"], info["nb_frames"], info["pix_fmt"]) != (
        width, height, spec["output_fps"], expected_count, "yuv420p"
    ):
        raise ValueError(f"Unexpected attack format for {shot.id}/{method}/{attack}: {info}")
    return dest, dict(spec, video=info)


def load_neural_model(method: str, checkpoints: Path, device_name: str):
    import torch
    import videoseal
    from omegaconf import OmegaConf
    from videoseal.utils.cfg import setup_model

    card = "videoseal_1.0" if method == "videoseal" else "pixelseal"
    config = OmegaConf.load(Path(videoseal.__file__).parent / "cards" / f"{card}.yaml")
    device = device_name
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = setup_model(config, checkpoints / MODEL_CHECKPOINTS[method]).to(device).eval()
    if config.args.nbits != 256 or model.attenuation is None:
        raise ValueError(f"Unexpected model card configuration for {card}")
    return model, device


def neural_input(frames_rgb: np.ndarray, device: str):
    import torch

    return torch.tensor(frames_rgb, device=device).permute(0, 3, 1, 2).float() / 255.0


def embed_neural(model, frames: np.ndarray, payload: np.ndarray, device: str) -> np.ndarray:
    import torch

    message = torch.tensor(payload, device=device).unsqueeze(0)
    marked = np.empty_like(frames)
    # Aligned chunks preserve temporal propagation groups across chunk boundaries.
    for start in range(0, len(frames), 16):
        batch = neural_input(frames[start:start + 16], device)
        output = model.embed(batch, msgs=message, is_video=True, lowres_attenuation=False)["imgs_w"]
        marked[start:start + 16] = (output.permute(0, 2, 3, 1).clamp(0, 1) * 255).round().byte().cpu().numpy()
    return marked


def detect_neural(model, frames: np.ndarray, payload: np.ndarray, device: str) -> dict:
    from rendermark.baseline_videoseal import _split_detector_preds, compute_bit_accuracy_stats

    # Detect every distinct decoded frame. Identical RGB frames share detector logits,
    # and the inverse index restores the original frame count and equal temporal weights.
    _, first, inverse = np.unique(
        [hashlib.sha256(frame).digest().hex() for frame in frames], return_index=True, return_inverse=True,
    )
    logits = []
    for start in range(0, len(first), 16):
        batch = neural_input(frames[first[start:start + 16]], device)
        preds = model.detect(batch, is_video=True)["preds"].detach().cpu().numpy()
        if preds.ndim != 2 or preds.shape[1] != 257:
            raise ValueError(f"Unexpected neural detector output shape: {preds.shape}")
        logits.append(preds)
    all_logits = np.concatenate(logits)[inverse]
    prob, bits = _split_detector_preds(all_logits, 256)
    return dict(asdict(compute_bit_accuracy_stats(bits, payload, detection_prob=prob)),
                detected_frames=len(frames), unique_frames=len(first))


@dataclass(frozen=True)
class ManimShot:
    """Adapt a Manim example to the common shot interface."""

    example: Example

    @property
    def id(self):
        return self.example.id

    @property
    def slug(self):
        return self.id

    @property
    def duration_s(self):
        return self.example.duration_s

    @property
    def config(self):
        return MultiBitPacketConfig(key=KEY, width=WIDTH, height=HEIGHT, fps=FPS,
                                    duration_sec=self.duration_s)

    @property
    def payload(self):
        return derive_payload_bits(f"{KEY}::msg::{self.id}", 32)

    def folder(self, output):
        return output / "shots" / self.id
