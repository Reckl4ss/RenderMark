"""Export schedule, package 320 Blender 1080p frames for Demo 08: LUMINA PRISM // Daylight Optical Bench 32,
synthesize Swiss optics glass/micrometer stereo audio, apply RenderMark Ch2 zero-grain LUT,
and run full 8-attack RenderMark verification."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import wave
from pathlib import Path
import numpy as np
from PIL import Image

SANITY_ROOT = Path(__file__).resolve().parents[3]
ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "deliverables"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SANITY_ROOT))

from rendermark.hybrid_v7 import global_config, score_hybrid_keys
from rendermark.manim_hook import FrameSchedule
from rendermark.object_modulator_v6 import rgb_master_writer
from rendermark.packet import MultiBitPacketConfig, build_multibit_schedule

FROZEN_UNIFIED_CUTOFF = 2.26622680921
SCENE_ID = "demo8_lumina_prism_en"
KEY = f"rendermark-blender-3d/{SCENE_ID}"
SCHED_PATH = ROOT / "lumina_schedule.json"

ATTACK_FFMPEG_ARGS = {
    "crf28": [
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "28",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "4",
    ],
    "hevc_crf30": [
        "-an", "-vf", "format=yuv444p", "-c:v", "libx265", "-preset", "fast", "-crf", "30",
        "-tag:v", "hvc1", "-x265-params", "pools=2:frame-threads=2:log-level=error",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "4",
    ],
    "rot180_crf28": [
        "-an", "-vf", "format=yuv444p,hflip,vflip",
        "-c:v", "libx264", "-preset", "medium", "-crf", "28",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "4",
    ],
    "hqdn3d_spatial_crf28": [
        "-an", "-vf", "format=yuv444p,hqdn3d=10:8:0.000001:0.000001",
        "-c:v", "libx264", "-preset", "medium", "-crf", "28",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "4",
    ],
    "pip_overlay_crf28": [
        "-an", "-vf",
        "format=yuv444p,scale=896:504:flags=lanczos,pad=1280:720:192:108:color=0x303030,"
        "drawbox=x=212:y=128:w=152:h=68:color=0xDF542A:t=fill,"
        "drawbox=x=192:y=564:w=896:h=48:color=0x101010:t=fill",
        "-c:v", "libx264", "-preset", "medium", "-crf", "28",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "4",
    ],
    "deflicker_crf28": [
        "-an", "-vf", "format=yuv444p,deflicker=mode=am:size=5",
        "-c:v", "libx264", "-preset", "medium", "-crf", "28",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "4",
    ],
    "crop10_480p_crf28": [
        "-an", "-vf", "format=yuv444p,crop=iw*0.9:ih*0.9:iw*0.05:ih*0.05,scale=-2:480",
        "-c:v", "libx264", "-preset", "medium", "-crf", "28",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "4",
    ],
}

SR = 48000
N_SAMP = int(round(SR * (320 / 30.0)))


def _add(L, R, i0, s, pan=0.0):
    n = min(len(s), N_SAMP - i0)
    if i0 < 0 or n <= 0:
        return
    L[i0 : i0 + n] += s[:n] * math.cos((pan + 1.0) * math.pi * 0.25)
    R[i0 : i0 + n] += s[:n] * math.sin((pan + 1.0) * math.pi * 0.25)


def export_schedule():
    digest = hashlib.sha256(f"rendermark-demo8-lumina:{SCENE_ID}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big")
    bits = np.array([(val >> (31 - i)) & 1 for i in range(32)], dtype=np.int32)
    cfg = MultiBitPacketConfig(key=KEY, fps=30, duration_sec=320 / 30.0, width=1920, height=1080)
    ts_wm, _, _ = build_multibit_schedule(global_config(cfg), bits, watermarked=True)
    data = {
        "scene_id": SCENE_ID,
        "key": KEY,
        "payload_hex": f"{val:08x}",
        "payload_bits": bits.tolist(),
        "timestamps_wm_ms": [float(x) for x in ts_wm.tolist()],
    }
    SCHED_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Exported Demo 8 schedule: {SCHED_PATH} (payload=0x{val:08x})")


def build_audio(out_wav: Path):
    L, R = np.zeros(N_SAMP), np.zeros(N_SAMP)
    tt = np.arange(N_SAMP, dtype=np.float64) / SR
    # Clean Swiss crystal lab ambient harmonic bed (Eb major9)
    env = np.minimum(1.0, tt / 1.0) * np.minimum(1.0, (tt[-1] - tt) / 0.7)
    for idx, f in enumerate([155.56, 233.08, 311.13, 392.00, 466.16, 587.33]):
        pan = -0.4 + idx * 0.16
        _add(L, R, 0, np.sin(2 * math.pi * f * tt) * env * 0.045, pan=pan)
    # Precision micrometer clicks during Beat 2 & Beat 3 lens rail slide
    for tc in [2.9, 3.6, 4.3, 5.4, 5.9, 6.4, 6.9, 7.4]:
        i0 = int(tc * SR)
        n = int(0.03 * SR)
        t2 = np.arange(n) / SR
        clk = (np.sin(2 * math.pi * 3800 * t2) + 0.5 * np.sin(2 * math.pi * 6200 * t2)) * np.exp(-t2 * 240.0) * 0.14
        _add(L, R, i0, clk, pan=0.05)
    # Spectral crystal chime on Beat 4 lock
    il = int(8.15 * SR)
    nl = min(N_SAMP - il, int(2.2 * SR))
    t3 = np.arange(nl) / SR
    ch = (0.55 * np.sin(2 * math.pi * 1244.5 * t3) * np.exp(-t3 * 3.5) + 0.35 * np.sin(2 * math.pi * 1864.6 * t3) * np.exp(-t3 * 4.2)) * 0.18
    _add(L, R, il, ch, pan=0.0)

    L = np.tanh(L * 1.15) * 0.88
    R = np.tanh(R * 1.15) * 0.88
    inter = np.empty(N_SAMP * 2, dtype=np.int16)
    inter[0::2] = np.clip(L * 32767.0, -32768, 32767).astype(np.int16)
    inter[1::2] = np.clip(R * 32767.0, -32768, 32767).astype(np.int16)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(inter.tobytes())


def run_ffmpeg(args: list[str]) -> None:
    proc = subprocess.run(["ffmpeg", "-y", "-loglevel", "error"] + args, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed: {proc.stderr.strip()}")


def load_video_rgb(path: Path, max_h: int = 720) -> tuple[np.ndarray, float]:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(probe.stdout)["streams"][0]
    w, h = int(info["width"]), int(info["height"])
    num, den = info["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    vf = []
    if h > max_h:
        w = int(round(w * (max_h / h) / 2.0)) * 2
        h = max_h
        vf = ["-vf", f"scale={w}:{h}:flags=area"]
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path)] + vf + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout
    arr = np.frombuffer(raw, dtype=np.uint8)
    n_frames = len(arr) // (h * w * 3)
    return arr[: n_frames * h * w * 3].reshape(n_frames, h, w, 3).copy(), fps


def eval_video(video_path: Path, cfg: MultiBitPacketConfig, payload: np.ndarray, wrong_keys: list[str] | None = None) -> dict:
    frames, fps = load_video_rgb(video_path, max_h=720)
    keys = [cfg.key] + (wrong_keys or [])
    dets = score_hybrid_keys(frames, fps, cfg, keys, decode_first=True)
    d0 = dets[0]
    bit_ok = int(np.sum(d0.decoded_bits == payload)) if (d0.decoded_bits is not None and len(d0.decoded_bits) == len(payload)) else None
    out = {
        "z_unified": round(float(d0.z_unified), 4),
        "selected_branch": d0.selected_branch,
        "detected": bool(d0.z_unified >= FROZEN_UNIFIED_CUTOFF),
        "bit_ok": bit_ok,
    }
    if wrong_keys:
        wzs = [round(float(d.z_unified), 4) for d in dets[1:]]
        out["wrong_key_max_z"] = max(wzs)
        out["wrong_key_fps"] = sum(1 for z in wzs if z >= FROZEN_UNIFIED_CUTOFF)
    return out


def package_all():
    sched = json.loads(SCHED_PATH.read_text(encoding="utf-8"))
    payload = np.array(sched["payload_bits"], dtype=np.int32)
    cfg = MultiBitPacketConfig(key=KEY, fps=30, duration_sec=320 / 30.0, width=1920, height=1080)
    schedule = FrameSchedule(global_config(cfg), payload, watermarked=True)

    wav_path = ROOT / "audio" / "lumina_optics.wav"
    build_audio(wav_path)

    frames_dir = ROOT / "frames_en"
    clean_mkv = OUT_DIR / "demo8_lumina_clean.mkv"
    wm_mkv = OUT_DIR / "demo8_lumina_rendermark.mkv"
    mp4_path = OUT_DIR / "demo8_lumina_en_1080p_rendermark.mp4"
    mp4_web = OUT_DIR / "demo8_lumina_en_web_rendermark.mp4"

    psnrs, mdiffs = [], []
    prev_small = None
    with rgb_master_writer(clean_mkv, cfg) as (write_cl, _), rgb_master_writer(wm_mkv, cfg) as (write_wm, _):
        for f in range(320):
            fp = frames_dir / f"frame_{f:04d}.png"
            clean_rgb = np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8)
            wm_rgb = schedule.composite(clean_rgb, f)
            mse = float(np.mean((wm_rgb.astype(np.float64) - clean_rgb.astype(np.float64)) ** 2))
            psnrs.append(60.0 if mse < 1e-12 else 10.0 * math.log10((255.0 ** 2) / mse))
            small = clean_rgb[::6, ::6, :].astype(np.float32)
            if prev_small is not None:
                mdiffs.append(float(np.mean(np.abs(small - prev_small))))
            prev_small = small
            write_cl(clean_rgb)
            write_wm(wm_rgb)

    for out_p, crf in [(mp4_path, "17"), (mp4_web, "21")]:
        run_ffmpeg([
            "-i", str(wm_mkv), "-i", str(wav_path),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "medium", "-crf", crf,
            "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-shortest", "-movflags", "+faststart", str(out_p),
        ])

    wrong_keys = [f"wrong-key-lumina-{i}" for i in range(5)]
    evals = {"showcase_crf17_audio": eval_video(mp4_path, cfg, payload, wrong_keys=wrong_keys)}
    att_dir = ROOT / "attacks"
    att_dir.mkdir(parents=True, exist_ok=True)
    for atk_name, ff_args in ATTACK_FFMPEG_ARGS.items():
        att_mp4 = att_dir / f"{SCENE_ID}_{atk_name}.mp4"
        run_ffmpeg(["-i", str(wm_mkv)] + ff_args + [str(att_mp4)])
        evals[atk_name] = eval_video(att_mp4, cfg, payload)

    report = {
        "scene_id": SCENE_ID,
        "title": "Demo 8: LUMINA PRISM // Daylight Optical Bench 32 (Blender EEVEE 3D)",
        "engine": "Blender 5.3 EEVEE Metal Procedural PBR",
        "payload_hex": sched["payload_hex"],
        "ch2_psnr_db": round(float(np.mean(psnrs)), 2),
        "mean_motion_diff": round(float(np.mean(mdiffs)), 2),
        "showcase_mp4": str(mp4_path),
        "web_mp4": str(mp4_web),
        "evaluations": evals,
    }
    bench_path = OUT_DIR / "demo8_lumina_rendermark_bench.json"
    bench_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== {SCENE_ID} (PSNR={report['ch2_psnr_db']:.2f} dB, motion={report['mean_motion_diff']:.2f}) ===", flush=True)
    for k, v in evals.items():
        print(f"  {k:24s} | z={v['z_unified']:6.3f} | det={str(v['detected']):5s} | bits={v['bit_ok']}/32 | {v['selected_branch']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-schedule", action="store_true")
    ap.add_argument("--package", action="store_true")
    args = ap.parse_args()
    if args.export_schedule:
        export_schedule()
    if args.package:
        package_all()
