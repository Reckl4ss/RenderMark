"""Export RenderMark schedule, package 320 Blender 1080p frames for Demo 09 3D: XIAOKE ATELIER 3D,
synthesize playful tactile Bauhaus print-shop stereo audio (brass spring boing, C-O-D-E letterpress clacks,
swatch fan swoosh, heavy 32-BIT seal slam & verification chime), apply RenderMark Ch2 zero-grain LUT,
and run full 8-attack blind verification."""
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
SCENE_ID = "demo9_xiaoke_atelier3d_en"
KEY = f"rendermark-blender-3d/{SCENE_ID}"
SCHED_PATH = ROOT / "atelier3d_schedule.json"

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
    digest = hashlib.sha256(f"rendermark-demo9-atelier3d:{SCENE_ID}".encode("utf-8")).digest()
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
    print(f"Exported Demo 9 3D schedule: {SCHED_PATH} (payload=0x{val:08x})")


def build_audio(out_wav: Path):
    L, R = np.zeros(N_SAMP), np.zeros(N_SAMP)
    tt = np.arange(N_SAMP, dtype=np.float64) / SR
    rng = np.random.default_rng(90322026)

    # Warm playful Braun/Pixar studio Rhodes pad (G major9)
    env = np.minimum(1.0, tt / 0.8) * np.minimum(1.0, (tt[-1] - tt) / 0.65)
    for idx, f in enumerate([196.00, 293.66, 392.00, 493.88, 587.33, 659.25]):
        _add(L, R, 0, (np.sin(2 * math.pi * f * tt) + 0.10 * np.sin(4 * math.pi * f * tt)) * env * 0.038, pan=-0.35 + idx * 0.14)

    # 1. Brass helical spring BOING launch at t=0.50s + flip whoosh!
    i0 = int(0.50 * SR)
    n = int(0.42 * SR)
    t1 = np.arange(n) / SR
    f_boing = 190.0 + 380.0 * (1.0 - np.exp(-t1 * 10.0)) + 32.0 * np.sin(2 * math.pi * 18.0 * t1)
    boing = np.sin(2 * math.pi * np.cumsum(f_boing) / SR) * np.exp(-t1 * 6.0) * 0.26
    _add(L, R, i0, boing, pan=-0.45)

    # 2. Four snappy rising pentatonic wooden C-O-D-E block slams synced to exact landing frames!
    for tc, fq, pan in [
        (1.02, 523.25, -0.35),
        (1.56, 587.33, -0.12),
        (2.08, 659.25,  0.12),
        (2.62, 783.99,  0.35),
    ]:
        ib = int(tc * SR)
        nb = int(0.24 * SR)
        tb = np.arange(nb) / SR
        wood = (np.sin(2 * math.pi * fq * tb) * np.exp(-tb * 11.0) + 0.48 * np.sin(2 * math.pi * fq * 2.75 * tb) * np.exp(-tb * 45.0)) * 0.25
        _add(L, R, ib, wood, pan=pan)

    # 3. Silky Bauhaus blade whip-fan harmonic sweep (2.70s) + compass swing (3.48s) + jump whoosh (4.82s) — ZERO white-noise hiss!
    for tw0, dur, f0, f1, pan in [
        (2.70, 0.55, 240.0, 580.0, -0.10),
        (3.48, 0.45, 520.0, 260.0,  0.05),
        (4.82, 0.48, 280.0, 740.0,  0.15),
    ]:
        iw = int(tw0 * SR)
        nw = int(dur * SR)
        tw = np.arange(nw) / SR
        u_ = tw / tw[-1]
        fs = f0 + (f1 - f0) * (u_ ** 1.2)
        sw = np.sin(2 * math.pi * np.cumsum(fs) / SR) * np.sin(math.pi * u_) ** 1.8 * 0.10
        _add(L, R, iw, sw, pan=pan)

    for tf in [3.75, 3.92, 4.09, 4.26, 4.43]:
        ist = int(tf * SR)
        nst = int(0.045 * SR)
        ts = np.arange(nst) / SR
        tap = np.sin(2 * math.pi * 780.0 * ts) * np.exp(-ts * 82.0) * 0.13
        _add(L, R, ist, tap, pan=-0.1 + (tf - 3.75) * 0.4)

    # 4. HERO Heavy turned-brass 32-BIT seal stamp SLAM + radiant verification chord at exact t=5.52s!
    is_ = int(5.52 * SR)
    ns_ = min(N_SAMP - is_, int(2.6 * SR))
    ts_ = np.arange(ns_) / SR
    f_thud = 58.0 + 210.0 * np.exp(-ts_ * 42.0)
    thud = np.sin(2 * math.pi * np.cumsum(f_thud) / SR) * np.exp(-ts_ * 13.0) * 0.42
    chime = (
        0.55 * np.sin(2 * math.pi * 1046.50 * ts_) * np.exp(-ts_ * 3.0)
        + 0.42 * np.sin(2 * math.pi * 1318.51 * ts_) * np.exp(-ts_ * 3.4)
        + 0.35 * np.sin(2 * math.pi * 1567.98 * ts_) * np.exp(-ts_ * 3.8)
        + 0.28 * np.sin(2 * math.pi * 2093.00 * ts_) * np.exp(-ts_ * 4.5)
    ) * np.minimum(1.0, ts_ / 0.012) * 0.24
    _add(L, R, is_, thud + chime, pan=0.22)

    # 5. Dismount landing pop (6.62s) & victory star-spin sparkle (7.95s)!
    for tp, fq in [(6.62, 440.0), (7.95, 1318.5)]:
        ip = int(tp * SR)
        np_ = min(N_SAMP - ip, int(0.45 * SR))
        t_ = np.arange(np_) / SR
        _add(L, R, ip, np.sin(2 * math.pi * fq * t_) * np.exp(-t_ * 12.0) * 0.18, pan=0.18)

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

    wav_path = ROOT / "audio" / "xiaoke_atelier3d.wav"
    build_audio(wav_path)

    frames_dir = ROOT / "frames_en"
    clean_mkv = OUT_DIR / "demo9_xiaoke_atelier3d_clean.mkv"
    wm_mkv = OUT_DIR / "demo9_xiaoke_atelier3d_rendermark.mkv"
    mp4_path = OUT_DIR / "demo9_xiaoke_atelier3d_en_1080p_rendermark.mp4"
    mp4_web = OUT_DIR / "demo9_xiaoke_atelier3d_en_web_rendermark.mp4"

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

    wrong_keys = [f"wrong-key-atelier3d-{i}" for i in range(5)]
    evals = {"showcase_crf17_audio": eval_video(mp4_path, cfg, payload, wrong_keys=wrong_keys)}
    att_dir = ROOT / "attacks"
    att_dir.mkdir(parents=True, exist_ok=True)
    for atk_name, ff_args in ATTACK_FFMPEG_ARGS.items():
        att_mp4 = att_dir / f"{SCENE_ID}_{atk_name}.mp4"
        run_ffmpeg(["-i", str(wm_mkv)] + ff_args + [str(att_mp4)])
        evals[atk_name] = eval_video(att_mp4, cfg, payload)

    report = {
        "scene_id": SCENE_ID,
        "title": "Demo 9: XIAOKE ATELIER 3D // Bauhaus Letterpress Studio (Blender EEVEE 3D)",
        "engine": "Blender 5.3 EEVEE Metal Procedural PBR",
        "payload_hex": sched["payload_hex"],
        "ch2_psnr_db": round(float(np.mean(psnrs)), 2),
        "mean_motion_diff": round(float(np.mean(mdiffs)), 2),
        "showcase_mp4": str(mp4_path),
        "web_mp4": str(mp4_web),
        "evaluations": evals,
    }
    bench_path = OUT_DIR / "demo9_xiaoke_atelier3d_rendermark_bench.json"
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
