"""Export RenderMark schedule, render pure-English HUD, synthesize authentic marimba + domino + catch audio,
package 1080p bt709/tv MP4, and run full 8-condition RenderMark blind detection benchmark for Demo 3: Xiaoke Marble Machine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import wave
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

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
SCENE_ID = "demo3_xiaoke_marble_en"
KEY = f"rendermark-blender-3d/{SCENE_ID}"
SCHED_PATH = ROOT / "marble_schedule.json"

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


def export_schedule():
    digest = hashlib.sha256(f"rendermark-demo3-payload:{SCENE_ID}".encode("utf-8")).digest()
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
    print(f"Exported Marble Machine schedule: {SCHED_PATH} (payload=0x{val:08x})")


# ================= AUTHENTIC MARIMBA + CERAMIC DOMINO + TACTILE FOLEY AUDIO =================
SR = 48000
N_SAMP = int(round(SR * (320 / 30.0)))


def _add_stereo(L, R, i0, s, pan=0.0):
    n = min(len(s), N_SAMP - i0)
    if i0 < 0 or n <= 0:
        return
    gl = math.cos((pan + 1.0) * math.pi * 0.25)
    gr = math.sin((pan + 1.0) * math.pi * 0.25)
    L[i0 : i0 + n] += s[:n] * gl
    R[i0 : i0 + n] += s[:n] * gr


def _marimba(L, R, t0, freq=523.25, amp=0.30, pan=0.0, dur=0.55):
    """Warm resonant marimba bar strike (fundamental + crisp 4th-harmonic mallet transient)."""
    i0 = max(0, int(t0 * SR))
    n = min(N_SAMP - i0, int(dur * SR))
    if n <= 0:
        return
    tt = np.arange(n, dtype=np.float64) / SR
    body = np.sin(2.0 * math.pi * freq * tt) * np.exp(-tt * 7.2)
    overtone = 0.24 * np.sin(2.0 * math.pi * (freq * 3.98) * tt) * np.exp(-tt * 42.0)
    mallet = 0.14 * np.sin(2.0 * math.pi * (freq * 1.99) * tt) * np.exp(-tt * 24.0)
    env = np.minimum(1.0, tt / 0.0025)
    _add_stereo(L, R, i0, (body + overtone + mallet) * env * amp, pan=pan)


def _wood_clack(L, R, t0, freq=920.0, amp=0.22, pan=0.0):
    """Crisp ceramic/wooden domino click!"""
    i0 = max(0, int(t0 * SR))
    n = min(N_SAMP - i0, int(0.055 * SR))
    if n <= 0:
        return
    tt = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(int(t0 * 10000) + 7)
    s = (
        np.sin(2.0 * math.pi * freq * tt) * np.exp(-tt * 115.0)
        + 0.45 * np.sin(2.0 * math.pi * (freq * 1.62) * tt) * np.exp(-tt * 145.0)
        + 0.18 * rng.normal(0.0, 1.0, n) * np.exp(-tt * 220.0)
    ) * amp
    _add_stereo(L, R, i0, s, pan=pan)


def _thump(L, R, t0, amp=0.34, f_hi=150.0, f_lo=48.0):
    i0 = max(0, int(t0 * SR))
    n = min(N_SAMP - i0, int(0.18 * SR))
    if n <= 0:
        return
    tt = np.arange(n, dtype=np.float64) / SR
    ph = 2.0 * math.pi * np.cumsum(f_lo + (f_hi - f_lo) * np.exp(-tt * 34.0)) / SR
    s = np.sin(ph) * np.exp(-tt * 18.0) * amp
    _add_stereo(L, R, i0, s, pan=0.0)


def _rolling_wood(L, R, t0, t1, amp=0.075):
    """Subtle tactile wooden rolling rumble along the birch chute."""
    i0 = max(0, int(t0 * SR))
    i1 = min(N_SAMP, int(t1 * SR))
    n = i1 - i0
    if n <= 0:
        return
    raw = np.random.default_rng(42).normal(0.0, 1.0, n)
    # Band-limited warm wood rumble via simple 1-pole LP + slow pitch modulation
    y = np.zeros(n, dtype=np.float64)
    acc = 0.0
    for i in range(n):
        acc += 0.035 * (raw[i] - acc)
        y[i] = acc
    y /= max(np.max(np.abs(y)), 1e-6)
    tt = np.arange(n, dtype=np.float64) / SR
    env = np.minimum(1.0, tt / 0.12) * np.minimum(1.0, (tt[-1] - tt) / 0.15)
    mod = 0.75 + 0.25 * np.sin(2.0 * math.pi * 11.0 * tt)
    s = y * env * mod * amp
    pan = np.linspace(-0.45, -0.05, n)
    L[i0:i1] += s * np.cos((pan + 1.0) * math.pi * 0.25)
    R[i0:i1] += s * np.sin((pan + 1.0) * math.pi * 0.25)


def build_audio(out_wav: Path):
    L, R = np.zeros(N_SAMP), np.zeros(N_SAMP)

    # Gentle warm minimalist 120 BPM acoustic pulse bed
    bass_notes = [196.00, 246.94, 293.66, 220.00, 196.00, 246.94, 293.66, 329.63]
    for b in range(21):
        tb = b * 0.50
        _thump(L, R, tb, amp=0.14 if b % 2 == 0 else 0.08, f_hi=112, f_lo=44)
        _marimba(L, R, tb, freq=bass_notes[b % 8], amp=0.10, pan=-0.18 if b % 2 == 0 else 0.18, dur=0.35)

    # Stage 1: Brass drop click (0.24s) + birch rail wooden rolling (0.26..2.68s)
    _wood_clack(L, R, 0.24, freq=1180.0, amp=0.25, pan=-0.45)
    _rolling_wood(L, R, 0.26, 2.68, amp=0.085)

    # Stage 2: Exact 5 Musical Xylophone Strikes (ascending warm G-major pentatonic!)
    xylo_hits = [
        (2.95, 587.33, -0.35),  # D5
        (3.45, 659.25, -0.18),  # E5
        (3.95, 783.99,  0.00),  # G5
        (4.45, 880.00,  0.18),  # A5
        (4.95, 1046.50, 0.35),  # C6
    ]
    for th, fq, pn in xylo_hits:
        _marimba(L, R, th, freq=fq, amp=0.34, pan=pn, dur=0.68)

    # Stage 3: Exact 8 Ceramic Domino Cascade Clicks (5.55 .. 6.215s, gently rising pitch!)
    for i in range(8):
        th = 5.55 + i * 0.095
        _wood_clack(L, R, th, freq=780.0 + i * 75.0, amp=0.26, pan=-0.25 + i * 0.08)

    # Brass Seesaw Catapult slam & launch at 6.46s!
    _thump(L, R, 6.46, amp=0.36, f_hi=175, f_lo=52)
    _marimba(L, R, 6.48, freq=523.25, amp=0.24, pan=0.18, dur=0.45)

    # Stage 4: Xiaoke Hero Elastic Catch at 8.15s + Radiant Major-9th Verification Chord!
    _thump(L, R, 8.15, amp=0.42, f_hi=155, f_lo=45)
    for idx, fq in enumerate([392.00, 493.88, 587.33, 739.99, 880.00]):
        _marimba(L, R, 8.17 + idx * 0.045, freq=fq, amp=0.22, pan=-0.30 + idx * 0.15, dur=1.85)
    # Joyful hop landing tap at 9.10s
    _thump(L, R, 9.10, amp=0.22, f_hi=130, f_lo=48)

    fade = min(N_SAMP, int(0.16 * SR))
    w = np.linspace(1.0, 0.0, fade)
    L[-fade:] *= w
    R[-fade:] *= w
    L = np.tanh(L * 1.12) * 0.86
    R = np.tanh(R * 1.12) * 0.86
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


def package_and_bench():
    sched = json.loads(SCHED_PATH.read_text(encoding="utf-8"))
    payload = np.array(sched["payload_bits"], dtype=np.int32)
    ts_ms = sched["timestamps_wm_ms"]
    fdir = ROOT / "frames_en"
    cfg = MultiBitPacketConfig(key=sched["key"], fps=30, duration_sec=320 / 30.0, width=1920, height=1080)
    schedule = FrameSchedule(global_config(cfg), payload, watermarked=True)

    hud_html = ROOT / "src" / "hud_marble_en.html"
    wav_path = ROOT / "audio" / "marble_120bpm.wav"
    build_audio(wav_path)

    wm_mkv = OUT_DIR / "demo3_marble_rendermark.mkv"
    mp4_path = OUT_DIR / "demo3_xiaoke_marble_en_1080p_rendermark.mp4"

    psnrs, mdiffs = [], []
    prev_small = None
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        page.goto(hud_html.resolve().as_uri(), wait_until="load")
        hud_cache = {}
        with rgb_master_writer(wm_mkv, cfg) as (write_wm, _):
            for f in range(320):
                t_sec = ts_ms[f] / 1000.0
                st_i = 0 if t_sec < 2.70 else (1 if t_sec < 5.35 else (2 if t_sec < 8.15 else 3))
                if st_i not in hud_cache:
                    page.evaluate("t => window.__setMarbleHud(t)", t_sec)
                    hud_cache[st_i] = Image.open(BytesIO(page.screenshot(type="png", omit_background=True))).convert("RGBA")
                with Image.open(fdir / f"frame_{f:04d}.png") as base:
                    comp = Image.alpha_composite(base.convert("RGBA"), hud_cache[st_i]).convert("RGB")
                    rgb = np.asarray(comp)
                    small = np.asarray(comp.convert("L").resize((160, 90)), dtype=np.float32)
                if prev_small is not None:
                    mdiffs.append(float(np.mean(np.abs(small - prev_small))))
                prev_small = small
                marked = schedule.composite(rgb, f)
                write_wm(marked)
                diff = marked.astype(np.float64) - rgb.astype(np.float64)
                mse = float(np.mean(diff * diff))
                if mse > 0:
                    psnrs.append(10.0 * math.log10((255.0 * 255.0) / mse))
        browser.close()

    run_ffmpeg([
        "-i", str(wm_mkv),
        "-i", str(wav_path),
        "-vf", "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
        "-c:v", "libx264", "-preset", "slow", "-crf", "17",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-shortest", "-movflags", "+faststart",
        str(mp4_path),
    ])

    res = {
        "scene_id": SCENE_ID,
        "title": "Demo 3: Xiaoke Marble Machine (Kinetic Rube-Goldberg 3D, EN)",
        "ch2_psnr_db": round(float(np.mean(psnrs)), 2) if psnrs else 99.9,
        "mean_motion_diff": round(float(np.mean(mdiffs)), 2),
        "showcase_mp4": str(mp4_path),
        "evaluations": {},
    }
    wkeys = [f"wrong-marble/{i}" for i in range(5)]
    print("[MARBLE] Evaluating showcase_crf17_audio...", flush=True)
    res["evaluations"]["showcase_crf17_audio"] = eval_video(mp4_path, cfg, payload, wrong_keys=wkeys)
    atk_dir = OUT_DIR / "attacks"
    atk_dir.mkdir(exist_ok=True)
    for name, ff_args in ATTACK_FFMPEG_ARGS.items():
        ap = atk_dir / f"{name}.mp4"
        run_ffmpeg(["-i", str(wm_mkv)] + ff_args + [str(ap)])
        print(f"[MARBLE] Evaluating {name}...", flush=True)
        res["evaluations"][name] = eval_video(ap, cfg, payload)

    rep_path = OUT_DIR / "demo3_marble_rendermark_bench.json"
    rep_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("WROTE MARBLE BENCH:", rep_path)
    print(f"\n=== {SCENE_ID} (PSNR={res['ch2_psnr_db']} dB, motion={res['mean_motion_diff']}) ===")
    for k, ev in res["evaluations"].items():
        print(f"  {k:24s} | z={ev['z_unified']:6.3f} | det={str(ev['detected']):5s} | bits={ev['bit_ok']}/32 | {ev['selected_branch']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["schedule", "package"], required=True)
    args = ap.parse_args()
    if args.mode == "schedule":
        export_schedule()
    else:
        package_and_bench()
