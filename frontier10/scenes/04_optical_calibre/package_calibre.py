"""Export RenderMark schedule, render pure-English horology HUD, synthesize Swiss mechanical escapement +
magnetic titanium lock-in audio, package 1080p bt709/tv MP4, and run 8-condition RenderMark benchmark for Demo 4.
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
SCENE_ID = "demo4_optical_calibre_en"
KEY = f"rendermark-blender-3d/{SCENE_ID}"
SCHED_PATH = ROOT / "calibre_schedule.json"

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
    digest = hashlib.sha256(f"rendermark-demo4-payload:{SCENE_ID}".encode("utf-8")).digest()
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
    print(f"Exported Calibre 32 schedule: {SCHED_PATH} (payload=0x{val:08x})")


# ================= SWISS HOROLOGY ESCAPEMENT + TITANIUM LOCK-IN SOUND DESIGN =================
SR = 48000
N_SAMP = int(round(SR * (320 / 30.0)))


def _add(L, R, i0, s, pan=0.0):
    n = min(len(s), N_SAMP - i0)
    if i0 < 0 or n <= 0:
        return
    L[i0 : i0 + n] += s[:n] * math.cos((pan + 1.0) * math.pi * 0.25)
    R[i0 : i0 + n] += s[:n] * math.sin((pan + 1.0) * math.pi * 0.25)


def _tick(L, R, t0, bright=True, amp=0.14):
    """Crisp Swiss lever escapement tick/tock impulse."""
    i0 = max(0, int(t0 * SR))
    n = min(N_SAMP - i0, int(0.028 * SR))
    if n <= 0:
        return
    tt = np.arange(n, dtype=np.float64) / SR
    f1 = 4200.0 if bright else 3350.0
    f2 = 6900.0 if bright else 5400.0
    s = (np.sin(2.0 * math.pi * f1 * tt) * np.exp(-tt * 280.0) + 0.55 * np.sin(2.0 * math.pi * f2 * tt) * np.exp(-tt * 380.0)) * amp
    _add(L, R, i0, s, pan=-0.12 if bright else 0.12)


def _metal_lock(L, R, t0, base_f=180.0, ring_f=1480.0, amp=0.34):
    """Precision magnetic titanium click + crisp resonant metallic overtone."""
    i0 = max(0, int(t0 * SR))
    n = min(N_SAMP - i0, int(0.32 * SR))
    if n <= 0:
        return
    tt = np.arange(n, dtype=np.float64) / SR
    ph = 2.0 * math.pi * np.cumsum(52.0 + (base_f - 52.0) * np.exp(-tt * 42.0)) / SR
    thud = np.sin(ph) * np.exp(-tt * 22.0) * amp
    ring = (0.28 * np.sin(2.0 * math.pi * ring_f * tt) + 0.16 * np.sin(2.0 * math.pi * (ring_f * 1.50) * tt)) * np.exp(-tt * 14.0) * amp
    _add(L, R, i0, thud + ring, pan=0.0)


def _cinematic_pad(L, R, t0, t1, freqs, amp=0.065):
    i0 = max(0, int(t0 * SR))
    i1 = min(N_SAMP, int(t1 * SR))
    n = i1 - i0
    if n <= 0:
        return
    tt = np.arange(n, dtype=np.float64) / SR
    env = np.minimum(1.0, tt / 0.65) * np.minimum(1.0, (tt[-1] - tt) / 0.55)
    for idx, f in enumerate(freqs):
        pan = -0.35 + idx * (0.70 / max(1, len(freqs) - 1))
        s = (np.sin(2.0 * math.pi * f * tt) + 0.10 * np.sin(4.0 * math.pi * f * tt)) * env * amp
        _add(L, R, i0, s, pan=pan)


def build_audio(out_wav: Path):
    L, R = np.zeros(N_SAMP), np.zeros(N_SAMP)

    # Deep atmospheric obsidian luxury drone bed (D minor9 -> D major9 resolution at lock-in!)
    _cinematic_pad(L, R, 0.0, 7.80, [73.42, 146.83, 220.00, 261.63, 329.63], amp=0.055)
    _cinematic_pad(L, R, 7.65, 10.67, [73.42, 146.83, 220.00, 293.66, 369.99, 440.00], amp=0.072)

    # Authentic 6 Hz high-beat mechanical escapement ticks (louder during macro Beat 2!)
    for k in range(int(10.5 * 6)):
        tk = k / 6.0
        amp = 0.16 if (2.70 <= tk <= 5.50) else 0.095
        _tick(L, R, tk, bright=(k % 2 == 0), amp=amp)

    # Precision layer-by-layer magnetic lock-in snaps!
    _metal_lock(L, R, 4.92, base_f=155.0, ring_f=1174.66, amp=0.30)  # Gear train seated
    _metal_lock(L, R, 5.75, base_f=168.0, ring_f=1318.51, amp=0.30)  # Balance bridge seated
    _metal_lock(L, R, 6.82, base_f=182.0, ring_f=1479.98, amp=0.32)  # Swiss chapter ring seated
    _metal_lock(L, R, 7.65, base_f=210.0, ring_f=1760.00, amp=0.44)  # Titanium bezel final lock!

    fade = min(N_SAMP, int(0.18 * SR))
    w = np.linspace(1.0, 0.0, fade)
    L[-fade:] *= w
    R[-fade:] *= w
    L = np.tanh(L * 1.15) * 0.86
    R = np.tanh(R * 1.15) * 0.86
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

    hud_html = ROOT / "src" / "hud_calibre_en.html"
    wav_path = ROOT / "audio" / "calibre_horology.wav"
    build_audio(wav_path)

    wm_mkv = OUT_DIR / "demo4_calibre_rendermark.mkv"
    mp4_path = OUT_DIR / "demo4_optical_calibre_en_1080p_rendermark.mp4"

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
                st_i = 0 if t_sec < 2.70 else (1 if t_sec < 5.35 else (2 if t_sec < 7.90 else 3))
                if st_i not in hud_cache:
                    page.evaluate("t => window.__setCalibreHud(t)", t_sec)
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
        "title": "Demo 4: Optical Calibre 32 (Luxury Industrial Macro 3D, EN)",
        "ch2_psnr_db": round(float(np.mean(psnrs)), 2) if psnrs else 99.9,
        "mean_motion_diff": round(float(np.mean(mdiffs)), 2),
        "showcase_mp4": str(mp4_path),
        "evaluations": {},
    }
    wkeys = [f"wrong-calibre/{i}" for i in range(5)]
    print("[CALIBRE] Evaluating showcase_crf17_audio...", flush=True)
    res["evaluations"]["showcase_crf17_audio"] = eval_video(mp4_path, cfg, payload, wrong_keys=wkeys)
    atk_dir = OUT_DIR / "attacks"
    atk_dir.mkdir(exist_ok=True)
    for name, ff_args in ATTACK_FFMPEG_ARGS.items():
        ap = atk_dir / f"{name}.mp4"
        run_ffmpeg(["-i", str(wm_mkv)] + ff_args + [str(ap)])
        print(f"[CALIBRE] Evaluating {name}...", flush=True)
        res["evaluations"][name] = eval_video(ap, cfg, payload)

    rep_path = OUT_DIR / "demo4_calibre_rendermark_bench.json"
    rep_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("WROTE CALIBRE BENCH:", rep_path)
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
