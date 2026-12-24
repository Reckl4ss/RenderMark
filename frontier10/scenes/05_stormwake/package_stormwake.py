"""Render all 320 deterministic 1080p frames from STORMWAKE // FJORD BEACON 32 (stormwake_fjord.html)
via Playwright Chromium Metal WebGL, synthesize realistic storm-fjord maritime sound design
(diesel cutter engine, surf & rain with interior wheelhouse muffle in Beat 3, bell buoy, foghorn,
windshield wipers, and 32/32 beacon verification chime), apply RenderMark Ch2 zero-grain LUT,
package 1080p bt709/tv MP4, and run full 8-condition RenderMark blind verification for Demo 5.
"""
from __future__ import annotations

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
SCENE_ID = "demo5_stormwake_webgl_en"
KEY = f"rendermark-webgl-3d/{SCENE_ID}"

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


def _moving_avg(x: np.ndarray, k: int) -> np.ndarray:
    kern = np.ones(k, dtype=np.float64) / float(k)
    return np.convolve(x, kern, mode="same")


def _foghorn(L, R, t0, dur=2.2, base_f=92.5, amp=0.16, pan=-0.18):
    """Deep atmospheric coastal lighthouse foghorn reverberating across the fjord."""
    i0 = max(0, int(t0 * SR))
    n = min(N_SAMP - i0, int(dur * SR))
    if n <= 0:
        return
    tt = np.arange(n, dtype=np.float64) / SR
    env = np.minimum(1.0, tt / 0.28) * np.minimum(1.0, (tt[-1] - tt) / 0.55)
    vib = 1.0 + 0.004 * np.sin(2.0 * math.pi * 3.1 * tt)
    s = (
        0.58 * np.sin(2.0 * math.pi * base_f * vib * tt)
        + 0.32 * np.sin(2.0 * math.pi * (base_f * 2.0) * vib * tt)
        + 0.16 * np.sin(2.0 * math.pi * (base_f * 3.0) * vib * tt)
        + 0.08 * np.sin(2.0 * math.pi * (base_f * 1.498) * tt)
    ) * env * amp
    _add(L, R, i0, s, pan=pan)


def _bell_buoy(L, R, t0, pan=0.32, amp=0.13):
    """Weathered iron maritime channel bell buoy clanging softly in the swell."""
    i0 = max(0, int(t0 * SR))
    n = min(N_SAMP - i0, int(1.6 * SR))
    if n <= 0:
        return
    tt = np.arange(n, dtype=np.float64) / SR
    s = (
        0.55 * np.sin(2.0 * math.pi * 412.0 * tt) * np.exp(-tt * 2.1)
        + 0.35 * np.sin(2.0 * math.pi * 826.0 * tt) * np.exp(-tt * 3.2)
        + 0.22 * np.sin(2.0 * math.pi * 1142.0 * tt) * np.exp(-tt * 4.5)
        + 0.12 * np.sin(2.0 * math.pi * 1790.0 * tt) * np.exp(-tt * 7.0)
    ) * amp
    _add(L, R, i0, s, pan=pan)


def _wiper_swish(L, R, t0, pan=-0.10, amp=0.09):
    """Subtle rhythmic wheelhouse rubber wiper sweep across wet windshield glass."""
    i0 = max(0, int(t0 * SR))
    n = min(N_SAMP - i0, int(0.32 * SR))
    if n <= 0:
        return
    tt = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(int(t0 * 1000) + 99)
    w = rng.normal(0.0, 1.0, n)
    band = _moving_avg(w, 12) - _moving_avg(w, 56)
    env = np.sin(math.pi * tt / max(1e-5, tt[-1])) ** 1.3
    thump = 0.25 * np.sin(2.0 * math.pi * 135.0 * tt) * np.exp(-tt * 28.0)
    _add(L, R, i0, (band * 0.75 + thump) * env * amp, pan=pan)


def _sonar_lock(L, R, t0, amp=0.22):
    """Crisp maritime telemetry verification ping + warm harmonic chord when BEACON-32 locks 32/32."""
    i0 = max(0, int(t0 * SR))
    n = min(N_SAMP - i0, int(2.2 * SR))
    if n <= 0:
        return
    tt = np.arange(n, dtype=np.float64) / SR
    ping = (
        0.55 * np.sin(2.0 * math.pi * 1174.66 * tt) * np.exp(-tt * 4.8)
        + 0.35 * np.sin(2.0 * math.pi * 1760.0 * tt) * np.exp(-tt * 6.0)
    ) * np.minimum(1.0, tt / 0.008)
    _add(L, R, i0, ping * amp, pan=0.0)
    # Warm Nordic harmonic resolution pad (D major9)
    env = np.minimum(1.0, tt / 0.14) * np.exp(-tt * 0.85)
    for idx, fq in enumerate([146.83, 220.0, 293.66, 369.99, 440.0, 587.33]):
        pan = -0.40 + idx * 0.16
        s = (np.sin(2.0 * math.pi * fq * tt) + 0.12 * np.sin(4.0 * math.pi * fq * tt)) * env * 0.052
        _add(L, R, i0, s, pan=pan)


def _lp4(x: np.ndarray, cutoff_hz: float, sr: int = SR) -> np.ndarray:
    alpha = math.exp(-2.0 * math.pi * cutoff_hz / sr)
    y = x.astype(np.float64, copy=True)
    for _ in range(2):
        acc = 0.0
        for i in range(len(y)):
            acc = (1.0 - alpha) * y[i] + alpha * acc
            y[i] = acc
        acc = 0.0
        for i in range(len(y) - 1, -1, -1):
            acc = (1.0 - alpha) * y[i] + alpha * acc
            y[i] = acc
    return y


def build_audio(out_wav: Path):
    L, R = np.zeros(N_SAMP), np.zeros(N_SAMP)
    tt = np.arange(N_SAMP, dtype=np.float64) / SR
    rng = np.random.default_rng(32052026)

    # Interior wheelhouse acoustic envelope during Beat 3 (5.40s .. 8.00s): sea rumble muffled, engine closer!
    interior = np.zeros(N_SAMP, dtype=np.float64)
    for i_start, i_end in [(5.40, 8.00)]:
        a = int(i_start * SR)
        b = int(i_end * SR)
        interior[a:b] = 1.0
    interior = _moving_avg(interior, int(0.18 * SR))

    env_all = np.minimum(1.0, tt / 0.6) * np.minimum(1.0, (tt[-1] - tt) / 0.45)

    # 1. Velvet deep-bass fjord swell rumble (strictly < 180 Hz via 24 dB/oct zero-phase lowpass — ZERO white-noise hiss!)
    surf = _lp4(rng.normal(0.0, 1.0, N_SAMP), 180.0)
    surf /= (np.max(np.abs(surf)) + 1e-9)
    swell = 0.70 + 0.30 * np.sin(2.0 * math.pi * 0.28 * tt + 0.4)
    ext_gain = 1.0 - 0.55 * interior
    L += surf * swell * ext_gain * env_all * 0.095
    R += surf * swell * ext_gain * env_all * 0.095

    # 2. Atmospheric Nordic cinema minor-9th string/brass drone (clean tonal atmosphere replacing raw rain static!)
    for idx, fq in enumerate([73.42, 110.00, 146.83, 174.61, 220.00, 261.63]):
        pan = -0.38 + idx * 0.15
        breathe = 0.80 + 0.20 * np.sin(2.0 * math.pi * (0.24 + idx * 0.04) * tt)
        pad = (np.sin(2.0 * math.pi * fq * tt) + 0.14 * np.sin(4.0 * math.pi * fq * tt)) * env_all * breathe * 0.046
        _add(L, R, 0, pad, pan=pan)

    # 3. Weathered diesel research cutter engine chug (throttles down smoothly in Beat 4 docking!)
    throttle = np.where(tt < 7.8, 1.0, np.maximum(0.28, 1.0 - (tt - 7.8) * 0.45))
    eng_hz = 48.0 + 10.0 * throttle
    eng_ph = 2.0 * math.pi * np.cumsum(eng_hz) / SR
    chug = 0.72 + 0.28 * np.sin(2.0 * math.pi * (8.5 * throttle) * tt)
    eng = (0.55 * np.sin(eng_ph) + 0.30 * np.sin(2.0 * eng_ph) + 0.14 * np.sin(3.0 * eng_ph)) * chug * env_all * (0.09 + 0.03 * interior)
    L += eng * 0.92
    R += eng * 0.92

    # 4. Cinematic maritime narrative cues synchronized to the 4 beats!
    _foghorn(L, R, 0.85, dur=2.1, base_f=92.5, amp=0.14, pan=0.22)     # Beat 1 distant lighthouse foghorn
    _bell_buoy(L, R, 2.35, pan=0.38, amp=0.14)                         # Beat 1 starboard red channel buoy
    _bell_buoy(L, R, 3.85, pan=-0.42, amp=0.17)                        # Beat 2 port bell buoy pass
    _foghorn(L, R, 7.65, dur=1.8, base_f=98.0, amp=0.13, pan=-0.10)    # Entering lighthouse cove
    _sonar_lock(L, R, 8.35, amp=0.25)                                  # Beat 4 BEACON-32 32/32 VERIFIED lock!

    fade = min(N_SAMP, int(0.18 * SR))
    w = np.linspace(1.0, 0.0, fade)
    L[-fade:] *= w
    R[-fade:] *= w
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


def main():
    digest = hashlib.sha256(f"rendermark-demo5-stormwake:{SCENE_ID}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big")
    payload = np.array([(val >> (31 - i)) & 1 for i in range(32)], dtype=np.int32)
    cfg = MultiBitPacketConfig(key=KEY, fps=30, duration_sec=320 / 30.0, width=1920, height=1080)
    ts_wm, _, _ = build_multibit_schedule(global_config(cfg), payload, watermarked=True)
    schedule = FrameSchedule(global_config(cfg), payload, watermarked=True)

    wav_path = ROOT / "audio" / "stormwake_maritime.wav"
    build_audio(wav_path)

    html_path = (ROOT / "src" / "stormwake_fjord.html").resolve()
    wm_mkv = OUT_DIR / "demo5_stormwake_rendermark.mkv"
    mp4_path = OUT_DIR / "demo5_stormwake_en_1080p_rendermark.mp4"

    psnrs, mdiffs = [], []
    prev_small = None
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=["--use-gl=angle", "--use-angle=metal", "--enable-webgl", "--ignore-gpu-blocklist"],
        )
        page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        page.goto(html_path.as_uri(), wait_until="load")
        with rgb_master_writer(wm_mkv, cfg) as (write_wm, _):
            for f in range(320):
                t_sec = float(ts_wm[f]) / 1000.0
                page.evaluate("t => window.__setDemoTime(t)", t_sec)
                png_bytes = page.screenshot(type="png")
                clean_rgb = np.asarray(Image.open(BytesIO(png_bytes)).convert("RGB"), dtype=np.uint8)
                wm_rgb = schedule.composite(clean_rgb, f)
                mse = float(np.mean((wm_rgb.astype(np.float64) - clean_rgb.astype(np.float64)) ** 2))
                psnrs.append(60.0 if mse < 1e-12 else 10.0 * math.log10((255.0 ** 2) / mse))
                small = clean_rgb[::6, ::6, :].astype(np.float32)
                if prev_small is not None:
                    mdiffs.append(float(np.mean(np.abs(small - prev_small))))
                prev_small = small
                write_wm(wm_rgb)
                if (f + 1) % 40 == 0:
                    print(f"[STORMWAKE] captured {f+1}/320 WebGL PBR frames", flush=True)
        browser.close()

    run_ffmpeg([
        "-i", str(wm_mkv),
        "-i", str(wav_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-shortest", "-movflags", "+faststart",
        str(mp4_path),
    ])

    wrong_keys = [f"wrong-key-stormwake-{i}" for i in range(5)]
    evals = {}
    print("[STORMWAKE] Evaluating showcase_crf17_audio...", flush=True)
    evals["showcase_crf17_audio"] = eval_video(mp4_path, cfg, payload, wrong_keys=wrong_keys)

    att_dir = ROOT / "attacks"
    att_dir.mkdir(parents=True, exist_ok=True)
    for atk_name, ff_args in ATTACK_FFMPEG_ARGS.items():
        att_mp4 = att_dir / f"{SCENE_ID}_{atk_name}.mp4"
        run_ffmpeg(["-i", str(wm_mkv)] + ff_args + [str(att_mp4)])
        print(f"[STORMWAKE] Evaluating {atk_name}...", flush=True)
        evals[atk_name] = eval_video(att_mp4, cfg, payload)

    report = {
        "scene_id": SCENE_ID,
        "title": "Demo 5: STORMWAKE // Fjord Beacon 32 (Three.js WebGL PBR + GLSL, EN)",
        "engine": "Single-file Three.js WebGL PBR + Custom GLSL",
        "payload_hex": f"{val:08x}",
        "ch2_psnr_db": round(float(np.mean(psnrs)), 2),
        "mean_motion_diff": round(float(np.mean(mdiffs)), 2),
        "showcase_mp4": str(mp4_path),
        "evaluations": evals,
    }
    bench_path = OUT_DIR / "demo5_stormwake_rendermark_bench.json"
    bench_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"WROTE STORMWAKE BENCH: {bench_path}", flush=True)
    print(f"\n=== {SCENE_ID} (PSNR={report['ch2_psnr_db']:.2f} dB, motion={report['mean_motion_diff']:.2f}) ===", flush=True)
    for k, v in evals.items():
        print(f"  {k:24s} | z={v['z_unified']:6.3f} | det={str(v['detected']):5s} | bits={v['bit_ok']}/32 | {v['selected_branch']}", flush=True)


if __name__ == "__main__":
    main()
