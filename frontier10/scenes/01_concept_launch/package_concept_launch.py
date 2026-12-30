"""Package BOTH Studio-Reference 3D Flat-Tablet One-Take Videos:
  1. Render minimal top-left HyperFrames HUD PNG overlays (320 transparent frames each, ~12s)
  2. Synthesize 120 BPM crisp percussive tactile soundtracks synced to exact leap/slam/drop timestamps
  3. Composite 3D frames + HyperFrames HUD + RenderMark Ch2 zero-grain 3-axis Y/Cb/Cr LUT -> lossless MKV
  4. Encode 1080p bt709/tv yuv420p H.264 + 48kHz stereo AAC MP4s
  5. Run exact frozen frozen/12 RenderMark blind detection + 7 real attacks + 5 wrong-key FP checks!
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import wave
from pathlib import Path
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

SANITY_ROOT = Path(__file__).resolve().parents[3]
ROOT = Path(__file__).resolve().parent
BL_SCHED = Path(__file__).resolve().parent
OUT_DIR = ROOT / "deliverables"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SANITY_ROOT))

from rendermark.hybrid_v7 import global_config, score_hybrid_keys
from rendermark.manim_hook import FrameSchedule
from rendermark.object_modulator_v6 import rgb_master_writer
from rendermark.packet import MultiBitPacketConfig

FROZEN_UNIFIED_CUTOFF = 2.26622680921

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


# ================= 120 BPM TACTILE SOUNDTRACK SYNTH =================
SR = 48000
N_SAMP = int(round(SR * (320 / 30.0)))


def _kick(L, R, t0, amp=0.30, f_hi=132.0, f_lo=44.0):
    i0 = max(0, int(t0 * SR))
    n = min(N_SAMP - i0, int(0.18 * SR))
    if n <= 0:
        return
    tt = np.arange(n, dtype=np.float64) / SR
    ph = 2.0 * math.pi * np.cumsum(f_lo + (f_hi - f_lo) * np.exp(-tt * 34.0)) / SR
    s = np.sin(ph) * np.exp(-tt * 19.0) * amp
    L[i0 : i0 + n] += s
    R[i0 : i0 + n] += s


def _tok(L, R, t0, freq=480.0, amp=0.14, pan=0.0, dur=0.075):
    i0 = max(0, int(t0 * SR))
    n = min(N_SAMP - i0, int(dur * SR))
    if n <= 0:
        return
    tt = np.arange(n, dtype=np.float64) / SR
    s = (np.sin(2.0 * math.pi * freq * tt) + 0.18 * np.sin(4.0 * math.pi * freq * tt)) * np.exp(-tt * 48.0) * amp
    gl, gr = math.cos((pan + 1.0) * math.pi * 0.25), math.sin((pan + 1.0) * math.pi * 0.25)
    L[i0 : i0 + n] += s * gl
    R[i0 : i0 + n] += s * gr


def _felt(L, R, t0, amp=0.28, pan=0.0):
    i0 = max(0, int(t0 * SR))
    n = min(N_SAMP - i0, int(0.14 * SR))
    if n <= 0:
        return
    tt = np.arange(n, dtype=np.float64) / SR
    ph = 2.0 * math.pi * np.cumsum(60.0 + 78.0 * np.exp(-tt * 42.0)) / SR
    s = np.sin(ph) * np.exp(-tt * 24.0) * amp
    gl, gr = math.cos((pan + 1.0) * math.pi * 0.25), math.sin((pan + 1.0) * math.pi * 0.25)
    L[i0 : i0 + n] += s * gl
    R[i0 : i0 + n] += s * gr


def _puff(L, R, t0, dur=0.18, amp=0.13, pan=0.0, lp=0.09):
    i0 = max(0, int(t0 * SR))
    n = min(N_SAMP - i0, int(dur * SR))
    if n <= 0:
        return
    raw = np.random.default_rng(int(t0 * 10000) + 19).normal(0.0, 1.0, n)
    y = np.zeros(n, dtype=np.float64)
    acc = 0.0
    for i in range(n):
        acc += lp * (raw[i] - acc)
        y[i] = acc
    y /= max(np.max(np.abs(y)), 1e-6)
    tt = np.arange(n, dtype=np.float64) / SR
    s = y * (np.sin(math.pi * (tt / max(dur, 1e-4))) ** 1.4) * amp
    gl, gr = math.cos((pan + 1.0) * math.pi * 0.25), math.sin((pan + 1.0) * math.pi * 0.25)
    L[i0 : i0 + n] += s * gl
    R[i0 : i0 + n] += s * gr


def _chord(L, R, t0, freqs, dur=1.8, amp=0.09):
    i0 = max(0, int(t0 * SR))
    n = min(N_SAMP - i0, int(dur * SR))
    if n <= 0:
        return
    tt = np.arange(n, dtype=np.float64) / SR
    env = np.minimum(1.0, tt / 0.025) * np.exp(-tt / max(dur * 0.44, 0.06))
    for idx, f in enumerate(freqs):
        pan = -0.35 + idx * (0.70 / max(1, len(freqs) - 1))
        gl, gr = math.cos((pan + 1.0) * math.pi * 0.25), math.sin((pan + 1.0) * math.pi * 0.25)
        s = (np.sin(2.0 * math.pi * f * tt) + 0.10 * np.sin(4.0 * math.pi * f * tt)) * env * amp
        L[i0 : i0 + n] += s * gl
        R[i0 : i0 + n] += s * gr


def build_audio(mode: str, out_wav: Path):
    L, R = np.zeros(N_SAMP), np.zeros(N_SAMP)
    scale = [146.83, 164.81, 196.00, 220.00] if mode == "v1" else [130.81, 146.83, 164.81, 196.00]
    for b in range(21):
        tb = b * 0.50
        _kick(L, R, tb, amp=0.25 if b % 2 == 0 else 0.16)
        _tok(L, R, tb, freq=scale[b % 4] * 2.0, amp=0.09, pan=-0.15 + (b % 3) * 0.15, dur=0.10)
        if b % 2 == 1:
            _tok(L, R, tb, freq=720.0, amp=0.07, pan=0.2, dur=0.04)

    # Exact Foley synced to Xiaoke's leaps, button slams, card tosses & tablet activations!
    _felt(L, R, 0.45, amp=0.26, pan=-0.3)                      # Drop onto T1
    _kick(L, R, 1.24, amp=0.40); _tok(L, R, 1.24, 587.33, 0.18, 0.2)  # T1 button slam + chip pop!
    _puff(L, R, 2.20, dur=0.24, amp=0.15)                      # Leap T1 -> T2
    _felt(L, R, 2.68, amp=0.30, pan=-0.1)                      # Land T2
    _puff(L, R, 3.22, dur=0.16, amp=0.12)                      # Toss card into drop-zone
    _kick(L, R, 3.60, amp=0.38); _tok(L, R, 3.60, 659.25, 0.18, 0.0)  # T2 drop-zone activate!
    _puff(L, R, 4.90, dur=0.24, amp=0.15)                      # Leap T2 -> T3
    _felt(L, R, 5.38, amp=0.30, pan=0.0)                       # Land T3
    _puff(L, R, 5.84, dur=0.20, amp=0.14)                      # Laser jump / render toss
    _kick(L, R, 6.26, amp=0.40); _tok(L, R, 6.26, 739.99, 0.18, 0.1)  # T3 PASS / 100%!
    _puff(L, R, 7.60, dur=0.24, amp=0.15)                      # Final Leap T3 -> T4
    _felt(L, R, 8.08, amp=0.30, pan=0.15)                      # Land T4
    _kick(L, R, 8.66, amp=0.45); _felt(L, R, 8.66, amp=0.34)   # Final Verify Slam!
    ch = [293.66, 369.99, 440.0, 554.37, 659.25] if mode == "v1" else [261.63, 329.63, 392.0, 493.88, 587.33]
    _chord(L, R, 8.68, ch, dur=1.95, amp=0.10)

    fade = min(N_SAMP, int(0.14 * SR))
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


def render_hud_states(mode: str, hud_html: Path) -> dict[int, Image.Image]:
    """Render the 5 crisp transparent HUD pill states in 1 second via Chromium."""
    sample_ts = {0: 0.5, 1: 3.0, 2: 6.0, 3: 8.0, 4: 9.2}
    imgs = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        page.goto(hud_html.resolve().as_uri(), wait_until="load")
        for sid, ts in sample_ts.items():
            page.evaluate("([m, t]) => window.__setHud(m, t)", [mode, ts])
            raw = page.screenshot(type="png", omit_background=True)
            from io import BytesIO
            imgs[sid] = Image.open(BytesIO(raw)).convert("RGBA")
        browser.close()
    return imgs


def hud_state_for(t_sec: float) -> int:
    if t_sec < 2.40:
        return 0
    if t_sec < 5.10:
        return 1
    if t_sec < 7.80:
        return 2
    if t_sec < 8.70:
        return 3
    return 4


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


def process_one(mode: str, title: str, frames_dir: Path, out_name: str, hud_html: Path, tag_suffix: str = ""):
    sched = json.loads((BL_SCHED / f"{mode}_schedule.json").read_text(encoding="utf-8"))
    payload = np.array(sched["payload_bits"], dtype=np.int32)
    ts_ms = sched["timestamps_wm_ms"]
    cfg = MultiBitPacketConfig(key=sched["key"], fps=30, duration_sec=320 / 30.0, width=1920, height=1080)
    schedule = FrameSchedule(global_config(cfg), payload, watermarked=True)

    hud_imgs = render_hud_states(mode, hud_html)
    wav_path = ROOT / "audio" / f"{mode}_concept_launch_120bpm.wav"
    build_audio(mode, wav_path)

    work = OUT_DIR / f"{mode}{tag_suffix}"
    work.mkdir(parents=True, exist_ok=True)
    wm_mkv = work / f"{mode}{tag_suffix}_rendermark.mkv"
    mp4_path = OUT_DIR / out_name

    psnrs, mdiffs = [], []
    prev_small = None
    with rgb_master_writer(wm_mkv, cfg) as (write_wm, _):
        for f in range(320):
            with Image.open(frames_dir / f"frame_{f:04d}.png") as base:
                comp = Image.alpha_composite(base.convert("RGBA"), hud_imgs[hud_state_for(ts_ms[f] / 1000.0)]).convert("RGB")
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
        "mode": mode,
        "title": title,
        "ch2_psnr_db": round(float(np.mean(psnrs)), 2) if psnrs else 99.9,
        "mean_motion_diff": round(float(np.mean(mdiffs)), 2),
        "showcase_mp4": str(mp4_path),
        "evaluations": {},
    }
    wkeys = [f"wrong-concept_launch-{mode}/{i}" for i in range(5)]
    print(f"[{mode}] Evaluating showcase_crf17_audio...", flush=True)
    res["evaluations"]["showcase_crf17_audio"] = eval_video(mp4_path, cfg, payload, wrong_keys=wkeys)
    atk_dir = work / "attacks"
    atk_dir.mkdir(exist_ok=True)
    for name, ff_args in ATTACK_FFMPEG_ARGS.items():
        ap = atk_dir / f"{name}.mp4"
        run_ffmpeg(["-i", str(wm_mkv)] + ff_args + [str(ap)])
        print(f"[{mode}] Evaluating {name}...", flush=True)
        res["evaluations"][name] = eval_video(ap, cfg, payload)
    (OUT_DIR / f"{mode}{tag_suffix}_bench.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["v1", "v2", "all"], default="all")
    ap.add_argument("--lang", choices=["zh", "en"], default="en")
    args = ap.parse_args()
    sfx = "_en" if args.lang == "en" else ""
    hud_html = ROOT / "src" / ("hud_overlay_en.html" if args.lang == "en" else "hud_overlay.html")
    specs = [
        ("v1", "Video 1: RenderMark Concept Launch (3D Flat-Tablet One-Take, EN)", ROOT / f"frames_v1{sfx}", f"v1_concept_launch3d_concept{sfx}_1080p_rendermark.mp4"),
        ("v2", "Video 2: RenderMark 3D Code Pipeline (3D Multi-App Workflow, EN)", ROOT / f"frames_v2{sfx}", f"v2_concept_launch3d_flowchart{sfx}_1080p_rendermark.mp4"),
    ]
    for mode, title, fdir, mp4_name in specs:
        if args.only != "all" and args.only != mode:
            continue
        if (fdir / "frame_0319.png").exists():
            process_one(mode, title, fdir, mp4_name, hud_html, tag_suffix=sfx)
    vids = []
    for m in ("v1", "v2"):
        p = OUT_DIR / f"{m}{sfx}_bench.json"
        if p.exists():
            vids.append(json.loads(p.read_text(encoding="utf-8")))
    rep = {"frozen_cutoff": FROZEN_UNIFIED_CUTOFF, "videos": vids}
    rp = OUT_DIR / f"concept_launch3d{sfx}_rendermark_bench.json"
    rp.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print("WROTE STUDIO-3D BENCH:", rp)
    for v in vids:
        print(f"\n=== {v['mode']} ({v['title']}, PSNR={v['ch2_psnr_db']} dB, motion={v['mean_motion_diff']}) ===")
        for k, ev in v["evaluations"].items():
            print(f"  {k:24s} | z={ev['z_unified']:6.3f} | det={str(ev['detected']):5s} | bits={ev['bit_ok']}/32 | {ev['selected_branch']}")


if __name__ == "__main__":
    main()
