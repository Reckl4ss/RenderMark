"""Stage 9 offline pilot. Run with .venv/bin/python -B experiments/run_stage9_pilot_v9.py."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", PIP_NO_INDEX="1", PYTHONDONTWRITEBYTECODE="1",
                  OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
sys.dont_write_bytecode = True


def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "urllib.Request"}:
        raise RuntimeError(f"Offline experiment blocked {event}")


sys.addaudithook(offline)
import numpy as np
import run_p0_fairness_v8 as v8
from score_rendermark_v8 import rm_rows
from summarize_p0_fairness_v8 import decision_score
from measure_attack_strength_v8 import sample_frames

ROOT = v8.ROOT
os.chdir(ROOT)
OUT = ROOT / "outputs_v9_pilot"
ENV = OUT / "env_inventory_v9.json"
REF = v8.OUTPUT / "p0_fairness_v8.json"
IDS = ("glm_low/vvb_W0052/shot_02", "glm_low/vvb_D0088/shot_03", "glm_low/vvb_D0032/shot_01",
       "black_pythagorean_proof", "light_static_architecture", "dark_gradient_descent")
TH = dict(unified=2.266226809210, legacy=2.305876758946, videoseal=0.091483921043,
          pixelseal=0.086801755073)
RM = ("unified", "legacy")
NN = ("videoseal", "pixelseal")
SPEED = "crf28_speed_105"
ORACLE = "oracle_speed_105"
PY = ".venv/bin/python"
GPU = ".venv_gpu/bin/python"
SCRIPT = str(Path(__file__).resolve().relative_to(ROOT))


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def save(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    pending = p.with_suffix(p.suffix + ".tmp")
    pending.write_text(json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2) + "\n")
    pending.replace(p)


def read(p):
    return json.loads(p.read_text())


def cmd(*args):
    return subprocess.check_output(args, text=True, timeout=90).strip()


def inventory():
    packages = """import importlib.metadata as m, json, sys
names = 'torch torchvision torchaudio diffusers transformers timm cv2 skimage scipy bm3d realesrgan basicsr lpips open_clip videoseal numpy PIL accelerate safetensors huggingface_hub omegaconf einops av'.split()
dists = dict(cv2=['opencv-python', 'opencv-python-headless', 'opencv-contrib-python'],
             PIL=['Pillow'], skimage=['scikit-image'], open_clip=['open-clip-torch'])
out = {}
for name in names:
    for dist in dists.get(name, [name]):
        try:
            out[name] = dict(distribution=dist,version=m.version(dist))
            break
        except m.PackageNotFoundError:
            pass
    out.setdefault(name, 'absent')
print(json.dumps(dict(python=sys.version,packages=out)))"""
    envs = {v: json.loads(cmd(f"{v}/bin/python", "-B", "-c", packages))
            for v in (".venv", ".venv_gpu", ".venv_manim")}
    ff = {"version": cmd("ffmpeg", "-version").splitlines()[0]}
    for mode, names in dict(filters="hflip vflip transpose scale pad drawbox nlmeans hqdn3d gblur unsharp bm3d bilateral atadenoise",
                            encoders="libx264 libx265 libvpx-vp9 libsvtav1 libaom-av1").items():
        listing = cmd("ffmpeg", "-hide_banner", "-" + mode)
        ff[mode] = {n: bool(re.search(r"^\s*\S+\s+" + re.escape(n) + r"\s+", listing, re.M))
                    for n in names.split()}
    cache = Path.home() / ".cache"
    roots = [ROOT / "ckpts", cache / "huggingface", cache / "torch", cache]
    weights = []
    for root in (roots[0], cache):
        for base, dirs, files in os.walk(root):
            for name in files:
                path = Path(base) / name
                if not path.is_file():
                    continue
                size = path.stat().st_size
                if (path.suffix.lower() in {".ckpt", ".safetensors", ".pth", ".pt", ".onnx", ".gguf",
                                            ".mlpackage", ".mlmodel", ".h5", ".pb", ".tflite", ".pkl",
                                            ".npz", ".bin", ".weights", ".params", ".ot", ".msgpack"}
                        or size >= 20_000_000 or "blobs" in path.parts or root == roots[0]):
                    if size < 10000 and not ("blobs" in path.parts or root == roots[0]):
                        continue
                    weights.append(dict(path=str(path), resolved=str(path.resolve()), MB=round(size / 1e6, 6)))
    candidates = [i["path"] for i in weights if re.search("vae|diffusion|diffusers|esrgan", i["path"], re.I)]
    data = dict(environments=envs, ffmpeg=ff, cache_roots={str(p): p.is_dir() for p in roots},
                model_files_and_large_candidates=sorted(weights, key=lambda x: x["path"]),
                scan="Checkpoint extensions >=10 kB, HF blobs, all ckpts and files >=20 MB including non-model binaries. Symlink targets may repeat.",
                vae_or_esrgan_candidates=candidates, local_only=True,
                vae_regen_crf28="Inspect local candidates" if candidates else "VAE regeneration was skipped because no SD-VAE or diffusers weights were cached. No Real-ESRGAN checkpoint was found.")
    save(ENV, data)
    require(not candidates, candidates)
    print(ff, len(weights), flush=True)


@lru_cache(None)
def inputs():
    ref = read(REF)
    require({m: v["threshold"] for m, v in ref["calibration"].items()} == TH, "Calibration mismatch")
    selected = {s["scene"]: s for s in ref["scenes"] if s["scene"] in IDS}
    catalog = {s.id: s for s in v8.v7.scene_catalog()}
    require(len(ref["scenes"]) == 30 and len(selected) == 6, "Invalid cohort")
    for k in IDS:
        require(v8.bits_to_bytes(catalog[k].payload).hex() == selected[k]["payload_hex"], k)
    return [catalog[k] for k in IDS], selected, ref["calibration"]


@lru_cache(None)
def master(k, method):
    item = inputs()[1][k]["quality"][method]["marked_master"]
    p = ROOT / item["path"]
    require(v8.fingerprint(p) == item, p)
    return p


def directory(scene, m):
    return OUT / "shots" / scene.slug / m


def score_path(scene, m, a):
    return directory(scene, m) / "scores" / (a + ".json")


def finish(scene, m, a, clip, info):
    # All inference, phase, branch and threshold decisions precede comparison with truth.
    z = decision_score(info["score"])
    detected = z > TH[m]
    truth = inputs()[1][scene.id]["payload_hex"]
    errors = bin(int(info["decoded_hex"], 16) ^ int(truth, 16)).count("1")
    row = dict(scene=scene.id, method=m, attack=a, input=clip, payload_hex=truth,
               post_ecc_bit_accuracy=1 - errors / 32, exact=errors == 0, detected=detected,
               verified_exact=detected and errors == 0, threshold=TH[m], decision_score=z, **info)
    save(score_path(scene, m, a), row)
    print(scene.slug, m, a, errors, z, detected, flush=True)


def render_mark(scene, m, a, path):
    clip = v8.fingerprint(path)
    p = score_path(scene, m, a)
    if p.exists() and read(p)["input"] == clip:
        return
    frames, fps = v8.decode_video(path)
    require(fps == 30, path)
    timing = dict(input_frames=len(frames), fps=fps)
    if a == ORACLE:
        # FFmpeg fps rounds the setpts timestamps to output ticks, dropping
        # colliding frames. Map each nominal tick back to that same output tick.
        idx = np.minimum((np.arange(scene.config.num_frames) * 20 + 10) // 21, len(frames) - 1)
        frames = frames[idx]
        timing.update(resampled_frames=len(frames), source_indices=idx.tolist(),
                      inverse="nearest output tick round(i * 20/21), clamped, no re-encoding")
    # rm_rows also computes diagnostic metrics. Supply a constant dummy and
    # discard these metrics so the blind detector never sees the true payload.
    raw = rm_rows(frames, fps, scene.config, np.zeros(32, dtype=np.uint8), requested=(m,))[m]
    info = {k: v for k, v in raw.items() if k in ("score", "decoded_hex", "global_p", "object_p",
                                                 "selected_branch", "raw_channel_llrs")}
    info.setdefault("selected_branch", "global")
    info["timing"] = timing
    finish(scene, m, a, clip, info)


def speed(scene, m, a):
    expected = inputs()[1][scene.id]["scores"][m][SPEED]
    path = ROOT / expected["input"]["path"]
    require(v8.fingerprint(path) == expected["input"], path)
    render_mark(scene, m, a, path)
    if a == SPEED:
        row = read(score_path(scene, m, a))
        require(row["decoded_hex"] == expected["decoded_hex"] and
                row["decision_score"] == decision_score(expected["score"]), (scene.id, m, row, expected["score"]))


def diagnostic():
    with ThreadPoolExecutor(2) as pool:
        for a in (SPEED, ORACLE):
            futures = [pool.submit(speed, scene, m, a) for scene in inputs()[0] for m in RM]
            for f in futures:
                f.result()


NLM = "nlmeans_strong_crf28"
PIP = "pip_overlay_crf28"
GEO = ("hflip_crf28", "rot180_crf28", "rot90_crf28", PIP)
FILTERS = {
    GEO[0]: "hflip", GEO[1]: "hflip,vflip", GEO[2]: "transpose=1",
    PIP: ("scale=896:504:flags=lanczos,pad=1280:720:192:108:color=0x303030,"
          "drawbox=x=212:y=128:w=152:h=68:color=0xDF542A:t=fill,"
          "drawbox=x=192:y=564:w=896:h=48:color=0x101010:t=fill"),
    NLM: "nlmeans=s=8:p=5:r=9",
    # Zero selects automatic temporal strengths (15,12) in FFmpeg 9.1.
    "hqdn3d_spatial_crf28": "hqdn3d=10:8:0.000001:0.000001",
    "hqdn3d_literal_crf28": "hqdn3d=10:8:0:0",
    "gblur_unsharp_crf28": "gblur=sigma=1.8,unsharp=5:5:1.2:5:5:0.5",
    "bilateral_crf28": "bilateral=sigmaS=4:sigmaR=0.08:planes=7",
    "hevc_crf30": "", "vp9_crf34": "",
}


def encoding(a):
    vf = "format=yuv444p" + ("," + FILTERS[a] if FILTERS[a] else "")
    params = ["libx264", "-preset", "medium", "-crf", "28"]
    if a == "hevc_crf30":
        params = ["libx265", "-preset", "fast", "-crf", "30", "-tag:v", "hvc1",
                  "-x265-params", "pools=2:frame-threads=2:log-level=error"]
    if a == "vp9_crf34":
        params = ["libvpx-vp9", "-b:v", "0", "-crf", "34", "-deadline", "realtime", "-cpu-used", "4"]
    return ["-an", "-vf", vf, "-c:v", *params, "-pix_fmt", "yuv420p", "-threads", "3"]


def encode(scene, m, a):
    src = master(scene.id, m)
    path = directory(scene, m) / (a + ".mp4")
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = path.with_suffix(".json")
    pending = path.with_suffix(".pending.mp4")
    args = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-filter_threads", "3", "-threads", "2",
            "-i", str(src.relative_to(ROOT)), *encoding(a), str(pending.relative_to(ROOT))]
    if meta.exists() and path.exists():
        old = read(meta)
        require(old["argv"] == args and old["master"] == v8.fingerprint(src)
                and old["input"] == v8.fingerprint(path), meta)
        return old
    t = time.monotonic()
    subprocess.run(args, check=True, timeout=300)
    elapsed = time.monotonic() - t
    pending.replace(path)
    row = dict(master=v8.fingerprint(src), input=v8.fingerprint(path), argv=args,
               filter=encoding(a)[2], encode_seconds=elapsed)
    save(meta, row)
    print("encoded", scene.slug, m, a, round(elapsed, 2), flush=True)
    return row


def sample(path, n):
    info = v8.video_info(path)
    require(info["nb_frames"] == n and info["fps"] == 30, (path, info))
    indices = np.rint(np.linspace(0, n - 1, 16)).astype(int)
    return sample_frames(path, info, indices)


def mse(x, y):
    diff = x.astype(np.float32) - y
    return float(np.mean(np.square(diff, out=diff), dtype=np.float64))


def psnr(x, y):
    return 10 * math.log10(255**2 / mse(x, y))


def benchmark():
    scene, m = inputs()[0][0], "unified"
    n = scene.config.num_frames
    trial = encode(scene, m, NLM)
    baseline = inputs()[1][scene.id]["scores"][m]["crf28"]["input"]
    require(v8.fingerprint(ROOT / baseline["path"]) == baseline, baseline)
    ref = sample(master(scene.id, m), n)
    control = psnr(ref, sample(ROOT / baseline["path"], n))
    treated = psnr(ref, sample(ROOT / trial["input"]["path"], n))
    result = dict(scene=scene.id, method=m, frames=n, nlmeans=trial, control=baseline,
                  control_psnr_db=control, nlmeans_psnr_db=treated, change_db=treated - control)
    print(result, flush=True)
    save(OUT / "nlmeans_benchmark_v9.json", result)


def nlmeans_batch():
    require((OUT / "nlmeans_benchmark_v9.json").exists(), "Benchmark required")
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(encode, s, m, NLM) for s in inputs()[0] for m in TH]
        for f in jobs:
            f.result()


def ready(methods, wait, available_only=False):
    pending = [(s, m, a) for s in inputs()[0] for a in FILTERS for m in methods
               if not available_only or (directory(s, m) / (a + ".json")).is_file()]
    last = time.monotonic()
    while pending:
        for s, m, a in pending.copy():
            meta = directory(s, m) / (a + ".json")
            if not meta.exists():
                continue
            pending.remove((s, m, a))
            path = meta.with_suffix(".mp4")
            clip = read(meta)["input"]
            require(clip == v8.fingerprint(path), path)
            cached = score_path(s, m, a)
            if not cached.exists() or read(cached)["input"] != clip:
                yield s, m, a, path
            last = time.monotonic()
        if pending:
            require(wait and time.monotonic() - last < 600, f"Missing inputs: {len(pending)}")
            time.sleep(2)


def rm_batch(wait=False):
    with ThreadPoolExecutor(2) as pool:
        futures = []
        for task in ready(RM, wait):
            if len(futures) >= 2:
                futures.pop(0).result()
            futures.append(pool.submit(render_mark, *task))
        for f in futures:
            f.result()


def neural_batch(wait=False, methods=NN, available_only=False):
    import torch

    torch.set_num_threads(2)
    require(torch.backends.mps.is_available(), "MPS unavailable")
    for m in methods:
        model = None
        ckpt = v8.fingerprint(ROOT / "ckpts" / v8.MODEL_CHECKPOINTS[m])
        with torch.inference_mode():
            for scene, method, a, path in ready((m,), wait, available_only):
                require(inputs()[1][scene.id]["embeddings"][m]["checkpoint"] == ckpt, ckpt)
                if model is None:
                    model, device = v8.load_neural_model(m, ROOT / "ckpts", "mps")
                frames, fps = v8.decode_video(path)
                require(fps == 30 and len(frames) == scene.config.num_frames, path)
                logits, distinct = v8.neural_logits(model, frames, device)
                del frames
                soft = v8.combine_repetition(logits, v8.KEY)
                score = v8.repetition_score(logits, v8.KEY)
                finish(scene, m, a, v8.fingerprint(path),
                       dict(score=score, decoded_hex=v8.bits_to_bytes(soft > 0).hex(),
                            unique_frames=distinct, device=device, checkpoint=ckpt,
                            raw_logits=logits.tolist(), soft_scores=soft.tolist()))
        del model
        torch.mps.empty_cache()


def hqdn_probe():
    """Does a different preceding frame change the exact same final frame?"""
    rng = np.random.default_rng(9)
    final = rng.integers(96, 128, (3, 128, 128), dtype=np.uint8)
    checks = {}
    for a in ("hqdn3d_spatial_crf28", "hqdn3d_literal_crf28"):
        args = ["ffmpeg", "-nostdin", "-v", "verbose", "-f", "rawvideo", "-s", "128x128",
                "-pix_fmt", "yuv444p", "-i", "pipe:0", "-vf", FILTERS[a], "-pix_fmt", "yuv444p",
                "-f", "rawvideo", "pipe:1"]
        def last(previous):
            r = subprocess.run(args, input=previous.tobytes() + final.tobytes(),
                               capture_output=True, check=True)
            require(len(r.stdout) == 2 * final.size, a)
            log = re.search(r"ls:\S+ cs:\S+ lt:\S+ ct:\S+", r.stderr.decode()).group()
            return np.frombuffer(r.stdout[-final.size:], dtype=np.uint8), log
        one, effective = last(final - 4)
        two, _ = last(final + 4)
        changes = int(np.count_nonzero(one != two))
        require((changes == 0) == (a == "hqdn3d_spatial_crf28"), (a, changes))
        checks[a] = dict(requested=FILTERS[a], effective=effective, changed_final_samples=changes,
                         samples=final.size, test="same final yuv444p frame after -4 vs +4 previous frame")
    return checks


def geometry(a, ref, output):
    from PIL import Image

    if a == PIP:
        patches = {"border": (output[:, 20:80, 40:120], (48, 48, 48)),
                   "badge": (output[:, 140:180, 230:330], (223, 84, 42)),
                   "subtitle": (output[:, 575:600, 220:1060], (16, 16, 16))}
        colors = {k: x.mean(axis=(0, 1, 2)).tolist() for k, (x, rgb) in patches.items()}
        require(all(np.max(np.abs(np.array(colors[k]) - rgb)) < 8 for k, (_, rgb) in patches.items()), colors)
        center = output[:, 108:564, 192:1088]
        resized = np.stack([np.asarray(Image.fromarray(f).resize((896, 504), Image.Resampling.LANCZOS))
                            for f in ref])[:, :456]
        # Omit the badge band when verifying the scaled image.
        good = mse(center[:, 95:], resized[:, 95:])
        bad = mse(center[:, 95:], ref[:, 203:564, 192:1088])
        extra = dict(sampled_rgb=colors, inner_rect_xywh=[192, 108, 896, 504])
    else:
        expected = {GEO[0]: ref[:, :, ::-1], GEO[1]: ref[:, ::-1, ::-1],
                    GEO[2]: np.rot90(ref, -1, axes=(1, 2))}[a]
        alt = np.rot90(ref, 1, axes=(1, 2)) if a == GEO[2] else ref
        good, bad = mse(output, expected), mse(output, alt)
        extra = dict(alternative="counterclockwise" if a == GEO[2] else "identity")
    require(good < bad, (a, good, bad))
    return dict(verified=True, transform=FILTERS[a], expected_rgb_mse=good,
                alternative_rgb_mse=bad, **extra)


def probe(path):
    fields = "stream=width,height,avg_frame_rate,nb_frames,pix_fmt,codec_name,codec_tag_string,bit_rate,duration"
    result = json.loads(cmd("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            fields, "-of", "json", str(path)))["streams"][0]
    result["nb_frames"] = int(result["nb_frames"])
    result["bit_rate"] = int(result["bit_rate"])
    result["bytes"] = path.stat().st_size
    require(result["bit_rate"] > 0 and result["avg_frame_rate"] == "30/1" and
            result["pix_fmt"] == "yuv420p", path)
    return result


def measure(scene, m, a, ref, indices):
    dest = directory(scene, m) / "quality" / (a + ".json")
    if a == SPEED:
        item = inputs()[1][scene.id]["scores"][m][a]["input"]
    else:
        item = read(directory(scene, m) / (a + ".json"))["input"]
    path = ROOT / item["path"]
    require(v8.fingerprint(path) == item, path)
    if dest.exists() and read(dest)["input"] == item:
        return read(dest)
    info = probe(path)
    size = (720, 1280) if a == GEO[2] else (1280, 720)
    codec = {"hevc_crf30": "hevc", "vp9_crf34": "vp9"}.get(a, "h264")
    require((info["width"], info["height"]) == size and info["codec_name"] == codec, path)
    require(a != "hevc_crf30" or info["codec_tag_string"] == "hvc1", path)
    n = scene.config.num_frames
    if a == SPEED:
        require(abs(info["nb_frames"] - n / 1.05) <= 1, path)
        actual = np.minimum((indices * 20 + 10) // 21, info["nb_frames"] - 1)
    else:
        require(info["nb_frames"] == n, path)
        actual = indices
    frames = sample_frames(path, info, actual)
    row = dict(input=item, video=info, master_indices=indices.tolist(), attack_indices=actual.tolist())
    if a in GEO:
        row.update(psnr_db="N/A (geometric)", geometry=geometry(a, ref, frames))
    else:
        row.update(psnr_db=psnr(ref, frames))
    save(dest, row)
    return row


def quality_batch(wait=False):
    for scene in inputs()[0]:
        for m in TH:
            n = scene.config.num_frames
            indices = np.rint(np.linspace(0, n - 1, 16)).astype(int)
            ref = None
            for a in list(FILTERS) + ([SPEED] if m in RM else []):
                if a != SPEED and not (directory(scene, m) / (a + ".json")).exists():
                    if wait:
                        continue
                    raise FileNotFoundError((scene.id, m, a))
                q = directory(scene, m) / "quality" / (a + ".json")
                if q.exists():
                    cached = read(q)
                    if cached["input"] == v8.fingerprint(ROOT / cached["input"]["path"]):
                        continue
                if ref is None:
                    ref = sample(master(scene.id, m), n)
                measure(scene, m, a, ref, indices)
            print("measured", scene.slug, m, flush=True)


def audit_row(scene, m, a):
    from rendermark.codec import decode_payload_symbols
    from score_rendermark_v8 import normalized_global_llrs

    row = read(score_path(scene, m, a))
    require((row["scene"], row["method"], row["attack"]) == (scene.id, m, a), row["input"])
    if m in NN:
        raw = np.array(row["raw_logits"])
        soft = v8.combine_repetition(raw, v8.KEY)
        require(np.array_equal(soft, row["soft_scores"]) and
                abs(v8.repetition_score(raw, v8.KEY) - row["score"]) < 1e-12 and
                row["checkpoint"] == inputs()[1][scene.id]["embeddings"][m]["checkpoint"], row["input"])
        decoded = soft > 0
    else:
        raw = np.array(row["raw_channel_llrs"])
        require(raw.shape == (64,) and np.isfinite(raw).all(), row["input"])
        if row["selected_branch"] == "global":
            raw = normalized_global_llrs(raw)
        decoded, _ = decode_payload_symbols(raw, v8.KEY)
    score = decision_score(row["score"])
    pred = score > TH[m]
    require((row["threshold"], row["decision_score"], row["detected"]) == (TH[m], score, pred), a)
    truth = inputs()[1][scene.id]["payload_hex"]
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(truth), dtype=np.uint8))
    acc = float(np.mean(bits == decoded))
    require(v8.bits_to_bytes(decoded).hex() == row["decoded_hex"] and row["payload_hex"] == truth
            and row["post_ecc_bit_accuracy"] == acc and row["exact"] == (acc == 1)
            and row["verified_exact"] == (acc == 1 and pred), row["input"])
    if a in (SPEED, ORACLE):
        expected = inputs()[1][scene.id]["scores"][m][SPEED]
        require(row["input"] == expected["input"], row["input"])
        if a == SPEED:
            require(score == decision_score(expected["score"]) and row["decoded_hex"] == expected["decoded_hex"], a)
        else:
            ix = row["timing"]["source_indices"]
            require(ix == [min(round(i / 1.05), row["timing"]["input_frames"] - 1)
                           for i in range(scene.config.num_frames)], ix)
        vf = v8.v7.attack_spec(scene, "crf28")["filter"] + ",setpts=PTS/1.05,fps=30"
        spec = dict(master=v8.fingerprint(master(scene.id, m)), input=expected["input"], filter=vf,
                    source="Frozen Stage 7 MP4 verified against Stage 8B SHA-256",
                    encoder_args=["-c:v", "libx264", "-preset", "medium", "-crf", "28",
                                  "-pix_fmt", "yuv420p", "-threads", "3"])
    else:
        spec = encode(scene, m, a)
        control = inputs()[1][scene.id]["scores"][m]["crf28"]["input"]
        require(spec["input"]["sha256"] != control["sha256"], ("Unchanged CRF28", scene.id, m, a))
        spec["control_crf28"] = control
    q = read(directory(scene, m) / "quality" / ((SPEED if a == ORACLE else a) + ".json"))
    require(q["input"] == row["input"] == spec["input"] == v8.fingerprint(ROOT / row["input"]["path"]), a)
    require(spec["master"]["sha256"] != row["input"]["sha256"] and len(q["attack_indices"]) == 16, a)
    if a in GEO:
        require(q["psnr_db"] == "N/A (geometric)" and q["geometry"]["verified"], a)
    else:
        require(math.isfinite(q["psnr_db"]), a)
    return {**row, **spec, **q}


def rates(rows):
    require(len(rows) == 6 and {r["scene"] for r in rows} == set(IDS), "Incomplete group")
    d = dict(n=len(rows), post_ecc_bit_accuracy=sum(r["post_ecc_bit_accuracy"] for r in rows) / len(rows),
             mean_kbps=sum(r["video"]["bit_rate"] for r in rows) / (1000 * len(rows)))
    for k in ("exact", "detected", "verified_exact"):
        d[k] = sum(r[k] for r in rows)
        d[k + "_rate"] = d[k] / len(rows)
    d["mean_psnr_db"] = ("N/A (geometric)" if rows[0]["attack"] in GEO else
                         sum(r["psnr_db"] for r in rows) / len(rows))
    return d


def group(rows, attacks, methods):
    return {a: {m: rates([r for r in rows if r["method"] == m and r["attack"] == a])
                for m in methods} for a in attacks}


def paired(rows):
    lookup = {(r["scene"], r["attack"], r["method"]): r["verified_exact"] for r in rows}
    result = {}
    for a in FILTERS:
        failed = [k for k in IDS if not any(lookup[k, a, m] for m in NN)]
        result[a] = dict(both_neural_failed=failed,
                         unified_survived=[k for k in failed if lookup[k, a, "unified"]],
                         legacy_survived=[k for k in failed if lookup[k, a, "legacy"]])
    return result


def storage():
    files = [p for p in OUT.rglob("*") if p.is_file()]
    videos = [p for p in files if p.suffix == ".mp4"]
    return dict(files=len(files), logical_bytes=sum(p.stat().st_size for p in files),
                allocated_KiB=int(cmd("du", "-sk", str(OUT)).split()[0]),
                attack_files=len(videos), attack_bytes=sum(p.stat().st_size for p in videos))


def report():
    scenes, frozen, calibration = inputs()
    results = [audit_row(s, m, a) for s in scenes for m in TH for a in FILTERS]
    speeds = [audit_row(s, m, a) for s in scenes for m in RM for a in (SPEED, ORACLE)]
    require(len(set(r["input"]["path"] for r in results)) == len(FILTERS) * 24, "Repeated path")
    summary, timing = group(results, FILTERS, TH), group(speeds, (SPEED, ORACLE), RM)
    require(all(timing[SPEED][m]["detected"] == timing[SPEED][m]["exact"] == 0 for m in RM), SPEED)
    require(all(r["video"]["nb_frames"] == r["timing"]["input_frames"] for r in speeds), SPEED)
    require(all(len({r["input"]["sha256"] for r in results if r["scene"] == k and r["method"] == m})
                == len(FILTERS) for k in IDS for m in TH), "Duplicate attack within one master")
    data = dict(protocol=dict(reference=v8.fingerprint(REF), script=v8.fingerprint(ROOT / SCRIPT),
                              rule="round(score,12) > threshold, fixed Stage 8B wrong-key calibration",
                              neural="Keyed 8x repetition, sum demasked logits after inverse permutation, >0",
                              rendermark="Stage 8B rm_rows with dummy zeros, TBCC and blind pilots unchanged",
                              quality="RGB24 pooled pixel MSE at 16 evenly spaced nominal frames vs own marked master. Speed PSNR uses known tick alignment.",
                              oracle="Known speed and duration, nearest tick on frozen accelerated frames, unchanged 30 fps"),
                scenes=[dict(scene=k, engine=frozen[k]["engine"], bucket=frozen[k]["bucket"],
                             route=frozen[k]["route"]["mode"], payload_hex=frozen[k]["payload_hex"]) for k in IDS],
                calibration=calibration, thresholds=TH, methods=v8.LABELS, filters=FILTERS,
                inventory=v8.fingerprint(ENV), vae=read(ENV)["vae_regen_crf28"],
                offline=True, ffmpeg_version=read(ENV)["ffmpeg"]["version"],
                benchmark=read(OUT / "nlmeans_benchmark_v9.json"), hqdn3d_probe=hqdn_probe(),
                summary=summary, paired=paired(results), records=results,
                speed_diagnostic=dict(summary=timing, records=speeds),
                validation=dict(attack_cells=len(results), speed_cells=len(speeds), checked_masters=24,
                                geometric_checks=sum(r["attack"] in GEO for r in results),
                                checks="Unique complete grid, video and master SHA-256, finite values, geometry, ECC re-decode, decisions, speed baseline parity"))
    require(not list(OUT.rglob("*.pending.mp4")), "Pending encode")
    require(len(list(OUT.rglob("*.mp4"))) == len(results), "Video count mismatch")
    require(len(list(OUT.glob("shots/*/*/scores/*.json"))) == len(results) + len(speeds),
            "Unexpected or missing score checkpoints")
    for _ in range(6):
        data["disk"] = storage()
        save(OUT / "pilot_results_v9.json", data)
        (OUT / "pilot_summary_v9.md").write_text(markdown(data))
        if storage() == data["disk"]:
            break
    require(storage() == data["disk"], "Disk measurement did not converge")
    print(data["validation"], data["disk"])


def markdown(data):
    summary = data["summary"]
    timing = data["speed_diagnostic"]["summary"]
    trial = data["benchmark"]
    disk = data["disk"]
    spatial = data["hqdn3d_probe"]["hqdn3d_spatial_crf28"]
    literal = data["hqdn3d_probe"]["hqdn3d_literal_crf28"]
    paired_cases = data["paired"]
    failed = sum(len(v["both_neural_failed"]) for v in paired_cases.values())
    wins = {m: sum(len(v[m + "_survived"]) for v in paired_cases.values()) for m in RM}
    shared = [f"| {a} | {len(v['both_neural_failed'])}/6 | {len(v['unified_survived'])} | "
              f"{len(v['legacy_survived'])} |" for a, v in paired_cases.items() if v["both_neural_failed"]]
    oracle_counts = " and ".join(f"{timing[ORACLE][m]['verified_exact']}/6 for {m}" for m in RM)
    lines = [
        "# Stage 9 · Offline watermark pilot",
        "",
        "Six fixed scenes (three HTML, three Manim), four matched 32-bit payload methods. "
        "Each cell gives **post-ECC bit accuracy · exact 32-bit recovery · detection · detected and exact**. "
        "Counts are out of six. Accuracy pools 192 decoded bits per cell.",
        "",
        "| Attack | Unified v7 | Legacy Global | VideoSeal ECC | PixelSeal ECC |",
        "|---|---|---|---|---|",
    ]

    def cell(d):
        return (f"{d['post_ecc_bit_accuracy']:.1%} · {d['exact']}/6 · "
                f"{d['detected']}/6 · **{d['verified_exact']}/6**")

    for a, group_data in summary.items():
        lines.append(f"| {a} | " + " | ".join(cell(group_data[m]) for m in TH) + " |")
    lines += [
        "",
        "The literal hqdn3d control includes temporal filtering. Compare the spatial and literal rows separately. "
        "These six preselected scenes give pilot evidence only.",
        "",
        f"Both neural methods failed verified recovery on {failed} of {len(FILTERS)*len(IDS)} matched scene–attack pairs. "
        f"Of those pairs, Unified recovered {wins['unified']} and Legacy recovered {wins['legacy']}. "
        "The full records identify each scene. Counts reuse scenes across attacks.",
        "",
        "| Attack with simultaneous failures | Neither neural method verified | Unified successes among those | Legacy successes among those |",
        "|---|---:|---:|---:|",
        *shared,
        "",
        "## Known 1.05× speed · upper bound",
        "",
        "| Method and input | Bit accuracy | Exact | Detected | Detected and exact |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in RM:
        for a in (SPEED, ORACLE):
            d = timing[a][m]
            lines.append(f"| {m} / {a} | {d['post_ecc_bit_accuracy']:.2%} | {d['exact']}/6 | "
                         f"{d['detected']}/6 | {d['verified_exact']}/6 |")
    lines += [
        "",
        "All 12 frozen accelerated MP4 hashes, raw baseline decodes and rounded scores match Stage 8B. "
        "The oracle restores the nominal frame count at 30 fps by copying accelerated frame round(i / 1.05) "
        "at nominal frame i, clamped at the last frame. It uses no reference pixels or extra compression.",
        "",
        f"At the known ratio, verified recovery reaches {oracle_counts}. A narrow blind speed search is worth testing. "
        "It must choose speed without payload feedback and recalibrate wrong-key maxima over the search grid.",
        "",
        "## Realized distortion",
        "",
        "Mean of clip PSNR values in dB against each method’s own marked master, then mean video kb/s. "
        "Each clip pools squared RGB errors on 16 evenly spaced frames. "
        "Geometric clips use orientation or layout checks in place of unaligned PSNR.",
        "",
        "| Attack | Unified v7 | Legacy Global | VideoSeal ECC | PixelSeal ECC |",
        "|---|---:|---:|---:|---:|",
    ]
    for a, group_data in summary.items():
        def quality(d):
            ps = "N/A (geometric)" if a in GEO else f"{d['mean_psnr_db']:.2f}"
            return f"{ps} / {d['mean_kbps']:.1f}"
        lines.append(f"| {a} | " + " | ".join(quality(group_data[m]) for m in TH) + " |")
    lines += [
        "",
        f"All {data['validation']['geometric_checks']} geometric outputs passed decoded pixel checks. The 24 clockwise rotations are 720×1280. "
        "PiP uses an 896×504 inset with a 152×68 badge and an 896×48 subtitle bar. "
        "All other outputs are 1280×720. HEVC uses libx265 fast CRF 30 with hvc1. "
        "VP9 uses libvpx-vp9 realtime CRF 34, zero target bitrate and cpu-used 4.",
        "",
        "## Controls and reproducibility",
        "",
        f"- The 165-frame Unified W0052 trial took {trial['nlmeans']['encode_seconds']:.2f} s "
        f"with nlmeans=s=8:p=5:r=9. PSNR moved from {trial['control_psnr_db']:.2f} dB for CRF 28 alone "
        f"to {trial['nlmeans_psnr_db']:.2f} dB ({trial['change_db']:+.2f} dB).",
        "- FFmpeg 9.1 maps hqdn3d=10:8:0:0 to temporal strengths 15 and 12. "
        f"With the same second frame and different first frames, {literal['changed_final_samples']:,} of "
        f"{literal['samples']:,} output samples differed. Using 0.000001 for both temporal strengths "
        f"reduced this to {spatial['changed_final_samples']}. Both settings were tested on all clips.",
        "- Scores use the frozen Stage 8B 1% wrong-key calibration. Strict detection requires "
        "round(score, 12) > threshold. The pilot does not estimate a new false positive rate.",
        "- " + " · ".join(f"{m} {v:.12f}" for m, v in TH.items()),
        "- Local VideoSeal and PixelSeal checkpoints were verified before MPS inference. "
        "The caches also contain CLIP and AlexNet. " + data["vae"],
        f"- {len(data['records'])} attack cells and 24 speed evaluations passed hash, decoding and decision checks.",
        "- The frozen object extractor raised intermittent NumPy matmul warnings. Its finite-score checks passed, "
        "and all recorded logits, channel evidence and scores passed the final finite-value and decode audits.",
        f"- Output footprint including checkpoints and reports is {disk['allocated_KiB']/1024:.2f} MiB allocated "
        f"({disk['logical_bytes']:,} logical bytes). The {disk['attack_files']} MP4s total "
        f"{disk['attack_bytes']/2**20:.2f} MiB. Frozen inputs are outside this directory.",
        "",
        "Run the following from the repository root to resume or audit.",
        "",
        "    .venv/bin/python -B experiments/run_stage9_pilot_v9.py",
        "    .venv/bin/python -B experiments/run_stage9_pilot_v9.py --phase report",
        "",
        "[Full records](pilot_results_v9.json) · [Environment](env_inventory_v9.json) · "
        "[Implementation](../run_stage9_pilot_v9.py)",
    ]
    return "\n".join(lines) + "\n"


def ordinary():
    for s in inputs()[0]:
        for a in FILTERS:
            if a != NLM:
                for m in TH:
                    encode(s, m, a)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("all", "inventory", "encode", "speed", "rm", "neural",
                                       "quality", "report"), default="all")
    p.add_argument("--method", choices=NN)
    p.add_argument("--available-only", action="store_true")
    args = p.parse_args()
    phase = args.phase
    target = GPU if phase == "neural" else PY
    if Path(sys.prefix).resolve() != (ROOT / target).parents[1].resolve():
        os.execv(target, [target, "-B", SCRIPT, *sys.argv[1:]])
    if phase in ("inventory", "all"):
        inventory()
        if phase == "inventory":
            return
    require(ENV.exists() and not read(ENV)["vae_or_esrgan_candidates"], "Run inventory first")
    for k in IDS:
        for m in TH:
            master(k, m)
    if phase in ("all", "encode"):
        print(hqdn_probe())
        benchmark()
        with ThreadPoolExecutor(2) as pool:
            tasks = [pool.submit(f) for f in (ordinary, nlmeans_batch)]
            for task in tasks:
                task.result()
    if phase in ("all", "speed"):
        diagnostic()
    if phase == "all":
        with ThreadPoolExecutor(2) as pool:
            gpu = pool.submit(subprocess.run, [GPU, "-B", SCRIPT, "--phase", "neural"], check=True)
            quality = pool.submit(quality_batch)
            rm_batch()
            quality.result()
            gpu.result()
    if phase == "rm":
        rm_batch()
    if phase == "neural":
        neural_batch(methods=(args.method,) if args.method else NN, available_only=args.available_only)
    if phase == "quality":
        quality_batch(args.available_only)
    if phase in ("report", "all"):
        report()


if __name__ == "__main__":
    main()
