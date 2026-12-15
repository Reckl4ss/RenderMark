"""Objective Stage 7 metrics on aligned, native lossless RGB masters."""

from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
from importlib import metadata
from pathlib import Path
import subprocess

import numpy as np
from scipy.ndimage import binary_propagation, minimum_filter, maximum_filter

from rendermark.metrics import compute_ssim
from run_stage7_full_v7 import METHODS, OUTPUT, ROOT, read_json, scene_catalog
from benchmark_io import decode_video, log, video_info, write_json


CLIP_MODEL = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
VMAF_MODEL = "vmaf_v0.6.1"
METRICS = (
    ("psnr_db", "PSNR dB ↑"), ("ssim", "SSIM ↑"), ("flat_var_mean", "FlatVar mean ↓"),
    ("flat_var_median", "FlatVar median ↓"), ("mean_delta_e", "Mean ΔE ↓"),
    ("flat_delta_e", "Flat ΔE ↓"), ("flat_dt_lab", "Flat dtLab ↓"),
    ("bg_max_abs_diff", "BG max abs ↓"), ("bg_dt_lab", "BG dtLab ↓"),
    ("vmaf", "VMAF ↑"), ("lpips", "LPIPS ↓"), ("tlp", "tLP ↓"),
    ("vbench_flicker", "VBench-Flicker ↑"), ("vbench_abs_delta", "|Flicker Δ| ↓"),
    ("vbench_full_frame", "Full-frame Flicker ↑"), ("vbench_full_frame_delta", "Full-frame Flicker Δ"),
    ("clip_i", "CLIP-I ↑"), ("clip_temp", "CLIP-Temp ↑"),
    ("clip_temp_delta", "CLIP-Temp Δ"),
)


def vmaf_score(marked, clean, log_path):
    """Pool all aligned frames with the pinned default libvmaf model."""
    marked, clean, log_path = (Path(p).resolve() for p in (marked, clean, log_path))
    source, target = video_info(clean), video_info(marked)
    fields = ("width", "height", "fps", "nb_frames")
    if any(source[field] != target[field] for field in fields):
        raise ValueError("VMAF requires aligned clips with equal geometry and timing")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not log_path.stem.replace("_", "").replace("-", "").isalnum() or log_path.suffix != ".json":
        raise ValueError("Use an alphanumeric VMAF log filename ending in .json")
    # Set the pixel format and timestamps on both streams explicitly.
    graph = ("[0:v]format=yuv420p,setpts=PTS-STARTPTS[dist];"
             "[1:v]format=yuv420p,setpts=PTS-STARTPTS[ref];"
             f"[dist][ref]libvmaf=model=version={VMAF_MODEL}:n_threads=2:n_subsample=1:"
             f"log_fmt=json:log_path={log_path.name}:shortest=1:repeatlast=0")
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-filter_complex_threads", "1", "-threads", "2", "-i", str(marked),
                    "-threads", "2", "-i", str(clean), "-lavfi", graph, "-an", "-f", "null", "-"],
                   cwd=log_path.parent, check=True)
    result = read_json(log_path)
    if len(result["frames"]) != source["nb_frames"]:
        raise ValueError(f"VMAF frame count mismatch at {log_path}")
    return float(result["pooled_metrics"]["vmaf"]["mean"]), result["version"]


def vbench_flicker(frames, mask=None):
    """VBench's RGB MAE formula on all pixels or an explicitly fixed static region."""
    if len(frames) < 2:
        raise ValueError("Flicker requires at least two frames")
    if mask is not None and (mask.shape != frames.shape[1:3] or not mask.any()):
        raise ValueError("Flicker mask must have nonempty support in the frame")
    total = 0.
    for a, b in zip(frames[:-1], frames[1:]):
        diff = np.abs(a.astype(np.int16) - b)
        total += float(diff.sum() if mask is None else diff[mask].sum())
    pixels = frames.shape[1] * frames.shape[2] if mask is None else np.count_nonzero(mask)
    return 1. - total / (255. * (len(frames) - 1) * pixels * frames.shape[-1])


def temporal_lpips(marked, clean):
    """Mean absolute difference of aligned adjacent-frame LPIPS distances."""
    marked, clean = np.asarray(marked), np.asarray(clean)
    if marked.shape != clean.shape or marked.ndim != 1 or not len(marked):
        raise ValueError("Expected equal nonempty per-pair LPIPS distance vectors")
    return float(np.mean(np.abs(marked - clean)))


def sample_indices(frame_count):
    spatial = np.rint(np.linspace(0, frame_count - 1, min(16, frame_count))).astype(int)
    pairs = min(30, frame_count - 1)
    first = (frame_count - pairs - 1) // 2
    temporal = np.arange(first, first + pairs + 1)
    return spatial, temporal


def packed_rgb(frame):
    return (frame[..., 0].astype(np.uint32) << 16) | (frame[..., 1].astype(np.uint32) << 8) | frame[..., 2]


def flat_mask(frame):
    codes = packed_rgb(frame)
    return minimum_filter(codes, size=19) == maximum_filter(codes, size=19)


def _pick(mask, limit=4096):
    points = np.flatnonzero(mask)
    if len(points) > limit:
        points = points[np.linspace(0, len(points) - 1, limit, dtype=int)]
    return points


def reference_masks(clean, scene):
    """Use the same clean-defined static, flat and backdrop masks for all methods."""
    import cv2

    first = clean[0]
    stable = np.ones(first.shape[:2], dtype=bool)
    for frame in clean[1:]:
        stable &= cv2.inRange(cv2.absdiff(frame, first), (0, 0, 0), (0, 0, 0)) != 0
    static_flat = stable & flat_mask(first)
    codes = packed_rgb(first)
    if scene.engine == "Manim":
        backdrop_codes = [int(scene.shot.example.background[1:], 16)]
    else:
        border = np.concatenate((codes[0], codes[-1], codes[:, 0], codes[:, -1]))
        values, counts = np.unique(border, return_counts=True)
        backdrop_codes = values[counts >= .05 * len(border)]
    seeds = np.zeros_like(stable)
    seeds[[0, -1], :] = True
    seeds[:, [0, -1]] = True
    backdrop = np.zeros_like(stable)
    for code in backdrop_codes:
        match = codes == code
        backdrop |= binary_propagation(seeds & match, mask=match)
    luma = first @ np.array([.299, .587, .114], dtype=np.float32)
    bg = static_flat & (backdrop | (luma < 65))
    return stable, static_flat, bg


def backdrop_proxy(clean):
    """Pick the quietest clean edge samples when an exact-static backdrop is absent."""
    import cv2

    low = clean[0].copy()
    high = clean[0].copy()
    for frame in clean[1:]:
        cv2.min(low, frame, dst=low)
        cv2.max(high, frame, dst=high)
    h, w = low.shape[:2]
    border = np.zeros((h, w), dtype=bool)
    border[:max(1, h // 20)] = True
    border[-max(1, h // 20):] = True
    border[:, :max(1, w // 20)] = True
    border[:, -max(1, w // 20):] = True
    points = np.flatnonzero(border)
    spans = (high - low).max(axis=2).ravel()[points]
    order = np.argsort(spans, kind="stable")[:4096]
    proxy = np.zeros_like(border)
    proxy.ravel()[points[order]] = True
    return proxy


def _lab(rgb):
    import cv2

    return cv2.cvtColor(rgb.astype(np.float32) * (1. / 255.), cv2.COLOR_RGB2LAB)


def _sample_dt_lab(frames, mask):
    points = _pick(mask)
    if not len(points):
        return None
    # Batch all adjacent pairs in one conversion. OpenCV's range is L=[0,100].
    rgb = frames.reshape(len(frames), -1, 3)[:, points]
    lab = _lab(rgb)
    return float(np.linalg.norm(np.diff(lab, axis=0), axis=-1).mean())


def background_metrics(clean, marked, mask, scope, clean_bg_dt):
    import cv2

    cv_mask = mask.astype(np.uint8)
    maximum = max(cv2.norm(a, b, cv2.NORM_INF, cv_mask) for a, b in zip(clean, marked))
    dt_lab = _sample_dt_lab(marked, mask)
    return {"bg_scope": scope, "bg_pixels": int(mask.sum()), "bg_max_abs_diff": int(maximum),
            "bg_dt_lab": dt_lab, "bg_dt_lab_clean": clean_bg_dt, "bg_dt_lab_delta": dt_lab - clean_bg_dt}


def pixel_metrics(clean, marked, spatial, spatial_masks, masks, clean_flicker, bg_scope, clean_bg_dt):
    import cv2

    if clean.shape != marked.shape:
        raise ValueError("Pixel metrics require aligned RGB masters")
    stable, static_flat, bg = masks
    squared = sum(cv2.norm(a, b, cv2.NORM_L2SQR) for a, b in zip(clean, marked))
    psnr = 10. * np.log10(255. ** 2 / (squared / clean.size)) if squared else 99.
    lab_all, lab_flat, flat_var = [], [], []
    for i, flat in zip(spatial, spatial_masks):
        c, w = clean[i], marked[i]
        d = np.linalg.norm(_lab(c) - _lab(w), axis=-1)
        lab_all.append(float(d.mean(dtype=np.float64)))
        if flat.any():
            lab_flat.append(float(d[flat].mean(dtype=np.float64)))
            y = w @ np.array([.299, .587, .114], dtype=np.float64)
            variance = cv2.blur(y * y, (5, 5)) - cv2.blur(y, (5, 5)) ** 2
            flat_var.append(float(np.maximum(variance[flat] - 1e-8, 0.).mean()))
    static = _fast_flicker(marked, stable) if stable.any() else None
    full = _fast_flicker(marked)
    signed_delta = None if static is None else static - clean_flicker[0]
    return {
        "psnr_db": float(psnr), "ssim": compute_ssim(clean[spatial], marked[spatial], len(spatial)),
        "flat_var_mean": float(np.mean(flat_var)) if flat_var else None,
        "flat_var_median": float(np.median(flat_var)) if flat_var else None,
        "mean_delta_e": float(np.mean(lab_all)), "flat_delta_e": float(np.mean(lab_flat)) if lab_flat else None,
        "flat_dt_lab": _sample_dt_lab(marked, static_flat),
        **background_metrics(clean, marked, bg, bg_scope, clean_bg_dt),
        "vbench_flicker": static, "vbench_clean": clean_flicker[0],
        "vbench_delta": signed_delta, "vbench_abs_delta": abs(signed_delta) if signed_delta is not None else None,
        "vbench_full_frame": full, "vbench_full_frame_clean": clean_flicker[1],
        "vbench_full_frame_delta": full - clean_flicker[1],
        "static_pixels": int(stable.sum()), "static_flat_pixels": int(static_flat.sum()),
        "flat_var_sample_count": len(flat_var),
    }


def _fast_flicker(frames, mask=None):
    import cv2

    cv_mask = None if mask is None else mask.astype(np.uint8)
    total = sum(cv2.norm(a, b, cv2.NORM_L1, cv_mask) for a, b in zip(frames[:-1], frames[1:]))
    pixels = frames.shape[1] * frames.shape[2] if mask is None else int(mask.sum())
    return 1. - total / (255. * (len(frames) - 1) * pixels * frames.shape[-1])


class LearnedMetrics:
    def __init__(self, device):
        import lpips
        import torch
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        from transformers import CLIPImageProcessorFast, CLIPModel

        torch.set_num_threads(2)
        self.device = ("mps" if torch.backends.mps.is_available() else "cpu") if device == "auto" else device
        filenames = ("config.json", "preprocessor_config.json", "pytorch_model.bin")
        initial_cache = {}
        for name in filenames:
            try:
                hf_hub_download(CLIP_MODEL, name, revision=CLIP_REVISION, local_files_only=True)
                initial_cache[name] = "cached"
            except LocalEntryNotFoundError:
                initial_cache[name] = "downloaded"
        if "downloaded" in initial_cache.values():
            for name in filenames:
                hf_hub_download(CLIP_MODEL, name, revision=CLIP_REVISION)
        self.clip = CLIPModel.from_pretrained(CLIP_MODEL, revision=CLIP_REVISION, local_files_only=True,
                                              use_safetensors=False).eval().to(self.device)
        self.processor = CLIPImageProcessorFast.from_pretrained(CLIP_MODEL, revision=CLIP_REVISION,
                                                                 local_files_only=True)
        alexnet = Path(torch.hub.get_dir()) / "checkpoints/alexnet-owt-7be5be79.pth"
        alexnet_status = "cached" if alexnet.is_file() else "downloaded"
        self.lpips = lpips.LPIPS(net="alex").eval().to(self.device)
        self.provenance = {
            "clip_model": CLIP_MODEL, "clip_revision": CLIP_REVISION, "clip_initial_cache": initial_cache,
            "lpips_trunk": "AlexNet IMAGENET1K_V1 alexnet-owt-7be5be79.pth",
            "lpips_calibration": "lpips/weights/v0.1/alex.pth", "lpips_alexnet_cache": alexnet_status,
            "infer_device": self.device,
            "packages": {name: metadata.version(name) for name in ("torch", "torchvision", "transformers", "lpips")},
        }

    def embeddings(self, frames):
        import torch

        batches = []
        with torch.inference_mode():
            for start in range(0, len(frames), 16):
                inputs = self.processor(images=list(frames[start:start + 16].copy()), return_tensors="pt")
                features = self.clip.get_image_features(pixel_values=inputs["pixel_values"].to(self.device))
                batches.append(torch.nn.functional.normalize(features, dim=-1).cpu().numpy())
        return np.concatenate(batches)

    @staticmethod
    def lpips_inputs(frames, spatial, temporal):
        import cv2

        idx = np.union1d(spatial, temporal)
        h, w = frames.shape[1:3]
        size = (round(w * 224 / min(h, w)), round(h * 224 / min(h, w)))
        scaled = np.stack([cv2.resize(frames[i], size, interpolation=cv2.INTER_AREA) for i in idx])
        return scaled[np.searchsorted(idx, spatial)], scaled[np.searchsorted(idx, temporal)]

    def distances(self, a, b):
        import torch

        scores = []
        with torch.inference_mode():
            for start in range(0, len(a), 12):
                x, y = (torch.from_numpy(np.ascontiguousarray(arr[start:start + 12])).to(self.device)
                        .permute(0, 3, 1, 2).float().div(127.5).sub(1.) for arr in (a, b))
                scores.append(self.lpips(x, y).flatten().cpu().numpy())
        return np.concatenate(scores)


def _clip_temp(embeddings):
    return float(np.mean(np.sum(embeddings[1:] * embeddings[:-1], axis=1), dtype=np.float64))


def measure_scene(output, scene, metrics, methods):
    clean_path = scene.master(output, "clean")
    folder = scene.folder(output) / "visual"
    missing = [method for method in methods if not (folder / f"{method}.json").is_file()]
    route = scene.folder(output) / "routing.json"
    ready = [method for method in missing if scene.master(output, method).is_file() and
             (method != "unified" or (route.is_file() and
              read_json(route).get("coverage_method") == "visible_paint_raster"))]
    if not ready:
        return

    # Some Cairo fallback masters are symlinks to the frozen Stage 5.1 RGB
    # input. Pixel-identical inputs share the same metric values.
    available = {scene.master(output, method).resolve(): method for method in METHODS
                 if (folder / f"{method}.json").is_file()}
    for method in tuple(ready):
        source = available.get(scene.master(output, method).resolve())
        if source is not None:
            _copy_identical_metrics(folder, scene, output, method, source)
            ready.remove(method)
    if not ready:
        return
    clean, fps = decode_video(clean_path)
    spatial, temporal = sample_indices(len(clean))
    spatial_masks = [flat_mask(clean[i]) for i in spatial]
    stable, static_flat, bg = reference_masks(clean, scene)
    bg_scope = "static dark/backdrop interior" if bg.any() else "quiet edge proxy"
    if not bg.any():
        bg = backdrop_proxy(clean)
    clean_bg_dt = _sample_dt_lab(clean, bg)
    clean_flicker = (_fast_flicker(clean, stable) if stable.any() else None, _fast_flicker(clean))
    clean_embed = metrics.embeddings(clean)
    clean_lp_i, clean_lp_t = metrics.lpips_inputs(clean, spatial, temporal)
    clean_tlp = metrics.distances(clean_lp_t[1:], clean_lp_t[:-1])
    clean_temp = _clip_temp(clean_embed)
    for method in ready:
        marked_path = scene.master(output, method)
        source = available.get(marked_path.resolve())
        if source is not None:
            _copy_identical_metrics(folder, scene, output, method, source)
            continue
        marked, marked_fps = decode_video(marked_path)
        if marked_fps != fps or clean.shape != marked.shape:
            raise ValueError(f"Unaligned RGB masters for {scene.id}/{method}")
        record = pixel_metrics(clean, marked, spatial, spatial_masks, (stable, static_flat, bg),
                               clean_flicker, bg_scope, clean_bg_dt)
        mark_embed = metrics.embeddings(marked)
        mark_lp_i, mark_lp_t = metrics.lpips_inputs(marked, spatial, temporal)
        clip_temp = _clip_temp(mark_embed)
        record.update(
            clip_i=float(np.mean(np.sum(mark_embed[spatial] * clean_embed[spatial], axis=1), dtype=np.float64)),
            clip_temp=clip_temp, clip_temp_clean=clean_temp, clip_temp_delta=clip_temp - clean_temp,
            lpips=float(metrics.distances(mark_lp_i, clean_lp_i).mean(dtype=np.float64)),
            tlp=temporal_lpips(metrics.distances(mark_lp_t[1:], mark_lp_t[:-1]), clean_tlp),
        )
        del marked
        record["vmaf"], record["libvmaf_version"] = vmaf_score(marked_path, clean_path, folder / f"vmaf_{method}.json")
        write_json(folder / f"{method}.json", dict(record, scene=scene.id, engine=scene.engine, bucket=scene.bucket,
                   method=method, frame_count=len(clean), fps=fps, spatial_samples=spatial.tolist(),
                   temporal_lpips_frames=temporal.tolist(), clean_master=str(clean_path), marked_master=str(marked_path)))
        available[marked_path.resolve()] = method
        log(f"{scene.id} {method} PSNR={record['psnr_db']:.3f} VMAF={record['vmaf']:.3f}")


def _copy_identical_metrics(folder, scene, output, method, source):
    record = read_json(folder / f"{source}.json")
    record.update(method=method, marked_master=str(scene.master(output, method)), identical_master_metrics=source)
    write_json(folder / f"{method}.json", record)
    log(f"{scene.id} {method} reused identical RGB input from {source}")


def _aggregate(rows):
    return {method: {key: {"mean": float(np.mean(values)) if values else None, "n": len(values)}
                     for key, _ in METRICS for values in
                     [[r[key] for r in rows if r["method"] == method and r[key] is not None]]}
            for method in METHODS}


@lru_cache(maxsize=160)
def _file_sha256(path, size, modified_ns):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_metrics(output):
    scenes = scene_catalog()
    rows = [read_json(path) for scene in scenes for method in METHODS
            for path in [scene.folder(output) / "visual" / f"{method}.json"] if path.is_file()]
    for row in rows:
        for label in ("clean", "marked"):
            recorded = Path(row[f"{label}_master"])
            path = recorded.resolve()
            stat = path.stat()
            row[f"{label}_master_sha256"] = _file_sha256(path, stat.st_size, stat.st_mtime_ns)
            if recorded.is_relative_to(ROOT):
                row[f"{label}_master"] = str(recorded.relative_to(ROOT))
    groups = {"All 30 scenes": _aggregate(rows)}
    for engine in ("Probe 2 HTML", "Manim"):
        groups[engine] = _aggregate([r for r in rows if r["engine"] == engine])
    for engine, bucket in dict.fromkeys((s.engine, s.bucket) for s in scenes):
        groups[f"{engine} · {bucket}"] = _aggregate([r for r in rows if r["engine"] == engine and r["bucket"] == bucket])
    provenance = output / "shots/visual_provenance.json"
    result = {"coverage": len(rows), "expected": len(scenes) * len(METHODS), "groups": groups, "rows": rows,
              "provenance": read_json(provenance) if provenance.is_file() else None}
    write_json(output / "visual_metrics_v7.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--method", action="append", choices=METHODS)
    parser.add_argument("--scene", action="append")
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if not args.collect_only:
        import cv2

        cv2.setNumThreads(1)
        metrics = LearnedMetrics(args.device)
        provenance = dict(metrics.provenance, ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                          vmaf_model=VMAF_MODEL, opencv=cv2.__version__)
        prefetch = output / "shots/models.log"
        if prefetch.is_file():
            fetch = prefetch.read_text()
            provenance["stage7_initial_prefetch"] = {
                "clip_files_downloaded": [line.rsplit("/", 1)[-1] for line in fetch.splitlines()
                                          if line.startswith("downloaded ")],
                "alexnet_downloaded": "Downloading:" in fetch and "alexnet-owt-7be5be79.pth" in fetch,
            }
        write_json(output / "shots/visual_provenance.json", provenance)
        for scene in scene_catalog():
            if not args.scene or scene.id in args.scene:
                measure_scene(output, scene, metrics, args.method or METHODS)
    result = collect_metrics(output)
    log(f"Visual coverage {result['coverage']}/{result['expected']}")


if __name__ == "__main__":
    main()
