"""Regenerate benchmark clips with SD-VAE on CUDA.

Mirrors `stress_attacks_v9.py::VAE` and `run_stress_killer_v9.py::attack_batch('vae')`
on an NVIDIA GPU (RTX 4090 D) so all 6 scenes x 7 methods use one uniform CUDA pipeline.
"""
import hashlib
import json
import math
import subprocess
import argparse
import time
from pathlib import Path

import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_rgb24(path: Path, n_frames: int) -> np.ndarray:
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-noautorotate",
        "-i", str(path),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    arr = np.frombuffer(raw, dtype=np.uint8)
    expected = n_frames * 720 * 1280 * 3
    if arr.size != expected:
        raise ValueError(f"{path}: expected {expected} bytes, got {arr.size}")
    return arr.reshape((n_frames, 720, 1280, 3)).copy()


def encode_crf28(frames: np.ndarray, dest: Path) -> tuple[list[str], float]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    pending = dest.with_suffix(".pending.mp4")
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-filter_threads", "3",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "1280x720",
        "-framerate", "30", "-i", "-",
        "-an", "-vf", "format=yuv444p", "-c:v", "libx264", "-preset", "medium",
        "-crf", "28", "-pix_fmt", "yuv420p", "-threads", "3", str(pending),
    ]
    t0 = time.monotonic()
    subprocess.run(
        cmd,
        input=memoryview(np.ascontiguousarray(frames)).cast("B"),
        check=True,
        timeout=600,
    )
    pending.replace(dest)
    return cmd, time.monotonic() - t0


def psnr_db(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    return 99.0 if mse == 0.0 else float(10.0 * math.log10((255.0 ** 2) / mse))


def rgb_from_tensor(x: "torch.Tensor") -> np.ndarray:
    arr = x.float().permute(0, 2, 3, 1).cpu().numpy()
    if not np.isfinite(arr).all():
        raise FloatingPointError("non-finite VAE output")
    return np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing manifest.json, masters/ and ckpts/")
    root = parser.parse_args().root
    import torch
    from diffusers import AutoencoderKL
    manifest = json.loads((root / "manifest.json").read_text())
    ckpt_dir = root / "ckpts"
    masters_dir = root / "masters"
    out_dir = root / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_ver = subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
    gpu_name = torch.cuda.get_device_name(0)
    import diffusers as _diffusers

    print(
        f"[cloud_vae] GPU={gpu_name} torch={torch.__version__} "
        f"diffusers={_diffusers.__version__} ffmpeg={ffmpeg_ver}",
        flush=True,
    )

    model = (
        AutoencoderKL.from_pretrained(
            ckpt_dir,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=torch.float16,
        )
        .eval()
        .to("cuda", memory_format=torch.channels_last)
    )

    # Deduplicate identical (scene_idx, master_sha256) work items (e.g. symlinked F unified==legacy)
    cache_done: dict[tuple[int, str], dict] = {}
    t_all = time.monotonic()

    for idx, job in enumerate(manifest["jobs"], start=1):
        slug = job["slug"]
        method = job["method"]
        scene_idx = job["scene_idx"]
        n_frames = job["num_frames"]
        seed_base = 990000 + 1000 * scene_idx
        master_file = masters_dir / job["master_filename"]
        master_sha = job["master_sha256"]

        job_dir = out_dir / slug / method
        meta_path = job_dir / "cloud_vae_meta.json"
        mp4_clean = job_dir / "vae_regen_crf28.mp4"
        mp4_noisy = job_dir / "vae_regen_n01_crf28.mp4"

        if meta_path.exists() and mp4_clean.exists() and mp4_noisy.exists():
            prev = json.loads(meta_path.read_text())
            if prev.get("master_sha256") == master_sha:
                print(f"[{idx:02d}/{len(manifest['jobs'])}] SKIP cached {slug} {method}", flush=True)
                cache_done[(scene_idx, master_sha)] = prev
                continue

        dedup_key = (scene_idx, master_sha)
        if dedup_key in cache_done:
            src_meta = cache_done[dedup_key]
            src_dir = out_dir / src_meta["slug"] / src_meta["method"]
            job_dir.mkdir(parents=True, exist_ok=True)
            mp4_clean.write_bytes((src_dir / "vae_regen_crf28.mp4").read_bytes())
            mp4_noisy.write_bytes((src_dir / "vae_regen_n01_crf28.mp4").read_bytes())
            cloned = dict(src_meta)
            cloned["slug"] = slug
            cloned["method"] = method
            cloned["deduplicated_from"] = f"{src_meta['slug']}/{src_meta['method']}"
            meta_path.write_text(json.dumps(cloned, indent=2) + "\n")
            print(f"[{idx:02d}/{len(manifest['jobs'])}] CLONE byte-identical {slug} {method}", flush=True)
            continue

        actual_sha = sha256_file(master_file)
        if actual_sha != master_sha:
            raise ValueError(f"Master hash mismatch for {master_file}: {actual_sha} != {master_sha}")

        frames = decode_rgb24(master_file, n_frames)
        out_clean = np.empty_like(frames)
        out_noisy = np.empty_like(frames)

        t0 = time.monotonic()
        with torch.inference_mode():
            for i in range(n_frames):
                x = (
                    torch.from_numpy(frames[i : i + 1].copy())
                    .permute(0, 3, 1, 2)
                    .to("cuda", dtype=torch.float16, memory_format=torch.channels_last)
                    / 255.0
                ) * 2.0 - 1.0
                z = model.encode(x).latent_dist.mode()
                noise = torch.randn(
                    z.shape, generator=torch.Generator().manual_seed(seed_base + i)
                ).to(device=z.device, dtype=z.dtype)
                dec0 = model.decode(z).sample * 0.5 + 0.5
                dec1 = model.decode(z + noise * 0.10).sample * 0.5 + 0.5
                out_clean[i] = rgb_from_tensor(dec0)[0]
                out_noisy[i] = rgb_from_tensor(dec1)[0]
            torch.cuda.synchronize()
        vae_elapsed = time.monotonic() - t0

        psnr0 = psnr_db(frames[::12], out_clean[::12])
        psnr1 = psnr_db(frames[::12], out_noisy[::12])

        cmd0, enc0 = encode_crf28(out_clean, mp4_clean)
        cmd1, enc1 = encode_crf28(out_noisy, mp4_noisy)

        rec = {
            "slug": slug,
            "scene": job["scene"],
            "method": method,
            "scene_idx": scene_idx,
            "num_frames": n_frames,
            "seed_base": seed_base,
            "master_sha256": master_sha,
            "vae_elapsed_s": vae_elapsed,
            "vae_regen_crf28_before_codec_db": psnr0,
            "vae_regen_n01_crf28_before_codec_db": psnr1,
            "vae_regen_crf28_encode_s": enc0,
            "vae_regen_n01_crf28_encode_s": enc1,
            "vae_regen_crf28_sha256": sha256_file(mp4_clean),
            "vae_regen_n01_crf28_sha256": sha256_file(mp4_noisy),
            "vae_regen_crf28_argv": cmd0,
            "vae_regen_n01_crf28_argv": cmd1,
            "execution_host": {
                "gpu": gpu_name,
                "torch": torch.__version__,
                "diffusers": _diffusers.__version__,
                "ffmpeg": ffmpeg_ver,
                "precision": "fp16",
                "device": "cuda",
            },
        }
        meta_path.write_text(json.dumps(rec, indent=2) + "\n")
        cache_done[dedup_key] = rec
        print(
            f"[{idx:02d}/{len(manifest['jobs'])}] DONE {slug} {method} "
            f"vae={vae_elapsed:.1f}s ({vae_elapsed/n_frames:.3f}s/f) "
            f"psnr0={psnr0:.2f}dB psnr1={psnr1:.2f}dB",
            flush=True,
        )

    print(f"[cloud_vae] ALL COMPLETE in {time.monotonic() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
