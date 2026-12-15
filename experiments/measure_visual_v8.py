"""Pixel and video metrics against the frozen and clock-matched RGB references."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from eval_visual_suite_v7 import (
    LearnedMetrics, _fast_flicker, _sample_dt_lab, backdrop_proxy, flat_mask, pixel_metrics,
    reference_masks, sample_indices, temporal_lpips, vmaf_score,
)
from run_p0_fairness_v8 import (
    CELLS, METHODS, clean_master, factorial_output, fingerprint, frozen_master, local_master, v7,
)
from benchmark_io import decode_video, log, write_json


class LocalLPIPS(LearnedMetrics):
    """Reuse Stage 7 sampling and normalization without loading the semantic model."""

    def __init__(self, device):
        import lpips
        import torch

        torch.set_num_threads(2)
        alexnet = Path(torch.hub.get_dir()) / "checkpoints/alexnet-owt-7be5be79.pth"
        if not alexnet.is_file():
            raise FileNotFoundError(f"Existing LPIPS trunk required at {alexnet}")
        self.device = ("mps" if torch.backends.mps.is_available() else "cpu") if device == "auto" else device
        self.lpips = lpips.LPIPS(net="alex").eval().to(self.device)
        self.provenance = {"device": self.device, "trunk": fingerprint(alexnet),
                           "torch": str(torch.__version__), "lpips": "AlexNet, weights v0.1"}


def reference_context(scene, source, metrics):
    clean, fps = decode_video(source)
    spatial, temporal = sample_indices(len(clean))
    spatial_masks = tuple(flat_mask(clean[i]) for i in spatial)
    stable, static_flat, bg = reference_masks(clean, scene)
    bg_scope = "static dark/backdrop interior" if bg.any() else "quiet edge proxy"
    if not bg.any():
        bg = backdrop_proxy(clean)
    c_i, c_t = metrics.lpips_inputs(clean, spatial, temporal)
    return dict(clean=clean, fps=fps, spatial=spatial, temporal=temporal,
                spatial_masks=spatial_masks, masks=(stable, static_flat, bg),
                clean_flicker=(_fast_flicker(clean, stable) if stable.any() else None, _fast_flicker(clean)),
                bg_scope=bg_scope, clean_bg_dt=_sample_dt_lab(clean, bg), c_i=c_i,
                c_tlp=metrics.distances(c_t[1:], c_t[:-1]))


def measure_pair(source, marked_path, dest, context, metrics):
    if dest.is_file():
        return
    import cv2

    c = context
    clean = c["clean"]
    marked, fps = decode_video(marked_path)
    if fps != c["fps"] or marked.shape != clean.shape:
        raise ValueError(f"Unaligned RGB master: {marked_path}")
    row = pixel_metrics(clean, marked, c["spatial"], c["spatial_masks"], c["masks"],
                        c["clean_flicker"], c["bg_scope"], c["clean_bg_dt"])
    m_i, m_t = metrics.lpips_inputs(marked, c["spatial"], c["temporal"])
    rgb_l1 = sum(cv2.norm(a, b, cv2.NORM_L1) for a, b in zip(clean, marked))
    rgb_max = max(cv2.norm(a, b, cv2.NORM_INF) for a, b in zip(clean, marked))
    fg_mask = (~c["masks"][0]).astype(np.uint8)
    edges_l1 = sum(cv2.norm(clean[i], marked[i], cv2.NORM_L1, fg_mask) for i in c["spatial"]) if fg_mask.any() else None
    row.update(native_rgb_mae=float(rgb_l1 / clean.size), native_rgb_max=float(rgb_max),
               dynamic_region_rgb_mae=float(edges_l1 / (fg_mask.sum() * 3 * len(c["spatial"])))
               if edges_l1 is not None else None,
               lpips=float(metrics.distances(m_i, c["c_i"]).mean(dtype=np.float64)),
               tlp=temporal_lpips(metrics.distances(m_t[1:], m_t[:-1]), c["c_tlp"]),
               one_minus_vbench_flicker=1 - row["vbench_flicker"] if row["vbench_flicker"] is not None else None,
               frame_count=len(clean), fps=fps, spatial_samples=c["spatial"].tolist(),
               temporal_lpips_frames=c["temporal"].tolist(),
               flat_support_pixels=[int(mask.sum()) for mask in c["spatial_masks"]],
               clean_master=fingerprint(source), marked_master=fingerprint(marked_path), lpips_provenance=metrics.provenance)
    del marked
    row["vmaf"], row["libvmaf_version"] = vmaf_score(marked_path, source, dest.with_name(f"vmaf_{dest.name}"))
    write_json(dest, row)
    log(f"{marked_path.name} {source.parent.name}/{source.name} PSNR={row['psnr_db']:.3f}")


@lru_cache(maxsize=1)
def frozen_visual():
    path = v7.OUTPUT / "visual_metrics_v7.json"
    report = v7.read_json(path)
    return {(r["scene"], r["method"]): r for r in report["rows"]}, fingerprint(path), report["provenance"]


def use_frozen_visual(scene, method, source, master, dest):
    """Reuse hash-verified Stage 7 metrics, adding native RGB residuals from disk."""
    import cv2

    rows, report_source, provenance = frozen_visual()
    row = rows[scene.id, method]
    clean_sig, marked_sig = fingerprint(source), fingerprint(master)
    if (clean_sig["sha256"], marked_sig["sha256"]) != (
        row["clean_master_sha256"], row["marked_master_sha256"]
    ):
        return False
    clean, fps = decode_video(source)
    marked, marked_fps = decode_video(master)
    if fps != marked_fps or clean.shape != marked.shape:
        raise ValueError("Frozen metric masters must remain frame-aligned")
    rgb_mae = sum(cv2.norm(a, b, cv2.NORM_L1) for a, b in zip(clean, marked)) / clean.size
    rgb_max = max(cv2.norm(a, b, cv2.NORM_INF) for a, b in zip(clean, marked))
    field_set = {"clip_i", "clip_temp", "clip_temp_clean", "clip_temp_delta"}
    result = {k: v for k, v in row.items() if k not in field_set}
    flicker = row["vbench_flicker"]
    result.update(native_rgb_mae=float(rgb_mae), native_rgb_max=float(rgb_max),
                  one_minus_vbench_flicker=1 - flicker if flicker is not None else None,
                  clean_master=clean_sig, marked_master=marked_sig, dynamic_region_rgb_mae=None,
                  visual_score_source=report_source, lpips_provenance=provenance)
    write_json(dest, result)
    log(f"{scene.id} {method} hash-verified metrics + native RGB residual")
    return True


def visual_phase(output, scenes, device, *, factorial=False):
    metrics = None
    for scene in scenes:
        scene_output = factorial_output(output, scene) if factorial else output
        folder = scene.folder(scene_output)
        nominal = clean_master(scene)
        if factorial:
            clock = local_master(scene_output, scene, "clean_ch1_only")
            same_path = local_master(scene_output, scene, "clean_nominal_path_control")
            extra = ("clean_ch1_only", "clean_nominal_path_control")
            by_reference = [(nominal, "nominal", (*CELLS, *extra)),
                            (clock, "clock_matched", tuple(c for c in CELLS if c.endswith("_on"))),
                            (same_path, "clock_matched", tuple(c for c in CELLS if c.endswith("_off")))]
        else:
            by_reference = [(nominal, "nominal", METHODS)]
        tag = "factorial_visual" if factorial else "visual"
        for ref, label, methods in by_reference:
            pending = []
            for method in methods:
                dest = folder / tag / label / f"{method}.json"
                master = (frozen_master(scene, method) if not factorial and method in ("unified", "legacy")
                          else local_master(scene_output, scene, method))
                if master.is_file() and ref.is_file() and not dest.is_file():
                    if not factorial and method in ("unified", "legacy"):
                        if use_frozen_visual(scene, method, ref, master, dest):
                            continue
                    if factorial and label == "clock_matched" and method.endswith("_off"):
                        control = v7.read_json(folder / tag / "nominal/clean_nominal_path_control.json")
                        original = folder / tag / "nominal" / f"{method}.json"
                        if control["native_rgb_max"] == 0 and original.is_file():
                            write_json(dest, dict(v7.read_json(original), clean_master=fingerprint(ref),
                                                identical_reference=fingerprint(nominal)))
                            continue
                    pending.append((master, dest))
            if pending:
                if metrics is None:
                    metrics = LocalLPIPS(device)
                context = reference_context(scene, ref, metrics)
                for master, dest in pending:
                    measure_pair(ref, master, dest, context, metrics)
                del context
