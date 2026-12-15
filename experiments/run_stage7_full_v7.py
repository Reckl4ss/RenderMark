"""Run the resumable 30-scene Stage 7 benchmark against frozen RGB masters."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys

# Keep BLAS, FFmpeg and the concurrent clip jobs within the laptop's core budget.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np

from rendermark.baseline_videoseal import derive_binary_message
from rendermark.codec import bits_to_bytes, derive_payload_bits
from rendermark.hybrid_v7 import (
    extract_and_decode_hybrid_v7, global_key_scores, render_cairo_hybrid,
    render_html_hybrid, score_hybrid_keys,
)
from rendermark.metrics import compute_roc_auc_and_tpr_at_fpr
from rendermark.multibit_extractor import decode_extracted_features, extract_multibit_features
from rendermark.object_modulator_v6 import rgb_master_writer
from rendermark.packet import select_adaptive_ch2_betas
from benchmark_io import ManimShot
from deflicker import apply_global_offset, global_deflicker_offsets, score_summary
from benchmark_io import (
    ASSETS, ATTACKS as STANDARD_ATTACKS, KEY, ROOT, attack_spec, decode_video, detect_neural,
    ffmpeg, load_index, load_neural_model, log, make_attack, selection, validate_master,
    video_info, write_json,
)
from samples.manim.catalog import SCENES

OUTPUT = ROOT / "outputs_v7_full"
PROBE2 = ROOT / "outputs_v4b_probe2"
MANIM = ROOT / "outputs_v5_manim"
NEW_ATTACKS = ("adaptive_global_deflicker", "crf28_deflicker_crop10_480p",
               "local_temporal_smooth", "crf28_speed_105")
ATTACKS = (*STANDARD_ATTACKS, *NEW_ATTACKS)
METHODS = ("unified", "legacy", "videoseal", "pixelseal")
NEURAL_METHODS = METHODS[2:]
WRONG_KEYS = tuple(f"rendermark-v7-benchmark-wrong-{i:03d}" for i in range(100))
MANIM_PYTHON = ROOT / ".venv_manim/bin/python"
GPU_PYTHON = ROOT / ".venv_gpu/bin/python"


def read_json(path):
    return json.loads(path.read_text())


@dataclass(frozen=True)
class Scene:
    engine: str
    bucket: str
    shot: object

    @property
    def id(self):
        return self.shot.id

    @property
    def slug(self):
        return self.shot.slug

    @property
    def duration_s(self):
        return self.shot.duration_s

    @property
    def config(self):
        return self.shot.config

    @property
    def payload(self):
        return derive_payload_bits(f"{KEY}::msg::{self.id}", 32)

    @property
    def frozen_folder(self):
        return (MANIM if self.engine == "Manim" else PROBE2) / "shots" / self.slug

    @property
    def legacy_folder(self):
        revised = MANIM / "v5_1/shots" / self.slug
        if self.engine == "Manim" and (revised / "rendermark_v3_master.mp4").is_file():
            return revised
        return self.frozen_folder

    def folder(self, output):
        return output / "shots" / self.slug

    def master(self, output, method):
        if method == "unified":
            return self.folder(output) / "unified_master.mp4"
        if method == "legacy":
            return self.legacy_folder / "rendermark_v3_master.mp4"
        return self.frozen_folder / f"{method}_master.mp4"


def scene_catalog():
    return [Scene("Probe 2 HTML", bucket, shot) for bucket, shot in selection(load_index(ASSETS))] + [
        Scene("Manim", example.bucket, ManimShot(example)) for example in SCENES
    ]


def clean_cohort():
    members = [(f"probe2/{shot.slug}", ASSETS / shot.mp4_path, "Probe 2 HTML")
               for shot in load_index(ASSETS).values() if shot.status == "ok"]
    for example in SCENES:
        folder = MANIM / "shots" / example.id
        members.append((f"manim/{example.id}/master", folder / "clean_master.mp4", "Manim"))
        members.extend((f"manim/{example.id}/{attack}", folder / "attacks/clean" / f"{attack}.mp4", "Manim")
                       for attack in STANDARD_ATTACKS)
    if len(members) != 269 or len({path for _, path, _ in members}) != 269:
        raise ValueError("Expected 269 distinct clean clips")
    for _, path, _ in members:
        if not path.is_file():
            raise FileNotFoundError(path)
    return members


@lru_cache(maxsize=1)
def frozen_reports():
    probe = read_json(PROBE2 / "probe2_eval_v4b2.json")
    manim = read_json(MANIM / "manim_eval_v5_1.json")
    return dict({row["shot"]: row for row in probe["shots"]},
                **{row["id"]: row for row in manim["scenes"]})


def legacy_betas(scene):
    report = frozen_reports()[scene.id]
    if scene.engine == "Manim":
        return tuple(report["render"]["rendermark_v3"]["ch2_betas"])
    return report["eff_beta_y"], report["eff_beta_c"]


def render_scene(output, scene):
    destination = scene.master(output, "unified")
    checkpoint = scene.folder(output) / "routing.json"
    if checkpoint.is_file() and destination.is_file():
        return
    if scene.engine == "Manim":
        if Path(sys.executable).parent != MANIM_PYTHON.parent:
            subprocess.run([str(MANIM_PYTHON), str(Path(__file__).resolve()), "--phase", "render",
                            "--output", str(output), "--scene", scene.id], check=True)
            return
        from samples.manim import scenes

        example = scene.shot.example
        scene_class = getattr(scenes, example.class_name)
        frozen = frozen_reports()[scene.id]["render"]
        betas = select_adaptive_ch2_betas(frozen["clean"]["frame0_mean_luma"])
        reuse = None
        if legacy_betas(scene) == betas:
            reuse = {"ch2_betas": betas, "rgb_sha256": frozen["rendermark_v3"]["rgb_sha256"],
                     "compatible_global_master": str(scene.master(output, "legacy").relative_to(ROOT))}
        route, detail = render_cairo_hybrid(
            scene_class, scene.config, scene.payload, destination, background_color=example.background,
            media_dir=scene.folder(output) / "manim_media", compatible_global=reuse)
        if detail.get("compatible_global_master"):
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.symlink_to(os.path.relpath(ROOT / detail["compatible_global_master"], destination.parent))
    else:
        route, detail = render_html_hybrid(ASSETS / scene.shot.html_path, scene.config,
                                           scene.payload, destination)
    validate_master(destination, scene.config.num_frames)
    write_json(checkpoint, dict(asdict(route), **detail, legacy_betas=legacy_betas(scene),
                                coverage_method="visible_paint_raster",
                                clean_master=str(scene.master(output, "clean").relative_to(ROOT))))
    log(f"{scene.id} {route.mode} ({route.area_A_frac:.4f}, {route.area_B_frac:.4f})")


def local_temporal_frame(frames, i, tolerance=6):
    """Smooth a pixel only when all RGB channels in its five-frame window agree."""
    current = frames[i].astype(np.int16)
    total = current.copy()
    stationary = np.ones(current.shape[:2], dtype=bool)
    for offset in (-2, -1, 1, 2):
        neighbor = frames[min(len(frames) - 1, max(0, i + offset))]
        stationary &= (np.abs(neighbor - current) <= tolerance).all(axis=2)
        total += neighbor
    return np.where(stationary[..., None], (total + 2) // 5, current).astype(np.uint8)


def _filter_master(output, scene, method, kind):
    source = scene.master(output, method)
    path = scene.folder(output) / "attacks" / method / f"{kind}_rgb_master.mp4"
    if path.is_file():
        return path
    frames, fps = decode_video(source)
    if fps != scene.config.fps or len(frames) != scene.config.num_frames:
        raise ValueError(f"Unexpected master timing at {source}")
    with rgb_master_writer(path, scene.config) as (write, _):
        if kind == "local_temporal_smooth":
            for i in range(len(frames)):
                write(local_temporal_frame(frames, i))
        else:
            means = np.stack([frames[..., i].mean(axis=(1, 2)) for i in range(3)], axis=1)
            offsets = global_deflicker_offsets(means)
            for frame, offset in zip(frames, offsets):
                write(apply_global_offset(frame, offset))
    return path


def attack_video(output, scene, method, attack):
    if attack in STANDARD_ATTACKS:
        if method == "unified" and scene.master(output, method).is_symlink():
            path = scene.legacy_folder / "attacks/rendermark_v3" / f"{attack}.mp4"
            return path, dict(attack_spec(scene, attack), video=video_info(path),
                              reused_identical_master_attack=True)
        return make_attack(output, scene, method, attack)
    dest = scene.folder(output) / "attacks" / method / f"{attack}.mp4"
    spec = attack_spec(scene, "crf28_crop10_480p" if "480p" in attack else "crf28")
    if attack == "crf28_speed_105":
        source = scene.master(output, method)
        spec["filter"] += ",setpts=PTS/1.05,fps=30"
    else:
        kind = "local_temporal_smooth" if attack == "local_temporal_smooth" else "adaptive_global_deflicker"
        source = _filter_master(output, scene, method, kind)
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        pending = dest.with_suffix(".pending.mp4")
        ffmpeg(["-threads", "2", "-i", str(source), "-an", "-vf", spec["filter"], "-c:v", "libx264",
                "-preset", "medium", "-crf", "28", "-pix_fmt", "yuv420p", "-threads", "3", str(pending)])
        pending.replace(dest)
    info = video_info(dest)
    dims = (854, 480) if "480p" in attack else (1280, 720)
    if (info["width"], info["height"], info["fps"], info["pix_fmt"]) != (*dims, 30, "yuv420p"):
        raise ValueError(f"Unexpected attack format {dest}: {info}")
    expected = spec["source_frames"] / (1.05 if attack == "crf28_speed_105" else 1.)
    if abs(info["nb_frames"] - expected) > 1:
        raise ValueError(f"Unexpected attack duration {dest}: {info}")
    return dest, dict(spec, video=info, output_duration_s=info["nb_frames"] / info["fps"],
                      temporal_filter_input=str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source))


def _score_checkpoint(output, scene, method, attack):
    return scene.folder(output) / "scores" / method / f"{attack}.json"


def _watermark_row(decoded, payload, score, wrong):
    return {"z": float(score), "bit_accuracy": float(np.mean(decoded == payload)),
            "exact": bool(np.array_equal(decoded, payload)), "payload_hex": bits_to_bytes(decoded).hex(),
            "wrong_z": [float(z) for z in wrong]}


def score_render_marks(output, scene, method, attack):
    checkpoint = _score_checkpoint(output, scene, method, attack)
    if checkpoint.is_file():
        return
    path, spec = attack_video(output, scene, method, attack)
    frames, fps = decode_video(path)
    if method == "unified":
        result, *wrong = score_hybrid_keys(frames, fps, scene.config, (KEY, *WRONG_KEYS))
        row = _watermark_row(result.decoded_bits, scene.payload, result.z_unified,
                             [item.z_unified for item in wrong])
        detail = asdict(result)
        detail.pop("decoded_bits")
        row.update(detail)
    else:
        features = extract_multibit_features(frames, fps, scene.config)
        result = decode_extracted_features(features, scene.config, KEY)
        _, _, wrong = global_key_scores(features, scene.config, WRONG_KEYS)
        row = _watermark_row(result.decoded_bits, scene.payload, result.joint_z, wrong)
        row.update(best_phase=result.best_phase)
    write_json(checkpoint, dict(row, attack=spec))
    log(f"{scene.id} {method}/{attack} z={row['z']:.3f} exact={row['exact']}")


def audit_clean(output, member):
    key, path, engine = member
    dest = output / "shots/clean_audit" / f"{key}.json"
    if dest.is_file():
        return
    frames, fps = decode_video(path)
    result = extract_and_decode_hybrid_v7(frames, fps, ManimShot(SCENES[0]).config, KEY)
    record = asdict(result)
    record.pop("decoded_bits")
    write_json(dest, dict(record, clip=key, source=str(path.relative_to(ROOT)), engine=engine,
                           frames=len(frames), fps=fps))
    log(f"clean {key} z={result.z_unified:.3f}")


def neural_phase(output, scenes, device):
    import torch

    torch.set_num_threads(2)
    for method in NEURAL_METHODS:
        tasks = [(scene, attack) for scene in scenes for attack in NEW_ATTACKS
                 if not _score_checkpoint(output, scene, method, attack).is_file()]
        if not tasks:
            continue
        model, active_device = load_neural_model(method, ROOT / "ckpts", device)
        with torch.inference_mode():
            for scene, attack in tasks:
                path, spec = attack_video(output, scene, method, attack)
                frames, _ = decode_video(path)
                payload = derive_binary_message(f"{KEY}::msg::{scene.id}", 256)
                row = detect_neural(model, frames, payload, active_device)
                del frames
                write_json(_score_checkpoint(output, scene, method, attack),
                           dict(row, attack=spec, device=active_device))
                log(f"{scene.id} {method}/{attack} BitAcc={row['bit_accuracy']:.4f}")
        del model
        if active_device == "mps":
            torch.mps.empty_cache()


def _reuse_standard(output, scene, method, attack):
    frozen_method = "rendermark_v3" if method == "legacy" else method
    row = frozen_reports()[scene.id]["methods"][frozen_method]["attacks"][attack]
    folder = scene.legacy_folder if method == "legacy" else scene.frozen_folder
    path = folder / "attacks" / frozen_method / f"{attack}.mp4"
    if not path.is_file():
        raise FileNotFoundError(path)
    if method == "legacy":
        return dict(z=row["joint_z"], bit_accuracy=row["bit_acc"], exact=row["exact_match"],
                    wrong_z=row["wrong_key_z"], best_phase=row["best_phase"],
                    reused_clip=str(path.relative_to(ROOT)))
    return dict(row, reused_clip=str(path.relative_to(ROOT)))


def _aggregate(rows, method):
    if not rows:
        return {"n": 0}
    z = [r["z"] if "z" in r else r["binomial_z"] for r in rows]
    exact = [r["exact"] if "exact" in r else r["bit_accuracy"] == 1. for r in rows]
    wrong = [score for r in rows for score in r.get("wrong_z", [])]
    auc, tpr = compute_roc_auc_and_tpr_at_fpr(z, wrong) if wrong else (None, None)
    return {"n": len(rows), "mean_bit_accuracy": float(np.mean([r["bit_accuracy"] for r in rows])),
            "exact": sum(exact), "detected_z233": sum(s > 2.33 for s in z),
            "detected_z309": sum(s > 3.09 for s in z),
            "verified_exact_z309": sum(e and s > 3.09 for e, s in zip(exact, z)),
            "mean_z": float(np.mean(z)), "auc": auc, "tpr_at_1pct_fpr": tpr, "n_wrong": len(wrong),
            "payload_bits": 32 if method in METHODS[:2] else 256}


def summarize_robustness(output, visual=None):
    rows = []
    missing = []
    background = {(r["scene"], r["method"]): r for r in visual["rows"]} if visual else {}
    for scene in scene_catalog():
        record = {"scene": scene.id, "engine": scene.engine, "bucket": scene.bucket, "methods": {}}
        route = scene.folder(output) / "routing.json"
        record["routing"] = read_json(route) if route.is_file() else None
        quality = background.get((scene.id, "unified"))
        if record["routing"] is not None and quality is not None:
            record["routing"].update(bg_max_abs_diff=quality["bg_max_abs_diff"], bg_dtLab=quality["bg_dt_lab"],
                                     bg_scope=quality.get("bg_scope"))
        for method in METHODS:
            by_attack = record["methods"][method] = {}
            for attack in ATTACKS:
                checkpoint = _score_checkpoint(output, scene, method, attack)
                if method != "unified" and attack in STANDARD_ATTACKS:
                    by_attack[attack] = _reuse_standard(output, scene, method, attack)
                elif checkpoint.is_file():
                    by_attack[attack] = read_json(checkpoint)
                else:
                    missing.append([scene.id, method, attack])
        rows.append(record)

    def aggregate(group):
        return {attack: {method: _aggregate([row["methods"][method][attack] for row in group
                                              if attack in row["methods"][method]], method)
                         for method in METHODS} for attack in ATTACKS}

    clean = []
    for name, _, _ in clean_cohort():
        checkpoint = output / "shots/clean_audit" / f"{name}.json"
        if checkpoint.is_file():
            clean.append(read_json(checkpoint))
    audit = {name: {branch: score_summary([r[f"z_{branch}"] for r in subset]) for branch in
                    ("unified", "global", "object")}
             for name, subset in (("all", clean), *((engine, [r for r in clean if r["engine"] == engine])
                                 for engine in ("Probe 2 HTML", "Manim"))) if subset}
    report = {
        "scene_count": len(rows), "attacks": list(ATTACKS), "missing": missing,
        "by_attack": aggregate(rows), "by_engine": {engine: aggregate([r for r in rows if r["engine"] == engine])
                                                    for engine in ("Probe 2 HTML", "Manim")},
        "by_route": {mode: aggregate([r for r in rows if r["routing"] and r["routing"]["mode"] == mode])
                     for mode in ("object_zero_mean", "global_adaptive")},
        "audit": audit, "clean_rows": clean, "expected_clean": 269, "scenes": rows,
    }
    write_json(output / "robustness_v7.json", report)
    return report


METHOD_LABELS = dict(zip(METHODS, ("RenderMark Unified v7", "RenderMark Legacy Global",
                                   "VideoSeal v1.0", "PixelSeal")))


def _table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows], ""]


def _value(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def _percent(value):
    return "—" if value is None else f"{100. * value:.1f}%"


def _pair(row, field):
    return f"{row[field]}/{row['n']}" if row["n"] else "—"


def render_summary(output, report, visual):
    from eval_visual_suite_v7 import METRICS

    scenes, audit = report["scenes"], report["audit"]
    measured = sum(len(attacks) for scene in scenes for attacks in scene["methods"].values())
    routes = [s for s in scenes if s["routing"] is not None]
    complete = measured == 1680 and len(report["clean_rows"]) == 269 and visual["coverage"] == 120 and len(routes) == 30
    lines = ["# Stage 7 — Unified Hybrid RenderMark", "",
             f"{'Complete' if complete else 'In progress'} · {measured}/1,680 method–scene–attack cells · "
             f"{len(report['clean_rows'])}/269 clean clips · {visual['coverage']}/120 objective quality pairs.", "",
             "## Robustness across 30 scenes", "",
             "Cells give detected at z > 3.09 / full payload correct / mean bit accuracy. Counts use the denominator "
             "in each cell. RenderMark carries 32 bits and the neural baselines carry 256 bits. "
             "Neural scores use their existing binomial z on the recovered 256-bit message.", "",
             *_table(("Attack", *METHOD_LABELS.values()), [
                 (attack, *["—" if not row["n"] else
                           f"{_pair(row, 'detected_z309')} · {_pair(row, 'exact')} · {_percent(row['mean_bit_accuracy'])}"
                           for row in stats.values()]) for attack, stats in report["by_attack"].items()
             ]),
             "RenderMark ROC metrics pool the positive scores with 100 wrong keys per clip where available. "
             "TPR uses the existing strict threshold above the 99th-percentile wrong-key score. AUC gives ties half "
             "credit. The final count in each field is exact payload recovery with z > 3.09.", "",
             *_table(("Attack", "Unified AUC / TPR@1% / verified", "Legacy AUC / TPR@1% / verified"), [
                 (attack, *[f"{_value(rows[m].get('auc'))} · {_percent(rows[m].get('tpr_at_1pct_fpr'))} · "
                             f"{_pair(rows[m], 'verified_exact_z309')}" for m in METHODS[:2]])
                 for attack, rows in report["by_attack"].items()
             ]),
             "The ten standard filters and baseline scores come from Stage 4B.2 (HTML) and Stage 5.1 (Manim). "
             "Frozen HTML legacy masters include (0.80, 0.442), (0.9628, 0.6113), and (1.00, 0.65); "
             "the exact pair per scene appears below. Manim uses the locked Stage 5.1 schedule. "
             "All four adaptive and temporal tests use each method's own RGB master. Unified always uses the "
             "same branch detector with no routing or attack metadata.", "",
             "## Render-time routing and backdrop audit", "",
             "Each of the two probes recolors eligible paint in isolation and counts pixels changing by at least "
             "eight RGB code values in any channel. Shared pixels count half for each group. The stronger of frame "
             "zero and the midpoint must have ≥6% combined coverage and ≥2.5% per group. Greedy grouping follows "
             "object identity over time; footprints can diverge from frame to frame. Object mode applies opposite "
             "(1.00, 0.65) packet shifts at nominal scene time. Source paint under luma 65 and full-screen or "
             "edge-to-edge backdrop paint remain untouched. Unequal coverage, alpha and RGB clipping can leave "
             "a nonzero RGB frame mean. Global mode uses the locked Stage 5.1 adaptive luma ramp "
             "(0.50, 0.65) to (1.00, 0.65).", "",
             *_table(("Cohort", "Object", "Global"), [
                 (cohort, sum(s["routing"]["mode"] == "object_zero_mean" for s in members),
                  sum(s["routing"]["mode"] == "global_adaptive" for s in members))
                 for cohort, members in (("Overall", routes), *((engine, [s for s in routes if s["engine"] == engine])
                                         for engine in ("Probe 2 HTML", "Manim")))
             ])]
    visual_by_scene = {(row["scene"], row["method"]): row for row in visual["rows"]}
    lines += _table(("Scene", "Mode", "Frame", "Area A", "Area B", "BG max abs", "BG dtLab",
                     "BG scope", "Legacy βY / βC"), [
        (s["scene"], s["routing"]["mode"], s["routing"]["probe_frame"], _percent(s["routing"]["area_A_frac"]),
         _percent(s["routing"]["area_B_frac"]),
         _value(visual_by_scene.get((s["scene"], "unified"), {}).get("bg_max_abs_diff"), 0),
         _value(visual_by_scene.get((s["scene"], "unified"), {}).get("bg_dt_lab"), 6),
         visual_by_scene.get((s["scene"], "unified"), {}).get("bg_scope", "—"),
         " / ".join(f"{b:g}" for b in s["routing"]["legacy_betas"])) for s in routes
    ])
    lines += ["## Sampling stride diagnostic", ""]
    diagnostic = output / "stride_diagnostic_v7.json"
    if diagnostic.is_file():
        diagnostic_rows = read_json(diagnostic)
        lines += ["Stage 6 `manim_dark_bfs` was held fixed. The 720p stride 4 branch recovered phase 0 after "
                  "both attacks, while stride 2 selected phase 95 and used substantially more time. Neither stride "
                  "decoded all 32 bits on the marked clips. The rollout uses `max(1, round(H / 190))`.", "",
                  *_table(("Input", "Attack", "Stride", "Regions", "Features s", "Object z", "Phase", "Bit accuracy",
                            "100 wrong keys >2.33 / >3.09"), [
                      (r["method"], r["attack"], r["stride"], r["regions"], _value(r["features_s"], 2),
                       _value(r["z"], 3), r["phase"], _percent(r["bit_accuracy"]),
                       f"{r['wrong_above_233']} / {r['wrong_above_309']}") for r in diagnostic_rows])]
    lines += ["## Fixed-key clean audit", "",
              "The clean audit decodes all 115 successful original Probe 2 MP4s and the 14 Manim clean RGB "
              "masters plus 140 Manim clean attacks at their native decoded frame rates. Both detector branches "
              "maximize over cyclic phase and rank the peak with a conservative +1 null count, using 32,768 "
              "global and 4,095 split-pilot object replicates. The unified p-value is "
              "`min(1, 2 × min(p_global, p_object))`, valid without independence between branches. "
              "The smallest unified p is 2/32,769. Only the displayed z clips its upper-p endpoint at "
              "`1 − 2/32,769`, so p=1 yields a finite negative z. The branch with lower p supplies the payload "
              f"(global wins ties). Bonferroni saturated at p=1 for "
              f"{sum(r['p_unified'] == 1. for r in report['clean_rows'])} clean clips. "
              "This point mass contributes to the reported z mean and SD.", "",
              *_table(("Cohort", "Branch", "N", "Mean z", "SD z", "Max z", "FPR >2.33", "FPR >3.09"), [
                  (cohort, branch, stats["n"], _value(stats["mean_z"]), _value(stats["std_z"]),
                   _value(stats["max_z"]),
                   f"{stats['above_2.33']}/{stats['n']} ({_percent(stats['fpr_2.33'])})",
                   f"{stats['above_3.09']}/{stats['n']} ({_percent(stats['fpr_3.09'])})")
                  for cohort, branches in audit.items() for branch, stats in branches.items()])]
    outliers = [r for r in report["clean_rows"] if r["z_unified"] > 2.33]
    if outliers:
        lines += ["Unified clean clips above 2.33", "",
                  *[f"- `{r['clip']}` · z={r['z_unified']:.4f} · selected {r['selected_branch']}" for r in outliers], ""]
    lines += ["## Objective video quality", "",
              "Metrics compare each method's native RGB master with the exact same clean RGB master for that "
              "scene. Tables show unweighted clip means. PSNR uses every RGB sample (99 dB for exact identity); "
              "luminance SSIM (11×11 box) and CIE76 ΔE use 16 evenly spaced frames. FlatVar gives mean and median "
              "over those frames of spatial 5×5 luma variance on clean uniform 19×19 interiors. "
              "Flat dtLab and BG dtLab use every consecutive pair on up to 4,096 deterministic samples from "
              "clean static flat interiors. BG max uses all pixels and all frames on the dark or edge-connected "
              "backdrop mask. Scenes without exact-static backdrop support use the 4,096 quietest pixels in "
              "the outer 5% of the clean frame as an edge proxy. The per-scene JSON identifies that proxy, "
              "gives the clean BG dtLab and records mask coverage. Empty static-only metrics are excluded "
              "from their respective means.", "",
              "VMAF uses the FFmpeg/libvmaf model `vmaf_v0.6.1` on all aligned frames in yuv420p. AlexNet LPIPS "
              "uses RGB resized by area to 224 pixels on the shorter side, keeping aspect ratio. LPIPS uses the "
              "same 16 samples as SSIM and tLP uses 30 consecutive pairs from the center. VBench-Flicker "
              "is 1 − adjacent RGB MAE/255 on pixels static in the clean reference; every adjacent pair is "
              "included and full-frame scores are also recorded. CLIP-I uses 16 aligned frames and CLIP-Temp "
              "uses all consecutive pairs, with the signed clean delta. Model revisions and tool versions "
              "are recorded in [visual_metrics_v7.json](visual_metrics_v7.json). "
              "[VBench temporal flickering protocol](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Huang_VBench_Comprehensive_Benchmark_CVPR_2024_supplemental.pdf), "
              "[CLIP model](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268).", ""]
    for group, by_method in visual["groups"].items():
        n = max(by_method["unified"]["psnr_db"]["n"], by_method["legacy"]["psnr_db"]["n"])
        lines += [f"### {group} ({n} scenes measured)", ""]
        for metrics in (METRICS[:9], METRICS[9:]):
            lines += _table(("Method", *(label for _, label in metrics)), [
                (METHOD_LABELS[method], *[_value(values[key]["mean"], 6 if key in {
                    "flat_var_mean", "flat_var_median", "lpips", "tlp", "vbench_flicker",
                    "vbench_abs_delta", "clip_i", "clip_temp", "clip_temp_delta"} else 4)
                    for key, _ in metrics]) for method, values in by_method.items()])
    lines += ["## Stress-test interpretation", "",
              "Local temporal smoothing uses a centered five-frame box window on pixels whose RGB channels "
              "all stay within six code values of the center across all four neighbors. It targets locally static "
              "vector carrier pixels and represents a white-box stress test. The speed attack uses "
              "`setpts=PTS/1.05,fps=30` and the default extractor with fixed 30 fps packet geometry. "
              "No speed-factor or time-warp search is used.", ""]
    object_bg = [(s["scene"], visual_by_scene[(s["scene"], "unified")]) for s in routes
                 if s["routing"]["mode"] == "object_zero_mean" and (s["scene"], "unified") in visual_by_scene
                 and visual_by_scene[(s["scene"], "unified")]["bg_max_abs_diff"] is not None]
    if object_bg:
        nonzero = [(scene, row["bg_max_abs_diff"]) for scene, row in object_bg if row["bg_max_abs_diff"]]
        lines += [f"The raster backdrop masks were exactly unchanged in {len(object_bg) - len(nonzero)}/"
                  f"{len(object_bg)} measured object-route scenes. The masks use clean RGB appearance, so "
                  "a foreground layer of matching color or a composited shadow can share that mask.", ""]
        if nonzero:
            lines += ["Nonzero mask maxima (RGB code values): " + ", ".join(
                      f"`{scene}` {delta}" for scene, delta in nonzero) + ".", ""]
        if complete:
            lines += ["In D0088 shot 05 and W0441 shot 02, some foreground paint uses exactly the same "
                      "RGB code as the backdrop. Those ambiguous pixels are included in the full reported "
                      "raster maxima.", ""]
    for attack in NEW_ATTACKS:
        lines.append(f"- `{attack}` · " + " · ".join(
            f"{METHOD_LABELS[method]} {_pair(row, 'verified_exact_z309')} verified"
            for method, row in report["by_attack"][attack].items()))
    lines += ["", "Unified branch selection by render route", ""]
    for mode in ("object_zero_mean", "global_adaptive"):
        records = [row for s in routes if s["routing"]["mode"] == mode for row in s["methods"]["unified"].values()]
        counts = [(name, sum(r["selected_branch"] == name for r in records)) for name in ("global", "object")]
        lines.append(f"- `{mode}` · {len(records)} cells · " + " · ".join(f"{name} {n}" for name, n in counts))
    lines += ["", "Unified verified exact by render route on the additional attacks", "",
              *_table(("Attack", "Object render", "Global fallback"),
                      [(attack, *[_pair(report["by_route"][mode][attack]["unified"], "verified_exact_z309")
                                  for mode in ("object_zero_mean", "global_adaptive")]) for attack in NEW_ATTACKS])]
    lines += ["", "Per-clip payload, branch, score, route and quality records are in "
              "[robustness_v7.json](robustness_v7.json) and [visual_metrics_v7.json](visual_metrics_v7.json).", ""]
    (output / "stage7_summary_v7.md").write_text("\n".join(lines))


def _parallel(items, callback, jobs):
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for _ in pool.map(callback, items):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all", "render", "scores", "audit", "neural", "summarize"),
                        default="all")
    parser.add_argument("--scene", action="append")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    scenes = [scene for scene in scene_catalog() if not args.scene or scene.id in args.scene]
    if args.scene and set(args.scene) != {scene.id for scene in scenes}:
        parser.error("Unknown scene identifier")
    if args.phase in ("all", "render"):
        _parallel(scenes, lambda scene: render_scene(output, scene), args.jobs)
    if args.phase in ("all", "scores"):
        # Group each scene/method's transforms so shared deflicker data is published only once.
        def score_group(task):
            scene, method, attacks = task
            for attack in attacks:
                score_render_marks(output, scene, method, attack)
        _parallel(((scene, method, attacks) for scene in scenes for method, attacks in
                   (("unified", ATTACKS), ("legacy", NEW_ATTACKS))), score_group, args.jobs)
    if args.phase in ("all", "audit"):
        _parallel(clean_cohort(), lambda row: audit_clean(output, row), args.jobs)
    if args.phase in ("all", "neural"):
        if Path(sys.executable).parent == GPU_PYTHON.parent:
            neural_phase(output, scenes, args.device)
        else:
            selection_args = [part for identifier in args.scene or [] for part in ("--scene", identifier)]
            subprocess.run([str(GPU_PYTHON), str(Path(__file__).resolve()), "--phase", "neural",
                            "--device", args.device, "--output", str(output), *selection_args], check=True)
    if args.phase in ("all", "summarize"):
        from eval_visual_suite_v7 import collect_metrics

        visual = collect_metrics(output)
        report = summarize_robustness(output, visual)
        render_summary(output, report, visual)
        log(f"Robustness {sum(len(r) for s in report['scenes'] for r in s['methods'].values())}/1680, "
            f"clean audit {len(report['clean_rows'])}/269")


if __name__ == "__main__":
    main()
