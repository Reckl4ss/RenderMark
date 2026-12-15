"""Aggregate the completed Stage 8B evidence and retain all paired scene rows."""

from collections import Counter

import numpy as np

from measure_attack_strength_v8 import PAIRS
from rendermark.codec import bits_to_bytes
from run_p0_fairness_v8 import ATTACKS, CELLS, FACTOR_ATTACKS, FACTOR_SCENES, KEYS, LABELS, METHODS, factorial_output, v7
from benchmark_io import write_json

BRIGHT_BUCKETS = ("Bright-Flat", "Warm-Complex", "Light-White")
FACTOR_METRICS = ("psnr_db", "ssim", "vmaf", "lpips", "tlp", "vbench_flicker",
                  "one_minus_vbench_flicker", "flat_var_mean", "flat_var_median",
                  "bg_max_abs_diff", "bg_dt_lab", "native_rgb_mae", "dynamic_region_rgb_mae")
QUALITY_FIELDS = (*FACTOR_METRICS, "native_rgb_max", "bg_dt_lab_delta")


def empirical_threshold(rows):
    """Freeze the nearest-rank 99th percentile, using a strict > decision."""
    if not rows or any(len(row["wrong_scores"]) != len(KEYS) - 1 for row in rows):
        raise ValueError("Calibration requires all 100 wrong keys from every calibration clip")
    values = np.sort([decision_score(x) for row in rows for x in row["wrong_scores"]])
    if not np.isfinite(values).all():
        raise ValueError("Calibration scores must be finite")
    rank = (99 * len(values) + 99) // 100
    threshold = float(values[rank - 1])
    exceeds = int((values > threshold).sum())
    return {"threshold": threshold, "rank": rank, "wrong_n": len(values),
            "wrong_exceeds": exceeds, "wrong_fpr": exceeds / len(values),
            "ties_at_threshold": int((values == threshold).sum()), "clip_n": len(rows)}


def decision_score(value):
    """Preserve empirical ties across floating point implementations."""
    return round(float(value), 12)


def sample_stats(values):
    data = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if not len(data):
        return {"n": 0, "mean": None, "median": None, "q25": None, "q75": None}
    q25, median, q75 = np.quantile(data, (.25, .5, .75))
    return {"n": len(data), "mean": float(np.mean(data)), "median": float(median),
            "q25": float(q25), "q75": float(q75)}


def rates(rows, threshold):
    detected = sum(decision_score(row["score"]) > threshold for row in rows)
    exact = sum(row["exact"] for row in rows)
    verified = sum(row["exact"] and decision_score(row["score"]) > threshold for row in rows)
    wrong_n = sum(len(row["wrong_scores"]) for row in rows)
    wrong_exceeds = sum(decision_score(score) > threshold for row in rows for score in row["wrong_scores"])
    n = len(rows)
    return {"n": n, "exact": exact, "exact_rate": exact / n,
            "detected": detected, "tpr": detected / n, "verified_exact": verified,
            "verified_exact_rate": verified / n, "wrong_exceeds": wrong_exceeds,
            "wrong_n": wrong_n, "wrong_fpr": wrong_exceeds / wrong_n,
            "raw_channel_accuracy": sample_stats([row["raw_channel_accuracy"] for row in rows])["mean"],
            "post_ecc_bit_accuracy": sample_stats([row["bit_accuracy"] for row in rows])["mean"]}


def clean_rates(rows, threshold):
    fixed = sum(decision_score(row["score"]) > threshold for row in rows)
    wrong = sum(decision_score(score) > threshold for row in rows for score in row["wrong_scores"])
    n_wrong = sum(len(row["wrong_scores"]) for row in rows)
    return {"n": len(rows), "fixed_key_positives": fixed, "fixed_key_fpr": fixed / len(rows),
            "wrong_key_positives": wrong, "wrong_key_n": n_wrong, "wrong_key_fpr": wrong / n_wrong}


def groups(records):
    yield "all", records
    for engine in ("Probe 2 HTML", "Manim"):
        yield engine, [r for r in records if r["engine"] == engine]
    yield "Bright/flat-light + Warm-Complex", [r for r in records if r["bucket"] in BRIGHT_BUCKETS]
    for bucket in BRIGHT_BUCKETS:
        yield bucket, [r for r in records if r["bucket"] == bucket]
    for route in ("object_zero_mean", "global_adaptive"):
        yield route, [r for r in records if r["route"]["mode"] == route]


def compare(values):
    a, b, c, d = (values[cell] for cell in CELLS)
    return {"ch1_on_minus_off_global": a - b, "ch1_on_minus_off_object": c - d,
            "object_minus_global_ch1_on": c - a, "object_minus_global_ch1_off": d - b,
            "interaction": (c - d) - (a - b)}


def factorial_summary(records):
    branches = ("unified", "legacy", "object")
    calibration = {b: empirical_threshold([r["scores"][cell][attack][b]
                                           for r in records for cell in CELLS for attack in FACTOR_ATTACKS])
                   for b in branches}
    attacks = {a: {cell: {b: rates([r["scores"][cell][a][b] for r in records],
                                  calibration[b]["threshold"]) for b in branches}
                   for cell in CELLS} for a in FACTOR_ATTACKS}
    quality = {ref: {cell: {field: sample_stats([r["quality"][ref][cell][field] for r in records])
                            for field in FACTOR_METRICS} for cell in CELLS}
               for ref in ("nominal", "clock_matched")}
    contrasts = {}
    for ref in quality:
        contrasts[ref] = {}
        for metric in FACTOR_METRICS:
            paired = []
            for row in records:
                values = {cell: row["quality"][ref][cell][metric] for cell in CELLS}
                if all(value is not None for value in values.values()):
                    paired.append(compare(values))
            contrasts[ref][metric] = {name: sample_stats([p[name] for p in paired])
                                       for name in compare(dict.fromkeys(CELLS, 0))}
    controls = {cell: {f: sample_stats([row["quality"]["nominal"][cell][f] for row in records])
                       for f in FACTOR_METRICS} for cell in ("clean_ch1_only", "clean_nominal_path_control")}
    return {"n": len(records), "cells": list(CELLS), "wrong_key_calibration": calibration,
            "quality": quality, "paired_contrasts": contrasts, "attacks": attacks, "controls": controls,
            "scenes": records}


def summarize(output, scenes):
    def read(path):
        if not path.is_file():
            raise FileNotFoundError(f"Complete the required phase before summarizing: {path}")
        return v7.read_json(path)

    if len(scenes) != 30 or Counter(s.engine for s in scenes) != {"Probe 2 HTML": 16, "Manim": 14}:
        raise ValueError("Expected all 30 frozen benchmark scenes")
    records, factor = [], []
    for scene in scenes:
        folder = scene.folder(output)
        route = read(scene.folder(v7.OUTPUT) / "routing.json")
        common = {"scene": scene.id, "engine": scene.engine, "bucket": scene.bucket,
                  "cluster": scene.id.split("/")[1] if scene.engine == "Probe 2 HTML" else scene.id,
                  "route": route, "payload_hex": bits_to_bytes(scene.payload).hex()}
        row = dict(common, scores={m: {a: read(folder / "scores" / m / f"{a}.json") for a in ATTACKS}
                                   for m in METHODS},
                   clean={m: read(folder / "clean_scores" / f"{m}.json") for m in METHODS},
                   quality={m: read(folder / "visual/nominal" / f"{m}.json") for m in METHODS},
                   embeddings={m: read(folder / "embedding" / f"{m}.json") for m in v7.NEURAL_METHODS},
                   attack_strength={m: read(folder / "attack_strength" / f"{m}.json") for m in METHODS})
        matched_sources = {r["source"]["sha256"] for r in row["clean"].values()} | {
            r["clean"]["sha256"] for r in row["embeddings"].values()
        } | {r["clean_master"]["sha256"] for r in row["quality"].values()}
        if len(matched_sources) != 1:
            raise ValueError(f"Clean masters differ across methods for {scene.id}")
        for method in METHODS:
            master = row["quality"][method]["marked_master"]["sha256"]
            embedding_master = row["embeddings"][method]["master"]["sha256"] if method in v7.NEURAL_METHODS else master
            for attack, values in row["scores"][method].items():
                score_master = values["master"]
                if method in v7.NEURAL_METHODS:
                    score_master = score_master["master"]
                if score_master["sha256"] != master:
                    raise ValueError(f"Score/visual master mismatch for {scene.id}/{method}/{attack}")
            if master != embedding_master:
                raise ValueError(f"Embedding/visual master mismatch for {scene.id}/{method}")
            for attack, base in PAIRS:
                strength = row["attack_strength"][method][attack]
                if any(strength[field]["sha256"] != row["scores"][method][condition]["input"]["sha256"]
                       for field, condition in (("attack", attack), ("same_codec_control", base))):
                    raise ValueError(f"Attack strength inputs mismatch score inputs for {scene.id}/{method}")
        records.append(row)
        if scene.id in FACTOR_SCENES:
            folder = scene.folder(factorial_output(output, scene))
            nominal = {cell: read(folder / "factorial_visual/nominal" / f"{cell}.json")
                       for cell in (*CELLS, "clean_ch1_only", "clean_nominal_path_control")}
            clock = {cell: read(folder / "factorial_visual/clock_matched" / f"{cell}.json") for cell in CELLS}
            scores = {cell: {a: read(folder / "factorial_scores" / cell / f"{a}.json")
                             for a in FACTOR_ATTACKS} for cell in CELLS}
            renders = {ch1: read(folder / "factorial_render" / f"ch1_{ch1}.json") for ch1 in ("on", "off")}
            if renders["on"]["global_betas"] != renders["off"]["global_betas"]:
                raise ValueError(f"Global Ch2 amplitude drifted between Ch1 levels for {scene.id}")
            for cell in CELLS:
                if any(r["master"]["sha256"] != nominal[cell]["marked_master"]["sha256"]
                       for r in scores[cell].values()):
                    raise ValueError(f"Factorial score/visual master mismatch for {scene.id}/{cell}")
                ch1 = "on" if cell.endswith("_on") else "off"
                control = "clean_ch1_only" if ch1 == "on" else "clean_nominal_path_control"
                if (clock[cell]["clean_master"]["sha256"] != renders[ch1]["masters"][control]["sha256"]
                        or any(r["detector_ch1_enabled"] != (ch1 == "on") for r in scores[cell].values())):
                    raise ValueError(f"Factorial reference or detector clock mismatch for {scene.id}/{cell}")
            factor.append(dict(common, quality={"nominal": nominal, "clock_matched": clock},
                               scores=scores, renders=renders))
    if len(factor) != 8 or any(row["route"]["mode"] != "object_zero_mean" for row in factor):
        raise ValueError("Expected the eight preselected object-eligible scenes")
    calibration = {m: empirical_threshold([r["scores"][m][a] for r in records for a in ATTACKS[1:]])
                   for m in METHODS}
    results = {}
    for group, members in groups(records):
        results[group] = {
            "n": len(members),
            "attacks": {a: {m: rates([r["scores"][m][a] for r in members], calibration[m]["threshold"])
                            for m in METHODS} for a in ATTACKS},
            "clean": {m: clean_rates([r["clean"][m] for r in members], calibration[m]["threshold"])
                      for m in METHODS},
            "quality": {m: {field: sample_stats([r["quality"][m][field] for r in members])
                            for field in QUALITY_FIELDS} for m in METHODS},
            "attack_strength": {a: {m: sample_stats([r["attack_strength"][m][a]["rgb_mae"]
                                                     for r in members]) for m in METHODS} for a, _ in PAIRS},
        }
    result = {
        "protocol": {
            "net_bits": 32, "render_mark_code": "64 coded bits, K=7 rate-1/2 TBCC",
            "neural_code": "256 coded bits, 8x repetition with HMAC-SHA256 permutation and XOR mask",
            "neural_decision": "sum the original frame-weighted raw logits for each group after undoing the keyed permutation and mask; strictly positive means 1",
            "neural_detection": "(sum squared group logits minus total logit energy)/(7 * total logit energy), payload-blind",
            "render_mark_detection": "Stage 7 calibrated pilot scores, global or blind dual branch as applicable",
            "calibration": "one nearest-rank 99th percentile per method, pooled wrong scores from the seven attacked conditions; native and true keys excluded; strict score > threshold",
            "calibration_rounding": "all decisions round scores to 12 decimal places to preserve numerical ties",
            "factorial_calibration": "one pooled nearest-rank 99th percentile for each detector branch across four cells and four attacks; strict score > threshold",
            "legacy_amplitude": "frozen earlier per-scene amplitude policy; factorial global and object have their prescribed v8 amplitude policies",
            "wrong_keys": list(v7.WRONG_KEYS), "attacks": list(ATTACKS), "model_head": "auxiliary unused; VideoSeal checkpoint lambda_det=0.0 per local audit",
            "raw_channel_accuracy": "blind locked-phase channel symbols; zero LLR counts as half for RenderMark; neural input uses all 256 native logits",
            "bright_cohort": "5 Bright-Flat + 5 Warm-Complex Probe 2 HTML + 4 Light-White Manim",
            "units": "one scene per row; seven attacks and 100 wrong keys on each scene are repeated observations",
            "reused_rendermark_pilot_rows": {method: sum(
                "pilot_score_source" in row["scores"][method][attack]
                for row in records for attack in ATTACKS
            ) for method in METHODS[:2]},
            "reused_rendermark_visual_rows": {method: sum(
                "visual_score_source" in row["quality"][method] for row in records
            ) for method in METHODS[:2]},
        },
        "calibration": calibration, "groups": results, "factorial": factorial_summary(factor),
        "scenes": records,
    }
    write_json(output / "p0_fairness_v8.json", result)
    (output / "p0_fairness_summary_v8.md").write_text(format_summary(result), encoding="utf-8")
    return result


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |",
                      *("| " + " | ".join(str(item) for item in row) + " |" for row in rows)])


def robust_cell(row):
    return (f"{row['raw_channel_accuracy']:.1%} / {row['post_ecc_bit_accuracy']:.1%} / "
            f"{row['exact']}/{row['n']} ({row['exact_rate']:.1%}) / "
            f"{row['detected']}/{row['n']} ({row['tpr']:.1%}) / "
            f"{row['verified_exact']}/{row['n']} ({row['verified_exact_rate']:.1%})")


def format_summary(report):
    groups_data = report["groups"]
    lines = ["# Stage 8B 实验汇总", "",
             "所有分数及逐场景文件哈希见 [完整 JSON](p0_fairness_v8.json)。", "",
             "## 匹配净载荷与误报校准", "",
             "四法使用每场相同的 32 位消息和无损 RGB 干净母版。神经方法用新嵌入的 256 位码字。每列用七种攻击下 21,000 个错密钥分数的最近秩 99 分位作统一阈值，分数严格大于阈值判检出。干净母版与正确密钥分数均未参与校准。", "",
             table(["方法", "阈值", "校准错密钥超阈", "干净正确密钥超阈", "干净错密钥超阈"], [
                 [LABELS[m], f"{report['calibration'][m]['threshold']:.12f}",
                  f"{report['calibration'][m]['wrong_exceeds']}/{report['calibration'][m]['wrong_n']}",
                  f"{groups_data['all']['clean'][m]['fixed_key_positives']}/30",
                  f"{groups_data['all']['clean'][m]['wrong_key_positives']}/3000"] for m in METHODS]),
             "", "每格依次为纠错前位准确率、纠错后位准确率、完整恢复、检出和通过检测门槛的完整恢复。", ""]
    for group, value in groups_data.items():
        lines.extend([f"### {group}（n={value['n']}）", "",
                      table(["条件", *(LABELS[m] for m in METHODS)],
                            [[attack, *(robust_cell(value["attacks"][attack][m]) for m in METHODS)]
                             for attack in ATTACKS]), ""])
    factor = report["factorial"]
    lines.extend(["## 同场景 2×2 析因", "",
                  "每格 8 场。两个 Ch2 策略在每个时钟条件下共用同路径无 Ch2 参考。冻结名义母版另行比较。",
                  "统一检测器及两个独立分支的门槛分别在四格、四攻击的错密钥分数上合并校准。", ""])
    for ref, values in factor["quality"].items():
        lines.extend([f"### {ref}", "",
                      table(["指标", *CELLS],
                            [[field, *(f"{values[cell][field]['mean']:.6g} (n={values[cell][field]['n']})"
                                       if values[cell][field]["mean"] is not None else "—" for cell in CELLS)]
                             for field in FACTOR_METRICS]), ""])
    for branch in ("unified", "legacy", "object"):
        lines.extend([f"### {branch} 检测", "",
                      table(["条件", *CELLS], [[a, *(robust_cell(factor["attacks"][a][c][branch]) for c in CELLS)]
                                               for a in FACTOR_ATTACKS]), ""])
    lines.extend(["## 空间残差与时间稳定性", "",
                  table(["指标", *(LABELS[m] for m in METHODS)],
                        [[q, *((f"{cell['mean']:.6g} (n={cell['n']})" if cell["n"] else "—")
                               for cell in (groups_data["all"]["quality"][m][q] for m in METHODS))]
                         for q in QUALITY_FIELDS]), "",
                  "## 时域攻击的实际交付差异", "",
                  "逐场均匀抽取至多 16 帧，比较攻击交付与同裁剪、同分辨率和同编码参数的 CRF28 对照。每格是解码 RGB 的平均绝对码值差。", "",
                  table(["攻击", *(LABELS[m] for m in METHODS)],
                        [[a, *(f"{groups_data['all']['attack_strength'][a][m]['mean']:.6g}" for m in METHODS)]
                         for a, _ in PAIRS]), "",
                  "固定密钥干净误报与池内错密钥误报对应两种观测。HTML 按故事聚簇，攻击和密钥是同一素材上的重复条件。",
                  "", "## 复现入口", "",
                  "在仓库根目录运行。视频和中间日志位于本目录的 shots 子树，画质用本地 AlexNet 权重。",
                  "", "```sh",
                  "caffeinate -i .venv_gpu/bin/python experiments/run_p0_fairness_v8.py --phase neural",
                  "caffeinate -i .venv_gpu/bin/python experiments/run_p0_fairness_v8.py --phase rendermark --jobs 3 --reuse-frozen-render-mark-scores",
                  "caffeinate -i .venv/bin/python experiments/run_p0_fairness_v8.py --phase factor-render --engine 'Probe 2 HTML' --jobs 2",
                  "caffeinate -i .venv_manim/bin/python experiments/run_p0_fairness_v8.py --phase factor-render --engine Manim",
                  "caffeinate -i .venv_gpu/bin/python experiments/run_p0_fairness_v8.py --phase factor-score --jobs 2",
                  "caffeinate -i .venv_gpu/bin/python experiments/run_p0_fairness_v8.py --phase visual --device cpu",
                  "caffeinate -i .venv_gpu/bin/python experiments/run_p0_fairness_v8.py --phase factor-visual --device cpu",
                  "caffeinate -i .venv/bin/python experiments/measure_attack_strength_v8.py",
                  ".venv/bin/python experiments/run_p0_fairness_v8.py --phase summarize",
                  "```"])
    return "\n".join(lines) + "\n"
