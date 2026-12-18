"""Verify release checksums and recompute the headline results without model weights."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

if __package__:
    from . import story_disjoint_audit as audit
else:
    import sys
    sys.dont_write_bytecode = True
    import story_disjoint_audit as audit

RESULTS = Path(__file__).resolve().parents[1] / "results"
DEF = "adaptive_global_deflicker"
CROP = "crf28_crop10_color_480p"
SPEED = "crf28_speed_105"


def check(label, value, expected):
    if value != expected:
        raise ValueError(f"{label} expected {expected}, got {value}")
    print(f"  {label}  {value}")


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def integrity():
    entries = (RESULTS / "SHA256SUMS").read_text().splitlines()
    found = set()
    for line in entries:
        expected, name = line.split("  ", 1)
        file = RESULTS.parent / name
        if sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch in {name}")
        found.add(file)
    if found != set(RESULTS.rglob("*.json")):
        raise ValueError("Result inventory differs from SHA256SUMS")
    if len(entries) != len(found):
        raise ValueError("Duplicate checksum entry")
    check("Verified JSON files", len(found), 21)


def verified(row, cutoff):
    exact = row["exact"]
    if "decoded_hex" in row and "payload_hex" in row:
        if exact != (row["decoded_hex"] == row["payload_hex"]):
            raise ValueError("Payload mismatch in exact recovery flag")
    return exact and round(row["score"], 12) > cutoff


def corpus(scene):
    return {"glm_low": "GLM", "qwen_nothink": "Qwen"}.get(scene.split("/")[0], "Manim")


def benchmark(data):
    scenes = data["scenes"]
    check("Net bits", data["protocol"]["net_bits"], 32)
    check("Scenes", len(scenes), 30)
    check("Sources", Counter(corpus(r["scene"]) for r in scenes), {"GLM": 8, "Qwen": 8, "Manim": 14})
    check("HTML", sum(r["engine"] == "Probe 2 HTML" for r in scenes), 16)
    methods = ["unified", "videoseal", "pixelseal"]
    flat = [[r["quality"][m]["flat_var_mean"] for m in methods] for r in scenes]
    eligible = [values for values in flat if None not in values]
    check("Eligible scenes", len(eligible), 29)
    check("Lower FlatVar than both baselines", sum(a < min(b, c) for a, b, c in eligible), 28)
    check("Exact zeros", [column.count(0) for column in zip(*eligible)], [24, 0, 0])

    def count(rows, attack, method="unified"):
        cutoff = data["calibration"][method]["threshold"]
        return sum(verified(r["scores"][method][attack], cutoff) for r in rows)

    check("Crop + color + 480p", [count(scenes, CROP, m) for m in methods], [25, 3, 23])
    objects = [r for r in scenes if r["route"]["mode"] == "object_zero_mean"]
    check("Global deflicker (object, object total, all)", (count(objects, DEF), len(objects), count(scenes, DEF)), (18, 18, 18))
    check("Local temporal smoothing", count(scenes, "local_temporal_smooth"), 1)
    check("Fixed speed at 1.05x", count(scenes, SPEED), 0)
    cohort = read("benchmark_30scene/robustness_v7.json")["clean_rows"]
    check("Extended clean cohort", (len(cohort), sum(row["z_unified"] > 2.33 for row in cohort)), (269, 0))


    # Refit each p99 on the other 23 groups and compare all fold statistics.
    frozen = read("benchmark_30scene/story_disjoint_audit.json")
    replay = audit.compute()
    for method in audit.METHODS + (audit.SPEED,):
        if replay["methods"][method]["loso"] != frozen["methods"][method]["loso"]:
            raise ValueError(f"Story-disjoint replay differs for {method}")
    held = replay["methods"]["unified"]["loso"]
    check("LOSO groups", len(held["folds"]), 24)
    deltas = [delta for m in audit.METHODS for delta in
              replay["methods"][m]["loso"]["aggregate"]["verified_delta_vs_pooled"].values()]
    check("Unchanged fixed-scale counts", (deltas.count(0), len(deltas)), (28, 28))
    for field, expected in [("wrong_key", (208, 21000)), ("clean_true_key", (0, 30))]:
        result = held["aggregate"][field]
        check("LOSO " + field + " positives", (result["exceeds"], result["n"]), expected)
    for baseline in methods[1:]:
        test = replay["paired_tests"]["FlatVar"][baseline]
        check("FlatVar vs " + baseline + " (wins, n, two-sided p)",
              (test["wins"], test["n"], float(f"{test['p_two_sided']:.3g}")), (28, 29, 1.12e-7))


def ablation(factorial):
    rows = factorial["scenes"]
    check("Cells and shared scenes", (len(factorial["cells"]), len(rows)), (4, 8))
    cells = ("global_ch1_off", "object_ch1_off")

    def values(reference, metric):
        return [mean(r["quality"][reference][c][metric] for r in rows) for c in cells]

    for reference, gain in [("clock_matched", 6.18), ("nominal", 5.95)]:
        a, b = values(reference, "psnr_db")
        check(reference + " PSNR gain (dB)", round(b - a, 2), gain)
    a, b = values("clock_matched", "bg_dt_lab")
    check("BG dtLab and reduction (%)", (round(a, 4), round(b, 4), round(100 * (1 - b / a), 1)), (0.6384, 0.0311, 95.1))
    cutoff = factorial["wrong_key_calibration"]["unified"]["threshold"]
    check("Global deflicker", [sum(verified(r["scores"][c][DEF]["unified"], cutoff) for r in rows) for c in cells], [1, 7])


def speed():
    first = read("speed_sync/speed_search_results_v9.json")
    final = read("speed_sync/speed_search_results_v9b.json")
    check("Initial object draws", first["protocol"]["object_null"], 4095)
    check("Symmetric draws", [final["protocol"][name + "_draws"] for name in ("global", "object")], [32768, 32768])

    def rows(data, speed):
        return [r for r in data["records"] if r["method"] == "unified" and r.get("true_speed") == speed]

    for data, label, count in [(first, "unified", 13), (final, "unified_32768", 27)]:
        trials = rows(data, 1.05)
        calibration = data["calibration"][label]
        cutoff = calibration.get("multiscale", calibration)["threshold"]
        check("At 1.05x (total, exact, verified)", (len(trials), sum(r["exact"] for r in trials),
              sum(verified(r, cutoff) for r in trials)), (30, 27, count))
    passed = [r for r in trials if verified(r, cutoff)]
    check("Verification (%)", 100 * len(passed) / len(trials), 90.0)
    check("Verified by source", Counter(corpus(r["scene"]) for r in passed), {"GLM": 7, "Qwen": 7, "Manim": 13})
    clean = [r for r in final["records"] if r["attack"] == "clean"]
    check("Clean fixed-key positives", (sum(round(r["score"], 12) > cutoff for r in clean), len(clean)), (0, 30))
    unseen = read("speed_sync/unseen_speeds_30scene_v11.json")
    check("Frozen cutoff", unseen["protocol"]["thresholds"]["unified"], cutoff)
    seen = {r["scene"] for r in trials}
    held = []
    for ratio, count in [(0.95, 28), (1.03, 26), (1.08, 23)]:
        clips = rows(unseen, ratio)
        if {r["scene"] for r in clips} != seen:
            raise ValueError(f"Unmatched scenes at {ratio}x")
        check(f"Held out at {ratio}x", (sum(verified(r, cutoff) for r in clips), len(clips)), (count, 30))
        held.extend(clips)
    recovered = sum(verified(r, cutoff) for r in held)
    check("Unseen", (recovered, len(held)), (77, 90))
    check("Four speeds", (len(passed) + recovered, len(trials + held)), (104, 120))
    wrong = [round(s, 12) > cutoff for r in held for s in r["wrong_scores"]]
    check("Unseen wrong-key positives", (sum(wrong), len(wrong)), (93, 9000))
    cuda_timing()


def cuda_timing():
    cuda = read("speed_sync/cuda_speed_sync_v11.json")
    records = cuda["records"]
    matches = sum(all(r["prediction"][k] == v for k, v in r["frozen"].items()) for r in records)
    drift = max(abs(r["prediction"][k] - r["frozen"][k]) for r in records for k in ("z_uni", "raw_peak"))
    check("CUDA matches and maximum drift", (matches, len(records), drift), (48, 48, 0.0))
    cpu = read("speed_sync/single_key_timing_v9b.json")["runs"]
    # The paper compares both cohorts against the published 29.64 s CPU mean.
    baseline = round(mean(r["cached_ms"] for r in cpu) / 1000, 2) * 1000
    check("CPU baseline (ms)", baseline, 29640)
    clips = [r for r in records if r["attack"] == SPEED]
    matched = [r for r in clips if r["scene"] in {c["scene"] for c in cpu}]
    for group, expected in [(matched, (6, 760.55, 38.97)), (clips, (30, 709.28, 41.79))]:
        wall = mean(t["cached_ms"] for r in group for t in r["timed_runs"])
        check("CUDA (clips, ms, speedup)", (len(group), round(wall, 2), round(baseline / wall, 2)), expected)


def pilot():
    data = read("stress_test/killer_results_v9.json")
    protocol = data["protocol"]
    attacks = set(protocol["attacks"]) - {"native"}
    check("Methods, attacks, scenes", (len(protocol["methods"]), len(attacks), len(protocol["scenes"])), (7, 11, 6))
    totals = {"unified": 61, "legacy": 60, "trustmark_q": 47, "pixelseal": 44,
              "videoseal": 30, "dwtdctsvd": 9, "rivagan": 2}
    specialists = {"realesrgan_wash_crf28": [], "rot180_crf28": []}
    for method, count in totals.items():
        rows = [r for r in data["records"] if r["method"] == method and r["attack"] in attacks]
        cutoff = data["calibration"][method]["threshold"]
        pairs = {(r["scene"], r["attack"]) for r in rows}
        check(method + " (verified, distinct pairs)", (sum(verified(r, cutoff) for r in rows), len(pairs)), (count, 66))
        if method == "unified":
            check("RenderMark detections", sum(r["detected"] for r in rows), 66)
        for attack, counts in specialists.items():
            counts.append(sum(verified(r, cutoff) for r in rows if r["attack"] == attack))
    for attack, maximum in zip(specialists, (2, 3)):
        rm, global_only, *pixel = specialists[attack]
        check(attack + " (RenderMark, global, pixel range)", (rm, global_only, min(pixel), max(pixel)), (6, 6, 0, maximum))
    timing = mean(r["schedule_ms_per_frame"] for r in data["quality"] if r["method"] == "unified")
    check("Schedule only (ms/frame)", round(timing, 5), 0.00072)


def stress():
    data = read("stress_test/stress30_results_v11.json")
    attacks = data["protocol"]["attacks"]
    scenes = [s["scene"] for s in data["scenes"]]
    pairs = {(scene, attack) for scene in scenes for attack in attacks}
    check("Scenes, attacks, method-clip pairs", (len(scenes), len(attacks), len(data["records"])), (30, 11, 2310))
    totals = {"unified": (291, 318), "legacy": (295, 327), "trustmark_q": (226, 248),
              "pixelseal": (207, 267), "videoseal": (110, 203), "dwtdctsvd": (50, 195), "rivagan": (4, 140)}
    wins = {}
    for method, (total, detected) in totals.items():
        rows = [r for r in data["records"] if r["method"] == method]
        if {(r["scene"], r["attack"]) for r in rows} != pairs or len(pairs) != 330:
            raise ValueError(f"Incomplete stress grid for {method}")
        cutoff = data["calibration"][method]["threshold"]
        wins[method] = Counter(r["attack"] for r in rows if verified(r, cutoff))
        check(method + " (verified, detected, pairs)",
              (sum(wins[method].values()), sum(round(r["score"], 12) > cutoff for r in rows), len(rows)),
              (total, detected, 330))
    check("Real-ESRGAN", wins["unified"]["realesrgan_wash_crf28"], 29)
    check("PiP (RenderMark, RM-Global)", [wins[m]["pip_overlay_crf28"] for m in ("unified", "legacy")], [28, 20])
    latency = read("benchmark_30scene/e2e_latency_benchmark.json")["scenes"]
    frames = sum(r["frames"] for r in latency)
    check("E2E scenes and frames", (len(latency), frames), (6, 1155))
    clean, marked = [sum(mean(t[key] for t in r["trials"]) for r in latency)
                     for key in ("clean_render_s", "rm_marked_render_s")]
    check("E2E (marked s, clean s, added ms/frame)",
          (round(marked, 2), round(clean, 2), round(1000 * (marked - clean) / frames, 2)), (33.92, 26.01, 6.85))
    official = read("stress_test/official_unmarker_v11.json")
    for m, n in zip(("unified", "legacy", "videoseal", "pixelseal", "trustmark_q", "dwtdctsvd", "rivagan"),
                    (3, 3, 3, 6, 6, 2, 0)):
        clips = [r for r in official["records"] if r["method"] == m]
        cutoff = official["protocol"]["cutoffs"][m]
        check("720p UnMarker " + m, (sum(verified(r["attack"], cutoff) for r in clips), len(clips)), (n, 6))


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    integrity()
    data = read("benchmark_30scene/p0_fairness_v8.json")
    for label, action in [("RQ1", lambda: benchmark(data)), ("RQ2", lambda: ablation(data["factorial"])),
                          ("RQ3", speed), ("RQ4", stress), ("Six-scene pilot", pilot)]:
        print(label)
        action()


if __name__ == "__main__":
    main()
