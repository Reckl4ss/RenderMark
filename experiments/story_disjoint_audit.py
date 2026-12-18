"""Recompute out-of-fold decisions using only frozen scores. Python 3.9+, standard library."""

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

from collections import Counter, defaultdict
from hashlib import sha256
from math import comb, isfinite, sqrt
from pathlib import Path
from statistics import mean
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs_replay/benchmark_30scene"
FILES = ("results/benchmark_30scene/p0_fairness_v8.json",
         "results/speed_sync/speed_search_results_v9b.json",
         "results/stress_test/killer_results_v9.json")
METHODS = ("unified", "legacy", "videoseal", "pixelseal")
SPEED = "unified_32768"
CROP = "crf28_crop10_color_480p"
LABELS = dict(crf28="CRF28", crf28_crop10_480p="Crop", crf28_crop10_color_480p="Crop + color",
              adaptive_global_deflicker="Deflicker", crf28_deflicker_crop10_480p="Deflicker + crop",
              local_temporal_smooth="Smooth", crf28_speed_105="1.05×", crf28_speed_095="0.95×",
              crf28_speed_103="1.03×", crf28_speed_108="1.08×")
ALL = slice(0, 100)


def score(x):
    assert isfinite(x)
    return round(float(x), 12)


def rate(k, n):
    # Wilson score interval, without continuity correction.
    z = 1.959963984540054
    p = k / n
    center = (k + z*z/2) / (n + z*z)
    radius = z * sqrt(n*p*(1-p) + z*z/4) / (n + z*z)
    return dict(exceeds=k, n=n, fpr=p, wilson95=[max(0., center-radius), min(1., center+radius)])


def normalized(row):
    assert len(row["wrong_scores"]) == 100
    return (score(row["score"]), tuple(map(score, row["wrong_scores"])), row.get("exact", False))


def audit(data, groups, engines, cal, reference, counts):
    names = list(groups)
    attacks = list(counts)
    assert set(data) == set(names)
    assert all(set(cal + ["clean"]) <= data[n].keys() for n in names)

    def fit(train, keys=ALL):
        values = sorted(x for n in train for a in cal for x in data[n][a][1][keys])
        rank = (99 * len(values) + 99) // 100
        threshold = values[rank-1]
        return dict(threshold=threshold, rank=rank, wrong_n=len(values),
                    wrong_exceeds=sum(x > threshold for x in values),
                    ties_at_threshold=values.count(threshold), clip_n=len(train)*len(cal),
                    train_groups=len({groups[n] for n in train}))

    def evaluate(cut, keys=ALL):
        # One cutoff per test scene, shared by every attack and every key on it.
        def fp(conditions):
            trials = [x > t for n, t in cut.items() for a in conditions if a in data[n]
                      for x in data[n][a][1][keys]]
            return rate(sum(trials), len(trials))
        results = {}
        for a in attacks:
            cohort = [n for n in cut if a in data[n]]
            if cohort:
                exact = sum(data[n][a][2] and data[n][a][0] > cut[n] for n in cohort)
                results[a] = dict(verified_exact=exact, n=len(cohort), wrong_key=fp([a]))
        return dict(n_scenes=len(cut), wrong_key=fp(cal),
                    clean_true_key=rate(sum(data[n]["clean"][0] > t for n, t in cut.items()), len(cut)),
                    clean_wrong_key=fp(["clean"]), attacks=results)

    def fold(test):
        train = [n for n in names if n not in test]
        assert {groups[n] for n in train}.isdisjoint(groups[n] for n in test)
        model = fit(train)
        return dict(fit=model, test_scenes=test,
                    test=evaluate({n: model["threshold"] for n in test}))

    pooled_fit = fit(names)
    assert all(pooled_fit[k] == v for k, v in reference.items() if k in pooled_fit)
    pooled = evaluate(dict.fromkeys(names, pooled_fit["threshold"]))
    assert pooled["wrong_key"]["exceeds"] == reference["wrong_exceeds"]
    for a, count in counts.items():
        assert pooled["attacks"][a]["verified_exact"] == count, (a, count, pooled["attacks"][a])

    folds = {g: fold([n for n in names if groups[n] == g]) for g in sorted(set(groups.values()))}
    assert len(folds) == 24 and all(v["fit"]["train_groups"] == 23 for v in folds.values())
    cuts = {n: v["fit"]["threshold"] for v in folds.values() for n in v["test_scenes"]}
    assert set(cuts) == set(names)
    loso = evaluate(cuts)
    assert sum(v["test"]["wrong_key"]["exceeds"] for v in folds.values()) == loso["wrong_key"]["exceeds"]
    loso["fold_mean_fpr"] = mean(v["test"]["wrong_key"]["fpr"] for v in folds.values())
    loso["threshold_range"] = [min(cuts.values()), max(cuts.values())]
    loso["verified_delta_vs_pooled"] = {
        a: v["verified_exact"] - counts[a] for a, v in loso["attacks"].items()}
    cross = {train + "_to_" + test: fold([n for n in names if engines[n] == test])
             for train, test in [("HTML", "Manim"), ("Manim", "HTML")]}

    halves = []
    for train, test in [(slice(0, 50), slice(50, 100)), (slice(50, 100), slice(0, 50))]:
        model = fit(names, train)
        halves.append(dict(train_indices=[train.start, train.stop-1], test_indices=[test.start, test.stop-1],
                           fit=model, test=evaluate(dict.fromkeys(names, model["threshold"]), test)))
    split = dict(folds=halves, absolute_threshold_gap=abs(halves[0]["fit"]["threshold"] -
                                                         halves[1]["fit"]["threshold"]))
    for key in ("wrong_key", "clean_wrong_key"):
        split[key] = rate(*(sum(h["test"][key][field] for h in halves) for field in ("exceeds", "n")))
    return dict(calibration_attacks=cal, pooled=dict(fit=pooled_fit, test=pooled),
                loso=dict(aggregate=loso, folds=folds), cross_engine=cross, key_disjoint=split)


def signs(values):
    w, l = sum(x > 0 for x in values), sum(x < 0 for x in values)
    n = w + l
    p = min(1., 2 * sum(comb(n, j) for j in range(min(w, l)+1)) / 2**n)
    return dict(wins=w, losses=l, ties=len(values)-n, n=len(values), p_two_sided=p)


def paired(pairs, binary):
    # Positive contrast favors RenderMark. As a sensitivity check, give each
    # story / independent Manim scene one vote on its aggregate difference.
    diffs, sums = [], defaultdict(float)
    for group, u, b in pairs:
        diff = int(u)-int(b) if binary else b-u
        diffs.append(diff)
        sums[group] += diff
    result = signs(diffs)
    result["group_sign"] = signs(list(sums.values()))
    if binary:
        result.update(rm_verified=sum(u for _, u, _ in pairs),
                      baseline_verified=sum(b for _, _, b in pairs),
                      both_verified=sum(u and b for _, u, b in pairs),
                      neither_verified=sum(not u and not b for _, u, b in pairs))
    return result


def significance(f, killer, groups):
    tests = defaultdict(dict)
    cuts = {m: f["calibration"][m]["threshold"] for m in METHODS}
    def hit(r, method):
        a = r["scores"][method][CROP]
        return a["exact"] and score(a["score"]) > cuts[method]
    for m in METHODS[2:]:
        flat = [(r["cluster"], r["quality"]["unified"]["flat_var_mean"], r["quality"][m]["flat_var_mean"])
                for r in f["scenes"]]
        valid = [p for p in flat if None not in p]
        assert len(valid) == 29
        tests["FlatVar"][m] = paired(valid, False)
        tests["Crop + color"][m] = paired([(r["cluster"], hit(r, "unified"), hit(r, m))
                                          for r in f["scenes"]], True)

    scenes = killer["protocol"]["scenes"]
    attacks = [a for a in killer["protocol"]["attacks"] if a != "native"]
    entries = {(r["scene"], r["attack"], r["method"]): r["verified_exact"] for r in killer["records"]}
    assert len(entries) == len(killer["records"]) == 504 and len(scenes)*len(attacks) == 66
    for row in killer["records"]:
        threshold = killer["calibration"][row["method"]]["threshold"]
        assert row["verified_exact"] == (row["exact"] and score(row["score"]) > threshold)
    for m in ("trustmark_q", "rivagan", "dwtdctsvd"):
        wrong = sorted(score(x) for r in killer["records"] if r["method"] == m and r["attack"] != "native"
                       for x in r["wrong_scores"])
        cal = killer["calibration"][m]
        assert len(wrong) == 33000 and wrong[32669] == cal["threshold"]
        assert sum(x > cal["threshold"] for x in wrong) == cal["wrong_exceeds"]
    for label, subset in [("Real-ESRGAN", ["realesrgan_wash_crf28"]), ("180°", ["rot180_crf28"]),
                          ("11 attacks", attacks)]:
        for m in ("trustmark_q", "pixelseal", "videoseal"):
            tests[label][m] = paired([(groups[n], entries[n, a, "unified"], entries[n, a, m])
                                      for n in scenes for a in subset], True)
    return tests


def compute():
    blobs = [(ROOT / p).read_bytes() for p in FILES]
    f, s, k = map(json.loads, blobs)
    names = [r["scene"] for r in f["scenes"]]
    groups = {r["scene"]: r["cluster"] for r in f["scenes"]}
    engines = {r["scene"]: {"Probe 2 HTML": "HTML", "Manim": "Manim"}[r["engine"]] for r in f["scenes"]}
    assert len(names) == len(groups) == 30 and Counter(engines.values()) == {"HTML": 16, "Manim": 14}
    assert all(g == (n.split("/")[1] if engines[n] == "HTML" else n) for n, g in groups.items())
    assert len(set(groups.values())) == 24
    keys = f["protocol"]["wrong_keys"]
    assert keys == s["protocol"]["keys"] and len(set(keys)) == 100
    assert s["protocol"]["object_draws"] == s["protocol"]["global_draws"] == 32768
    results = {}
    attacks = [a for a in f["protocol"]["attacks"] if a != "native"]
    assert len(attacks) == 7
    for m in METHODS:
        data = {r["scene"]: dict({a: normalized(r["scores"][m][a]) for a in attacks},
                                 clean=normalized(r["clean"][m])) for r in f["scenes"]}
        counts = {a: f["groups"]["all"]["attacks"][a][m]["verified_exact"] for a in attacks}
        results[m] = audit(data, groups, engines, attacks, f["calibration"][m], counts)
    sync = defaultdict(dict)
    for r in s["records"]:
        assert r["method"] == "unified" and r["attack"] not in sync[r["scene"]]
        sync[r["scene"]][r["attack"]] = normalized(r)
    sync_counts = {a: d["verified_exact"] for a, d in s["metrics"][SPEED].items()}
    results[SPEED] = audit(sync, groups, engines, s["protocol"]["calibration_attacks"],
                           s["calibration"][SPEED], sync_counts)
    return dict(sources_sha256={p: sha256(b).hexdigest() for p, b in zip(FILES, blobs)},
                protocol=dict(group_by_scene=groups, engine_by_scene=engines,
                              decision="round(score,12) > nearest-rank p99 of rounded training wrong scores",
                              verified_exact="Exact decoded payload and positive decision",
                              units="Primary wrong-key FPR pools the specified calibration attacks on test scenes.",
                              key_indices="Zero-based inclusive indices in the shared frozen protocol order",
                              ci="Descriptive binomial Wilson 95%. Scores reuse keys and scenes.",
                              tests="Two-sided exact McNemar for binary pairs and sign test for FlatVar. "
                                    "Ties omitted, unadjusted. Group check signs the sum of paired differences."),
                methods=results, paired_tests=significance(f, k, groups))


def fmt(r):
    return f"{r['exceeds']}/{r['n']} ({r['fpr']:.3%})"


def summary(report):
    methods = report["methods"]
    unchanged = sum(d == 0 for m in METHODS for d in methods[m]["loso"]["aggregate"]["verified_delta_vs_pooled"].values())
    rm = methods["unified"]["loso"]["aggregate"]
    speed = methods[SPEED]["loso"]["aggregate"]
    lines = ["# Calibration on unseen stories, engines and wrong keys", "",
             f"LOSO preserved **{unchanged}/28** fixed-scale recovery counts. RenderMark’s wrong-key FPR "
             f"was **{fmt(rm['wrong_key'])}** at fixed scale and **{fmt(speed['wrong_key'])}** with blind "
             f"speed search. The latter verified **{speed['attacks']['crf28_speed_105']['verified_exact']}/30** "
             f"clips at 1.05× with **{speed['clean_true_key']['exceeds']}/30** clean fixed-key positives.", "",
             "The 16 HTML shots form 10 story groups across generators. Each of the 14 Manim scenes forms "
             "one group. Each leave-one-story-out (LOSO) fold calibrates on 23 other groups. "
             "The detector and its internal null banks stay frozen throughout.", "",
             "Scores are rounded to 12 decimals. Detection requires a score strictly above the nearest-rank "
             "training p99. Verification also requires exact 32-bit recovery. The four fixed-scale methods "
             "fit seven non-native attacks. The blind synchronizer (unified_32768) uses symmetric 32,768 draws "
             "and fits only 1.05×, CRF28 and crop + color. Clean clips never enter fitting.", "",
             "## Held-out false positives", "",
             "The primary FPR pools held-out wrong keys over each method’s calibration attacks. "
             "The fold mean gives each of the 24 groups equal weight. Wilson intervals describe score-level "
             "binomial variation only. Reuse of scenes and keys makes these intervals optimistic for "
             "generalization to new stories.", "",
             "| Method | Pooled p99 | LOSO p99 range | Held-out FPR | 95% Wilson | Fold mean | Clean fixed key | Clean wrong keys |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m, d in methods.items():
        r = d["loso"]["aggregate"]
        lo, hi = r["threshold_range"]
        a, b = r["wrong_key"]["wilson95"]
        lines.append(f"| {m} | {d['pooled']['fit']['threshold']:.12f} | {lo:.12f}–{hi:.12f} | "
                     f"{fmt(r['wrong_key'])} | {a:.3%}–{b:.3%} | {r['fold_mean_fpr']:.3%} | "
                     f"{fmt(r['clean_true_key'])} | {fmt(r['clean_wrong_key'])} |")
    lines += ["", "## Verified payloads", "",
              "The two counts in each cell give LOSO and original pooled verification, in that order. "
              "All pooled cutoffs, exceedance counts and recovery totals were reproduced from raw scores.", ""]
    for subset in (METHODS, (SPEED,)):
        lines += ["| Attack | n | " + " | ".join(subset) + " |", "|---|---:|" + "---:|" * len(subset)]
        for attack, r in methods[subset[0]]["pooled"]["test"]["attacks"].items():
            cells = []
            for m in subset:
                d = methods[m]
                held = d["loso"]["aggregate"]["attacks"][attack]["verified_exact"]
                orig = d["pooled"]["test"]["attacks"][attack]["verified_exact"]
                cells.append(f"{held} vs {orig}")
            lines.append(f"| {LABELS[attack]} | {r['n']} | " + " | ".join(cells) + " |")
        lines.append("")
    r = methods[SPEED]["loso"]["aggregate"]
    lines += [f"Blind 1.05× verification reaches {r['attacks']['crf28_speed_105']['verified_exact']}/30 "
              f"with {fmt(r['clean_true_key'])} clean fixed-key positives. Deflicker and the three "
              "additional six-clip speeds are evaluation-only for this detector.", "",
              "## Cross-engine transfer", "",
              "Each cutoff uses only the source engine. All counts and rates use the target engine.", "",
              "| Fit → test | Method | p99 | Wrong keys | Clean fixed key | Clean wrong keys |",
              "|---|---|---:|---:|---:|---:|"]
    for m, d in methods.items():
        for direction, fold in d["cross_engine"].items():
            r = fold["test"]
            lines.append(f"| {direction.replace('_to_', ' → ')} | {m} | {fold['fit']['threshold']:.12f} | "
                         f"{fmt(r['wrong_key'])} | {fmt(r['clean_true_key'])} | {fmt(r['clean_wrong_key'])} |")
    for subset in (METHODS, (SPEED,)):
        attacks = methods[subset[0]]["pooled"]["test"]["attacks"]
        lines += ["", "| Fit → test | Method | " + " | ".join(LABELS[a] for a in attacks) + " |",
                  "|---|---|" + "---:|" * len(attacks)]
        for m in subset:
            for direction, fold in methods[m]["cross_engine"].items():
                cells = [f"{a['verified_exact']}/{a['n']}" for a in fold["test"]["attacks"].values()]
                lines.append(f"| {direction.replace('_to_', ' → ')} | {m} | " + " | ".join(cells) + " |")
    lines += ["", "## Key-disjoint calibration", "",
              "All scenes are shared here. Split A fits wrong-key indices 0–49 and tests 50–99. "
              "Split B reverses the halves. Each wrong score contributes once to the combined test.", "",
              "| Method | p99 A | FPR A | p99 B | FPR B | Combined | Clean wrong keys |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for m, d in methods.items():
        split = d["key_disjoint"]
        cells = [f"{h['fit']['threshold']:.12f} | {fmt(h['test']['wrong_key'])}" for h in split["folds"]]
        lines.append(f"| {m} | {cells[0]} | {cells[1]} | {fmt(split['wrong_key'])} | {fmt(split['clean_wrong_key'])} |")
    lines += ["", "## Paired evidence at frozen pooled cutoffs", "",
              "FlatVar uses a paired sign test on the 29 scenes with measurable flat interiors. "
              "Lower variance wins. Binary recovery uses exact McNemar tests matched by scene and attack. "
              "All p-values are two-sided and unadjusted, excluding ties. The group check signs the "
              "summed difference within each story or Manim scene, giving one vote per group. "
              "The 66 stress-test pairs reuse six scenes, so the pair-level p-values there are exploratory.", "",
              "| Endpoint | Comparator | RM vs baseline | RM wins / losses / ties | Pair p | Group wins / losses / ties | Group p |",
              "|---|---|---|---:|---:|---:|---:|"]
    for endpoint, tests in report["paired_tests"].items():
        for m, r in tests.items():
            g = r["group_sign"]
            totals = (f"{r['wins']}/{r['n']} lower" if endpoint == "FlatVar" else
                      f"{r['rm_verified']}/{r['n']} vs {r['baseline_verified']}/{r['n']}")
            lines.append(f"| {endpoint} | {m} | {totals} | {r['wins']} / {r['losses']} / {r['ties']} | "
                         f"{r['p_two_sided']:.6g} | {g['wins']} / {g['losses']} / {g['ties']} | {g['p_two_sided']:.6g} |")
    lines += ["", "The crop + color advantage over PixelSeal is inconclusive. The difference from TrustMark-Q "
              "across 11 attacks also falls short of the 5% level when each scene gets one vote. "
              "The six-scene tests use the original stress-test decisions. TrustMark-Q, RivaGAN and DWT-DCT-SVD "
              "each provide 33,000 non-native wrong scores, while the other four methods reuse V8 cutoffs.", "",
              "The companion JSON includes scene membership, training ranks and ties, every fold, "
              "per-attack wrong-key rates, clean rates, paired contingency counts and input hashes. "
              "Run `.venv/bin/python -B experiments/story_disjoint_audit.py` from the repository root.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    report = compute()
    markdown = summary(report)
    (OUT / "story_disjoint_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (OUT / "story_disjoint_audit.md").write_text(markdown)
