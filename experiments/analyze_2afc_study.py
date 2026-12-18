"""Score completed blinded response files against their private v11 study key."""
import argparse
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_KEY = Path(__file__).resolve().parents[1] / "outputs_replay/study_2afc/private_key.json"
BASELINES = {"videoseal": "VideoSeal", "pixelseal": "PixelSeal", "trustmark_q": "TrustMark-Q"}
LEVELS = ["Pure guess", "Slightly unsure", "Clearly visible"]
CAVEAT = ("Rates count RenderMark selections. Wilson intervals and two-sided exact binomial "
          "tests against 50% pool trials and assume independence. Repeated observers and scenes "
          "limit that inference. Participant sign tests exclude ties and condition on these scenes. "
          "Subgroups are exploratory, with no multiplicity adjustment. Failure to reject chance "
          "does not establish perceptual equivalence. Baselines use different scene subsets.")


def schedule(seed):
    """Mirror the JS unsigned LCG and Fisher-Yates draws, including order."""
    def draw(n):
        nonlocal seed
        seed = (1664525 * seed + 1013904223) % (1 << 32)
        return (seed * n) >> 32

    for block in range(2):
        ids = list(range(1 + 12 * block, 13 + 12 * block))
        for i in range(11, 0, -1):
            j = draw(i + 1)
            ids[i], ids[j] = ids[j], ids[i]
        for trial in ids:
            yield trial, "x" if draw(2) else "y"


def exact(k, n):
    # At p=1/2 the probability-ordered two-sided test has symmetric tails.
    if n == 0:
        return None
    m = min(k, n - k)
    if 2 * m >= n - 1:
        return 1.0
    term = total = 1
    for i in range(1, m + 1):
        term = term * (n - i + 1) // i
        total += term
    return (2 * total) / (1 << n)


def stats(values):
    k, n = sum(values), len(values)
    result = dict(k=k, n=n, rate=None, wilson95=None, p_two_sided=exact(k, n))
    if n:
        p = k / n
        z = 1.959963984540054
        center = (p + z*z / (2*n)) / (1 + z*z/n)
        half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
        result.update(rate=p, wilson95=[max(0, center-half), min(1, center+half)])
    return result


def subject_summary(counts):
    above, below = sum(k > 6 for k in counts), sum(k < 6 for k in counts)
    return dict(score_histogram=dict(sorted(Counter(counts).items())), above=above, below=below,
                tied=len(counts)-above-below, sign_p_two_sided=exact(above, above+below))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def validate_key(key):
    check(key["version"] == 11 and len(key["trials"]) == 24 and len(key["scenes"]) == 12,
          "Unexpected study version or size")
    methods = Counter()
    for block in (1, 2):
        scenes = set()
        for i in range(1 + (block-1)*12, 1 + block*12):
            t = key["trials"][str(i)]
            scenes.add(t["scene"])
            pair = [t["clips"][s]["method"] for s in "xy"]
            check(t["block"] == block and pair.count("unified") == 1, f"Invalid pair {i}")
            pair.remove("unified")
            check(pair[0] in (["clean"] if block == 1 else BASELINES), f"Invalid baseline {i}")
            if block == 2:
                methods[pair[0]] += 1
        check(scenes == set(key["scenes"]), "Each scene must occur once per block")
    check(methods == {m: 4 for m in BASELINES}, "Expected four pairs per baseline")


def decode(response, key):
    check(response["version"] == 11 and response["study_id"] == key["study_id"],
          "Wrong study or key")
    check(re.fullmatch(r"[A-Za-z0-9_-]{1,40}", response["participant_id"]), "Invalid participant ID")
    seed = response["seed"]
    check(type(seed) is int and 0 <= seed < 2**32, "Invalid seed")
    check(len(response["responses"]) == 24, "Expected 24 completed trials")
    for row, (trial, a) in zip(response["responses"], schedule(seed)):
        check(type(row["trial"]) is int and (row["trial"], row["a"]) == (trial, a),
              f"Order or side differs from seed at trial {trial}")
        check(row["choice"] in ("A", "B"), "Invalid choice")
        check(type(row["rt_ms"]) is int and type(row["elapsed_ms"]) is int
              and 0 <= row["rt_ms"] <= row["elapsed_ms"], "Invalid timing")
        c = row["confidence"]
        check((type(c) is int and 1 <= c <= 3) if trial <= 12 else c is None,
              "Missing or invalid confidence")
        t = key["trials"][str(trial)]
        chosen = a if row["choice"] == "A" else ("y" if a == "x" else "x")
        success = int(t["clips"][chosen]["method"] == "unified")
        yield t, success, c, row["rt_ms"]


def analyze(directory, key):
    validate_key(key)
    files = sorted(directory.glob("response_*.json"))
    check(files, f"No response_*.json found under {directory}")
    ids = set()
    detections, preferences = [], []
    by_bucket, votes = defaultdict(list), defaultdict(list)
    confidence = {c: [] for c in LEVELS}
    baseline = {m: [] for m in BASELINES.values()}
    scene_method = {}
    scores, times = [[], []], [[], []]
    for file in files:
        try:
            response = json.loads(file.read_text())
            rows = list(decode(response, key))
            pid = response["participant_id"].casefold()
            check(pid not in ids, "Duplicate participant ID")
            ids.add(pid)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{file.name}: {exc}") from exc
        for j in range(2):
            scores[j].append(sum(r[1] for r in rows[12*j:12*j+12]))
        for t, success, c, rt in rows:
            name = t["scene"]
            times[t["block"]-1].append(rt)
            if t["block"] == 1:
                detections.append(success)
                by_bucket[key["scenes"][name]["bucket"]].append(success)
                confidence[LEVELS[c-1]].append(success)
            else:
                method = next(x["method"] for x in t["clips"].values() if x["method"] != "unified")
                scene_method[name] = BASELINES[method]
                preferences.append(success)
                baseline[BASELINES[method]].append(success)
                votes[name].append(success)

    def summarize(groups):
        return {name: stats(values) for name, values in groups.items()}

    n = len(ids)
    scenes = {}
    for name, values in sorted(votes.items()):
        k = sum(values)
        scenes[name] = dict(baseline=scene_method[name], k=k, n=n, consensus=max(k, n-k)/n,
                            majority="Tie" if 2*k == n else "RenderMark" if 2*k > n else scene_method[name])
    # Labels are aligned to method before comparing two distinct raters.
    agreement = kappa = None
    if n > 1:
        agreement = statistics.mean((sum(v)*(sum(v)-1) + (n-sum(v))*(n-sum(v)-1)) / (n*(n-1))
                                    for v in votes.values())
        kappa = 2*agreement - 1  # Randolph's free-marginal kappa for two categories.
    return dict(study_id=key["study_id"], participants=n, notes=CAVEAT,
                detection=dict(overall=stats(detections), by_bucket=summarize(by_bucket),
                               by_confidence=summarize(confidence), participants=subject_summary(scores[0]),
                               median_rt_ms=statistics.median(times[0])),
                preference=dict(overall=stats(preferences), by_baseline=summarize(baseline),
                                per_scene=scenes, mean_pairwise_agreement=agreement, randolph_kappa=kappa,
                                participants=subject_summary(scores[1]), median_rt_ms=statistics.median(times[1])))


def tables(report):
    d, p = report["detection"], report["preference"]
    rows = [("Detection", d["overall"]), *d["by_bucket"].items(), *d["by_confidence"].items(),
            ("Preference", p["overall"]), *[("vs. " + m, v) for m, v in p["by_baseline"].items()]]
    md = ["# Blinded video comparisons", "", f"Study \x60{report['study_id']}\x60 · {report['participants']} participants",
          "", CAVEAT, "", "| Condition | k/n | Rate (%) | Wilson 95% CI (%) | Exact p |",
          "|:---|---:|---:|---:|---:|"]
    tex = [r"\begin{tabular}{lrrrr}", r"\hline",
           r"Condition & $k/n$ & Rate (\%) & Wilson 95\% CI (\%) & Exact $p$ \\", r"\hline"]
    fmt = lambda v: "n/a" if v is None else f"{v:.4g}"
    for name, s in rows:
        ci = "n/a" if not s["n"] else "[%.1f, %.1f]" % tuple(x*100 for x in s["wilson95"])
        rate = "n/a" if not s["n"] else "%.1f" % (s["rate"]*100)
        fields = [name, f"{s['k']}/{s['n']}", rate, ci, fmt(s["p_two_sided"])]
        md.append("| " + " | ".join(fields) + " |")
        if name == "Preference":
            tex.append(r"\hline")
        tex.append(" & ".join(fields) + r" \\")
    tex.extend([r"\hline", r"\end{tabular}"])
    md.extend(["", "## Participant-level checks", ""])
    for label, part in [("Detection", d), ("Preference", p)]:
        q = part["participants"]
        md.append(f"- {label} — {q['above']} above chance, {q['below']} below, {q['tied']} tied. "
                  f"Sign test p = {fmt(q['sign_p_two_sided'])}. Median response time {part['median_rt_ms']} ms.")
    md.extend(["", "## Preference agreement", "",
               f"Mean pairwise agreement = {fmt(p['mean_pairwise_agreement'])}. "
               f"Randolph's κ = {fmt(p['randolph_kappa'])}. Agreement requires two or more participants.",
               "", "| Scene | Baseline | RenderMark votes | Majority | Consensus |", "|---|---|---:|---|---:|"])
    for name, row in p["per_scene"].items():
        md.append(f"| \x60{name}\x60 | {row['baseline']} | {row['k']}/{row['n']} | "
                  f"{row['majority']} | {row['consensus']:.1%} |")
    return "\n".join(md) + "\n", "\n".join(tex) + "\n"


def smoke_test(key_path, key):
    """Use known aligned outcomes, then run a fresh CLI process. Never mix with real data."""
    with tempfile.TemporaryDirectory(prefix="2afc-v11-") as tmp:
        for participant, seed in enumerate([0, 987654321, 2**32-1]):
            rows = []
            for i, (trial, a) in enumerate(schedule(seed)):
                target = key["trials"][str(trial)]["clips"][a]["method"] == "unified"
                hit = i % 2 == 0 if trial <= 12 else trial % 3 != participant
                rows.append(dict(trial=trial, a=a, choice="A" if hit == target else "B",
                                 confidence=i % 3 + 1 if i < 12 else None, rt_ms=1010, elapsed_ms=1450))
            data = dict(version=11, study_id=key["study_id"], participant_id=f"dummy{participant}",
                        seed=seed, responses=rows, display="Laptop")
            (Path(tmp) / f"response_dummy{participant}.json").write_text(json.dumps(data))
        result = json.loads(subprocess.check_output([
            sys.executable, "-B", __file__, tmp, "--key", str(key_path), "--stdout"]))
        d, p = result["detection"], result["preference"]
        check(d["overall"]["k"] == 18 and d["overall"]["n"] == 36 and d["overall"]["p_two_sided"] == 1,
              "Detection smoke test failed")
        check(abs(d["overall"]["wilson95"][0] - 0.34474) < 0.0001, "Wilson smoke test failed")
        check(all(g["n"] == 12 for g in d["by_confidence"].values()), "Confidence mismatch")
        check(p["overall"]["k"] == 24 and abs(p["overall"]["p_two_sided"] - 0.0652453352) < 1e-8,
              "Exact binomial smoke test failed")
        check(all((g["k"], g["n"]) == (8, 12) for g in p["by_baseline"].values()),
              "Baseline counts failed")
        check(abs(p["randolph_kappa"] + 1/3) < 1e-10, "Agreement smoke test failed")
        check(all(tables(result)), "Table generation failed")
    print("PASS: 3 synthetic participants, 18/36 detections, 24/36 preferences, kappa -1/3. Temporary files removed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses", nargs="?", type=Path)
    parser.add_argument("--key", type=Path, default=DEFAULT_KEY)
    parser.add_argument("--out", type=Path, help="Default: report_v11 inside the response folder")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--stdout", action="store_true", help="Emit only JSON to stdout")
    args = parser.parse_args()
    try:
        key = json.loads(args.key.read_text())
        if args.smoke_test:
            return smoke_test(args.key, key)
        if not args.responses:
            parser.error("Specify a response directory or --smoke-test")
        report = analyze(args.responses, key)
        raw = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        if args.stdout:
            print(raw)
            return
        md, tex = tables(report)
        out = args.out or args.responses / "report_v11"
        out.mkdir(exist_ok=True, parents=True)
        for ext, text in [("json", raw + "\n"), ("md", md), ("tex", tex)]:
            (out / f"study_v11.{ext}").write_text(text, encoding="utf-8")
        print(f"Scored {report['participants']} participants. Reports written to {out}")
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

