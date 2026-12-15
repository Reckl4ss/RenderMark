"""Read-only v9 inputs, resumable symmetric-bank v9b evaluation."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
from pathlib import Path
from time import perf_counter

import run_speed_search_v9 as base
from run_speed_search_v9 import MAIN, CAL, EXTRA, PILOT, v8, average, require, save, read
import numpy as np
from rendermark import speed_search_v9b as sync
from rendermark.speed_search_v9b import DRAWS, PREFIX
from summarize_p0_fairness_v8 import empirical_threshold, clean_rates, decision_score

OUTPUT = v8.ROOT / "outputs_v9_speed_v9b"
KEYS = tuple(v8.KEYS)
DETECTOR = hashlib.sha256(Path(sync.__file__).read_bytes() + base.detector_id().encode()).hexdigest()
REFERENCE = base.OUTPUT / "speed_search_results_v9.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inputs():
    files = {str(p.relative_to(base.OUTPUT)): sha(p) for p in sorted(base.OUTPUT.rglob("*")) if p.is_file()}
    manifest = OUTPUT / "v9_sha256.json"
    if not manifest.exists():
        save(manifest, files)
    require(files == read(manifest), "v9 inputs changed")
    return len(files)


def checkpoint(digest):
    return OUTPUT / "scores" / (digest + ".json")


def summarize_locks(locks):
    return dict(**asdict(locks[0]), wrong_scores=[x.score for x in locks[1:]],
                wrong_speeds=[x.speed for x in locks[1:]], wrong_evaluated=[x.evaluated for x in locks[1:]])


def score(digest):
    """Only a trace identifier crosses into inference. Metadata stays outside."""
    dest = checkpoint(digest)
    trace_sha = sha(base.cache_file(digest))
    if dest.exists():
        cached = read(dest)
        if cached["detector"] == DETECTOR and cached["trace_sha256"] == trace_sha:
            return
    cache, timing = base.load_cache(digest)
    t = perf_counter()
    locks, lengths = sync.search(cache, KEYS)
    t1 = perf_counter()
    bits, phase = base.blind.decode(cache, KEYS[0], locks[DRAWS][0])
    t2 = perf_counter()
    # Audit the exact same 4,095 prefix after all v9b decisions.
    prefix = summarize_locks(locks[PREFIX])
    original = read(base.checkpoint(digest, "unified"))
    require(all(original[k] == val for k, val in prefix.items()), f"Prefix mismatch {digest}")
    row = dict(**summarize_locks(locks[DRAWS]), m_seen=len(cache.y), detector=DETECTOR,
               trace_sha256=trace_sha, decoded_hex=v8.bits_to_bytes(bits).hex(), decoded_phase=int(phase),
               object_draws=DRAWS, prefix_checks=len(KEYS), distinct_lengths=lengths,
               timing=dict(**timing, search_ms=1000 * (t1 - t), payload_ms=1000 * (t2 - t1)))
    save(dest, row)
    print(digest[:10], lengths, f"{(t2-t):.2f}s", flush=True)


def score_all(jobs):
    check_inputs()
    unique = [h for h, methods in base.groups() if "unified" in methods]
    require(len(unique) == 159, "Unexpected input cohort")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(score, digest) for digest in unique]
        for f in as_completed(futures):
            f.result()


def benchmark():
    """Warm one-key timings on the six pilot inputs, checked against the batch."""
    from rendermark import object_extractor_v6 as obj

    dest = OUTPUT / "single_key_timing.json"
    if dest.is_file() and read(dest)["detector"] == DETECTOR:
        return
    runs = []
    for scene, method, attack, path in base.cases():
        if method != "unified" or attack != CAL[0] or scene.id not in PILOT:
            continue
        digest = v8.fingerprint(path)["sha256"]
        batch = read(checkpoint(digest))
        cache, prior = base.load_cache(digest)
        idx = base.blind.ticks(len(cache.y), 1.)
        layout = sync.build_packet_layout(sync.CFG, KEYS[0])
        features = base.blind.object_at(cache, idx)
        bank = sync.null_bank()
        if not runs:
            sync.score_pair(cache, idx, KEYS[:1])
        start = perf_counter()
        reference = obj._candidate_scores(features, layout, bank).max(axis=0)
        middle = perf_counter()
        packed = sync.null_maxima(features, layout)
        stop = perf_counter()
        require(np.array_equal(reference, packed), "Vectorized null is not equivalent")
        del features
        t = perf_counter()
        result, n = sync.search(cache, KEYS[:1])
        lock = result[DRAWS][0]
        t1 = perf_counter()
        bits, phase = base.blind.decode(cache, KEYS[0], lock)
        t2 = perf_counter()
        # The global energy tie-breaker uses a different einsum reduction
        # stride for one key. All ranks, decisions and locks must still match.
        peak_delta = abs(batch["peak"] - lock.peak)
        require(peak_delta <= 1e-12 and
                all(batch[k] == value for k, value in asdict(lock).items() if k != "peak")
                and v8.bits_to_bytes(bits).hex() == batch["decoded_hex"]
                and int(phase) == batch["decoded_phase"], "One-key mismatch")
        runs.append(dict(scene=scene.id, raw_peak_delta=peak_delta, frozen_null_ms=(middle-start)*1000,
                         packed_null_ms=(stop-middle)*1000, max_abs_error=0., distinct_lengths=n,
                         search_ms=(t1-t)*1000, payload_ms=(t2-t1)*1000, cached_ms=(t2-t)*1000,
                         estimated_total_ms=sum(prior.values())+(t2-t)*1000, **prior))
        print(scene.id, f"{(t2-t):.2f}s", flush=True)
    require(len(runs) == 6, "Timing cohort mismatch")
    save(dest, dict(detector=DETECTOR, runs=runs))


def aggregate():
    """Calibrate before reading any payload labels. Clean masters stay held out."""
    n_files = check_inputs()
    fresh = []
    for s, m, a, p in base.cases():
        if m != "unified":
            continue
        source = v8.fingerprint(p)
        h = source["sha256"]
        row = read(checkpoint(h))
        require(row["detector"] == DETECTOR and row["trace_sha256"] == sha(base.cache_file(h)),
                "Stale cache or checkpoint")
        require(row["object_draws"] == DRAWS and row["prefix_checks"] == 101 and
                len(row["wrong_scores"]) == len(row["wrong_speeds"]) == len(row["wrong_evaluated"]) == 100,
                "Incomplete null or keys")
        require(row["n_hat"] == round(row["m_seen"] * row["speed"]), "Invalid nominal length")
        fresh.append(dict(scene=s.id, method=m, attack=a, input=source, **row))
    require(len(fresh) == len({(r["scene"], r["attack"]) for r in fresh}) == 168, "Unexpected grid")
    clean = [r for r in fresh if r["attack"] == "clean"]
    cal = empirical_threshold([r for r in fresh if r["attack"] in CAL])
    require(cal["wrong_n"] == 9000 and cal["rank"] == 8910 and cal["wrong_fpr"] <= .01, "Calibration error")
    cutoff = cal["threshold"]
    negatives = clean_rates(clean, cutoff)
    require(negatives["n"] == 30 and negatives["wrong_key_n"] == 3000, "Clean cohort mismatch")
    for row in fresh:
        row["decision_score"] = decision_score(row["score"])
        row["detected"] = row["decision_score"] > cutoff

    old = read(REFERENCE)
    require(old["protocol"]["keys"] == list(KEYS[1:]), "Key cohort changed")
    rows = {(r["method"], r["scene"], r["attack"]): r for r in old["records"]}
    require(len(rows) == 336, "Comparison grid mismatch")
    # Both controls stay at their own calibrated thresholds. Legacy has no object bank.
    for m in ("unified", "legacy"):
        cohort = [r for r in old["records"] if r["method"] == m]
        original = old["calibration"][m]["multiscale"]
        require(empirical_threshold([r for r in cohort if r["attack"] in CAL]) == original,
                f"Old calibration mismatch: {m}")
        require(clean_rates([r for r in cohort if r["attack"] == "clean"], original["threshold"]) ==
                old["clean"][m], f"Old clean check mismatch: {m}")
        for a in (*MAIN, *EXTRA):
            prev = base.decisions([r for r in cohort if r["attack"] == a], original["threshold"])
            require(all(old["metrics"][m][a][k] == v for k, v in prev.items()), f"Old metrics mismatch: {a}")

    for r in fresh:
        old_row = rows["unified", r["scene"], r["attack"]]
        require(old_row["input"] == r["input"], "Frozen input mismatch")
        if r["attack"] == "clean":
            continue
        truth = old_row["payload_hex"]
        errors = bin(int(r["decoded_hex"], 16) ^ int(truth, 16)).count("1")
        r.update(payload_hex=truth, bit_accuracy=1-errors/32, exact=errors == 0,
                 verified_exact=r["detected"] and errors == 0, true_speed=old_row["true_speed"],
                 speed_abs_error=abs(r["speed"] - old_row["true_speed"]))
    metrics = {}
    for a in (*MAIN, *EXTRA):
        subset = [r for r in fresh if r["attack"] == a]
        require(len(subset) == (6 if a in EXTRA else 30), "Missing test inputs")
        stats = base.decisions(subset, cutoff)
        stats.update(speed_mae=average(r["speed_abs_error"] for r in subset),
                     object_wins=sum(r["branch"] == "object" for r in subset),
                     verified_object=sum(r["branch"] == "object" and r["verified_exact"] for r in subset),
                     cached_ms=average(r["timing"]["search_ms"] + r["timing"]["payload_ms"] for r in subset))
        metrics[a] = stats
    timing = read(OUTPUT / "single_key_timing.json")
    require(timing["detector"] == DETECTOR and len(timing["runs"]) == 6, "Stale timings")
    hashes = {r["input"]["sha256"]: r["distinct_lengths"] for r in fresh}
    return dict(protocol=dict(detector=DETECTOR, source=v8.fingerprint(REFERENCE),
                              object_draws=DRAWS, global_draws=DRAWS, object_key_sha256=sync.BANK_SHA256,
                              object_key_format="rendermark-v6-calibration-{i:05d}, i=0..32767, newline joined",
                              keys=list(KEYS[1:]), calibration_attacks=list(CAL),
                              decision="round(z,12) > nearest-rank 99th percentile of rounded wrong-key maxima",
                              search={k: old["protocol"][k] for k in
                                      ("range", "coarse", "fine", "radius", "top_k", "resampling", "tie")}),
                audit=dict(original_files_unchanged=n_files, unique_inputs=len(hashes),
                           prefix_comparisons=len(hashes) * len(KEYS), unique_scales=sum(hashes.values()),
                           object_null_phase_maxima=sum(hashes.values()) * DRAWS),
                calibration=dict(unified_4095=old["calibration"]["unified"]["multiscale"],
                                 unified_32768=cal, legacy=old["calibration"]["legacy"]["multiscale"]),
                clean=dict(unified_4095=old["clean"]["unified"], unified_32768=negatives,
                           legacy=old["clean"]["legacy"]),
                metrics=dict(unified_4095=old["metrics"]["unified"], unified_32768=metrics,
                             legacy=old["metrics"]["legacy"]),
                timing=timing["runs"], records=fresh)


def markdown(data):
    audit = data["audit"]
    new, old, legacy = "unified_32768", "unified_4095", "legacy"
    metrics = data["metrics"]
    speed = metrics[new][CAL[0]]
    lines = [
        "# Stage 9E · Symmetric pilot calibration (v9b)",
        "",
        f"At 1.05× the upgraded Unified receiver recovers {speed['exact']}/30 exact messages, "
        f"detects {speed['detected']}/30 and verifies {speed['verified_exact']}/30 "
        f"({speed['verified_exact_rate']:.1%}). Verified means all 32 bits are correct and the rounded "
        "score strictly exceeds the receiver's own calibrated cutoff.",
        "",
        "## Calibration and clean checks",
        "",
        "The same 100 Stage 8B wrong keys are replayed on all 30 scenes under CRF28, 1.05× and "
        "crop/color/480p. Each receiver uses the 8,910th smallest of 9,000 rounded maxima. "
        "Decisions use `round(z, 12) > threshold`. Ties fail. The three-attack FPR is in-sample, "
        "with repeated keys and scenes. Clean masters, deflicker and unseen speeds stay outside calibration.",
        "",
        "| Receiver | p99 cutoff | Ties | Calibration FP | Clean true key | Clean wrong keys |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model, label in ((old, "Unified 4,095"), (new, "Unified 32,768"), (legacy, "Legacy Global")):
        c, neg = data["calibration"][model], data["clean"][model]
        lines.append(f"| {label} | {c['threshold']:.12f} | {c['ties_at_threshold']} | "
                     f"{c['wrong_exceeds']}/9000 ({c['wrong_fpr']:.3%}) | "
                     f"{neg['fixed_key_positives']}/30 | {neg['wrong_key_positives']}/3000 "
                     f"({neg['wrong_key_fpr']:.3%}) |")
    lines += ["", "The smallest object p-value changes from 1/4096 to 1/32769. After the unchanged "
              "two-branch Bonferroni correction the object ceiling rises from 3.297193345692 to "
              "3.841938174091. The old ceiling coincided with the 4,095-draw cutoff. "
              "Equal global and object p-values still select global.",
              "", "## Verified recovery", "",
              "Every count includes all inputs. Legacy Global uses the original global bank. "
              "Its decisions were rechecked from the original records. "
              "The Stage 8B column uses the original single-scale Unified decision and its "
              "published seven-attack cutoff. No such control was run for the three held-out ratios.",
              "", "| Attack | Stage 8B single | Unified 4,095 | Unified 32,768 | Change vs 4,095 | Legacy Global |",
              "|---|---:|---:|---:|---:|---:|"]

    def verified(stats):
        return f"{stats['verified_exact']}/{stats['n']} ({stats['verified_exact_rate']:.1%})"

    for a in (*MAIN, *EXTRA):
        before, after, control = (metrics[x][a] for x in (old, new, legacy))
        delta = after["verified_exact"] - before["verified_exact"]
        single = verified(before["single"]) if a in MAIN else "—"
        lines.append(f"| {a} | {single} | {verified(before)} | {verified(after)} | {delta:+d} | {verified(control)} |")
    lines += ["", "## Unified 32,768 details", "",
              "Speed MAE includes undetected clips. Held-out ratios use the same three HTML and three "
              "Manim pilot scenes, so these checks cover ratio transfer within the cohort.",
              "", "| Attack | Bit accuracy | Exact | Detected | Verified object wins / object wins | Speed MAE |",
              "|---|---:|---:|---:|---:|---:|"]
    for a, s in metrics[new].items():
        lines.append(f"| {a} | {s['bit_accuracy']:.2%} | {s['exact']}/{s['n']} | "
                     f"{s['detected']}/{s['n']} | {s['verified_object']}/{s['object_wins']} | {s['speed_mae']:.5f} |")
    for r in data["records"]:
        if r["attack"] in EXTRA and r["exact"] and not r["detected"]:
            lines += ["", f"At {r['true_speed']:.2f}×, `{r['scene']}` recovered all bits but its "
                      f"{r['branch']} score of {r['decision_score']:.12f} did not clear the threshold "
                      f"(estimated speed {r['speed']:.3f}×)."]

    def mean(field):
        return average(r[field] for r in data["timing"])

    main_ms = average(r["timing"]["search_ms"] + r["timing"]["payload_ms"]
                      for r in data["records"] if r["attack"] in MAIN)
    lines += ["", "## Runtime and numerical equivalence", "",
              "Warm one-key means over six 1.05× pilot videos. The end-to-end estimate adds the original "
              "video decode and feature pass to the measured cached time. No videos were re-encoded.",
              "", "| Search ms | Payload ms | Cached total ms | Estimated end-to-end ms |",
              "|---:|---:|---:|---:|",
              f"| {mean('search_ms'):.1f} | {mean('payload_ms'):.1f} | {mean('cached_ms'):.1f} | "
              f"{mean('estimated_total_ms'):.1f} |", "",
              f"One full 32,768-draw object bank at one scale averaged {mean('frozen_null_ms'):.1f} ms "
              f"with the frozen v6 calculation and {mean('packed_null_ms'):.1f} ms with packed BLAS "
              f"({mean('frozen_null_ms') / mean('packed_null_ms'):.2f}×). All 196,608 raw phase maxima match "
              "exactly on the six inputs. The six one-key calibrated scores, speeds, branches, phases "
              "and decoded messages match their 101-key batches exactly. "
              f"The largest absolute drift in raw tie-breaking energy was "
              f"{max(r['raw_peak_delta'] for r in data['timing']):.3g} due to summation order. "
              f"Main-attack batches averaged {main_ms:.1f} ms per clip from cached traces, including audits "
              "and one message decode. Batch times include concurrent local workloads.",
              "", "## Protocol and provenance", "",
              "The receiver uses observed traces only. Nearest-tick indices come from n = round(M × s). "
              "Each key searches 0.900–1.120 in 0.005 steps and refines its top two distinct lengths "
              "within ±0.005 in 0.001 steps. The tie rules, motion weighting, 160 phases, held-out folds "
              "and hue fit match v9. The decoder runs after the final lock.",
              "", "The object bank extends the frozen deterministic key sequence to indices 0–32767. "
              "Every scale computes all 32,768 null maxima before any rank is taken. The global bank stays "
              "at 32,768. The first 4,095 object maxima separately audit the original search, with independent "
              "candidate refinement. The accelerated calculation concatenates phase columns for BLAS and "
              "reuses identical Y signs. It preserves the frozen float64 promotion before the final float32 cast.",
              "", f"Across {audit['unique_inputs']} unique inputs and {audit['unique_scales']:,} distinct "
              f"input/length pairs, the run evaluated {audit['object_null_phase_maxima']:,} object phase maxima. "
              f"All {audit['prefix_comparisons']:,} unique input/key prefix checks match the original locks' "
              f"scores and speeds. SHA-256 verified all {audit['original_files_unchanged']} original output files. "
              "Byte-identical inputs share computation and retain separate evaluation rows.",
              "", "Resume with `.venv/bin/python experiments/run_speed_search_v9b.py --jobs 6`. "
              "See [per-clip results](speed_search_results_v9b.json) and [the v9 manifest](v9_sha256.json).", ""]
    return "\n".join(lines)


def report():
    data = aggregate()
    save(OUTPUT / "speed_search_results_v9b.json", data)
    path = OUTPUT / "speed_search_summary_v9b.md"
    path.write_text(markdown(data))
    print(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("all", "score", "benchmark", "report"), default="all")
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    if args.jobs < 1:
        p.error("Expected positive --jobs")
    if args.phase in ("all", "score"):
        score_all(args.jobs)
    if args.phase in ("all", "benchmark"):
        benchmark()
    if args.phase in ("all", "report"):
        report()


if __name__ == "__main__":
    main()
