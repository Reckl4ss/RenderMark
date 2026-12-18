"""Blind speed-synchronization offline benchmark. All inference checkpoints are truth-free."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

for var in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np

import run_p0_fairness_v8 as v8
from rendermark import speed_search_v9 as blind
from benchmark_io import ffmpeg
from score_rendermark_v8 import frozen_attack

OUTPUT = v8.ROOT / "outputs_v9_speed"
METHODS = ("unified", "legacy")
PILOT = ("glm_low/vvb_W0052/shot_02", "glm_low/vvb_D0088/shot_03", "glm_low/vvb_D0032/shot_01",
         "black_pythagorean_proof", "light_static_architecture", "dark_gradient_descent")
CAL = ("crf28_speed_105", "crf28", "crf28_crop10_color_480p")
MAIN = (*CAL, "adaptive_global_deflicker")
EXTRA = {f"crf28_speed_{v:03d}": v / 100 for v in (95, 103, 108)}


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    pending = path.with_suffix(".pending.json")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    pending.replace(path)


def unseen(scene, method, name):
    return OUTPUT / "unseen_speeds" / scene.slug / method / (name + ".mp4")


def encode(scene, method, name):
    source = v8.frozen_master(scene, method)
    path = unseen(scene, method, name)
    meta = path.with_suffix(".json")
    filters = f"format=yuv444p,setpts=PTS/{EXTRA[name]:.2f},fps=30"
    master = v8.fingerprint(source)
    if meta.exists() and path.exists():
        data = read(meta)
        if data == dict(master=master, video=v8.fingerprint(path), filters=filters):
            return
        raise ValueError(f"Unexpected existing video {path}")
    path.parent.mkdir(exist_ok=True, parents=True)
    pending = path.with_suffix(".pending.mp4")
    ffmpeg(["-threads", "2", "-i", str(source), "-an", "-vf", filters, "-c:v", "libx264",
            "-preset", "medium", "-crf", "28", "-pix_fmt", "yuv420p", "-threads", "3", str(pending)])
    info = v8.video_info(pending)
    if (info["width"], info["height"], info["fps"], info["pix_fmt"]) != (1280, 720, 30, "yuv420p"):
        raise ValueError(info)
    pending.replace(path)
    save(meta, dict(master=master, video=v8.fingerprint(path), filters=filters))


def catalog():
    scenes = {s.id: s for s in v8.v7.scene_catalog()}
    if len(scenes) != 30 or not set(PILOT).issubset(scenes):
        raise ValueError("Stage 8B cohort mismatch")
    return [scenes[k] for k in dict.fromkeys((*PILOT, *scenes))]


def cases():
    scenes = catalog()
    for attack in (*MAIN, "clean", *EXTRA):
        for s in scenes:
            if attack in EXTRA and s.id not in PILOT:
                continue
            for m in METHODS:
                if attack in EXTRA:
                    path = unseen(s, m, attack)
                elif attack == "clean":
                    path = v8.clean_master(s)
                else:
                    path = frozen_attack(s, m, attack)
                yield s, m, attack, path


def cache_file(digest):
    return OUTPUT / "traces" / (digest + ".npz")


def prepare(task):
    path, digest, objects = task
    dest = cache_file(digest)
    if dest.exists():
        return
    t = perf_counter()
    frames, fps = v8.decode_video(path)
    decoded = perf_counter()
    traces = blind.cache_traces(frames, fps, objects=objects)
    end = perf_counter()
    dest.parent.mkdir(exist_ok=True, parents=True)
    pending = dest.with_suffix(".pending.npz")
    np.savez(pending, **{k: v for k, v in vars(traces).items() if v is not None},
             decode_ms=1000 * (decoded - t), trace_ms=1000 * (end - decoded))
    pending.replace(dest)
    print(f"Cached {path.parent.name}/{path.name} {end - t:.2f}s", flush=True)


def prepare_all(jobs):
    sources = {}
    for s, m, attack, path in cases():
        if attack in EXTRA:
            encode(s, m, attack)
        digest = v8.fingerprint(path)["sha256"]
        objects = m == "unified" or (digest in sources and sources[digest][2])
        sources[digest] = (path, digest, objects)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for _ in pool.map(prepare, sources.values()):
            pass


def load_cache(digest):
    with np.load(cache_file(digest)) as z:
        return (blind.Traces(**{k: z[k] for k in z.files if not k.endswith("_ms")}),
                dict(decode_ms=float(z["decode_ms"]), trace_ms=float(z["trace_ms"])))


def pilot_one(item):
    s, m, attack, path = item
    digest = v8.fingerprint(path)["sha256"]
    cache, _ = load_cache(digest)
    native = blind.score_at(cache, blind.ticks(len(cache.y), 1.), v8.KEYS, unified=m == "unified")[m]
    from dataclasses import asdict
    data = []
    for step in (10, 5):
        start = perf_counter()
        lock = blind.search(cache, (v8.KEY,), methods=(m,), coarse=step, refine=False)[m][0]
        data.append(dict(scene=s.id, method=m, step=step / 1000, ms=1000 * (perf_counter() - start),
                         identity_z=native.z.tolist(), detector=detector_id(),
                         **asdict(lock)))
    print(data, flush=True)
    return data


def pilot(jobs):
    selected = [c for c in cases() if c[2] == CAL[0] and c[0].id in PILOT]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = [r for pair in pool.map(pilot_one, selected) for r in pair]
    save(OUTPUT / "coarse_pilot.json", rows)


def benchmark():
    """Replay the production one-key path, excluding the separate video pass."""
    path = OUTPUT / "single_key_timing.json"
    if path.exists() and read(path)["detector"] == detector_id():
        return
    rows = []
    for s, m, attack, source in cases():
        if s.id not in PILOT or attack != CAL[0]:
            continue
        digest = v8.fingerprint(source)["sha256"]
        cache, timing = load_cache(digest)
        if not rows:
            blind.score_at(cache, blind.ticks(len(cache.y), 1.), (v8.KEY,))
        t = perf_counter()
        lock = blind.search(cache, (v8.KEY,), methods=(m,))[m][0]
        decode_start = perf_counter()
        bits, _ = blind.decode(cache, v8.KEY, lock)
        end = perf_counter()
        batched = read(checkpoint(digest, m))
        require((lock.score, lock.speed, v8.bits_to_bytes(bits).hex()) ==
                (batched["score"], batched["speed"], batched["decoded_hex"]), "One-key mismatch")
        rows.append(dict(scene=s.id, method=m, single_search_ms=1000 * (decode_start - t),
                         payload_ms=1000 * (end - decode_start), cached_total_ms=1000 * (end - t),
                         **timing, estimated_total_ms=sum(timing.values()) + 1000 * (end - t)))
        print(s.id, m, round(rows[-1]["cached_total_ms"]), flush=True)
    require(len(rows) == 12, "Incomplete timing cohort")
    save(path, dict(detector=detector_id(), records=rows))


def checkpoint(digest, method):
    return OUTPUT / "scores" / method / (digest + ".json")


def detector_id():
    return hashlib.sha256(Path(blind.__file__).read_bytes() +
                          json.dumps(v8.KEYS).encode()).hexdigest()


def score_group(task):
    from dataclasses import asdict
    digest, methods = task
    code = detector_id()
    methods = tuple(m for m in methods if not checkpoint(digest, m).exists()
                    or read(checkpoint(digest, m))["detector"] != code)
    if not methods:
        return
    cache, timing = load_cache(digest)
    start = perf_counter()
    results = blind.search(cache, v8.KEYS, methods=methods)
    search_ms = 1000 * (perf_counter() - start)
    for m, locks in results.items():
        start = perf_counter()
        bits, phase = blind.decode(cache, v8.KEY, locks[0])
        decode_ms = 1000 * (perf_counter() - start)
        row = dict(**asdict(locks[0]), detector=code, m_seen=len(cache.y), decoded_phase=int(phase),
                   decoded_hex=v8.bits_to_bytes(bits).hex(), wrong_scores=[x.score for x in locks[1:]],
                   wrong_speeds=[x.speed for x in locks[1:]], wrong_evaluated=[x.evaluated for x in locks[1:]],
                   timing=dict(**timing, search_ms=search_ms, payload_ms=decode_ms, shared=list(methods)))
        save(checkpoint(digest, m), row)
    print(f"{digest[:8]} {'+'.join(methods)} {search_ms:.0f}ms", flush=True)


def groups():
    groups_by_hash = {}
    for s, m, attack, path in cases():
        digest = v8.fingerprint(path)["sha256"]
        group = groups_by_hash.setdefault(digest, [])
        if m not in group:
            group.append(m)
    return list(groups_by_hash.items())


def score_all(jobs, *, prepared_only=False):
    tasks = [(h, methods) for h, methods in groups() if not prepared_only or cache_file(h).exists()]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for _ in pool.map(score_group, tasks):
            pass


def average(values):
    return float(np.mean(list(values)))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def decisions(rows, threshold):
    from summarize_p0_fairness_v8 import decision_score
    detected = [decision_score(r["score"]) > threshold for r in rows]
    verified = [flag and r["exact"] for r, flag in zip(rows, detected)]
    n = len(rows)
    return dict(n=n, bit_accuracy=average(r["bit_accuracy"] for r in rows),
                exact=sum(r["exact"] for r in rows), exact_rate=average(r["exact"] for r in rows),
                detected=sum(detected), tpr=average(detected),
                verified_exact=sum(verified), verified_exact_rate=average(verified))


def assemble():
    """All pilot decisions, decoding and calibration finish before opening truth."""
    from summarize_p0_fairness_v8 import empirical_threshold, clean_rates, decision_score
    code = detector_id()
    rows = []
    for s, m, attack, path in cases():
        src = v8.fingerprint(path)
        entry = read(checkpoint(src["sha256"], m))
        require(entry["detector"] == code, "Stale scoring checkpoint")
        require(len(entry["wrong_scores"]) == len(entry["wrong_speeds"]) ==
                len(entry["wrong_evaluated"]) == 100, "Missing keys")
        require(entry["n_hat"] == round(entry["m_seen"] * entry["speed"]), "Invalid nominal length")
        require(all(.9 <= x <= 1.12 for x in [entry["speed"], *entry["wrong_speeds"]]), "Invalid scale")
        rows.append(dict(scene=s.id, method=m, attack=attack, input=src, **entry))
    require(len({(r["scene"], r["method"], r["attack"]) for r in rows}) == len(rows) == 336,
            "Incomplete or duplicate grid")

    def subset(m, attacks):
        return [r for r in rows if r["method"] == m and r["attack"] in attacks]

    calibration, clean = {}, {}
    for m in METHODS:
        wrong = subset(m, CAL)
        negatives = subset(m, ("clean",))
        threshold = empirical_threshold(wrong)
        require(threshold["wrong_n"] == 9000 and threshold["wrong_fpr"] <= .01, "Invalid calibration")
        calibration[m] = dict(multiscale=threshold, clean_wrong_only=empirical_threshold(negatives),
                              pooled_wrong=empirical_threshold(wrong + negatives))
        clean[m] = clean_rates(negatives, threshold["threshold"])
        for row in subset(m, (*MAIN, *EXTRA, "clean")):
            row["decision_score"] = decision_score(row["score"])
            row["detected"] = row["decision_score"] > threshold["threshold"]

    reference = v8.OUTPUT / "p0_fairness_v8.json"
    baseline = read(reference)
    require(baseline["protocol"]["wrong_keys"] == list(v8.KEYS[1:]), "Key cohort mismatch")
    ref = {s["scene"]: s for s in baseline["scenes"]}
    require(len(ref) == 30, "Missing reference scene")
    for row in rows:
        m, attack = row["method"], row["attack"]
        original = ref[row["scene"]]
        if attack == "clean":
            require(row["input"] == original["clean"][m]["source"], "Clean video mismatch")
            continue
        if attack in MAIN:
            old = original["scores"][m][attack]
            require(row["input"] == old["input"], "Frozen input mismatch")
            row["single"] = {k: old[k] for k in ("score", "bit_accuracy", "exact", "decoded_hex")}
            row["single"]["detected"] = decision_score(old["score"]) > baseline["calibration"][m]["threshold"]
        else:
            meta = read((v8.ROOT / row["input"]["path"]).with_suffix(".json"))
            require(meta["video"] == row["input"] and meta["master"] == original["quality"][m]["marked_master"],
                    "Unseen input provenance mismatch")
            row["generation"] = meta
        truth = original["payload_hex"]
        errors = bin(int(truth, 16) ^ int(row["decoded_hex"], 16)).count("1")
        speed = EXTRA.get(attack, 1.05 if attack == CAL[0] else 1.)
        row.update(payload_hex=truth, exact=errors == 0, bit_accuracy=1 - errors / 32,
                   verified_exact=errors == 0 and row["detected"], true_speed=speed,
                   speed_abs_error=abs(row["speed"] - speed))

    table = {}
    for m in METHODS:
        old = baseline["calibration"][m]
        matched = empirical_threshold([s["scores"][m][a] for s in ref.values() for a in CAL])
        calibration[m].update(stage8b=old, single_matched=matched)
        table[m] = {}
        for attack in (*MAIN, *EXTRA):
            group = subset(m, (attack,))
            require(len(group) == (30 if attack in MAIN else 6), "Incomplete attack")
            stats = decisions(group, calibration[m]["multiscale"]["threshold"])
            stats.update(speed_mae=average(r["speed_abs_error"] for r in group),
                         speed_max_error=max(r["speed_abs_error"] for r in group),
                         object_wins=sum(r["branch"] == "object" for r in group),
                         mean_unique_scales=average(r["evaluated"] for r in group))
            stats["timing_ms"] = {k: average(r["timing"][k] for r in group)
                                  for k in ("decode_ms", "trace_ms", "search_ms", "payload_ms")}
            stats["timing_ms"]["total"] = sum(stats["timing_ms"].values())
            if attack in MAIN:
                stats["single"] = decisions([r["single"] for r in group], old["threshold"])
            table[m][attack] = stats

    pilot_data = read(OUTPUT / "coarse_pilot.json")
    deviations = []
    for item in pilot_data:
        require(item["detector"] == code, "Stale pilot checkpoint")
        old = ref[item["scene"]]["scores"][item["method"]][CAL[0]]
        deviations.extend(np.abs(np.array(item["identity_z"]) - [old["score"], *old["wrong_scores"]]))
    identity_error = float(max(deviations))
    require(identity_error <= 1e-12, f"Identity mismatch {identity_error}")
    pilot_summary = {}
    for m in METHODS:
        pilot_summary[m] = {}
        for step in (.01, .005):
            group = [x for x in pilot_data if x["method"] == m and x["step"] == step]
            require({x["scene"] for x in group} == set(PILOT) and len(group) == 6, "Missing pilot comparison")
            pilot_summary[m][str(step)] = dict(
                mean_ms=average(x["ms"] for x in group),
                mean_peak_z=average(x["score"] for x in group),
                mae=average(abs(x["speed"] - 1.05) for x in group),
                within_005=sum(abs(x["speed"] - 1.05) <= .0050000001 for x in group))
    timing = read(OUTPUT / "single_key_timing.json")
    require(timing["detector"] == code and len(timing["records"]) == 12, "Invalid single-key timing")
    return dict(protocol=dict(code_sha256=code, source=v8.fingerprint(reference), keys=list(v8.KEYS[1:]),
                              range=[.9, 1.12], coarse=.005, fine=.001, radius=.005, top_k=2,
                              global_null=blind.GLOBAL_NULL_TRIALS, object_null=blind.obj.DEFAULT_NULL_TRIALS,
                              resampling="n=round(M*s), observed index=min(M-1, floor(i*M/n + 0.5))",
                              tie="pilot energy (global) or raw held-out score (object), then grid closest to n/M",
                              calibration_attacks=CAL, pilot_ids=PILOT, decision="round(z,12) > nearest rank p99",
                              timing="wall ms per input, 101 keys in one batch, shared methods charged full cost"),
                calibration=calibration, clean=clean, metrics=table, coarse_pilot=pilot_summary,
                identity=dict(comparisons=len(deviations) // 2, max_abs_error=identity_error),
                single_key=timing["records"], pilot_records=pilot_data, records=rows)


def format_report(data):
    u = data["metrics"]["unified"][CAL[0]]
    g = data["metrics"]["legacy"][CAL[0]]
    cost = data["metrics"]["unified"][MAIN[-1]]
    lines = [
        "# Blind speed synchronization",
        "",
        "## Main finding",
        "",
        f"At 1.05×, exact message recovery rises from {u['single']['exact']}/30 to {u['exact']}/30 for Unified "
        f"and from {g['single']['exact']}/30 to {g['exact']}/30 for Legacy. After the strict wrong-key test, "
        f"{u['verified_exact']}/30 Unified and {g['verified_exact']}/30 Legacy messages remain verified. "
        f"Under adaptive global deflicker, verified Unified recovery changes from "
        f"{cost['single']['verified_exact']}/30 to {cost['verified_exact']}/30. "
        "This loss must be included when comparing the benefits of speed search.",
        "",
        "## Blind selection",
        "",
        "The receiver sees only the observed 30 Hz frames, public packet geometry and test keys. "
        "It caches the flat-interior RGB residuals, region support and both motion traces once. "
        "Nearest-tick sampling uses n = round(M × s) and j = min(M − 1, floor(i × M / n + 0.5)). "
        "Equal n gives exactly the same samples, so reported grid resolution is finer than identifiable speed.",
        "",
        "Each key and method searches 0.900–1.120 every 0.005, then ±0.005 every 0.001 around its own "
        "two best distinct lengths. Each candidate repeats all 160 phases and the original 32,768 global "
        "and 4,095 object null trials with v6 two-fold fitting. Legacy maximizes global z. Unified maximizes "
        "the v7 Bonferroni z. Equal ranks use color pilot energy or the held-out object peak, then proximity "
        "to n/M and to unity. Only the winning branch and speed are decoded. Reference bits enter at evaluation.",
        "",
        f"At s = 1, the 12 pilot inputs × 101 keys agree with the Stage 8B scores to a maximum absolute "
        f"error of {data['identity']['max_abs_error']:.3g}.",
        "",
        "## Thresholds and independent clean checks",
        "",
        "Scores are rounded to 12 decimal places. Detection requires a strict exceedance of the nearest-rank "
        "99th percentile. Stage 8B used 21,000 wrong-key scores across seven attacks. The matched single-scale "
        "and new multi-scale columns each use the same 9,000 trials from CRF28, 1.05× and crop/color/480p. "
        "The 100 Stage 8B wrong keys are reused across scenes. Trials are correlated. Calibration FPR is in-sample.",
        "",
        "| Method | Stage 8B | Matched single | Blind | Wrong > blind | Clean true | Clean wrong |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in METHODS:
        cal, clean = data["calibration"][m], data["clean"][m]
        z = cal["multiscale"]
        lines.append(f"| {m} | {cal['stage8b']['threshold']:.12f} | {cal['single_matched']['threshold']:.12f} | "
                     f"{z['threshold']:.12f} | {z['wrong_exceeds']}/9000 ({z['wrong_fpr']:.3%}) | "
                     f"{clean['fixed_key_positives']}/30 | {clean['wrong_key_positives']}/3000 "
                     f"({clean['wrong_key_fpr']:.3%}) |")
    lines += ["", "Clean masters are held out of the decision threshold. Secondary p99 estimates from the "
              "3,000 clean wrong-key maxima and from all 12,000 wrong-key maxima are shown for sensitivity.",
              "", "| Method | Clean only | Pooled |", "|---|---:|---:|"]
    for m in METHODS:
        c = data["calibration"][m]
        lines.append(f"| {m} | {c['clean_wrong_only']['threshold']:.12f} | {c['pooled_wrong']['threshold']:.12f} |")
    from scipy.special import ndtri
    cap = round(float(-ndtri(2 / (blind.obj.DEFAULT_NULL_TRIALS + 1))), 12)
    cutoff = data["calibration"]["unified"]["multiscale"]["threshold"]
    saturated = [r for r in data["records"] if r["attack"] in MAIN and r["method"] == "unified"
                 and r["branch"] == "object" and r["decision_score"] == cap]
    lines += ["", f"The 4,095-draw object bank caps object-winning Unified scores at {cap:.12f}. "
              f"{len(saturated)} object winners reached this ceiling across the four main attacks. "
              + ("The strict threshold blocks all object winners, including correct messages at the ceiling."
                 if cutoff >= cap else "Scores at the ceiling clear the new threshold.")]
    if cutoff >= cap:
        z = data["calibration"]["unified"]["multiscale"]
        lines += ["", f"Changing the comparison to ≥ would count {z['ties_at_threshold']} additional ties, "
                  f"raising calibration false positives to {z['wrong_exceeds'] + z['ties_at_threshold']}/9000 "
                  f"({(z['wrong_exceeds'] + z['ties_at_threshold']) / 9000:.2%}). All results retain strict >. "
                  "A future higher-resolution object null would require a new full calibration."]

    def cell(values):
        n = values["n"]
        return (f"{values['bit_accuracy']:.2%} / {values['exact']}/{n} / {values['detected']}/{n} / "
                f"{values['verified_exact']}/{n}")

    lines += ["", "## Frozen attacks · 30 paired scenes",
              "", "Cells give post-ECC bit accuracy / exact 32-bit recovery / detection / detected and exact. "
              "The single-scale column uses the published Stage 8B cutoff. MAE is the mean absolute error "
              "of the returned scale on every clip, including missed detections.",
              "", "| Attack | Method | Stage 8B | Blind | MAE | Object wins |", "|---|---|---|---|---:|---:|"]
    for a in MAIN:
        for m in METHODS:
            v = data["metrics"][m][a]
            lines.append(f"| {a} | {m} | {cell(v['single'])} | {cell(v)} | {v['speed_mae']:.5f} | {v['object_wins']} |")
    lines += ["", "## Held-out ratios · 3 HTML and 3 Manim pilot scenes",
              "", "Same search and thresholds. The ratios were held out of calibration and grid selection. "
              "All lie within the coarse grid. The six scenes were used in the pilot and do not test scene transfer.",
              "", "| Attack | Method | Bit accuracy | Exact | Detected | Both | MAE | Max error |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for a in EXTRA:
        for m in METHODS:
            v = data["metrics"][m][a]
            lines.append(f"| {a} | {m} | {v['bit_accuracy']:.2%} | {v['exact']}/6 | {v['detected']}/6 | "
                         f"{v['verified_exact']}/6 | {v['speed_mae']:.5f} | {v['speed_max_error']:.5f} |")

    lines += ["", "## Grid pilot and runtime", "",
              "Six 1.05× clips per method, coarse search only, warm banks, one key. The denser grid retains "
              "all coarse candidates and is used for every subsequent search. Timing varies with concurrent load.",
              "", "| Method | Step | Mean peak z | MAE | Within 0.005 | Search ms/clip |",
              "|---|---:|---:|---:|---:|---:|"]
    for m in METHODS:
        for step, p in data["coarse_pilot"][m].items():
            lines.append(f"| {m} | {step} | {p['mean_peak_z']:.4f} | {p['mae']:.5f} | "
                         f"{p['within_005']}/6 | {p['mean_ms']:.1f} |")
    lines += ["", "One-key full coarse-to-fine search on the same six inputs per method, in ms/clip. "
              "Cached time includes the final payload decode. End-to-end estimates add the earlier video "
              "decode and trace measurement for that input. All 12 decisions and decoded messages match "
              "the batched run. Timings include concurrent local work.",
              "", "| Method | Search | Payload | Cached total | Estimated end-to-end |",
              "|---|---:|---:|---:|---:|"]
    for m in METHODS:
        timings = [t for t in data["single_key"] if t["method"] == m]
        lines.append(f"| {m} | " + " | ".join(f"{average(t[k] for t in timings):.1f}" for k in
                     ("single_search_ms", "payload_ms", "cached_total_ms", "estimated_total_ms")) + " |")
    lines += ["", "Mean wall time in ms/clip including a 101-key batch and one message decode. "
              "The total sums measured stages and excludes queue time, file hashing and checkpoint I/O. "
              "If two methods share an identical input, each is charged the full shared stage time. "
              "Times are under concurrent local load and are not isolated single-key latency.",
              "", "| Method | Set | Video decode | Features | Blind search | Payload | Total |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for m in METHODS:
        for label, attacks in (("Main", MAIN), ("Unseen", EXTRA)):
            times = [data["metrics"][m][a]["timing_ms"] for a in attacks]
            lines.append(f"| {m} | {label} | " + " | ".join(
                f"{average(t[k] for t in times):.1f}" for k in times[0]) + " |")
    lines += ["", "## Storage and reproduction", "",
              "Logical file sizes in outputs_v9_speed, including attack provenance and resumable intermediates.",
              "", "| Group | Files | Bytes | MiB |", "|---|---:|---:|---:|"]
    for name, value in data["storage"].items():
        lines.append(f"| {name} | {value['files']} | {value['bytes']} | {value['bytes'] / 2**20:.2f} |")
    lines += ["", "Run `.venv/bin/python experiments/run_speed_search_v9.py --jobs 3` to resume. "
              "The [JSON evidence](speed_search_results_v9.json) contains input SHA-256 digests, per-key maxima, "
              "estimated speeds, decisions and diagnostics. Repeated input bytes share one checkpoint.", ""]
    return "\n".join(lines)


def report():
    data = assemble()
    dest = OUTPUT / "speed_search_results_v9.json"
    md = OUTPUT / "speed_search_summary_v9.md"
    # Iterate to include the byte counts of these two reports themselves.
    for _ in range(8):
        storage = {}
        for path in OUTPUT.rglob("*"):
            if path.is_file():
                group = path.relative_to(OUTPUT).parts[0] if path.parent != OUTPUT else "Reports and pilot"
                item = storage.setdefault(group, dict(files=0, bytes=0))
                item["files"] += 1
                item["bytes"] += path.stat().st_size
        storage["Total"] = {k: sum(v[k] for v in storage.values()) for k in ("files", "bytes")}
        if storage == data.get("storage"):
            return
        data["storage"] = storage
        save(dest, data)
        md.write_text(format_report(data))
    raise RuntimeError("Storage did not converge")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all", "prepare", "pilot", "score", "benchmark", "report"), default="all")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.phase in ("prepare", "all"):
        prepare_all(args.jobs)
    pilot_path = OUTPUT / "coarse_pilot.json"
    if args.phase == "pilot" or (args.phase == "all" and (not pilot_path.exists() or
            any(x.get("detector") != detector_id() for x in read(pilot_path)))):
        pilot(args.jobs)
    if args.phase in ("score", "all"):
        score_all(args.jobs)
    if args.phase in ("benchmark", "all"):
        benchmark()
    if args.phase in ("report", "all"):
        report()


if __name__ == "__main__":
    main()
