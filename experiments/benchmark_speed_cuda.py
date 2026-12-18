"""Reproduce the one-key v11 cached-trace timing and frozen v9b comparison.

Run with python -B experiments/benchmark_speed_cuda.py from the project.
"""
from __future__ import annotations

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()


import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter

# Keep the many small host-side fold products on one BLAS thread.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from rendermark import speed_search_cuda as sync
from rendermark.codec import bits_to_bytes
from rendermark.packet import MultiBitPacketConfig

REFERENCE = ROOT / "results/speed_sync"
TRACES = ROOT / "outputs_v9_speed" / "traces"
OUTPUT = ROOT / "outputs_replay/speed_sync" / "cuda_speed_sync_v11"
KEY = MultiBitPacketConfig().key
MAIN = "crf28_speed_105"
PILOTS = ("crf28_speed_095", "crf28_speed_103", "crf28_speed_108")
CUTOFF = 3.426980482309
BASELINE_MS = 29640.
REPEATS = 3


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def traces(row):
    path = TRACES / (row["input"]["sha256"] + ".npz")
    if digest(path) != row["trace_sha256"]:
        raise ValueError(f"Trace checksum mismatch for {path.name}")
    with np.load(path, allow_pickle=False) as data:
        return sync.Traces(**{k: data[k] for k in data.files if not k.endswith("_ms")})


def run(engine, cache):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    locks, lengths = engine.search(cache, (KEY,))
    lock = locks[sync.DRAWS][0]
    torch.cuda.synchronize()
    middle = perf_counter()
    bits, phase = sync.decode(cache, KEY, lock)
    torch.cuda.synchronize()
    stop = perf_counter()
    prediction = dict(best_speed=lock.speed, winning_branch=lock.branch, n_hat=lock.n_hat,
                      phase=lock.phase, evaluated=lock.evaluated, distinct_lengths=lengths,
                      decoded_phase=int(phase), decoded_hex=bits_to_bytes(bits).hex(),
                      z_uni=lock.score, raw_peak=lock.peak, detected=round(lock.score, 12) > CUTOFF)
    timing = dict(search_ms=(middle - start) * 1000, decode_ms=(stop - middle) * 1000,
                  cached_ms=(stop - start) * 1000,
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    return prediction, timing


def check(engine, row):
    cache = traces(row)
    result, first = run(engine, cache)
    timings = []
    if row["attack"] == MAIN:
        for _ in range(REPEATS):
            repeated, timing = run(engine, cache)
            if repeated != result:
                raise ValueError(f"Non-reproducible search for {row['scene']}")
            timings.append(timing)
    result["verified_exact"] = result["detected"] and result["decoded_hex"] == row["payload_hex"]
    expected = dict(best_speed=row["speed"], winning_branch=row["branch"], n_hat=row["n_hat"],
                    phase=row["phase"], evaluated=row["evaluated"], decoded_phase=row["decoded_phase"],
                    decoded_hex=row["decoded_hex"], z_uni=row["score"], raw_peak=row["peak"],
                    detected=row["detected"], verified_exact=row["verified_exact"])
    differences = [k for k in expected if result[k] != expected[k]]
    print(row["attack"], row["scene"], differences or "exact",
          (f"{statistics.mean(t['cached_ms'] for t in timings):.2f} ms" if timings else ""), flush=True)
    return dict(scene=row["scene"], attack=row["attack"], input_sha256=row["input"]["sha256"],
                trace_sha256=row["trace_sha256"], frames=len(cache.y), payload_hex=row["payload_hex"],
                prediction=result, frozen=expected, differences=differences,
                abs_drift={k: abs(result[k] - expected[k]) for k in ("z_uni", "raw_peak")},
                first_run=first, timed_runs=timings)


def stats(values):
    return dict(mean=statistics.mean(values), median=statistics.median(values),
                min=min(values), max=max(values))


def latency(records):
    trials = [run for r in records for run in r["timed_runs"]]
    fields = ("search_ms", "decode_ms", "cached_ms")
    report = {k: stats([t[k] for t in trials]) for k in fields}
    report.update(clips=len(records), trials=len(trials),
                  per_clip_means={k: stats([statistics.mean(t[k] for t in r["timed_runs"])
                                            for r in records]) for k in fields},
                  peak_allocated_mib=max(t["peak_allocated_mib"] for t in trials),
                  peak_reserved_mib=max(t["peak_reserved_mib"] for t in trials),
                  speedup_vs_29_64s=BASELINE_MS / report["cached_ms"]["mean"])
    return report


def equivalence(records):
    same = {k: sum(k not in r["differences"] for r in records) for k in records[0]["frozen"]}
    return dict(n=len(records), matches=same, exact_records=sum(not r["differences"] for r in records),
                detected=sum(r["prediction"]["detected"] for r in records),
                verified_exact=sum(r["prediction"]["verified_exact"] for r in records),
                max_abs_drift={k: max(r["abs_drift"][k] for r in records) for k in ("z_uni", "raw_peak")})


def markdown(data):
    gpu = data["environment"]
    lines = ["# Blind speed synchronization", "",
             f"**{gpu['gpu']}** · PyTorch {gpu['torch']} · CUDA {gpu['cuda']} · "
             f"NumPy {gpu['numpy']} · Python {gpu['python']}", "",
             "## Frozen v9b agreement", "",
             "| Speed | Clips | Speed | Branch | Decoded hex | All fields | Detected | Verified | Max Δz | Max Δpeak |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for attack, summary in data["equivalence"].items():
        matches, drift = summary["matches"], summary["max_abs_drift"]
        lines.append(f"| {int(attack[-3:])/100:.2f}× | {summary['n']} | {matches['best_speed']} | "
                     f"{matches['winning_branch']} | {matches['decoded_hex']} | {summary['exact_records']} | "
                     f"{summary['detected']} | {summary['verified_exact']} | {drift['z_uni']} | {drift['raw_peak']} |")
    lines += ["", "Decoded hex compares the two decoders. Verification additionally requires the embedded "
              f"32-bit message and `round(z_uni, 12) > {CUTOFF}`. The three held-out ratios reuse the six pilot scenes.",
              "", "## Synchronized wall time on cached traces", "",
              "| Cohort | Step | Mean ms | Median ms | Min ms | Max ms |", "|---|---|---:|---:|---:|---:|"]
    for cohort, timing in data["timing"].items():
        for field in ("search_ms", "decode_ms", "cached_ms"):
            s = timing[field]
            lines.append(f"| {cohort} | {field[:-3]} | {s['mean']:.3f} | {s['median']:.3f} | "
                         f"{s['min']:.3f} | {s['max']:.3f} |")
    lines += ["", "| Cohort | Runs | Speedup vs 29.64 s | Peak allocated MiB | Peak reserved MiB |",
              "|---|---:|---:|---:|---:|"]
    for cohort, t in data["timing"].items():
        lines.append(f"| {cohort} | {t['trials']} | {t['speedup_vs_29_64s']:.2f}× | "
                     f"{t['peak_allocated_mib']:.2f} | {t['peak_reserved_mib']:.2f} |")
    lines += ["", "The six v9b timing clips are a subset of the 30 clips at 1.05×. "
              "One warm-up per clip precedes three timed searches and TBCC decodes. Statistics pool the timed "
              "runs. The CPU baseline is the rounded v9b six-clip cached mean, so only that comparison is paired. "
              "Times include host work, transfers and CUDA synchronization. They exclude bank setup, trace loading, "
              "video decoding and feature extraction. Memory is measured by the PyTorch allocator.",
              "", "## Numerical scope", "",
              "Both branches use 32,768 draws and all 160 phases at each distinct resampled length. "
              "Global products use float64. Object scores use float32 Gram matrices, packed symmetric "
              "products, and host recomputation of null rows within 0.0001 of the observed peak. "
              "The 4,095-row prefix refines independently. The checks compare the winning scores, peaks, "
              "phases, lengths, decisions and decoded messages to the frozen records. They do not establish "
              "bitwise identity of every intermediate null score.", "", "## Per-clip results", "",
              "| Attack | Scene | Speed | Branch | Phase | z | Decoded | Embedded | Verified | Mean cached ms |",
              "|---|---|---:|---|---:|---:|---|---|---|---:|"]
    for r in data["records"]:
        p = r["prediction"]
        ms = [t["cached_ms"] for t in r["timed_runs"]]
        elapsed = f"{statistics.mean(ms):.2f}" if ms else "—"
        lines.append(f"| {r['attack']} | `{r['scene']}` | {p['best_speed']:.3f} | {p['winning_branch']} | "
                     f"{p['phase']} | {p['z_uni']:.12f} | `{p['decoded_hex']}` | `{r['payload_hex']}` | "
                     f"{'yes' if p['verified_exact'] else 'no'} | {elapsed} |")
    return "\n".join(lines) + "\n"


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("The timing protocol requires CUDA")
    source = REFERENCE / "speed_search_results_v9b.json"
    timing_file = REFERENCE / "single_key_timing_v9b.json"
    frozen = json.loads(source.read_text())
    timing = json.loads(timing_file.read_text())
    if (frozen["calibration"]["unified_32768"]["threshold"] != CUTOFF or
            frozen["protocol"]["object_key_sha256"] != sync.ref.BANK_SHA256 or
            timing["detector"] != frozen["protocol"]["detector"]):
        raise ValueError("Unexpected reference protocol")
    scenes = [row["scene"] for row in timing["runs"]]
    cohorts = {a: [r for r in frozen["records"] if r["attack"] == a] for a in (MAIN, *PILOTS)}
    if (len(set(scenes)) != 6 or len(cohorts[MAIN]) != 30 or
            len({r["scene"] for r in cohorts[MAIN]}) != 30 or
            any(len(cohorts[a]) != 6 or {r["scene"] for r in cohorts[a]} != set(scenes) for a in PILOTS)):
        raise ValueError("Unexpected clip manifest")
    engine = sync.Synchronizer("cuda")
    records = [check(engine, row) for cohort in cohorts.values() for row in cohort]
    main_set = [r for r in records if r["attack"] == MAIN]
    six = [r for r in main_set if r["scene"] in scenes]
    if len(six) != 6:
        raise ValueError("Six-clip timing cohort incomplete")
    report = dict(
        environment=dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                         triton=getattr(sync.triton, "__version__", None), numpy=np.__version__,
                         python=platform.python_version(), host_threads=torch.get_num_threads()),
        protocol=dict(cutoff=CUTOFF, decision="round(z_uni, 12) > cutoff", draws_per_branch=sync.DRAWS,
                      phases=sync.P, search=frozen["protocol"]["search"], warmups_per_clip=1,
                      timed_runs_per_clip=REPEATS, timing_scenes=scenes, baseline_ms=BASELINE_MS,
                      exact_six_cpu_cached_ms=statistics.mean(r["cached_ms"] for r in timing["runs"]),
                      bank_sha256=sync.ref.BANK_SHA256, reference_sha256=digest(source),
                      timing_sha256=digest(timing_file), module_sha256=digest(Path(sync.__file__)),
                      benchmark_sha256=digest(Path(__file__))),
        equivalence={a: equivalence([r for r in records if r["attack"] == a]) for a in cohorts},
        max_abs_drift=equivalence(records)["max_abs_drift"],
        timing={"v9b six": latency(six), "all 30": latency(main_set)}, records=records)
    print(report["equivalence"], report["timing"], flush=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    OUTPUT.with_suffix(".md").write_text(markdown(report))
    summary = report["equivalence"][MAIN]
    if any(r["differences"] for r in records) or (summary["detected"], summary["verified_exact"]) != (30, 27):
        raise SystemExit("Equivalence failed. Inspect the per-record differences.")


if __name__ == "__main__":
    main()
