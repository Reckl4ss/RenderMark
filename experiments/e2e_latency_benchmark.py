"""Run from the repository root with .venv/bin/python -B experiments/e2e_latency_benchmark.py."""

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", nargs="?", choices=["Probe 2 HTML", "Manim"], help=argparse.SUPPRESS)
    parser.add_argument("scratch", nargs="?", help=argparse.SUPPRESS)
    parser.parse_args()

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from statistics import mean
from time import perf_counter as clock
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs_replay/benchmark_30scene"
NAME = "e2e_latency_benchmark"
V8 = ROOT / "results/benchmark_30scene/p0_fairness_v8.json"
V9 = ROOT / "results/stress_test/killer_results_v9.json"
EXTRA = ("trustmark_q", "rivagan", "dwtdctsvd")
NEURAL = ("videoseal", "pixelseal")
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True


def inputs():
    f = {r["scene"]: r for r in json.loads(V8.read_bytes())["scenes"]}
    k = json.loads(V9.read_bytes())
    return f, k["protocol"]["scenes"], {(q["scene"], q["method"]): q for q in k["quality"]}


def clean_html(h, html, cfg, payload, dest, warm=False):
    import numpy as np
    from PIL import Image
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = h._html_page(browser, html, cfg, False)
        ts, _, _ = h.build_multibit_schedule(cfg, payload, watermarked=False)
        if warm:
            page.screenshot(type="png")
            browser.close()
            return
        with h.rgb_master_writer(dest, cfg) as (write, digest):
            for t in ts.tolist():
                page.evaluate("t => window.__rmSetFrame(t,[0,0,0])", t)
                with Image.open(BytesIO(page.screenshot(type="png"))) as im:
                    write(np.asarray(im.convert("RGB")))
        browser.close()
    return digest.hexdigest()


def paired(s, tmp, reverse):
    import rendermark.hybrid_v7 as h
    import run_stage7_full_v7 as v
    cfg, payload = s.config, s.payload
    if s.engine == "Manim":
        from samples.manim import scenes
        cls = getattr(scenes, s.shot.example.class_name)
        opts = dict(background_color=s.shot.example.background, media_dir=tmp / "media")
        def clean(dest):
            with h.rgb_master_writer(dest, cfg) as (write, digest):
                h.capture_scene(cls, cfg, payload, write, watermarked=False, **opts)
            return digest.hexdigest()
        def marked(dest):
            return h.render_cairo_hybrid(cls, cfg, payload, dest, **opts)
        probe_start = "capture_cairo_objects"
    else:
        html = v.ASSETS / s.shot.html_path
        def clean(dest):
            return clean_html(h, html, cfg, payload, dest)
        def marked(dest):
            return h.render_html_hybrid(html, cfg, payload, dest)
        probe_start = "_html_page"

    # Time only the first page / probe pass through route selection. All costs
    # including launch and final writer close stay inside the outer timer.
    start_fn, select = getattr(h, probe_start), h.select_render_route
    events = {}
    def begin(*a, **kw):
        events.setdefault("begin", clock())
        return start_fn(*a, **kw)
    def finish(*a, **kw):
        route = select(*a, **kw)
        events["end"] = clock()
        return route

    row = dict(order=["marked", "clean"] if reverse else ["clean", "marked"])
    for mode in row["order"]:
        dest = tmp / (mode + ".mp4")
        if mode == "marked":
            with patch.object(h, probe_start, begin), patch.object(h, "select_render_route", finish):
                t = clock()
                route, detail = marked(dest)
                row["rm_marked_render_s"] = clock() - t
            row.update(route=route.mode, rm_route_probe_s=events["end"] - events["begin"],
                       marked_rgb_sha256=detail["rgb_sha256"])
        else:
            t = clock()
            row["clean_rgb_sha256"] = clean(dest)
            row["clean_render_s"] = clock() - t
        v.validate_master(dest, cfg.num_frames)
        print(s.id, mode, round(clock()-t, 3), flush=True)
    assert row["clean_rgb_sha256"] != row["marked_rgb_sha256"]
    row["rm_overhead_s"] = row["rm_marked_render_s"] - row["clean_render_s"]
    row["rm_overhead_ms_per_frame"] = 1000 * row["rm_overhead_s"] / cfg.num_frames
    return row


def render(engine, tmp):
    import run_stage7_full_v7 as v
    import rendermark.hybrid_v7 as h
    f, names, _ = inputs()
    catalog = {s.id: s for s in v.scene_catalog()}
    result = []
    for name in names:
        s = catalog[name]
        if s.engine != engine:
            continue
        if engine == "Manim":
            from samples.manim import scenes
            from manim import tempconfig
            with tempconfig(dict(media_dir=str(tmp / "media"), dry_run=True)):
                scenes.Text("Warmup")
        else:
            clean_html(h, v.ASSETS / s.shot.html_path, s.config, s.payload, None, warm=True)
        trials = [paired(s, tmp, False), paired(s, tmp, True)]
        assert all(r["route"] == f[name]["route"]["mode"] for r in trials)
        row = dict(scene=name, engine=engine, frames=s.config.num_frames, route=trials[0]["route"],
                   trials=trials, frozen_rgb_match=all(r["marked_rgb_sha256"] ==
                                                       f[name]["route"]["rgb_sha256"] for r in trials))
        for key in ("clean_render_s", "rm_marked_render_s", "rm_route_probe_s", "rm_overhead_s",
                    "rm_overhead_ms_per_frame"):
            row[key] = mean(r[key] for r in trials)
        result.append(row)
    assert len(result) == 3
    pkg = "manim" if engine == "Manim" else "playwright"
    (tmp / (engine + ".json")).write_text(json.dumps(dict(rows=result, python=platform.python_version(),
                                                          **{pkg: version(pkg)}), allow_nan=False))


def posthoc(rows, tmp):
    from benchmark_io import decode_video, encode_master
    f, _, q = inputs()
    def path(record):
        p = ROOT / record["path"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == record["sha256"]
        return p
    for row in rows:
        name, n = row["scene"], row["frames"]
        clean = path(q[name, "unified"]["clean"])
        t = clock()
        x, fps = decode_video(clean)
        read = clock() - t
        assert fps == 30 and len(x) == n
        del x
        baselines = {}
        for method in (*NEURAL, *EXTRA):
            data = q[name, method]
            embed = data["ms_per_frame"] * n / 1000
            rec = dict(in_memory_embed_s=embed, clean_plus_embed_s=row["clean_render_s"] + embed)
            if method in NEURAL:
                wall = f[name]["embeddings"][method]["embed_wall_seconds"]
                assert abs(wall - data["frozen_wall_ms_inc_io"] * n / 1000) < 1e-7
                rec.update(frozen_embed_with_io_s=wall)
            else:
                marked, fps = decode_video(path(data["marked"]))
                assert fps == 30 and len(marked) == n
                t = clock()
                encode_master(tmp / "replay.mp4", marked)
                write = clock() - t
                del marked
                wall = read + embed + write
                rec.update(replayed_clean_decode_s=read, replayed_marked_write_s=write)
            rec.update(posthoc_with_io_s=wall, pipeline_estimate_s=row["clean_render_s"] + wall)
            baselines[method] = rec
        row["posthoc"] = baselines
        print("I/O", name, flush=True)


def measure():
    OUT.mkdir(parents=True, exist_ok=True)
    start = clock()
    with tempfile.TemporaryDirectory(dir=OUT, prefix=".latency-") as d:
        tmp = Path(d)
        env = dict(os.environ, TMPDIR=d, MPLCONFIGDIR=d, PYTHONDONTWRITEBYTECODE="1",
                   PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD="1")
        rows, versions = [], {}
        for engine, venv in [("Probe 2 HTML", ".venv"), ("Manim", ".venv_manim")]:
            subprocess.run([ROOT / venv / "bin/python", "-B", Path(__file__).resolve(), engine, d],
                           env=env, cwd=tmp, check=True)
            block = json.loads((tmp / (engine + ".json")).read_text())
            rows.extend(block.pop("rows"))
            versions[engine] = block
        posthoc(rows, tmp)
    return dict(scenes=rows, versions=versions, host=platform.platform(), elapsed_s=clock()-start)


if __name__ == "__main__" and len(sys.argv) == 3:
    render(sys.argv[1], Path(sys.argv[2]))
    sys.exit()


def aggregate(rows):
    result = dict(n_scenes=len(rows), frames=sum(r["frames"] for r in rows))
    for key in ("clean_render_s", "rm_route_probe_s", "rm_marked_render_s", "rm_overhead_s"):
        result[key] = sum(r[key] for r in rows)
    result["rm_overhead_ms_per_frame"] = result["rm_overhead_s"] * 1000 / result["frames"]
    result["mean_scene_overhead_ms_per_frame"] = mean(r["rm_overhead_ms_per_frame"] for r in rows)
    result["overhead_fraction"] = result["rm_overhead_s"] / result["clean_render_s"]
    result["pipeline_s"] = dict(rendermark=result["rm_marked_render_s"])
    for m in (*NEURAL, *EXTRA):
        result["pipeline_s"][m] = sum(r["posthoc"][m]["pipeline_estimate_s"] for r in rows)
    return result


def publish(data):
    import benchmark_io as bench
    _, names, q = inputs()
    rows = data["scenes"]
    assert len(rows) == len(names) == 6 and {r["scene"] for r in rows} == set(names)
    for r in rows:
        # Validation is excluded from both render timers. Check the entire RGB
        # stream, independently of FFmpeg container metadata.
        ref, _ = bench.decode_video(ROOT / q[r["scene"], "unified"]["clean"]["path"])
        digest = hashlib.sha256(ref).hexdigest()
        del ref
        r["clean_frozen_rgb_match"] = all(t["clean_rgb_sha256"] == digest for t in r["trials"])
        assert len(r["trials"]) == 2 and r["clean_frozen_rgb_match"] and r["frozen_rgb_match"]
        assert all(0 < t["rm_route_probe_s"] < t["rm_marked_render_s"] for t in r["trials"])
    data["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    data["ffmpeg"] = subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
    data["sources_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (V8, V9)}
    data["protocol"] = dict(
        video="1280x720, 30 fps, libx264rgb lossless CRF 0, ultrafast, two threads for both renders",
        timing="perf_counter wall seconds. One warm-up screenshot or Pango text, then two paired trials "
               "per scene, clean first then marked first. Timers include per-render browser launch and "
               "shutdown for HTML. Imports, payload derivation and output validation are excluded.",
        route="First probe page or Cairo probe capture through route selection, included in marked time",
        pooling="Mean within scene then sum across scenes. Overall ms/frame weights by frame count.",
        neural="VideoSeal and PixelSeal use frozen V8 embeddings.embed_wall_seconds including I/O.",
        extra="TrustMark-Q, RivaGAN and DWT-DCT-SVD use V9 quality.ms_per_frame times frame count, "
              "plus one local replay of clean decode and corresponding marked master encode per scene. "
              "Retrieving marked frames for replay is excluded.",
        scope="Model load excluded. All post-hoc pipelines combine timings across runs and are estimates.",
        elapsed_s="Measurement session including warm-ups, validation of formats, I/O replay and scratch cleanup. "
                  "Excludes subsequent reporting and frozen clean RGB comparison.")
    data["aggregate"] = {"all": aggregate(rows)}
    for engine in data["versions"]:
        data["aggregate"][engine] = aggregate([r for r in rows if r["engine"] == engine])
    report = summary(data)
    (OUT / (NAME + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    (OUT / (NAME + ".md")).write_text(report)


def summary(data):
    all_rows = data["aggregate"]["all"]
    p = data["protocol"]
    rows = data["scenes"]
    lines = ["# Render-to-master latency on six stress-test scenes", "",
             f"On {data['cpu']}, the six scenes total {all_rows['frames']:,} frames. Rendering took "
             f"**{all_rows['clean_render_s']:.2f} s clean** and **{all_rows['rm_marked_render_s']:.2f} s "
             f"with RenderMark**. The paired difference was {all_rows['rm_overhead_s']:.2f} s "
             f"({all_rows['overhead_fraction']:.1%}), or **{all_rows['rm_overhead_ms_per_frame']:.2f} ms/frame** "
             f"including route probing, packet scheduling, paint hooks and the change in lossless write cost. "
             f"Probing alone accounted for {all_rows['rm_route_probe_s']:.2f} s. "
             "The earlier 0.00072 ms/frame figure covers schedule generation alone.", "",
             "## Direct wall-clock measurements", "",
             "Each scene reports the mean of two paired trials. Probe time is already included in the marked "
             "column. Overhead is marked minus clean. The final column shows both paired differences.", "",
             "| Scene | Route | Frames | Clean (s) | Probe (s) | Marked (s) | Δ (s) | Δ ms/frame | Trial Δ (s) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        trials = " / ".join(f"{t['rm_overhead_s']:.3f}" for t in r["trials"])
        lines.append(f"| {r['scene']} | {r['route']} | {r['frames']} | {r['clean_render_s']:.3f} | "
                     f"{r['rm_route_probe_s']:.3f} | {r['rm_marked_render_s']:.3f} | {r['rm_overhead_s']:.3f} | "
                     f"{r['rm_overhead_ms_per_frame']:.3f} | {trials} |")
    for label, r in data["aggregate"].items():
        lines.append(f"| **{label}** | — | {r['frames']} | {r['clean_render_s']:.3f} | {r['rm_route_probe_s']:.3f} | "
                     f"{r['rm_marked_render_s']:.3f} | {r['rm_overhead_s']:.3f} | {r['rm_overhead_ms_per_frame']:.3f} | — |")
    lines += ["", "## Pipeline time in seconds", "",
              "RenderMark is measured directly. Each post-hoc estimate adds a clean render to embedding and "
              "master I/O. VideoSeal and PixelSeal use frozen V8 wall time including decode and write. "
              "TrustMark-Q, RivaGAN and DWT-DCT-SVD use frozen V9 in-memory embedding time plus locally "
              "replayed decode of the clean master and lossless write of the corresponding frozen marked frames. "
              "These estimates combine separate runs. Model loading is excluded.", "",
              "| Scene | RenderMark | VideoSeal | PixelSeal | TrustMark-Q | RivaGAN | DWT-DCT-SVD |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        times = [r["rm_marked_render_s"]] + [r["posthoc"][m]["pipeline_estimate_s"] for m in (*NEURAL, *EXTRA)]
        lines.append(f"| {r['scene']} | " + " | ".join(f"{t:.3f}" for t in times) + " |")
    lines.append("| **Total** | " + " | ".join(f"{t:.3f}" for t in all_rows["pipeline_s"].values()) + " |")
    lines += ["", "## Reproduction and scope", "",
              f"- {data['host']}, {data['cpu']}, Playwright {data['versions']['Probe 2 HTML']['playwright']} "
              f"Chromium and Manim {data['versions']['Manim']['manim']} Cairo. {p['video']}.",
              f"- {p['timing']} {p['pooling']}",
              "- Every clean and marked trial matched its frozen reference by full-stream RGB SHA-256. "
              "The HTML clean path used the same virtual clock and PNG capture with zero color deltas. "
              "Cairo used unmarked capture. Both paths streamed new masters with the same writer.",
              f"- The measurement session lasted {data['elapsed_s']:.1f} s including scratch cleanup. "
              "Two pairs on one host provide descriptive timings. OS scheduling and filesystem caches can affect differences.",
              "- Run `.venv/bin/python -B experiments/e2e_latency_benchmark.py` from the repository root. "
              "The driver invokes the existing Manim environment and uses local assets only.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("Run without arguments from .venv/bin/python")
    publish(measure())
