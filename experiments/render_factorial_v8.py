"""Render the paired Stage 8B factorial masters using shared clock schedules."""

from contextlib import ExitStack
from io import BytesIO

import numpy as np

from rendermark.hybrid_v7 import OBJECT, _html_page
from rendermark.manim_hook import FrameSchedule
from rendermark.object_modulator_v6 import CairoObjectGroups, capture_cairo_objects, rgb_master_writer
from rendermark.packet import build_multibit_schedule
from run_p0_fairness_v8 import (
    CELLS, ROOT, clean_master, factorial_config, fingerprint, local_master, v7,
)
from benchmark_io import ASSETS, log, validate_master, write_json


def render_html(scene, object_cfg, global_schedule, write_object, write_global, write_control):
    from PIL import Image
    from playwright.sync_api import sync_playwright

    def screenshot(page):
        with Image.open(BytesIO(page.screenshot(type="png"))) as image:
            return np.asarray(image.convert("RGB"))

    timestamps, deltas, _ = build_multibit_schedule(object_cfg, scene.payload)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        source = ASSETS / scene.shot.html_path
        obj = _html_page(browser, source, object_cfg, objects=True)
        for i, (timestamp, delta) in enumerate(zip(timestamps.tolist(), deltas.tolist())):
            obj.evaluate("t => { window.__rmObjectRestore(); window.__rmSetFrame(t,[0,0,0]); }", timestamp)
            rgb = screenshot(obj)
            write_control(rgb)
            write_global(global_schedule.composite(rgb, i))
            obj.evaluate("d => window.__rmObjectApplyPaint(d)", delta)
            write_object(screenshot(obj))
        browser.close()
    return {}


def render_manim(scene, object_cfg, global_schedule, write_object, write_global, write_control, media):
    from samples.manim import scenes

    frame = 0

    def control(rgb):
        nonlocal frame
        write_control(rgb)
        write_global(global_schedule.composite(rgb, frame))
        frame += 1

    example = scene.shot.example
    groups = capture_cairo_objects(getattr(scenes, example.class_name), object_cfg, scene.payload,
                                   write_object, control, background_color=example.background,
                                   media_dir=media, groups=CairoObjectGroups(exclude_edge_strips=True))
    return {"groups": groups}


def render_factorial(output, scene):
    routing = v7.read_json(scene.folder(v7.OUTPUT) / "routing.json")
    if routing["mode"] != OBJECT:
        raise ValueError(f"Factorial scene is ineligible under the Stage 7 route: {scene.id}")
    validate_master(clean_master(scene), scene.config.num_frames)
    for ch1 in ("on", "off"):
        obj, glob = f"object_ch1_{ch1}", f"global_ch1_{ch1}"
        # The off control tests whether the no-paint render path reproduces the frozen
        # nominal clean. The public nominal reference always remains the disk master.
        control = "clean_ch1_only" if ch1 == "on" else "clean_nominal_path_control"
        obj_cfg, glob_cfg = (factorial_config(scene.config, cell) for cell in (obj, glob))
        global_schedule = FrameSchedule(glob_cfg, scene.payload, True)
        clock_cfg = factorial_config(scene.config, "clean_ch1_only" if ch1 == "on" else "clean_nominal")
        ts, clean_delta, _ = build_multibit_schedule(clock_cfg, scene.payload)
        if not np.array_equal(ts, global_schedule.timestamps_ms) or np.any(clean_delta):
            raise ValueError("Ch1-only reference differs from cell clock")
        if not np.array_equal(ts, build_multibit_schedule(obj_cfg, scene.payload)[0]):
            raise ValueError("Factorial cells disagree on clock")
        record = scene.folder(output) / "factorial_render" / f"ch1_{ch1}.json"
        if record.is_file():
            continue
        cells = (obj, glob, control)
        paths = [local_master(output, scene, cell) for cell in cells]
        with ExitStack() as stack:
            writers = [stack.enter_context(rgb_master_writer(path, clock_cfg)) for path in paths]
            write = [writer for writer, _ in writers]
            if scene.engine == "Manim":
                detail = render_manim(scene, obj_cfg, global_schedule, *write,
                                      scene.folder(output) / "factorial_media")
            else:
                detail = render_html(scene, obj_cfg, global_schedule, *write)
            rgb_hashes = [digest.hexdigest() for _, digest in writers]
        for path in paths:
            validate_master(path, scene.config.num_frames)
        write_json(record, dict(detail, cells=list(cells), clean_nominal=fingerprint(clean_master(scene)),
                                masters={cell: dict(fingerprint(path), rgb_sha256=rgb)
                                         for cell, path, rgb in zip(cells, paths, rgb_hashes)},
                                object_config=vars(obj_cfg), global_config=vars(glob_cfg),
                                control_config=vars(clock_cfg), global_betas=global_schedule.betas,
                                frame0_mean_luma=global_schedule.mean_luma, routing=routing,
                                global_compositor="integer RGB delta on the same raster captured for the control"))
        log(f"{scene.id} factorial Ch1 {ch1} rendered")
