"""Stage 7 render routing and blind, two-branch watermark detection."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from io import BytesIO

import numpy as np
from scipy.special import ndtri

from .hooks import VIRTUAL_CLOCK_INIT_JS
from .manim_hook import FrameSchedule, capture_scene
from .multibit_extractor import (
    _build_cyclic_match_model,
    decode_extracted_features,
    extract_multibit_features,
)
from .object_extractor_v6 import (
    DEFAULT_NULL_TRIALS,
    extract_object_features,
    score_object_keys,
)
from .object_modulator_v6 import (
    CairoObjectGroups,
    OBJECT_FILTER_INIT_JS,
    capture_cairo_objects,
    rgb_master_writer,
)
from .packet import MultiBitPacketConfig, build_multibit_schedule, build_packet_layout

OBJECT = "object_zero_mean"
GLOBAL = "global_adaptive"
MIN_AREA = .06
MIN_GROUP = .025
OBJECT_STRIDE_SCALE = 190
GLOBAL_NULL_TRIALS = 32768


@dataclass(frozen=True)
class RenderRoute:
    mode: str
    area_A_frac: float
    area_B_frac: float
    probe_frame: int


def select_render_route(probes: dict[int, tuple[float, float]]) -> RenderRoute:
    """Require balanced coverage on the stronger of the two nominal probes."""
    if not probes:
        raise ValueError("At least one foreground probe is required")
    for areas in probes.values():
        if len(areas) != 2 or any(not np.isfinite(a) or a < 0 for a in areas):
            raise ValueError("Expected two finite nonnegative foreground area fractions")
    frame = max(probes, key=lambda i: _coverage(*probes[i]))
    a, b = probes[frame]
    mode = OBJECT if a + b >= MIN_AREA and min(a, b) >= MIN_GROUP else GLOBAL
    return RenderRoute(mode, a, b, frame)


def _coverage(a, b):
    return min((a + b) / MIN_AREA, min(a, b) / MIN_GROUP)


def object_config(cfg):
    # Preserve the nominal scene clock and only move eligible vector colors.
    return replace(cfg, enable_ch1=False, ch2_beta_y=1., ch2_beta_c=.65, adaptive_luminance=False)


def global_config(cfg):
    return replace(cfg, ch2_beta_y=1., ch2_beta_c=.65, adaptive_luminance=True)


def _html_page(browser, html_path, cfg, objects):
    page = browser.new_page(viewport={"width": cfg.width, "height": cfg.height}, device_scale_factor=1)
    page.add_init_script(VIRTUAL_CLOCK_INIT_JS)
    if objects:
        page.add_init_script(OBJECT_FILTER_INIT_JS)
    page.goto(html_path.resolve().as_uri(), wait_until="load")
    page.evaluate("() => window.__rmSetFrame(0, [0, 0, 0])")
    return page


def measure_paint_coverage(clean, a, b):
    """Measure visible paint footprints, assigning overlap half to each group."""
    def mask(variant):
        return (np.abs(clean.astype(np.int16) - variant) >= 8).any(axis=-1)

    covered_a, covered_b = mask(a), mask(b)
    overlap = float((covered_a & covered_b).mean()) / 2.
    return float(covered_a.mean()) - overlap, float(covered_b.mean()) - overlap


def render_html_hybrid(html_path, cfg, payload, destination):
    """Probe Playwright paint targets, then stream one RGB master."""
    from PIL import Image
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = _html_page(browser, html_path, cfg, objects=True)
        probes = {}

        def screenshot():
            with Image.open(BytesIO(page.screenshot(type="png"))) as frame:
                return np.asarray(frame.convert("RGB"))

        # Keep the identity assignment consistent with the normal render, even
        # for scenes that insert and move objects between the two probes.
        nominal_timestamps, _, _ = build_multibit_schedule(cfg, payload, watermarked=False)
        for i, time in enumerate(nominal_timestamps[:cfg.num_frames // 2 + 1].tolist()):
            page.evaluate("t => { window.__rmSetFrame(t,[0,0,0]); window.__rmObjectProbe(); }", time)
            if i in (0, cfg.num_frames // 2):
                clean = screenshot()
                variants = []
                for group in (0, 1):
                    page.evaluate("g => window.__rmObjectApplyPaint([0,0,0],g)", group)
                    variants.append(screenshot())
                    page.evaluate("() => window.__rmObjectRestore()")
                probes[i] = measure_paint_coverage(clean, *variants)
        route = select_render_route(probes)
        page.context.close()
        page = _html_page(browser, html_path, cfg, route.mode == OBJECT)
        if route.mode == OBJECT:
            schedule_cfg = object_config(cfg)
            betas = (schedule_cfg.ch2_beta_y, schedule_cfg.ch2_beta_c)
            timestamps, deltas, _ = build_multibit_schedule(schedule_cfg, payload)
        else:
            schedule = FrameSchedule(global_config(cfg), payload, True)
            with Image.open(BytesIO(page.screenshot(type="png"))) as initial:
                schedule.probe(np.asarray(initial.convert("RGB")))
            betas = schedule.betas
            timestamps, deltas = schedule.timestamps_ms, schedule.delta_rgb
        with rgb_master_writer(destination, cfg) as (write, digest):
            for time, delta in zip(timestamps.tolist(), deltas.tolist()):
                if route.mode == OBJECT:
                    page.evaluate(
                        """([t,d]) => {
                            window.__rmObjectRestore();
                            window.__rmSetFrame(t,[0,0,0]);
                            window.__rmObjectApplyPaint(d);
                        }""", [time, delta],
                    )
                else:
                    page.evaluate("([t,d]) => window.__rmSetFrame(t,d)", [time, delta])
                with Image.open(BytesIO(page.screenshot(type="png"))) as frame:
                    write(np.asarray(frame.convert("RGB")))
        browser.close()
    return route, {"probe_areas": probes, "ch2_betas": betas, "rgb_sha256": digest.hexdigest()}


def render_cairo_hybrid(scene_class, cfg, payload, destination, *, background_color, media_dir,
                        compatible_global=None):
    """Probe native Cairo styles, then capture vectors or the adaptive compositor."""
    probe_frames = {0, cfg.num_frames // 2}
    options = {"background_color": background_color, "media_dir": media_dir}
    probe = capture_cairo_objects(scene_class, object_config(cfg), payload, None, None,
                                  **options, probe_frames=probe_frames,
                                  groups=CairoObjectGroups(exclude_edge_strips=True),
                                  measure_probe=measure_paint_coverage)
    probes = {i: tuple(counts[2:]) for i, counts in probe.items()}
    route = select_render_route(probes)
    if route.mode == GLOBAL and compatible_global is not None:
        # Caller verifies this is the same scene, frame geometry and locked schedule.
        return route, dict(probe_areas=probes, **compatible_global)
    with rgb_master_writer(destination, cfg) as (write, digest):
        if route.mode == OBJECT:
            capture_cairo_objects(scene_class, object_config(cfg), payload, write, None,
                                  **options, groups=CairoObjectGroups(exclude_edge_strips=True))
            betas = (1., .65)
        else:
            capture = capture_scene(scene_class, global_config(cfg), payload, write, **options)
            betas = capture.ch2_betas
    return route, {"probe_areas": probes, "ch2_betas": betas, "rgb_sha256": digest.hexdigest()}


@dataclass(frozen=True)
class HybridDetection:
    z_global: float
    p_global: float
    z_object: float
    p_object: float
    z_unified: float
    p_unified: float
    selected_branch: str
    decoded_bits: np.ndarray | None
    best_phase: int
    global_phase: int
    object_phase: int
    n_regions: int


def _z(p, floor):
    return float(-ndtri(np.clip(p, floor, 1. - floor)))


@lru_cache(maxsize=16384)
def _layout(cfg, key):
    return build_packet_layout(cfg, key)


def _global_match(features, cfg):
    model_key = (cfg.fps, cfg.packet_frames, cfg.ch1_chip_frames, cfg.ch2_y_chip_frames,
                 cfg.ch2_c_chip_frames, cfg.y_pilot_slots, cfg.c_pilot_slots,
                 cfg.enable_ch1, cfg.enable_ch2, True)
    if model_key not in features._models:
        features._models[model_key] = _build_cyclic_match_model(features, cfg, True)
    return features._models[model_key]


def global_key_scores(features, cfg, keys):
    """Use the legacy global phase statistic with its exact rank p-value.

    Score-only keys skip chroma refinement and payload decoding, which cannot
    affect calibrated pilot significance.
    """
    model = _global_match(features, cfg)
    geometry = replace(cfg, duration_sec=10., width=1280, height=720)
    layouts = [_layout(geometry, key) for key in keys]
    joint = np.zeros((model.num_phases, len(keys)))
    for weights, axis in ((model.ch1_pilot_w, "ch1"), (model.y_pilot_w, "y"),
                          (model.cb_pilot_w, "cb"), (model.cr_pilot_w, "cr")):
        if weights.shape[1]:
            joint += weights @ np.stack([getattr(layout, axis + "_pilot_signs")
                                         for layout in layouts], axis=1)
    joint /= model.joint_scale[:, None]
    peaks = joint.argmax(axis=0)
    raw = joint[peaks, np.arange(len(keys))]
    if len(model.null_max):
        ranks = np.searchsorted(model.null_max, np.round(raw, 12), side="left")
        p = (len(model.null_max) + 1 - ranks) / (len(model.null_max) + 1)
        # Retain the legacy z=0 convention for a degenerate null as a separate
        # score for head-to-head reuse. The hybrid uses the actual p=1.
        constant = (model.null_max[0] == np.round(raw, 12)) & (
            model.null_max[-1] == np.round(raw, 12))
        legacy_z = np.where(constant, 0., -ndtri(np.minimum(p, 1 - 1 / (len(model.null_max) + 1))))
    else:
        p = np.ones(len(keys))
        legacy_z = raw
    return p, peaks, legacy_z


def score_hybrid_keys(frames, fps, cfg, keys, *, n_object_null=DEFAULT_NULL_TRIALS,
                      decode_first=True):
    """Run both branches with no routing metadata, sharing features across keys.

    The two branch null banks have 32,768 and (by default) 4,095 draws.
    The smallest unified p is twice the smaller branch resolution. The exact
    conservative p-value is returned even at p=1. Only the z display is clipped.
    """
    keys = tuple(keys)
    if not keys:
        return []
    global_features = extract_multibit_features(frames, fps, cfg)
    global_p, global_phases, _ = global_key_scores(global_features, cfg, keys)
    stride = max(1, round(frames.shape[1] / OBJECT_STRIDE_SCALE))
    objects = extract_object_features(frames, fps, cfg, stride=stride)
    object_scores = score_object_keys(objects, cfg, keys, n_null=n_object_null,
                                      decode_first=decode_first and global_p[0] > 1. / (n_object_null + 1))
    global_floor = 1. / (GLOBAL_NULL_TRIALS + 1)
    union_floor = 2 * min(global_floor, 1. / (n_object_null + 1))
    results = []
    for i, (p_global, obj) in enumerate(zip(global_p, object_scores)):
        p_unified = min(1., 2. * min(p_global, obj.p_value))
        branch = "object" if obj.p_value < p_global else "global"
        global_phase = int(global_phases[i])
        if i == 0 and decode_first and branch == "global":
            decoded = decode_extracted_features(global_features, cfg, keys[i])
            payload = decoded.decoded_bits
            global_phase = decoded.best_phase
        else:
            payload = obj.decoded_bits if branch == "object" else None
        selected_phase = obj.best_phase if branch == "object" else global_phase
        results.append(HybridDetection(_z(p_global, global_floor), float(p_global), obj.joint_z,
                                       obj.p_value, _z(p_unified, union_floor), float(p_unified),
                                       branch, payload, selected_phase, global_phase,
                                       obj.best_phase, objects.n_regions))
    return results


def extract_and_decode_hybrid_v7(frames: np.ndarray, fps: float, cfg: MultiBitPacketConfig,
                                 test_key: str | None = None) -> HybridDetection:
    """Decode the winning 32-bit branch from RGB frames, FPS and the shared key."""
    return score_hybrid_keys(frames, fps, cfg, (cfg.key if test_key is None else test_key,))[0]
