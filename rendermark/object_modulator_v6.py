"""Render Object-level color shifts on DOM paint targets and Cairo vector styles."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from weakref import WeakKeyDictionary
import hashlib
import subprocess

import numpy as np

from .hooks import VIRTUAL_CLOCK_INIT_JS
from .manim_hook import segment_timestamp
from .packet import MultiBitPacketConfig, build_multibit_schedule


LUMA = np.array([0.299, 0.587, 0.114])
MIN_LUMA = 65
BACKDROP_FRACTION = 0.55

OBJECT_FILTER_INIT_JS = r"""
(() => {
  const svgNS = 'http://www.w3.org/2000/svg';
  const selector = 'rect,circle,ellipse,polygon,path';
  const identities = new WeakMap();
  let active = [];
  let transfers;

  const paint = document.createElement('canvas').getContext('2d');
  function brightColor(color) {
    if (!color || color === 'none' || color.startsWith('url(')) return null;
    paint.fillStyle = '#000000';
    paint.fillStyle = color;
    const s = paint.fillStyle;
    const v = s.startsWith('#') ? s.slice(1).match(/../g)?.map(x => parseInt(x, 16))
      : s.match(/[\d.]+/g)?.map(Number);
    return v && (v.length < 4 || v[3] > 0) && 0.299*v[0] + 0.587*v[1] + 0.114*v[2] >= 65 ? v : null;
  }

  function filters() {
    const svg = document.createElementNS(svgNS, 'svg');
    svg.setAttribute('aria-hidden', 'true');
    svg.style.cssText = 'position:fixed;width:0;height:0;overflow:hidden;pointer-events:none';
    svg.innerHTML = '<defs>' + ['pos', 'neg'].map(name =>
      `<filter id="__rm_obj_${name}" color-interpolation-filters="sRGB" x="-100%" y="-100%" width="300%" height="300%">` +
      '<feComponentTransfer>' + ['R','G','B'].map(ch =>
        `<feFunc${ch} type="linear" slope="1" intercept="0"/>`).join('') +
      '</feComponentTransfer></filter>').join('') + '</defs>';
    document.documentElement.appendChild(svg);
    return [...svg.querySelectorAll('feComponentTransfer')].map(transfer => [...transfer.children]);
  }

  function clippedArea(box) {
    return Math.max(0, Math.min(box.right, innerWidth) - Math.max(0, box.left)) *
      Math.max(0, Math.min(box.bottom, innerHeight) - Math.max(0, box.top));
  }

  function collect(paintOnly = false) {
    const viewport = innerWidth * innerHeight;
    const stage = document.querySelector('#stage');
    const vectors = paintOnly ? selector + ',line,polyline,text,tspan' : selector;
    const all = [...new Set([...(stage || document).querySelectorAll(vectors),
      ...(stage ? stage.querySelectorAll('div,span,section,article,aside,header,footer') : [])])];
    const styles = new Map();
    function css(el) {
      if (!styles.has(el)) styles.set(el, getComputedStyle(el));
      return styles.get(el);
    }
    const targets = [];
    for (const el of all) {
      if (el.closest('defs,clipPath,mask,pattern,marker,symbol') || el.children.length) continue;
      const vector = el instanceof SVGGraphicsElement;
      const style = css(el);
      const fillProp = vector ? 'fill' : 'background-color';
      const fill = brightColor(style.getPropertyValue(fillProp));
      const strokeColor = paintOnly && vector ? brightColor(style.stroke) : null;
      const visibleFill = fill && (!vector || Number(style.fillOpacity) > 0) &&
        (!paintOnly || !['line','polyline'].includes(el.localName));
      if ((!visibleFill && !strokeColor) || style.visibility !== 'visible') continue;
      const box = el.getBoundingClientRect();
      const area = clippedArea(box);
      const stroke = vector && style.stroke !== 'none' ? (parseFloat(style.strokeWidth) || 0) : 0;
      const matrix = vector && stroke ? el.getScreenCTM() : null;
      const pad = matrix ? stroke * Math.max(Math.hypot(matrix.a, matrix.b), Math.hypot(matrix.c, matrix.d)) : 0;
      // Include the painted stroke in the backdrop cutoff, and leave edge-to-edge
      // setting strips alone even when their height is small.
      const edgeStrip = (paintOnly || el.parentElement instanceof SVGSVGElement) &&
        ((box.left <= 1 && box.right >= innerWidth - 1) || (box.top <= 1 && box.bottom >= innerHeight - 1));
      if ((!paintOnly && area < 2) || (box.width + pad) * (box.height + pad) >= .55 * viewport || edgeStrip) continue;
      if (!paintOnly && vector && typeof el.getTotalLength === 'function' && el.localName === 'path') {
        // Open, fill-less paths and degenerate segments contribute no flat interior.
        if (box.width < 2 || box.height < 2) continue;
      }
      let opacity = 1;
      for (let p = el; p && opacity > 0; p = p.parentElement) opacity *= Number(css(p).opacity);
      if (opacity < .025) continue;
      const paints = [];
      let footprint = area;
      if (paintOnly) {
        footprint = 0;
        if (visibleFill) {
          const areaFactor = {circle: Math.PI / 4, ellipse: Math.PI / 4, polygon: .65,
                              path: .5, text: .3, tspan: .3}[el.localName] ?? 1;
          footprint += area * areaFactor * (fill[3] ?? 1) * (vector ? Number(style.fillOpacity) : 1);
          paints.push([fillProp, fill]);
        }
        if (strokeColor && Number(style.strokeOpacity) > 0 && pad > 0) {
          const visibleStroke = clippedArea({left: box.left - pad / 2, right: box.right + pad / 2,
            top: box.top - pad / 2, bottom: box.bottom + pad / 2});
          footprint += Math.min(visibleStroke, pad * 2 * (box.width + box.height + pad)) *
            (strokeColor[3] ?? 1) * Number(style.strokeOpacity);
          paints.push(['stroke', strokeColor]);
        }
        footprint *= opacity;
        if (footprint < 2) continue;
      }
      targets.push({el, area: footprint, paints, filter: style.filter, group: identities.get(el)});
    }
    const mass = [0, 0];
    const counts = [0, 0];
    for (const t of targets) if (t.group !== undefined) mass[t.group] += t.area;
    targets.sort((a, b) => b.area - a.area);
    for (const t of targets) {
      if (t.group === undefined) {
        t.group = mass[0] <= mass[1] ? 0 : 1;
        identities.set(t.el, t.group);
        mass[t.group] += t.area;
      }
      counts[t.group]++;
    }
    active = targets;
    return [counts[0], counts[1], mass[0] / viewport, mass[1] / viewport];
  }

  window.__rmObjectRestore = () => {
    for (const t of active) {
      for (const [property, value, priority] of t.original ?? []) {
        if (value) t.el.style.setProperty(property, value, priority);
        else t.el.style.removeProperty(property);
      }
    }
    active = [];
  };
  window.__rmObjectApply = delta => {
    transfers ??= filters();
    const stats = collect();
    for (const [g, functions] of transfers.entries()) {
      for (let c = 0; c < 3; c++) functions[c].setAttribute('intercept', (1 - 2*g) * delta[c] / 255);
    }
    for (const t of active) {
      t.original = [['filter', t.el.style.getPropertyValue('filter'), t.el.style.getPropertyPriority('filter')]];
      const prefix = t.filter === 'none' ? '' : t.filter + ' ';
      t.el.style.setProperty('filter', prefix + (t.group === 0 ? 'url(#__rm_obj_pos)' : 'url(#__rm_obj_neg)'), 'important');
    }
    return stats;
  };
  window.__rmObjectProbe = () => collect(true);
  window.__rmObjectApplyPaint = (delta, highlightGroup = null) => {
    const stats = collect(true);
    for (const t of active) {
      if (highlightGroup !== null && t.group !== highlightGroup) continue;
      t.original = [];
      for (const [prop, color] of t.paints) {
        t.original.push([prop, t.el.style.getPropertyValue(prop), t.el.style.getPropertyPriority(prop)]);
        const rgb = highlightGroup === null
          ? color.slice(0, 3).map((value, i) => Math.max(0, Math.min(255, value + (1 - 2 * t.group) * delta[i])))
          : color.slice(0, 3).map(value => value > 127 ? 0 : 255);
        t.el.style.setProperty(prop, 'rgba(' + [...rgb, color[3] ?? 1].join(',') + ')', 'important');
      }
    }
    return stats;
  };
})();
"""


@contextmanager
def rgb_master_writer(path: Path, cfg: MultiBitPacketConfig):
    """Stream exact RGB and atomically publish the completed H.264 master."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f"{path.stem}.{uuid4().hex}.pending.mp4")
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
           "-video_size", f"{cfg.width}x{cfg.height}", "-framerate", str(cfg.fps), "-i", "-",
           "-an", "-c:v", "libx264rgb", "-preset", "ultrafast", "-crf", "0", "-threads", "2", str(pending)]
    count = 0
    digest = hashlib.sha256()
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        def write(frame: np.ndarray):
            nonlocal count
            if frame.shape != (cfg.height, cfg.width, 3) or frame.dtype != np.uint8:
                raise ValueError("Expected a full-size uint8 RGB frame")
            buf = memoryview(np.ascontiguousarray(frame)).cast("B")
            encoder.stdin.write(buf)
            digest.update(buf)
            count += 1

        try:
            yield write, digest
            encoder.stdin.close()
            if encoder.wait() or count != cfg.num_frames:
                raise RuntimeError(f"Incomplete RGB master {path}: {count}/{cfg.num_frames} frames")
        except BaseException:
            if encoder.poll() is None:
                encoder.terminate()
            raise
    pending.replace(path)


def _group_log(stats):
    names = ("num_objects_A", "num_objects_B", "area_A_frac", "area_B_frac")
    series = np.asarray(stats).reshape(-1, 4)
    return {"first": dict(zip(names, series[0].tolist())),
            "mean": dict(zip(names, series.mean(axis=0).tolist())),
            "max_area_imbalance_frac": float(np.max(np.abs(series[:, 2] - series[:, 3]))),
            "per_frame": series.tolist()}


def render_html_objects(html_path: Path, cfg: MultiBitPacketConfig, payload: np.ndarray,
                        output: Path, clock_only: Path) -> dict:
    """Capture object and clock-matched control frames in the same browser session."""
    from PIL import Image
    from playwright.sync_api import sync_playwright

    timestamps, deltas, _ = build_multibit_schedule(cfg, payload, watermarked=True)
    stats = []
    with rgb_master_writer(output, cfg) as (write_obj, digest), \
            rgb_master_writer(clock_only, cfg) as (write_control, control_digest), sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": cfg.width, "height": cfg.height}, device_scale_factor=1)
        page.add_init_script(VIRTUAL_CLOCK_INIT_JS)
        page.add_init_script(OBJECT_FILTER_INIT_JS)
        page.goto(html_path.resolve().as_uri(), wait_until="load")
        page.evaluate("() => document.fonts.ready.then(() => window.__rmSetFrame(0, 0))")
        for time_ms, delta in zip(timestamps.tolist(), deltas.tolist()):
            page.evaluate("t => { window.__rmObjectRestore(); window.__rmSetFrame(t, 0); }", time_ms)
            with Image.open(BytesIO(page.screenshot(type="png"))) as image:
                write_control(np.asarray(image.convert("RGB")))
            stats.append(page.evaluate("d => window.__rmObjectApply(d)", delta))
            with Image.open(BytesIO(page.screenshot(type="png"))) as image:
                write_obj(np.asarray(image.convert("RGB")))
        browser.close()
    return {"groups": _group_log(stats), "object_sha256": digest.hexdigest(),
            "clock_only_sha256": control_digest.hexdigest()}


def _bright_rows(rgba: np.ndarray) -> np.ndarray:
    return (rgba[:, 3] > 0) & (rgba[:, :3] @ LUMA >= MIN_LUMA / 255)


@contextmanager
def shifted_styles(styles, delta: np.ndarray | None):
    """Temporarily change the selected RGBA rows and restore the exact array references."""
    originals = []
    try:
        for mobject, attr, sign, rgbas, eligible in styles:
            shifted = rgbas.copy()
            channels = rgbas[eligible, :3]
            shifted[eligible, :3] = ((channels <= .5) if delta is None else
                                     np.clip(channels + sign * delta / 255, 0, 1))
            originals.append((mobject, attr, rgbas))
            setattr(mobject, attr, shifted)
        yield
    finally:
        for mobject, attr, rgbas in reversed(originals):
            setattr(mobject, attr, rgbas)


class CairoObjectGroups:
    """Stable object identities with greedy balancing as new objects enter a scene."""

    def __init__(self, *, exclude_edge_strips=False):
        self.groups = WeakKeyDictionary()
        self.exclude_edge_strips = exclude_edge_strips

    def styles(self, camera, mobjects):
        from manim import VMobject

        area_screen = camera.frame_width * camera.frame_height
        targets = []
        for mobject in mobjects:
            if not isinstance(mobject, VMobject):
                continue
            w, h = mobject.width, mobject.height
            if w * h >= BACKDROP_FRACTION * area_screen:
                continue
            if self.exclude_edge_strips:
                x, y = mobject.get_center()[:2] - camera.frame_center[:2]
                half_w, half_h = camera.frame_width / 2, camera.frame_height / 2
                if (w >= 1.98 * half_w and abs(x) < .02 * half_w or
                        h >= 1.98 * half_h and abs(y) < .02 * half_h):
                    continue
                w = max(0., min(x + w / 2, half_w) - max(x - w / 2, -half_w))
                h = max(0., min(y + h / 2, half_h) - max(y - h / 2, -half_h))
                if not (w or h):
                    continue
            styles = []
            area = 0.0
            for attr, width in (("fill_rgbas", None), ("stroke_rgbas", mobject.get_stroke_width())):
                rgbas = getattr(mobject, attr)
                eligible = _bright_rows(rgbas)
                if not eligible.any() or width == 0:
                    continue
                # A stroked arrow has a wide bounding box but little painted area.
                footprint = w * h if width is None else (w + h) * width * camera.cairo_line_width_multiple
                area += footprint * float(np.mean(rgbas[eligible, 3]))
                styles.append((attr, rgbas, eligible))
            if styles and area > 0:
                targets.append((mobject, area, styles))

        mass = [0.0, 0.0]
        counts = [0, 0]
        for mobject, area, _ in targets:
            if mobject in self.groups:
                mass[self.groups[mobject]] += area
        edits = []
        for mobject, area, styles in sorted(targets, key=lambda t: -t[1]):
            if mobject not in self.groups:
                group = 0 if mass[0] <= mass[1] else 1
                self.groups[mobject] = group
                mass[group] += area
            group = self.groups[mobject]
            counts[group] += 1
            edits.extend((mobject, attr, 1 - 2 * group, rgbas, eligible) for attr, rgbas, eligible in styles)
        return edits, (*counts, mass[0] / area_screen, mass[1] / area_screen)


def capture_cairo_objects(scene_class, cfg: MultiBitPacketConfig, payload: np.ndarray,
                          write_obj: Callable | None, write_control: Callable | None, *, background_color,
                          media_dir: Path, probe_frames=None, groups=None, measure_probe=None) -> dict:
    """Rasterize all vectors each frame, including Manim-cached layers and frozen waits."""
    from manim import tempconfig
    from manim.renderer.cairo_renderer import CairoRenderer

    timestamps, deltas, _ = build_multibit_schedule(cfg, payload, watermarked=True)
    frame = 0
    stats = []
    probes = {}
    groups = groups if groups is not None else CairoObjectGroups()

    class ObjectScene(scene_class):
        def update_to_time(self, t):
            adjusted = segment_timestamp(t, frame, timestamps, cfg.fps, self.duration)
            write_time = self.renderer.time
            self.renderer.time += adjusted - t
            try:
                return super().update_to_time(adjusted)
            finally:
                self.renderer.time = write_time

    with tempconfig({"renderer": "cairo", "pixel_width": cfg.width, "pixel_height": cfg.height,
                     "frame_rate": cfg.fps, "dry_run": True, "disable_caching": True,
                     "progress_bar": "none", "verbosity": "ERROR", "seed": 0,
                     "media_dir": str(media_dir), "transparent": False,
                     "background_color": background_color, "from_animation_number": 0,
                     "upto_animation_number": -1}):
        scene = ObjectScene()
        renderer = scene.renderer
        if not isinstance(renderer, CairoRenderer):
            raise TypeError("The object hook requires a Cairo renderer")
        camera = renderer.camera

        def render(target, time, moving_mobjects=None):
            nonlocal frame
            if frame >= cfg.num_frames:
                raise ValueError("Manim emitted more frames than configured")
            roots = [m for m in target.mobjects if m not in target.foreground_mobjects]
            roots.extend(target.foreground_mobjects)
            display = camera.get_mobjects_to_display(roots, include_submobjects=True)
            styles, counts = groups.styles(camera, display)
            if probe_frames is not None:
                if frame in probe_frames:
                    renderer.static_image = None

                    def raster():
                        renderer.update_frame(target)
                        return renderer.get_frame()[..., :3].copy()

                    clean = raster()
                    variants = []
                    for sign in (1, -1):
                        with shifted_styles([entry for entry in styles if entry[2] == sign], None):
                            variants.append(raster())
                    probes[frame] = (*counts[:2], *measure_probe(clean, *variants))
            else:
                # Always repaint static vectors so the watermark changes during waits.
                renderer.static_image = None
                if write_control is not None:
                    renderer.update_frame(target)
                    write_control(renderer.get_frame()[..., :3])
                with shifted_styles(styles, deltas[frame]):
                    renderer.update_frame(target)
                    write_obj(renderer.get_frame()[..., :3])
                stats.append(counts)
            frame += 1
            renderer.time += 1 / cfg.fps

        def freeze(duration):
            for _ in range(int(duration / (1 / cfg.fps))):
                render(scene, 0)

        renderer.render = render
        renderer.freeze_current_frame = freeze
        scene.render()
        if not renderer.num_plays:
            for _ in range(cfg.num_frames):
                render(scene, 0)
    if frame != cfg.num_frames:
        raise ValueError(f"Expected {cfg.num_frames} Cairo frames, got {frame}")
    return probes if probe_frames is not None else _group_log(stats)


def render_cairo_objects(scene_class, cfg: MultiBitPacketConfig, payload: np.ndarray,
                         output: Path, clock_only: Path, **options) -> dict:
    with rgb_master_writer(output, cfg) as (write_obj, digest), \
            rgb_master_writer(clock_only, cfg) as (write_control, control_digest):
        groups = capture_cairo_objects(scene_class, cfg, payload, write_obj, write_control, **options)
    return {"groups": groups, "object_sha256": digest.hexdigest(),
            "clock_only_sha256": control_digest.hexdigest()}
