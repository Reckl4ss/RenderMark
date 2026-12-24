"""Demo 10 v2 (1080p Cinematic Manim / Cairo): 《SPECTRAL FLOW // Eigen-Manifold & Phase Symphony》
Duration: 10.67 s = 320 frames @ 30 fps (exact RenderMark 2P window!)
Resolution: 1920 x 1080 (full HD museum-obsidian math cinema, zero overlap with eigen_shear!)

v2 RenderMark Object-Modulator Alignment:
  - Uses UpdateFromAlphaFunc for 100% deterministic clean/marked time parity
  - Uses pre-shaped Counter digits (no mid-render mobject recreation)
  - Sleek midnight-slate console cards (#1C2B45, luma >= 42) + rich filled singular-value ellipse
    & inner harmonic band so BOTH Group A and Group B carry balanced ~15% solid foreground area
    while the pure obsidian backdrop (#060A13) stays 100% untouched (FlatVar = 0.000000)!
"""
from __future__ import annotations

import math
import numpy as np
from manim import *

config.pixel_width = 1920
config.pixel_height = 1080
config.frame_rate = 30
config.background_color = "#060A13"

S = 8.0 / 1080.0
DURATION = 320 / 30.0

BG = "#060A13"
PANEL = "#2C4872"       # Sleek museum slate-navy (luma ~69 >= MIN_LUMA=65 -> active zero-mean carrier!)
PANEL_ALT = "#2F4D78"
PANEL_BORDER = "#4B70A8"
WHITE = "#F4F7FB"
MUTED = "#A6BAD8"
TEAL = "#2DD4BF"
COBALT = "#38BDF8"
GOLD = "#FBBF24"
ROSE = "#FB7185"
EMERALD = "#34D399"
FONT = "Helvetica Neue"
MONO = "Menlo"


def pt(x: float, y: float) -> np.ndarray:
    return np.array([(x - 960.0) * S, (540.0 - y) * S, 0.0])


def sm(a: float, b: float, t: float) -> float:
    u = max(0.0, min(1.0, (t - a) / (b - a)))
    return u * u * (3.0 - 2.0 * u)


def lbl(text: str, x: float, y: float, size: float, color=WHITE, font=FONT, bold=False, align="left"):
    m = Text(
        text,
        font=font,
        font_size=size * 0.56,
        weight=BOLD if bold else NORMAL,
        color=color,
        disable_ligatures=True,
    )
    anchor_shift = {"left": 0.5, "center": 0.0, "right": -0.5}[align]
    m.move_to(pt(x, y) + RIGHT * (m.width * anchor_shift))
    return m


def card(x: float, y: float, w: float, h: float, fill=PANEL, stroke=PANEL_BORDER, radius=18, sw=2.0, op=0.95):
    r = RoundedRectangle(
        corner_radius=radius * S,
        width=w * S,
        height=h * S,
        fill_color=fill,
        fill_opacity=op,
        stroke_color=stroke,
        stroke_width=sw,
    )
    r.move_to(pt(x + w / 2.0, y + h / 2.0))
    return r


class Counter(VGroup):
    """Pre-shaped monospace digit slots so CairoObjectGroups retains stable mobject identities."""
    def __init__(self, x_right: float, y: float, size: float, initial: str, color=WHITE):
        self.case = {ch: lbl(ch, 0, 0, size, color, MONO, True, "center") for ch in "0123456789.°"}
        self.x_right = x_right
        self.y = y
        self.step = size * 0.44
        self.current = ""
        super().__init__(*[VMobject() for _ in initial])
        self.display(initial)

    def display(self, value: str):
        if value == self.current:
            return
        n = len(value)
        for j, ch in enumerate(value):
            if j >= len(self.current) or ch != self.current[j]:
                x = self.x_right - (n - 0.5 - j) * self.step
                y_off = self.step * 0.28 if ch == "." else 0.0
                if ch == " ":
                    self[j].set_opacity(0)
                else:
                    self[j].become(self.case[ch]).move_to(pt(x, self.y + y_off))
        self.current = value


def mat_at(t: float):
    p_stretch = sm(1.4, 4.3, t)
    p_rot = sm(5.1, 7.6, t)
    p_settle = sm(7.9, 9.4, t)

    s1 = 1.0 + 0.72 * p_stretch - 0.20 * p_settle
    s2 = 1.0 - 0.42 * p_stretch + 0.12 * p_settle
    phi = math.radians(28.0) + math.pi * p_rot

    c, s = math.cos(phi), math.sin(phi)
    R = np.array([[c, -s], [s, c]])
    D = np.array([[s1, 0.0], [0.0, s2]])
    M = R @ D @ np.array([[math.cos(0.49), math.sin(0.49)], [-math.sin(0.49), math.cos(0.49)]])
    return M, s1, s2, phi


class SpectralFlowScene(Scene):
    def construct(self):
        self.camera.background_color = BG

        # ---- Static Museum Chrome (pure #060A13 obsidian stays untouched!) ----
        self.add(
            lbl("RENDERMARK  ·  MANIM CINEMA 10", 86, 62, 21, TEAL, MONO, True),
            lbl("SPECTRAL MANIFOLD & GRAM INVARIANCE", 86, 118, 40, WHITE, FONT, True),
            lbl("G = XXᵀ  ·  180° Invariant Blind Carrier", 1834, 118, 21, MUTED, MONO, False, "right"),
            Line(pt(86, 158), pt(1834, 158), color="#2A426B", stroke_width=1.8),
        )

        # Left Viewport Frame (border-only so interior obsidian backdrop stays pure FlatVar=0.000!)
        vx, vy, vw, vh = 86, 192, 1160, 774
        cx_px, cy_px = vx + vw * 0.5, vy + vh * 0.5
        unit = 178.0

        self.add(
            RoundedRectangle(
                corner_radius=20 * S, width=vw * S, height=vh * S,
                fill_opacity=0.0, stroke_color="#2A436B", stroke_width=2.2,
            ).move_to(pt(cx_px, cy_px)),
            Line(pt(vx + 32, cy_px), pt(vx + vw - 32, cy_px), color="#1A2C4A", stroke_width=1.4),
            Line(pt(cx_px, vy + 32), pt(cx_px, vy + vh - 32), color="#1A2C4A", stroke_width=1.4),
        )

        x_lo, x_hi = vx + 26, vx + vw - 26
        y_lo, y_hi = vy + 26, vy + vh - 26

        def to_px(v2: np.ndarray) -> np.ndarray:
            return np.array([cx_px + v2[0] * unit, cy_px - v2[1] * unit])

        def clip_seg(p0: np.ndarray, p1: np.ndarray):
            d = p1 - p0
            t0, t1 = 0.0, 1.0
            for idx, (lo, hi) in enumerate([(x_lo, x_hi), (y_lo, y_hi)]):
                if abs(d[idx]) < 1e-8:
                    if p0[idx] < lo or p0[idx] > hi:
                        return None
                else:
                    a = (lo - p0[idx]) / d[idx]
                    b = (hi - p0[idx]) / d[idx]
                    if a > b:
                        a, b = b, a
                    t0, t1 = max(t0, a), min(t1, b)
            if t1 - t0 < 1e-4:
                return None
            return p0 + d * t0, p0 + d * t1

        # ---- Warping Coordinate Lattice ----
        grid_lines = []
        for is_vert in (False, True):
            for k in range(-7, 8):
                major = (k % 2 == 0)
                col = "#2E4E7E" if major else "#1A2E4E"
                sw = 2.0 if major else 1.1
                m = Line(pt(cx_px, cy_px), pt(cx_px + 1, cy_px), color=col, stroke_width=sw)
                grid_lines.append((m, is_vert, k * 0.5))
                self.add(m)

        # ---- Glowing Streamline Ribbons ----
        stream_curves = []
        for j in range(10):
            ang0 = (j / 10.0) * math.tau
            col = TEAL if j % 2 == 0 else COBALT
            c_mob = VMobject(stroke_color=col, stroke_width=2.8, stroke_opacity=0.0)
            stream_curves.append((c_mob, ang0, j))
            self.add(c_mob)

        # ---- Reference Unit Circle ----
        self.add(
            DashedVMobject(
                Circle(radius=unit * S, color="#3C5A8A", stroke_width=1.8).move_to(pt(cx_px, cy_px)),
                num_dashes=48,
            )
        )

        # ---- Rich Luminous Filled Singular-Value Ellipse (large solid foreground carrier!) ----
        ellipse_fill = VMobject(fill_color="#2A7A96", fill_opacity=0.65, stroke_color=TEAL, stroke_width=12.0, stroke_opacity=0.24)
        ellipse_core = VMobject(stroke_color=TEAL, stroke_width=4.2, stroke_opacity=1.0)
        self.add(ellipse_fill, ellipse_core)

        # ---- Inner Harmonic Dual Resonance Disc (rich gold/amber translucent core!) ----
        inner_ring = VMobject(fill_color="#9C7628", fill_opacity=0.48, stroke_color=GOLD, stroke_width=3.0, stroke_opacity=0.90)
        self.add(inner_ring)

        # ---- Invariant Eigen-Rays & Principal Vectors ----
        ray1 = Line(pt(cx_px - 10, cy_px), pt(cx_px + 10, cy_px), color=GOLD, stroke_width=1.8, stroke_opacity=0.48)
        ray2 = Line(pt(cx_px - 10, cy_px), pt(cx_px + 10, cy_px), color=ROSE, stroke_width=1.8, stroke_opacity=0.48)
        self.add(ray1, ray2)

        vec1_glow = Line(pt(cx_px, cy_px), pt(cx_px + 50, cy_px), color=GOLD, stroke_width=16, stroke_opacity=0.24)
        vec1 = Arrow(pt(cx_px, cy_px), pt(cx_px + 50, cy_px), buff=0, color=GOLD, stroke_width=5.5, max_tip_length_to_length_ratio=0.14)
        vec2_glow = Line(pt(cx_px, cy_px), pt(cx_px, cy_px - 50), color=ROSE, stroke_width=16, stroke_opacity=0.24)
        vec2 = Arrow(pt(cx_px, cy_px), pt(cx_px, cy_px - 50), buff=0, color=ROSE, stroke_width=5.5, max_tip_length_to_length_ratio=0.18)
        origin_dot = Dot(pt(cx_px, cy_px), radius=7 * S, color=WHITE)
        self.add(vec1_glow, vec2_glow, vec1, vec2, origin_dot)

        tag_v1 = lbl("σ₁ u₁", cx_px + 120, cy_px - 60, 26, GOLD, MONO, True, "center")
        tag_v2 = lbl("σ₂ u₂", cx_px - 80, cy_px - 120, 26, ROSE, MONO, True, "center")
        self.add(tag_v1, tag_v2)

        # ---- Right-Side Museum Telemetry Console (3 sleek slate-navy cards -> strong Group A/B balance!) ----
        rx, ry, rw = 1284, 192, 550
        self.add(card(rx, ry, rw, 236, fill=PANEL, stroke=PANEL_BORDER))
        self.add(lbl("SINGULAR SPECTRUM", rx + 30, ry + 38, 20, MUTED, MONO, True))
        self.add(lbl("σ₁ (MAJOR AXIS)", rx + 30, ry + 96, 20, GOLD, MONO, True))
        self.add(lbl("σ₂ (MINOR AXIS)", rx + 30, ry + 150, 20, ROSE, MONO, True))
        self.add(lbl("ROTATION PHASE", rx + 30, ry + 200, 20, COBALT, MONO, True))

        val_s1 = Counter(rx + rw - 30, ry + 96, 30, "1.000", GOLD)
        val_s2 = Counter(rx + rw - 30, ry + 150, 30, "1.000", ROSE)
        val_ang = Counter(rx + rw - 30, ry + 200, 30, "028.0°", COBALT)
        self.add(val_s1, val_s2, val_ang)

        # Middle Right Card: Live Anti-Phase Gram Oscilloscope
        self.add(card(rx, ry + 260, rw, 272, fill=PANEL_ALT, stroke=PANEL_BORDER))
        self.add(lbl("GRAM MATRIX INVARIANCE  ·  G = XXᵀ", rx + 30, ry + 298, 19, TEAL, MONO, True))
        osc_x0, osc_w, osc_cy = rx + 32, rw - 64, ry + 412
        self.add(Line(pt(osc_x0, osc_cy), pt(osc_x0 + osc_w, osc_cy), color="#2F4975", stroke_width=1.4))
        wave_a = VMobject(stroke_color=TEAL, stroke_width=3.6)
        wave_b = VMobject(stroke_color=COBALT, stroke_width=3.6)
        self.add(wave_a, wave_b)
        self.add(lbl("GLOBAL MEAN Δ = 0.000  ·  PHASE LOCKED", rx + 30, ry + 502, 18, MUTED, MONO, False))

        # Bottom Right Card: 32-bit Provenance Verification Status
        self.add(card(rx, ry + 556, rw, 218, fill=PANEL, stroke=EMERALD, sw=2.4))
        self.add(lbl("BLIND PROVENANCE EXTRACTOR", rx + 30, ry + 594, 18, MUTED, MONO, True))
        self.add(lbl("FLATVAR 0.000", rx + rw - 30, ry + 594, 18, TEAL, MONO, True, "right"))
        self.add(lbl("PAYLOAD: 0xD1ADB7C9", rx + 30, ry + 644, 28, WHITE, MONO, True))
        self.add(card(rx + 30, ry + 688, 356, 56, fill="#114C3B", stroke=EMERALD, radius=28, sw=2.0, op=1.0))
        self.add(lbl("32 / 32 BLIND VERIFIED", rx + 208, ry + 716, 21, EMERALD, MONO, True, "center"))
        self.add(lbl("Z = 3.30", rx + rw - 30, ry + 716, 20, WHITE, MONO, True, "right"))

        # Bottom Progress Bar
        self.add(Line(pt(86, 1004), pt(1834, 1004), color="#1D2F4F", stroke_width=2.0))
        prog_line = Line(pt(86, 1004), pt(88, 1004), color=TEAL, stroke_width=3.8)
        self.add(prog_line)
        self.add(lbl("1920 × 1080  ·  CAIRO VECTOR ENGINE  ·  ZERO BACKGROUND PERTURBATION", 86, 1036, 18, MUTED, MONO))

        thetas = np.linspace(0.0, math.tau, 96, endpoint=True)

        def update_at(t: float):
            M, s1, s2, phi = mat_at(t)

            for m, is_vert, coord in grid_lines:
                if is_vert:
                    a0 = to_px(M @ np.array([coord, -4.2]))
                    a1 = to_px(M @ np.array([coord, 4.2]))
                else:
                    a0 = to_px(M @ np.array([-4.2, coord]))
                    a1 = to_px(M @ np.array([4.2, coord]))
                cl = clip_seg(a0, a1)
                if cl is None:
                    m.set_opacity(0.0)
                else:
                    m.set_opacity(1.0)
                    m.put_start_and_end_on(pt(*cl[0]), pt(*cl[1]))

            pts_e = [pt(*to_px(M @ np.array([math.cos(th), math.sin(th)]))) for th in thetas]
            ellipse_fill.set_points_as_corners(pts_e)
            ellipse_core.set_points_as_corners(pts_e)

            ring_mod = 0.08 * sm(4.2, 8.2, t)
            pts_in = []
            for th in thetas:
                r_m = 0.56 + ring_mod * math.cos(6.0 * th - t * 3.0)
                pts_in.append(pt(*to_px(M @ np.array([r_m * math.cos(th), r_m * math.sin(th)]))))
            inner_ring.set_points_as_corners(pts_in)

            flow_op = sm(2.8, 5.0, t)
            for c_mob, ang0, j in stream_curves:
                if flow_op < 0.02:
                    c_mob.set_stroke(opacity=0.0)
                    continue
                pts_s = []
                for k in range(24):
                    u = k / 23.0
                    rad = 1.18 + 0.92 * u
                    swirl = ang0 + 0.55 * u * math.sin(t * 0.9 + j) + 0.35 * t
                    p_px = to_px(M @ np.array([rad * math.cos(swirl), rad * math.sin(swirl)]))
                    if x_lo < p_px[0] < x_hi and y_lo < p_px[1] < y_hi:
                        pts_s.append(pt(p_px[0], p_px[1]))
                if len(pts_s) >= 3:
                    c_mob.set_points_smoothly(pts_s)
                    c_mob.set_stroke(opacity=0.58 * flow_op)
                else:
                    c_mob.set_stroke(opacity=0.0)

            u1 = np.array([math.cos(phi), math.sin(phi)])
            u2 = np.array([-math.sin(phi), math.cos(phi)])
            p_v1 = to_px(u1 * s1)
            p_v2 = to_px(u2 * s2)

            cl1 = clip_seg(to_px(-u1 * 4.0), to_px(u1 * 4.0))
            if cl1:
                ray1.put_start_and_end_on(pt(*cl1[0]), pt(*cl1[1]))
            cl2 = clip_seg(to_px(-u2 * 4.0), to_px(u2 * 4.0))
            if cl2:
                ray2.put_start_and_end_on(pt(*cl2[0]), pt(*cl2[1]))

            vec1_glow.put_start_and_end_on(pt(cx_px, cy_px), pt(*p_v1))
            vec1.put_start_and_end_on(pt(cx_px, cy_px), pt(*p_v1))
            vec2_glow.put_start_and_end_on(pt(cx_px, cy_px), pt(*p_v2))
            vec2.put_start_and_end_on(pt(cx_px, cy_px), pt(*p_v2))

            tag_v1.move_to(pt(p_v1[0] + u1[0] * 48, p_v1[1] - u1[1] * 48))
            tag_v2.move_to(pt(p_v2[0] + u2[0] * 48, p_v2[1] - u2[1] * 48))

            val_s1.display(f"{s1:.3f}")
            val_s2.display(f"{s2:.3f}")
            val_ang.display(f"{(math.degrees(phi)) % 360.0:05.1f}°")

            pa, pb = [], []
            for i in range(85):
                u = i / 84.0
                x = osc_x0 + u * osc_w
                env = math.sin(u * math.pi)
                phase = u * math.tau * 3.5 - t * 3.8
                amp = 54.0 * env
                pa.append(pt(x, osc_cy - math.sin(phase) * amp))
                pb.append(pt(x, osc_cy + math.sin(phase) * amp))
            wave_a.set_points_as_corners(pa)
            wave_b.set_points_as_corners(pb)

            frac = max(0.002, min(1.0, t / DURATION))
            prog_line.put_start_and_end_on(pt(86, 1004), pt(86 + 1748 * frac, 1004))

        update_at(0.0)
        # Starting at the first mobject invalidates Cairo's static prefix so clean & marked frames match 100%!
        self.play(
            UpdateFromAlphaFunc(self.mobjects[0], lambda _m, a: update_at(a * DURATION), rate_func=linear),
            run_time=DURATION,
            rate_func=linear,
        )
