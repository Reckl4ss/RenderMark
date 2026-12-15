"""Original Pango/Cairo example scenes. Timelines are seven seconds at 30 fps."""

import numpy as np
from manim import (
    Arrow, Axes, Circle, Create, DashedLine,
    Dot, DOWN, FadeIn, FadeOut, GrowFromEdge, Indicate, LEFT, Line, MoveAlongPath,
    NumberPlane, Polygon, Rectangle, RIGHT,
    RoundedRectangle, Scene, Square, Star, TAU, Text, Transform, Triangle, UP,
    ValueTracker, VGroup, VMobject, always_redraw, linear,
)

INK = "#24324B"
WHITE = "#EEF3FF"
MUTED = "#A6B6D7"
BLUE = "#5B9CFF"
CYAN = "#57E1D1"
GOLD = "#F9BF61"
PINK = "#FA7098"
LILAC = "#A394FF"


def point(x, y):
    return np.array([x, y, 0.0])


def text(content, size=27, color=WHITE, **kwargs):
    return Text(content, font_size=size, color=color, **kwargs)


def heading(scene, title, subtitle, light=False):
    color, muted = (INK, "#52627D") if light else (WHITE, MUTED)
    top = text(title, 43, color, weight="BOLD").to_corner(UP + LEFT, buff=0.65)
    bottom = text(subtitle, 23, muted).next_to(top, DOWN, aligned_edge=LEFT, buff=0.12)
    scene.add(top, bottom)


def note(content, color=MUTED):
    return text(content, 23, color).to_edge(DOWN, buff=0.52)


def route(points, color, width=4):
    return VMobject(stroke_color=color, stroke_width=width).set_points_as_corners(points)


class PythagoreanProof(Scene):
    def construct(self):
        heading(self, "Pythagoras by rearrangement", "Keep the outer square and move the four triangles")
        center = point(-2.9, -0.39)

        def p(x, y):
            return center + 0.58 * point(x - 3.5, y - 3.5)

        def tile(vertices, color):
            return Polygon(*(p(*v) for v in vertices), color=color, stroke_width=2,
                           fill_color=color, fill_opacity=0.78)

        colors = (BLUE, LILAC, CYAN, PINK)
        first = (((0, 0), (4, 0), (0, 3)), ((7, 0), (7, 4), (4, 0)),
                 ((7, 7), (3, 7), (7, 4)), ((0, 7), (0, 3), (3, 7)))
        second = (((0, 0), (4, 0), (0, 3)), ((4, 3), (0, 3), (4, 0)),
                  ((7, 7), (7, 3), (4, 7)), ((4, 3), (4, 7), (7, 3)))
        tiles = VGroup(*(tile(v, c) for v, c in zip(first, colors)))
        outer = Square(side_length=4.06, color=WHITE, stroke_width=2).move_to(center)
        middle = tile(((4, 0), (7, 4), (3, 7), (0, 3)), GOLD).set_fill(opacity=0.22)
        middle_label = text("c²", 47, GOLD).move_to(center)
        caption = text("The uncovered area", 31, MUTED).move_to(point(2.65, 0.92))
        equality = text("c²", 54, GOLD).move_to(point(2.65, -0.06))
        self.add(outer, *tiles, middle, middle_label, caption, equality)
        self.wait(1)
        self.play(FadeOut(middle), FadeOut(middle_label), run_time=0.5)
        self.play(*(Transform(old, tile(v, c)) for old, v, c in zip(tiles, second, colors)),
                  run_time=3, rate_func=linear)
        parts = VGroup(tile(((0, 3), (4, 3), (4, 7), (0, 7)), GOLD),
                       tile(((4, 0), (7, 0), (7, 3), (4, 3)), GOLD)).set_fill(opacity=0.22)
        labels = VGroup(text("a²", 42, GOLD).move_to(p(2, 5)), text("b²", 40, GOLD).move_to(p(5.5, 1.5)))
        self.play(FadeIn(parts), FadeIn(labels),
                  Transform(equality, text("a² + b² = c²", 48, GOLD).move_to(equality)), run_time=1)
        self.wait(1.5)


class UnitCircleSine(Scene):
    def construct(self):
        heading(self, "A circle makes a sine wave", "The tip's vertical coordinate becomes sin θ")
        center = point(-4.22, -0.35)
        radius = 1.35
        x0 = -1.95
        angle = ValueTracker(0)
        circle = Circle(radius=radius, color=BLUE, stroke_width=3).move_to(center)
        axes = VGroup(Line(center - 1.65 * RIGHT, center + 1.65 * RIGHT, color=MUTED, stroke_opacity=0.5),
                      Line(center - 1.65 * UP, center + 1.65 * UP, color=MUTED, stroke_opacity=0.5),
                      Arrow(point(x0 - 0.15, center[1]), point(6.0, center[1]), buff=0, color=MUTED),
                      Arrow(point(x0, -2.05), point(x0, 1.4), buff=0, color=MUTED))

        def tip():
            a = angle.get_value()
            return center + radius * point(np.cos(a), np.sin(a))

        def wave(theta):
            return point(x0 + 7.4 * theta / TAU, center[1] + radius * np.sin(theta))

        phasor = always_redraw(lambda: Arrow(center, tip(), buff=0, color=GOLD, stroke_width=5))
        dot = always_redraw(lambda: Dot(tip(), radius=0.10, color=GOLD))
        cursor = always_redraw(lambda: Dot(wave(angle.get_value()), radius=0.09, color=CYAN))
        projection = always_redraw(lambda: DashedLine(tip(), wave(angle.get_value()), color=MUTED,
                                                       stroke_width=2, dash_length=0.13))
        curve = always_redraw(lambda: route([wave(a) for a in np.linspace(0, angle.get_value(), 100)], CYAN))
        self.add(axes, circle, curve, projection, phasor, dot, cursor, note("One revolution  →  one period (2π)"))
        self.play(angle.animate.set_value(TAU), rate_func=linear, run_time=6)
        self.wait(1, frozen_frame=True)


class SortingBars(Scene):
    def construct(self):
        heading(self, "Insertion sort", "Move the highlighted value left until the prefix is sorted")
        values = [5, 2, 6, 3, 1, 4]
        colors = [CYAN, LILAC, GOLD, BLUE, PINK, "#73E29B"]
        y0 = -2.18
        columns = np.linspace(-4.4, 4.4, len(values))
        baseline = Line(point(-5.5, y0), point(5.5, y0), color=MUTED, stroke_width=2)
        bars = []
        for i, value in enumerate(values):
            h = 0.52 * value
            bar = Rectangle(width=1.03, height=h, stroke_width=0, fill_opacity=1,
                            fill_color=colors[value - 1]).move_to(point(columns[i], y0 + h / 2))
            bars.append(VGroup(bar, text(str(value), 24).next_to(bar, UP, buff=0.1)))
        marker = Rectangle(width=1.33, height=4.02, color=GOLD, stroke_width=2).move_to(point(columns[1], -0.46))
        self.add(baseline, *bars, marker, note("Sorted prefix grows from left to right"))
        self.wait(0.5)
        swaps = []
        for i in range(1, len(values)):
            j = i
            while j and values[j - 1] > values[j]:
                swaps.append((j - 1, j))
                values[j - 1], values[j] = values[j], values[j - 1]
                j -= 1
        for i, j in swaps:
            marker.set_x(columns[j])
            self.play(bars[i].animate.set_x(columns[j]), bars[j].animate.set_x(columns[i]),
                      marker.animate.set_x(columns[i]), run_time=0.5, rate_func=linear)
            bars[i], bars[j] = bars[j], bars[i]
        self.play(FadeOut(marker), run_time=0.5)
        self.wait(6 - 0.5 * len(swaps))


class GradientDescent(Scene):
    def construct(self):
        heading(self, "Gradient descent", "A tangent gives the local downhill direction")
        axes = Axes(x_range=[-3, 3, 1], y_range=[0, 4, 1], x_length=8.6, y_length=3.7,
                    axis_config={"color": MUTED, "include_tip": False}).shift(0.43 * DOWN)
        loss = lambda x: 0.45 * x * x + 0.2
        curve = axes.plot(loss, x_range=[-2.8, 2.8], color=BLUE, stroke_width=4)
        x = ValueTracker(-2.72)
        ball = always_redraw(lambda: Dot(axes.c2p(x.get_value(), loss(x.get_value())), radius=0.11, color=GOLD))

        def tangent():
            x0 = x.get_value()
            return Line(*(axes.c2p(x0 + d, loss(x0) + 0.9 * x0 * d) for d in (-0.47, 0.47)),
                        color=CYAN, stroke_width=4)

        self.add(axes, curve, always_redraw(tangent), ball, note("x ← x − η · ∇L(x)"))
        for target in (-1.67, -0.94, -0.44, 0.0):
            self.play(x.animate.set_value(target), run_time=1.5, rate_func=linear)
        self.wait(1, frozen_frame=True)


class MatrixTransform(Scene):
    def construct(self):
        heading(self, "A matrix moves the grid", "Follow the two basis vectors through a shear and rotation")
        plane = NumberPlane(x_range=[-4, 4, 1], y_range=[-2, 2, 1], x_length=7.4, y_length=3.7,
                            axis_config={"color": MUTED, "stroke_width": 2},
                            background_line_style={"stroke_color": BLUE, "stroke_width": 2,
                                                   "stroke_opacity": 0.47}).shift(point(-1.0, -0.5))
        origin = plane.c2p(0, 0)
        basis = VGroup(Arrow(origin, plane.c2p(1.65, 0), buff=0, color=CYAN),
                       Arrow(origin, plane.c2p(0, 1.42), buff=0, color=GOLD))
        shape = Polygon(origin, plane.c2p(1.65, 0), plane.c2p(1.65, 1.42), plane.c2p(0, 1.42),
                        stroke_width=0, fill_color=LILAC, fill_opacity=0.31)
        badge = VGroup(text("A", 40, WHITE), text("1   0.55\n0.30   1", 25, MUTED)).arrange(DOWN, buff=0.2)
        badge.move_to(point(4.85, 0.6))
        figure = VGroup(plane, shape, basis)
        self.add(figure, badge, note("Straight lines stay straight"))
        self.play(figure.animate.apply_matrix([[1, 0.55], [0.30, 1]], about_point=origin),
                  run_time=3, rate_func=linear)
        self.play(figure.animate.rotate(-0.43, about_point=origin), run_time=3, rate_func=linear)
        self.wait(1)


class NeuralForward(Scene):
    def construct(self):
        heading(self, "Neural network forward pass", "Weighted signals feed the next layer")
        x_coords = [-4.35, -1.46, 1.46, 4.35]
        y_levels = [(0.8, -0.45, -1.7), (1.05, 0.06, -0.93, -1.92),
                    (1.05, 0.06, -0.93, -1.92), (0.37, -1.05)]
        layers = [[point(x, y) for y in ys] for x, ys in zip(x_coords, y_levels)]
        for layer, nxt in zip(layers, layers[1:]):
            self.add(VGroup(*(Line(a, b, color=BLUE, stroke_opacity=0.25, stroke_width=2)
                              for a in layer for b in nxt)))
        colors = (BLUE, LILAC, CYAN, GOLD)
        nodes = [VGroup(*(Dot(p, radius=0.16, color=c) for p in ps)) for ps, c in zip(layers, colors)]
        labels = [text(s, 22, MUTED).move_to(point(x, -2.57)) for s, x in
                  zip(("Input", "Hidden 1", "Hidden 2", "Output"), x_coords)]
        self.add(*nodes, *labels)
        for idx, (layer, nxt) in enumerate(zip(layers, layers[1:])):
            paths = [Line(a, b) for j, a in enumerate(layer) for k, b in enumerate(nxt) if (j + k) % 2 == 0]
            dots = [Dot(path.get_start(), radius=0.085, color=colors[idx + 1]) for path in paths]
            self.add(*dots)
            self.play(*(MoveAlongPath(dot, path) for dot, path in zip(dots, paths)), run_time=1.5, rate_func=linear)
            self.remove(*dots)
            self.play(Indicate(nodes[idx + 1], color=WHITE, scale_factor=1.13), run_time=0.5)
        self.wait(1)


class GraphBFS(Scene):
    def construct(self):
        heading(self, "Breadth-first search", "Visit every node at depth d before moving to depth d + 1")
        coords = dict(A=(-4.8, -0.35), B=(-2.5, 0.95), C=(-2.5, -1.65),
                      D=(0.15, 1.15), E=(0.15, -0.35), F=(0.15, -1.85), G=(3.05, -0.35))
        coords = {name: point(*xy) for name, xy in coords.items()}
        links = ("AB", "AC", "BD", "BE", "CE", "CF", "DG", "EG", "FG")
        arrows = {edge: Arrow(coords[edge[0]], coords[edge[1]], buff=0.38, stroke_width=3,
                              color="#54698C") for edge in links}
        disks = {name: Circle(radius=0.31, color=BLUE, stroke_width=2, fill_opacity=1,
                              fill_color="#253349").move_to(p) for name, p in coords.items()}
        labels = [text(name, 22).move_to(coords[name]) for name in coords]
        depth = text("depth 0", 31, GOLD).move_to(point(4.8, 0.9))
        disks["A"].set_fill(GOLD, opacity=0.55)
        self.add(*arrows.values(), *disks.values(), *labels, depth, note("Frontier expands one edge at a time"))
        for level, (edges, nodes) in enumerate(((links[:2], "BC"), (links[2:6], "DEF"), (links[6:], "G")), 1):
            pulses = [Dot(arrows[e].get_start(), color=CYAN, radius=0.07) for e in edges]
            self.add(*pulses)
            self.play(*(MoveAlongPath(d, arrows[e]) for d, e in zip(pulses, edges)), run_time=1.5, rate_func=linear)
            self.remove(*pulses)
            self.play(*(disks[n].animate.set_fill(CYAN, opacity=0.56) for n in nodes),
                      Transform(depth, text(f"depth {level}", 31, GOLD).move_to(depth)), run_time=0.5)
        self.wait(1)


class BinarySearch(Scene):
    def construct(self):
        heading(self, "Binary search", "Find 23 in a sorted array", light=True)
        values = [2, 5, 9, 12, 17, 23, 29, 35, 42]
        xs = np.linspace(-4.72, 4.72, len(values))
        y = -0.32
        cells = VGroup(*(RoundedRectangle(corner_radius=0.11, width=1.04, height=1.02,
                                         color="#9EB0CC", stroke_width=2, fill_color="#E5EAF6",
                                         fill_opacity=1).move_to(point(x, y)) for x in xs))
        numbers = VGroup(*(text(str(v), 27, INK).move_to(c) for v, c in zip(values, cells)))
        pointers = [text(s, 21, c).move_to(point(xs[i], ypos)) for s, c, i, ypos in
                    (("low", "#2459AD", 0, -1.27), ("mid", "#8C3B91", 4, 0.63), ("high", "#335886", 8, -1.65))]
        status = note("17 < 23   →   discard the left half", "#52627D")
        cells[4].set_fill("#DDCFF7", opacity=1)
        self.add(cells, numbers, *pointers, status)
        self.wait(1)
        self.play(*(cells[i].animate.set_fill("#F5F6FA", opacity=1) for i in range(5)),
                  pointers[0].animate.set_x(xs[5]), pointers[1].animate.set_x(xs[6]),
                  cells[6].animate.set_fill("#DDCFF7", opacity=1), run_time=1.5)
        self.play(Transform(status, note("29 > 23   →   discard the upper half", "#52627D")), run_time=0.5)
        self.play(*(cells[i].animate.set_fill("#F5F6FA", opacity=1) for i in range(6, 9)),
                  pointers[1].animate.set_x(xs[5]), pointers[2].animate.set_x(xs[5]),
                  cells[5].animate.set_fill("#ADE3D3", opacity=1), run_time=2)
        self.play(Transform(status, note("23 found at index 5", "#176953")), run_time=0.5)
        self.wait(1.5)


class DataBarChart(Scene):
    def construct(self):
        heading(self, "Monthly transit rides", "Thousands of trips on four routes", light=True)
        values = (28, 44, 62, 49)
        colors = ("#426AD2", "#8459CF", "#148E91", "#DC6E54")
        xs = (-3.6, -1.25, 1.1, 3.45)
        origin = -2.2
        y_scale = 0.045
        for tick in (0, 20, 40, 60):
            y = origin + tick * y_scale
            self.add(Line(point(-5.25, y), point(4.8, y), color="#CBCFE0", stroke_width=2),
                     text(str(tick), 18, "#52627D").move_to(point(-5.62, y)))
        bars = [Rectangle(width=1.45, height=value * y_scale, stroke_width=0, fill_color=color, fill_opacity=1)
                .move_to(point(x, origin + value * y_scale / 2)) for x, value, color in zip(xs, values, colors)]
        names = [text(label, 22, INK).next_to(bar, DOWN, buff=0.17) for label, bar in
                 zip(("North", "West", "Central", "South"), bars)]
        callouts = [text(str(value), 25, color, weight="BOLD").next_to(bar, UP, buff=0.15) for value, color, bar in
                    zip(values, colors, bars)]
        self.add(*names)
        for pair in ((0, 1), (2, 3)):
            self.play(*(GrowFromEdge(bars[i], DOWN) for i in pair), run_time=2, rate_func=linear)
            self.play(*(FadeIn(callouts[i], shift=0.14 * UP) for i in pair), run_time=0.5)
        self.play(Indicate(callouts[2], color=INK), run_time=1)
        self.wait(1)


class PolygonMorph(Scene):
    def construct(self):
        heading(self, "Four shapes, one canvas", "Watch the outline and its area expression change", light=True)
        center = point(-2.65, -0.45)
        shapes = [Circle(radius=1.62), Square(side_length=2.9), Triangle().scale(1.83), Star(outer_radius=1.77)]
        colors = ("#546CCC", "#178C86", "#CB7450", "#8D53BD")
        formulas = ("Circle\nA = πr²", "Square\nA = s²", "Triangle\nA = ½bh", "Star\nA = ∑ Aᵢ")
        for shape, color in zip(shapes, colors):
            shape.set_stroke(color, width=4).set_fill(color, opacity=0.36).move_to(center)
        formula_pos = point(2.55, -0.45)
        label = text(formulas[0], 42, colors[0], line_spacing=1.15).move_to(formula_pos)
        active = shapes[0]
        self.add(active, label)
        self.wait(0.5)
        for shape, formula, color in zip(shapes[1:], formulas[1:], colors[1:]):
            next_label = text(formula, 42, color, line_spacing=1.15).move_to(formula_pos)
            self.play(Transform(active, shape), FadeOut(label), FadeIn(next_label), run_time=2)
            label = next_label
        self.wait(0.5)


class StaticArchitecture(Scene):
    def construct(self):
        heading(self, "A request through the system", "An API validates work before the queue dispatches it", light=True)
        xs = (-4.65, -1.55, 1.55, 4.65)
        y = -0.37
        labels = ("Client", "API", "Queue", "Worker")
        fills = ("#EBF0FB", "#DCE7FC", "#E9E3FB", "#D9F0EB")
        for x, label, fill in zip(xs, labels, fills):
            box = RoundedRectangle(corner_radius=0.13, width=2.24, height=1.32, color="#657A9A",
                                   stroke_width=2, fill_color=fill, fill_opacity=1).move_to(point(x, y))
            self.add(box, text(label, 28, INK).move_to(box))
        edges = [Arrow(point(x + 1.16, y), point(next_x - 1.16, y), color="#788CAA", buff=0,
                       max_tip_length_to_length_ratio=0.24, stroke_width=2) for x, next_x in zip(xs, xs[1:])]
        self.add(*edges, note("Request path", "#52627D"))
        self.wait(1.5)
        for edge in edges:
            tracer = Dot(edge.get_start(), radius=0.045, color="#286ECB")
            self.play(MoveAlongPath(tracer, edge), run_time=1, rate_func=linear)
            self.remove(tracer)
            self.wait(0.5)
        self.wait(1)


class FourierEpicycles(Scene):
    def construct(self):
        heading(self, "Fourier epicycles", "Add rotating vectors to draw one closed curve")
        angle = ValueTracker(0)
        origin = point(0, -0.55)
        radii = (1.39, 0.64, 0.34, 0.18)
        speeds = (1, -2, 4, -5)
        colors = (CYAN, LILAC, GOLD, PINK)

        def positions(t):
            steps = [radius * point(np.cos(speed * t), np.sin(speed * t)) for radius, speed in zip(radii, speeds)]
            return np.vstack((origin, origin + np.cumsum(steps, axis=0)))

        def mechanism():
            pos = positions(angle.get_value())
            rings = [Circle(radius=r, color=c, stroke_width=2, stroke_opacity=0.64).move_to(p)
                     for r, c, p in zip(radii, colors, pos)]
            links = [Line(a, b, color=c, stroke_width=3) for a, b, c in zip(pos, pos[1:], colors)]
            return VGroup(*rings, *links, Dot(pos[-1], color=WHITE, radius=0.075))

        trace = always_redraw(lambda: route([positions(t)[-1] for t in
                                            np.linspace(0, angle.get_value(), 140)], "#F25F9C", 3))
        formula = text("∑ r(k) exp(i k θ)", 27, LILAC).move_to(point(4.35, -0.8))
        self.add(trace, always_redraw(mechanism), formula, note("Each ring contributes one frequency"))
        self.play(angle.animate.set_value(TAU), run_time=6.5, rate_func=linear)
        self.wait(0.5, frozen_frame=True)


class OrbitalParticles(Scene):
    def construct(self):
        heading(self, "Three orbital paths", "Each particle leaves a moving trail")
        t = ValueTracker(0)
        origin = point(-0.65, -0.58)
        ellipses = ((3.9, 1.05, 0.30, 1.0, 0.1), (3.25, 1.12, -0.38, 1.55, 2.6),
                    (2.25, 0.79, 0.65, -2.05, 4.3))

        def orbit(params, time):
            a, b, tilt, speed, phase = params
            theta = time * speed + phase
            x, y = a * np.cos(theta), b * np.sin(theta)
            return origin + point(x * np.cos(tilt) - y * np.sin(tilt), x * np.sin(tilt) + y * np.cos(tilt))

        star_field = np.random.default_rng(11).uniform((-6.5, -2.9), (6.4, 1.55), (45, 2))
        self.add(*(Dot(point(x, y), radius=0.018, color="#776BBE") for x, y in star_field),
                 Dot(origin, radius=0.14, color=GOLD))
        for params, color in zip(ellipses, (PINK, CYAN, LILAC)):
            guide = route([orbit(params, u) for u in np.linspace(0, TAU / abs(params[3]), 120)], color, 1)
            guide.set_stroke(opacity=0.21)
            trail = always_redraw(lambda p=params, c=color: route(
                [orbit(p, u) for u in np.linspace(t.get_value() - 0.85, t.get_value(), 42)], c, 4))
            body = always_redraw(lambda p=params, c=color: Dot(orbit(p, t.get_value()), color=c, radius=0.12))
            self.add(guide, trail, body)
        self.play(t.animate.set_value(11), run_time=7, rate_func=linear)


class SplitDashboard(Scene):
    def construct(self):
        backdrop = Rectangle(width=7.11, height=8, stroke_width=0, fill_color="#F0F3FB",
                             fill_opacity=1).move_to(point(3.56, 0))
        self.add(backdrop)
        self.add(text("Moving average", 37, WHITE, weight="BOLD").move_to(point(-3.55, 2.83)),
                 text("Smooth a noisy signal", 22, MUTED).move_to(point(-3.55, 2.28)),
                 text("Observed vs. smoothed", 34, INK, weight="BOLD").move_to(point(3.55, 2.83)))
        lines = VGroup(*(text(line, 24, color, font="Menlo") for line, color in
                         (("window = 3", LILAC), ("for t in time:", BLUE),
                          ("  y[t] = mean(x[t−2:t])", CYAN), ("  plot(t, y[t])", GOLD))))
        lines.arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to(point(-3.45, 0.05))
        cursor = RoundedRectangle(corner_radius=0.12, width=5.75, height=0.53, color=CYAN,
                                    stroke_width=2).move_to(point(-3.55, lines[0].get_y()))
        self.add(lines, cursor)
        axes = Axes(x_range=[0, 8, 1], y_range=[0, 6, 1], x_length=5.1, y_length=3.65,
                    axis_config={"color": "#7F91B1", "include_tip": False}).move_to(point(3.55, -0.28))
        observed = [1, 3, 2, 4.2, 2.4, 4.9, 3.2, 5.1, 4.1]
        averaged = [np.mean(observed[max(0, i - 2):i + 1]) for i in range(len(observed))]
        raw = route([axes.c2p(i, y) for i, y in enumerate(observed)], "#90A7D4", 3)
        smooth = route([axes.c2p(i, y) for i, y in enumerate(averaged)], "#813AC3", 5)
        self.add(axes, raw, text("Time →", 20, INK).move_to(point(5.43, -2.52)))
        self.play(cursor.animate.set_y(lines[1].get_y()), run_time=1)
        self.play(cursor.animate.set_y(lines[2].get_y()), Create(smooth), run_time=3, rate_func=linear)
        self.play(cursor.animate.set_y(lines[3].get_y()), run_time=1)
        self.wait(2)
