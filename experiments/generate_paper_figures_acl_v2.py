#!/usr/bin/env python3
"""Regenerate the ACL 2027 paper figures locally, from the repository root.

    .venv_manim/bin/python generate_paper_figures_acl_v2.py

Only the eight final PNG/PDF files are written. FFmpeg decodes the frozen
clips to memory. Each Cairo recording is replayed at 300 dpi and as a
seven-inch PDF with vector labels, graphics and embedded RGB frames.
Frame numbers and ROI origins are zero-based. The printout is an audit trail.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import subprocess
from functools import lru_cache
from pathlib import Path

import cairo
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "docs/figures_acl_v2"
DPI, WIDTH = 300, 504
INK, SUB, LINE, SOFT = "#10263C", "#42586D", "#C9D6DF", "#EDF3F7"
TEAL, BLUE, GOLD = "#006F66", "#285A92", "#BC5900"
MINT, SKY, SAND = "#E0F3EF", "#E5EFF9", "#FFF1DC"
WHITE = "#FFFFFF"
D, W, M = "glm_low/vvb_D0088/shot_03", "glm_low/vvb_W0052/shot_02", "black_pythagorean_proof"
# The selected frames have active modulation and rich content. Each crop
# spans 1/4 of the source width. Shorter height preserves the 4x aspect.
VIEWS = {D: ("Bright HTML  /  D0088-03", 126, 880, 105),
         W: ("Dark HTML  /  W0052-02", 63, 566, 60),
         M: ("Black Manim  /  Pythagorean proof", 126, 350, 180)}
METHODS = {"unified": "RenderMark", "legacy": "RM-Global", "trustmark_q": "TrustMark-Q",
           "pixelseal": "PixelSeal", "videoseal": "VideoSeal",
           "dwtdctsvd": "DWT-DCT-SVD", "rivagan": "RivaGAN"}
ATTACKS = {"realesrgan_wash_crf28": "Real-ESRGAN wash",
           "compressai_q3_crf28": "CompressAI Q3",
           "vae_regen_n01_crf28": "SD-VAE  (n = 0.1)",
           "vae_regen_crf28": "SD-VAE  (n = 0)",
           "rot180_crf28": "Rotation 180°", "hqdn3d_spatial_crf28": "Spatial denoise",
           "pip_overlay_crf28": "PiP overlay", "unmarker_wash_crf28": "Spectral-LPIPS",
           "bm3d_crf28": "BM3D", "crf28": "H.264 CRF28", "hevc_crf30": "HEVC CRF30"}


def report(path):
    return json.loads((ROOT / path).read_text())


K = report("outputs_v9_killer/killer_results_v9.json")
F = report("outputs_v8_fairness/p0_fairness_v8.json")
S = report("outputs_v9_speed/speed_search_results_v9.json")
B = report("outputs_v9_speed_v9b/speed_search_results_v9b.json")
BITS = F["protocol"]["net_bits"]
SCENES = {x["scene"]: x for x in F["scenes"]}
Q = {(x["scene"], x["method"]): x for x in K["quality"]}
R = {(x["scene"], x["method"], x["attack"]): x for x in K["records"]}
PILOT = K["protocol"]["scenes"]
assert K["status"] == "complete" and len(R) == K["completed"] == K["expected"]
assert set(METHODS) == set(K["protocol"]["methods"])
assert set(ATTACKS) == set(K["protocol"]["attacks"]) - {"native"}


@lru_cache(None)
def frame(path, sha256, n):
    """Check the exact source file before selecting a display-order RGB frame."""
    src = ROOT / path
    with src.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == sha256, path
    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(src),
        "-vf", rf"select=eq(n\,{n})", "-frames:v", "1", "-pix_fmt", "rgb24",
        "-f", "image2pipe", "-vcodec", "png", "-"])
    rgb = Image.open(io.BytesIO(raw)).convert("RGB")
    assert rgb.size == (1280, 720) and np.asarray(rgb).std() > 8
    return rgb


def rgb(color):
    return tuple(v / 255 for v in bytes.fromhex(color[1:]))


class Figure:
    """All coordinates are points. Check actual ink bounds before drawing."""
    def __init__(self, height):
        self.h = height
        self.sheet = cairo.RecordingSurface(cairo.CONTENT_COLOR_ALPHA, (0, 0, WIDTH, height))
        self.c = cairo.Context(self.sheet)
        self.labels = []
        self.box(0, 0, WIDTH, height, WHITE)

    def box(self, x, y, w, h, fill=None, edge=None, lw=0.5):
        c = self.c
        c.rectangle(x, y, w, h)
        if fill:
            c.set_source_rgb(*rgb(fill))
            c.fill_preserve()
        if edge:
            c.set_source_rgb(*rgb(edge))
            c.set_line_width(lw)
            c.stroke()
        c.new_path()

    def line(self, points, color=LINE, width=0.65):
        c = self.c
        c.move_to(*points[0])
        for p in points[1:]:
            c.line_to(*p)
        c.set_source_rgb(*rgb(color))
        c.set_line_width(width)
        c.stroke()

    def arrow(self, x, y, u, v, color=SUB):
        angle = math.atan2(v-y, u-x)
        self.line([(x, y), (u, v)], color, 1.1)
        self.line([(u-3.6*math.cos(angle+a), v-3.6*math.sin(angle+a))
                   if a else (u, v) for a in (-0.62, 0, 0.62)], color, 1.1)

    def text(self, x, y, value, size=8, bold=False, color=INK, align="c", limit=None):
        c = self.c
        c.select_font_face("Helvetica Neue", cairo.FONT_SLANT_NORMAL,
                           cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
        c.set_font_size(size)
        e = c.text_extents(str(value))
        if limit and e.width > limit:
            size *= limit / e.width
            c.set_font_size(size)
            e = c.text_extents(str(value))
        assert size >= 6.45, (value, size)
        left = x - e.width * {"l": 0, "c": .5, "r": 1}[align]
        base = y + size * .35
        top = base + e.y_bearing
        right, bottom = left + e.width, top + e.height
        assert 0 <= left < right <= WIDTH and 0 <= top < bottom <= self.h, value
        for l, t, r, b, other in self.labels:
            assert right <= l or left >= r or bottom <= t or top >= b, (value, other)
        self.labels.append((left, top, right, bottom, value))
        c.set_source_rgb(*rgb(color))
        c.move_to(left - e.x_bearing, base)
        c.show_text(str(value))

    def picture(self, im, x, y, w, h, sharp=False, border=True):
        assert abs(w/h - im.width/im.height) < 0.001
        c = self.c
        if not sharp:
            im = im.resize((round(w*DPI/72), round(h*DPI/72)), Image.Resampling.LANCZOS)
        buf = bytearray(im.convert("RGBA").tobytes("raw", "BGRA"))
        surf = cairo.ImageSurface.create_for_data(buf, cairo.FORMAT_ARGB32, *im.size)
        c.save()
        c.translate(x, y)
        c.scale(w/im.width, h/im.height)
        c.set_source_surface(surf)
        c.get_source().set_filter(cairo.FILTER_NEAREST if sharp else cairo.FILTER_BILINEAR)
        c.get_source().set_extend(cairo.EXTEND_PAD)
        c.rectangle(0, 0, *im.size)
        c.fill()
        c.restore()
        if border:
            self.box(x, y, w, h, edge="#ABBBC7", lw=.35)

    def panel(self, y, tag, title, meta=""):
        self.box(4, y, 19, 14, INK)
        self.text(13.5, y+6.8, tag, 8.5, True, WHITE)
        self.text(29, y+6.6, title, 10.4, True, INK, "l")
        if meta:
            self.text(500, y+7, meta, 7.8, True, SUB, "r")

    def save(self, name):
        OUT.mkdir(exist_ok=True)
        pdf, png = [OUT / (name + ext) for ext in (".pdf", ".png")]
        page = cairo.PDFSurface(str(pdf), WIDTH, self.h)
        page.set_metadata(cairo.PDF_METADATA_CREATE_DATE, "2026-12-15T00:00:00Z")
        ctx = cairo.Context(page)
        ctx.set_source_surface(self.sheet)
        ctx.paint()
        ctx.show_page()
        page.finish()
        dims = tuple(round(z*DPI/72) for z in (WIDTH, self.h))
        pix = cairo.ImageSurface(cairo.FORMAT_RGB24, *dims)
        ctx = cairo.Context(pix)
        ctx.scale(DPI/72, DPI/72)
        ctx.set_source_surface(self.sheet)
        ctx.paint()
        pix.flush()
        Image.frombytes("RGB", dims, pix.get_data(), "raw", "BGRX").save(png, dpi=(DPI, DPI))
        with Image.open(png) as out:
            assert out.size == dims and round(out.info["dpi"][0]) == DPI
            out.verify()
        assert pdf.read_bytes().startswith(b"%PDF-") and pdf.stat().st_size > 1000
        print(name, dims, "bytes (PNG, PDF)", png.stat().st_size, pdf.stat().st_size)


# Interpolated Inferno landmarks (van der Walt and Smith). The RGB mean is
# taken AFTER abs to avoid cancellation of chromatic residuals.
STOPS = np.array([list(bytes.fromhex(z)) for z in (
    "000004 0b0724 210c4a 3c0966 57106e 71196e 8a226a a52c60 bc3754 "
    "d44842 e65d2f f37819 f98e09 fbac11 f9cb35 f0ea69 fcffa4").split()])
LEVELS = np.linspace(0, 1, len(STOPS))
GAIN = 20


def heat(values):
    return Image.fromarray(np.stack([np.interp(values/255, LEVELS, c)
                                     for c in STOPS.T], axis=-1).round().astype("uint8"))


def purity():
    g = Figure(600)
    cols = ("clean", "unified", "videoseal", "pixelseal", "trustmark_q")
    w = 96
    for j, m in enumerate(cols):
        x = 4 + 100*j
        g.box(x, 2, w, 21, TEAL if j == 1 else INK)
        g.text(x+48, 8, ("Clean", "RenderMark", "VideoSeal", "PixelSeal", "TrustMark-Q")[j],
               8.7, True, WHITE)
        g.text(x+48, 17, ("Original", f"{BITS}b-TBCC")[j] if j < 2 else f"{BITS}b-ECC", 7.5, False, WHITE)
    for i, (scene, (title, n, rx, ry)) in enumerate(VIEWS.items()):
        y = 24 + 186*i
        row = SCENES[scene]
        assert row["route"]["mode"] == "object_zero_mean"
        bg = row["quality"]["unified"]["bg_max_abs_diff"]
        g.text(4, y+7, f"({chr(97+i)})  {title}   ·   Frame {n}", 8.1, True, INK, "l")
        g.text(500, y+7, f"RenderMark   /   Zero-mean objects   ·   Max background |Δ| = {bg:.2f}",
               7.4, True, TEAL, "r")
        y += 14
        base = frame(**Q[scene, "unified"]["clean"], n=n)
        roi = rx, ry, rx+320, ry+132
        ref = np.asarray(base.crop(roi), dtype=np.int16)
        for j, m in enumerate(cols):
            x = 4 + 100*j
            if j:
                q = Q[scene, m]
                assert q["clean"] == Q[scene, "unified"]["clean"]
                im = frame(**q["marked"], n=n)
            else:
                im = base
            crop = im.crop(roi)
            g.picture(im, x, y, w, 54)
            g.box(x+rx*w/im.width, y+ry*w/im.width, w/4, 132*w/im.width, edge=WHITE, lw=1.6)
            g.box(x+rx*w/im.width, y+ry*w/im.width, w/4, 132*w/im.width, edge="#DB231E", lw=.95)
            g.picture(crop, x, y+56, w, 39.6, True)
            if not j:
                g.box(x, y+97.6, w, 39.6, SOFT)
                g.text(x+48, y+104, f"4× ROI   /   |Δ| × {GAIN}", 8, True)
                g.text(x+48, y+114, "Mean absolute RGB error", 7.1, False, SUB)
                g.picture(heat(np.tile(np.arange(256), (16, 1))), x+8, y+121, 80, 5, True, False)
                for pos in (0, .5, 1):
                    g.text(x+8+80*pos, y+131, f"{255*pos/GAIN:.1f}", 6.9, True)
                metrics = ("PSNR  (dB)", "FlatVar", "BG dtLab")
            else:
                err = np.abs(np.asarray(crop) - ref).mean(axis=-1)
                assert err.max() > 0
                g.picture(heat(err*GAIN), x, y+97.6, w, 39.6, True, False)
                v = row["quality"].get(m)
                if v:
                    assert v["marked_master"] == q["marked"]
                metrics = (f"{q['psnr_db']:.2f}", f"{q['flat_var_mean']:.5f}",
                           f"{v['bg_dt_lab']:.6f}" if v else "—")
                print(scene, n, roi, m, *metrics, "frame MAE",
                      np.abs(np.asarray(im, dtype=np.int16)-np.asarray(base)).mean())
            g.box(x, y+139, w, 29.5, MINT if j == 1 else SOFT)
            for t, val in enumerate(metrics):
                g.text(x+48, y+144+9.6*t, val, 7.7, j <= 1, TEAL if j == 1 else INK)
    g.text(252, 590, f"Δ = marked − clean. The scale shows raw 8-bit error, clipped at {255/GAIN:.2f}. Metrics cover each clip.  —  Unreported.",
           7.2, False, SUB, limit=496)
    g.save("fig1_visual_purity_frames")


def badge(g, x, y, state):
    """Redundant shapes keep the three decisions legible in grayscale."""
    color = [TEAL, "#895000", "#A12F3B"][state]
    if state == 0:
        g.line([(x-3.5, y), (x-1, y+2.5), (x+3.6, y-2.7)], color, 1.5)
    elif state == 1:
        g.line([(x, y-3), (x, y+1)], color, 1.65)
        g.box(x-.82, y+2, 1.64, 1.5, color)
    else:
        for d in [-1, 1]:
            g.line([(x-2.6, y-d*2.6), (x+2.6, y+d*2.6)], color, 1.4)
    return color


def specialist():
    g = Figure(390)
    headers = {"native": ("Clean", "Native"),
               "realesrgan_wash_crf28": ("Real-ESRGAN", "Wash"),
               "compressai_q3_crf28": ("CompressAI", "Neural Q3"),
               "vae_regen_n01_crf28": ("SD-VAE", "Regen n = 0.1"),
               "rot180_crf28": ("180°", "Rotation"),
               "hqdn3d_spatial_crf28": ("Spatial", "Denoise"),
               "pip_overlay_crf28": ("PiP", "Overlay")}
    g.text(4, 8, "Matched bits", 8.5, True, INK, "l")
    for i, (x, name) in enumerate([(94, "Verified exact"), (203, "Detected with errors"),
                                   (334, "Undetected")]):
        badge(g, x, 8, i)
        g.text(x+8, 8, name, 7.8, True, INK, "l")
    g.text(500, 8, f"{BITS}-bit payload", 7.7, True, SUB, "r")
    for i, scene in enumerate((D, M)):
        title, n, *_ = VIEWS[scene]
        y = 18+i*174
        g.panel(y, f"({chr(97+i)})", title, f"Frame {n}   /   Clean reference and attacked RenderMark clips")
        y += 19
        g.text(4, y+9, "Condition", 7.7, True, SUB, "l")
        g.text(4, y+57, "PSNR (dB)", 7.7, True, SUB, "l")
        for a, name in enumerate(METHODS.values()):
            g.text(4, y+69+12*a, name, 7.7, a < 2, TEAL if a == 0 else INK, "l", 58)
        for j, (attack, label) in enumerate(headers.items()):
            x = 67+62.2*j
            u = R[scene, "unified", attack]
            source = u["input"] if j else Q[scene, "unified"]["clean"]
            pic = frame(**source, n=n)
            for t, val in enumerate(label):
                g.text(x+30, y+3+9*t, val, 7.7, t == 0, INK, limit=59)
            g.picture(pic, x, y+18, 60, 33.75)
            # Native cells are scored on each marked master. The clean image
            # serves only as the visual reference, so it has no attack PSNR.
            g.text(x+30, y+57, f"{u['psnr_db']:.2f}" if j else "Reference",
                   7.7, True, SUB)
            tags = []
            for a, m in enumerate(METHODS):
                r = R[scene, m, attack]
                count = r["post_ecc_bit_accuracy"]*BITS
                assert count.is_integer() and (count == BITS) == r["exact"]
                assert r["verified_exact"] == (r["detected"] and r["exact"])
                state = 0 if r["verified_exact"] else 1 if r["detected"] else 2
                cy = y+69+12*a
                g.box(x, cy-5.45, 60, 10.9, (MINT, "#FFF0C5", "#FBE5E6")[state])
                color = badge(g, x+13, cy, state)
                g.text(x+35, cy, f"{int(count)}/{BITS}", 8.0, True, color)
                tags.append("V!X"[state]+str(int(count)))
            print(scene, attack, u["psnr_db"], *tags)
    g.line([(4, 366), (500, 366)])
    g.text(4, 373, "Native scores use each method’s marked master. PSNR compares the attacked RenderMark clip with its marked master.",
           7.45, False, SUB, "l", 496)
    g.text(4, 383, "All six attacks include CRF28. DWT-DCT-SVD and RivaGAN use known-payload verification. Each score covers a full clip.",
           7.45, False, SUB, "l", 496)
    g.save("fig2_specialist_attacks_frames")


def matrix(g):
    n = len(PILOT)
    g.panel(3, "(a)", "Verified exact recovery under specialist attacks",
            f"{n}-scene pilot   /   {BITS} bits   /   {len(ATTACKS)} attacks")
    # Attacks run down the page so the bottom totals share method columns.
    palette = ("#F0F4F8", "#D8E9F0", "#B4D8E4", "#80BED1", "#4696B0", "#176D91", "#114665")
    g.text(4, 26, "Attack", 8, True, SUB, "l")
    g.text(4, 194, "Verified total", 8.5, True, INK, "l")
    for i, name in enumerate(ATTACKS.values()):
        g.text(4, 39+13*i, name, 8, False, INK, "l", 83)
    for j, (m, name) in enumerate(METHODS.items()):
        x = 90+58.7*j
        g.text(x+28.5, 26, name, 7.85, True, TEAL if j == 0 else INK, limit=56)
        vals = []
        for i, a in enumerate(ATTACKS):
            y = 39+13*i
            v = sum(R[scene, m, a]["verified_exact"] for scene in PILOT)
            assert v == K["summary"][a][m]["verified_exact"] and K["summary"][a][m]["n"] == n
            g.box(x, y-5.85, 57, 11.7, palette[v])
            g.text(x+28.5, y, f"{v}/{n}", 8.2, True, WHITE if v >= 5 else INK)
            vals.append(v)
        g.box(x, 186.5, 57, 15, TEAL if j == 0 else INK)
        g.text(x+28.5, 194, f"{sum(vals)}/{len(vals)*n}", 8.6, True, WHITE)
        print(m, vals, sum(vals))
    # The device and proxy names are protocol annotations from the
    # audit, not inferred from encoder names or included in attack totals.
    g.text(4, 209, "SD-VAE ran on a cloud RTX 4090 D. Spectral-LPIPS is a proxy. DWT-DCT-SVD and RivaGAN verify a registered payload.",
           7.45, False, SUB, "l", 496)


def speeds(g):
    old, new = S["protocol"]["object_null"], B["protocol"]["object_draws"]
    assert B["protocol"]["global_draws"] == S["protocol"]["global_null"] == new
    key = f"unified_{new}"
    fixed = F["groups"]["all"]
    clean = [fixed["clean"]["unified"], S["clean"]["unified"], B["clean"][key]]
    assert len({(r["fixed_key_positives"], r["n"]) for r in clean}) == 1
    g.panel(222, "(b)", "1D blind speed synchronization   /   Verified exact",
            f"Clean fixed-key positives   {clean[0]['fixed_key_positives']}/{clean[0]['n']} for each detector")
    colors = ("#697989", GOLD, TEAL)
    for j, (x, name) in enumerate([(31, "Fixed 1.00×"),
                                   (172, f"RM+Sync ({old:,} obj. null)"),
                                   (365, f"RM+Sync ({new:,} sym. null)")]):
        g.box(x, 243, 11, 6.5, colors[j])
        g.text(x+16, 246, name, 7.8, True, INK, "l")
    labels = {"crf28_speed_105": "1.05×", "crf28": "CRF28",
              "crf28_crop10_color_480p": "Crop + color",
              "adaptive_global_deflicker": "Global deflicker",
              "crf28_speed_095": "0.95×", "crf28_speed_103": "1.03×",
              "crf28_speed_108": "1.08×"}
    full_n = fixed["n"]
    unseen = len(S["protocol"]["pilot_ids"])
    g.box(31, 256, 268, 12, SOFT)
    g.box(303, 256, 197, 12, MINT)
    g.text(165, 262, f"Full cohort   /   {full_n} scenes", 7.8, True, SUB)
    g.text(401, 262, f"Unseen speeds   /   {unseen} scenes", 7.8, True, TEAL)
    bottom, height = 343, 61
    for frac in (0, .5, 1):
        y = bottom-height*frac
        g.text(27, y, f"{frac:.0%}", 7, False, SUB, "r")
        g.line([(31, y), (500, y)])
    g.line([(301, 270), (301, 357)])
    for i, (a, name) in enumerate(labels.items()):
        x = 65+67.3*i
        rows = [fixed["attacks"][a]["unified"] if a in fixed["attacks"] else None,
                S["metrics"]["unified"][a], B["metrics"][key][a]]
        assert rows[1]["verified_exact"] == B["metrics"][f"unified_{old}"][a]["verified_exact"]
        n = rows[1]["n"]
        assert n == (full_n if rows[0] else unseen)
        g.text(x, 352, name, 7.65, True, limit=64)
        print(a, [r["verified_exact"] if r else None for r in rows], "/", n)
        for j, r in enumerate(rows):
            center = x+(j-1)*17.8
            if r is None:
                g.text(center, bottom-5, "—", 8, True, SUB)
                continue
            assert r["n"] == n
            v = r["verified_exact"]
            h = height*v/n
            if v:
                g.box(center-7.1, bottom-h, 14.2, h, colors[j])
            g.text(center, bottom-h-5.8, v, 8, True, colors[j] if j else SUB)
    g.text(4, 366, f"Labels count verified messages. — Untested. Both sync decoders use {new:,} null draws for the global branch.",
           7.55, False, SUB, "l", 496)


def latency(g):
    g.panel(380, "(c)", "Embedding time per frame", f"Mean over {len(PILOT)} scenes   /   ms per frame, log scale")
    methods = ["unified", "pixelseal", "videoseal", "trustmark_q", "rivagan", "dwtdctsvd"]
    def pos(v):
        return 108+47.6*(v+4)
    for e in range(-4, 4):
        x = pos(e)
        g.line([(x, 401), (x, 478)])
        g.text(x, 486, f"{10**e:g}", 7.25, False, SUB)
    for i, m in enumerate(methods):
        k = "schedule_ms_per_frame" if not i else "ms_per_frame"
        v = float(np.mean([Q[s, m][k] for s in PILOT]))
        y = 407+i*13
        color = BLUE if i else TEAL
        g.text(4, y, METHODS[m] if i else "RenderMark schedule", 8, True, color, "l")
        g.box(pos(-4), y-3.4, pos(math.log10(v))-pos(-4), 6.8, color)
        g.text(500, y, f"{v:.6f}" if not i else f"{v:.2f}", 8, True, color, "r")
        print(m, k, v)
    g.box(4, 496, 496, 16, SOFT)
    g.text(252, 504, "RenderMark times packet and timestamp generation only, excluding rendering and paint. Other bars time post-hoc encoders.",
           7.55, True, INK, limit=486)


def quantitative():
    g = Figure(516)
    matrix(g)
    speeds(g)
    latency(g)
    g.save("fig3_killer_matrix_and_speed")


def pipeline(g):
    conf = F["factorial"]["scenes"][0]["renders"]["on"]["object_config"]
    axes = ("Y", "Cb", "Cr")
    pilots = conf["y_pilot_slots"] + (len(axes)-1)*conf["c_pilot_slots"]
    coded, spec = F["protocol"]["render_mark_code"].split(" coded bits, ")
    assert int(coded) == len(R[D, "unified", "native"]["raw_channel_llrs"])
    low, high = B["protocol"]["search"]["range"]
    g.panel(3, "(a)", "RenderMark   /   From source code to a verified payload",
            "Render-time embedding  +  blind decoding")
    # Top row: the two rendering engines share the same hook and router.
    for x, w, color, title in [(4, 98, INK, "Code source"), (116, 181, BLUE, "Render-time hook"),
                                (311, 189, TEAL, "Foreground router")]:
        g.box(x, 24, w, 106, WHITE, LINE)
        g.box(x, 24, w, 16, color)
        g.text(x+w/2, 32, title, 8.8, True, WHITE)
    g.arrow(103, 77, 114, 77)
    g.arrow(298, 77, 309, 77)
    # A miniature source window, with vector angle brackets.
    g.box(31, 47, 44, 24, SOFT, SUB)
    g.box(31, 47, 44, 5, SUB)
    for dx in (34, 38, 42):
        g.box(dx, 48.5, 2, 2, WHITE)
    g.line([(47, 57), (42, 61.5), (47, 66)], BLUE, 1.6)
    g.line([(59, 57), (64, 61.5), (59, 66)], BLUE, 1.6)
    g.line([(55, 56), (51, 67)], TEAL, 1.5)
    for y, text, bold in [(81, "HTML / SVG / JS", True), (92, "via Playwright", False),
                          (110, "Manim", True), (121, "via Cairo", False)]:
        g.text(53, y, text, 8.1, bold, INK if bold else SUB)
    g.line([(15, 101), (91, 101)])
    g.text(123, 50, "Motion clock", 8.5, True, BLUE, "l")
    g.text(123, 62, "Motion phase shift", 8, False, INK, "l")
    for shift, color in [(0, "#9DB7D4"), (1.25, BLUE)]:
        g.line([(216+t, 56-6*math.sin(.17*t+shift)) for t in range(74)], color, 1.15)
    g.line([(123, 71), (290, 71)])
    g.text(123, 80, f"Cyclic packet / P = {conf['packet_frames']}", 8.5, True, BLUE, "l")
    g.text(123, 92, f"Perceptually asymmetric {len(axes)}-axis modulation", 7.85, False, INK, "l", 167)
    g.text(123, 104, f"{spec}   ·   {BITS} to {coded} bits", 7.85, False, INK, "l")
    g.text(123, 117, f"{pilots} sync pilots   /   {', '.join(axes)}", 8, True, INK, "l")
    g.box(316, 45, 179, 48, MINT)
    g.text(322, 53, "Balanced foreground", 8.2, True, TEAL, "l")
    g.text(322, 64, "Area-balanced, zero-mean objects", 7.8, False, INK, "l")
    for x, sign, color in [(322, "+Δ", TEAL), (351, "−Δ", BLUE)]:
        g.box(x, 73, 26, 14, color)
        g.text(x+13, 80, sign, 8.2, True, WHITE)
    g.text(385, 80, "Dark background  Δ = 0", 7.75, True, INK, "l")
    g.box(316, 97, 179, 28, SOFT)
    g.text(322, 104, "Otherwise", 8.1, True, SUB, "l")
    g.text(322, 116, "Brightness-adaptive global compositor", 7.8, False, INK, "l")
    # Only the resulting video crosses from the renderer to the detector.
    g.line([(406, 130), (406, 142), (59, 142)], SUB, 1.1)
    g.arrow(59, 142, 59, 156)
    g.box(146, 135, 218, 14, WHITE)
    g.text(255, 142, "Marked video only   /   No source code or masks", 8.2, True, INK)
    for x, w, name, lines in [
        (4, 110, "Blind 1D sync", ["Search speed scale s", f"s in [{low:.2f}, {high:.2f}]"]),
        (128, 148, "Parallel extraction", None),
        (290, 123, "Null calibration", [f"{B['protocol']['global_draws']:,} draws per branch", "Bonferroni fusion"])]:
        g.box(x, 158, w, 55, SKY, LINE)
        g.text(x+w/2, 167, name, 8.5, True, BLUE)
        if lines is None:
            g.box(x+4, 175, 92, 34, WHITE)
            g.box(x+99, 175, 45, 34, WHITE)
            g.text(x+50, 181, "Object branch", 7.75, True, INK)
            g.text(x+50, 192, "2-fold split-pilot", 7.75)
            g.text(x+50, 202, "cross-fitting", 7.75)
            g.text(x+121.5, 186, "Global", 7.75, True)
            g.text(x+121.5, 197, "branch", 7.75, True)
        else:
            for j, label in enumerate(lines):
                g.text(x+w/2, 186+10.5*j, label, 7.85, limit=w-6)
        g.arrow(x+w+1, 185, x+w+12, 185)
    g.box(427, 158, 73, 55, TEAL)
    g.line([(457, 171), (462, 176), (471, 166)], WHITE, 2)
    g.text(463.5, 187, "Verified", 8.6, True, WHITE)
    g.text(463.5, 200, f"{BITS}-bit payload", 8.3, True, WHITE)


def ablation(g):
    f = F["factorial"]
    n = f["n"]
    g.panel(226, "(b)", "Controlled 2×2 ablation  /  Clock and color policy",
            f"2 × 2 factorial design   /   {n} shared scenes")
    g.text(4, 249, "Quality uses the nominal clean reference. Recovery counts exact payloads from RenderMark after global deflicker.",
           7.6, False, SUB, "l", 495)
    g.text(4, 268, "Clock", 8, True, SUB, "l")
    g.text(60, 268, "Color policy", 8, True, SUB, "l")
    for x, title in [(114, "PSNR (dB)"), (243, "BG dtLab"), (372, "Deflicker recovery")]:
        g.box(x, 260, 126, 16, INK)
        g.text(x+63, 268, title, 8, True, WHITE)
    data = {}
    for i, clock in enumerate(("on", "off")):
        y = 279+i*48
        g.box(4, y, 47, 43, SOFT if not i else MINT)
        g.text(27.5, y+21.5, clock.title(), 8.8, True, INK)
        for j, policy in enumerate(("global", "object")):
            cell = f"{policy}_ch1_{clock}"
            stats = f["quality"]["nominal"][cell]
            outcome = f["attacks"]["adaptive_global_deflicker"][cell]["unified"]
            assert outcome["n"] == stats["bg_dt_lab"]["n"] == stats["psnr_db"]["n"] == n
            p, d, r = stats["psnr_db"]["mean"], stats["bg_dt_lab"]["mean"], outcome["exact"]
            data[cell] = (p, d, r)
            print(cell, p, d, r, "/", n)
            cy = y+10+j*23
            color = TEAL if j else BLUE
            g.text(60, cy, policy.title(), 8.2, True, color, "l")
            for x, frac, label in [(114, p/60, f"{p:.2f}"), (243, d/.7, f"{d:.4f}"), (372, r/n, f"{r}/{n}")]:
                assert 0 <= frac <= 1
                g.box(x, cy-3.7, 82, 7.4, SOFT)
                g.box(x, cy-3.7, 82*frac, 7.4, color)
                g.text(x+120, cy, label, 8.3, True, color, "r")
    g.line([(4, 324.5), (498, 324.5)])
    p, d, r = data["global_ch1_off"]
    p1, d1, r1 = data["object_ch1_off"]
    g.box(4, 377, 496, 20, MINT)
    g.text(252, 387, f"With motion clock off, object modulation raises PSNR by {p1-p:.2f} dB, reduces BG dtLab by {1-d1/d:.1%} and recovers {r1}/{n} vs. {r}/{n}.",
           8.1, True, TEAL, limit=484)


def architecture():
    g = Figure(402)
    pipeline(g)
    ablation(g)
    g.save("fig4_architecture_and_ablation")


if __name__ == "__main__":
    purity()
    specialist()
    quantitative()
    architecture()
