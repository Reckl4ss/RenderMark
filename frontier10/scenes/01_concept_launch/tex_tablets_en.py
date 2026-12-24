"""Generate 100% PURE ENGLISH flat-lying tablet UI textures (Idle + Active states),
floating dark-glass step title cards, and 3D file-chip decals for BOTH 3D Tabletop Tablet Showcase Videos.
Zero Chinese characters anywhere — clean Apple/Linear/ACL-grade typography.
"""
from __future__ import annotations

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
TEX_DIR = ROOT / "tex_en"
TEX_DIR.mkdir(parents=True, exist_ok=True)


def font(size: int, bold: bool = False, mono: bool = False):
    cands = []
    if mono:
        cands += ["/System/Library/Fonts/SFNSMono.ttf", "/System/Library/Fonts/Menlo.ttc"]
    cands += [
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/System/Library/Fonts/SFNS.ttf",
    ]
    for p in cands:
        if Path(p).exists():
            try:
                idx = 1 if (bold and p.endswith(".ttc")) else 0
                return ImageFont.truetype(p, size=size, index=idx)
            except Exception:
                try:
                    return ImageFont.truetype(p, size=size)
                except Exception:
                    pass
    return ImageFont.load_default()


def draw_check(d: ImageDraw.ImageDraw, cx: float, cy: float, sz: float, col, w: int = 8):
    d.line(
        [(cx - sz * 0.42, cy + sz * 0.02), (cx - sz * 0.10, cy + sz * 0.36), (cx + sz * 0.48, cy - sz * 0.36)],
        fill=col,
        width=w,
        joint="curve",
    )


def draw_dashed_box(d: ImageDraw.ImageDraw, box, col, width=5, dash=22, gap=14):
    x0, y0, x1, y1 = box
    x = x0
    while x < x1:
        d.line([(x, y0), (min(x + dash, x1), y0)], fill=col, width=width)
        d.line([(x, y1), (min(x + dash, x1), y1)], fill=col, width=width)
        x += dash + gap
    y = y0
    while y < y1:
        d.line([(x0, y), (x0, min(y + dash, y1))], fill=col, width=width)
        d.line([(x1, y), (x1, min(y + dash, y1))], fill=col, width=width)
        y += dash + gap


def make_step_card(filename: str, num: str, eyebrow: str, title: str, accent=(238, 168, 92)):
    """Floating translucent dark-glass step header pill — 100% pure English."""
    W, H = 1040, 220
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([(8, 8), (W - 8, H - 8)], radius=56, fill=(24, 21, 32, 236), outline=(88, 76, 108, 190), width=4)
    d.ellipse([(48, 52), (164, 168)], fill=accent + (255,))
    d.text((106, 110), num, fill=(24, 20, 28, 255), font=font(60, bold=True, mono=True), anchor="mm")
    d.text((208, 66), eyebrow, fill=accent + (255,), font=font(30, bold=True, mono=True), anchor="lm")
    d.text((208, 138), title, fill=(246, 244, 252, 255), font=font(50, bold=True), anchor="lm")
    im.save(TEX_DIR / filename)


def make_file_chip(filename: str, tag: str, sub: str, bg=(26, 30, 46), accent=(236, 126, 86)):
    """Glowing 3D file card carried on Xiaoke's head — 100% pure English."""
    W, H = 560, 260
    im = Image.new("RGBA", (W, H), bg + (255,))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([(12, 12), (W - 12, H - 12)], radius=28, fill=bg + (255,), outline=accent + (255,), width=8)
    d.rounded_rectangle([(36, 46), (174, 118)], radius=18, fill=accent + (255,))
    d.text((105, 82), tag, fill=(255, 255, 255, 255), font=font(36, bold=True, mono=True), anchor="mm")
    d.text((200, 82), sub, fill=(244, 246, 255, 255), font=font(38, bold=True), anchor="lm")
    d.rounded_rectangle([(38, 152), (380, 174)], radius=10, fill=(130, 152, 198, 140))
    d.rounded_rectangle([(38, 192), (275, 214)], radius=10, fill=(130, 152, 198, 90))
    im.save(TEX_DIR / filename)


# =============================================================================
# VIDEO 1 TABLETS (Concept Promo — 100% Pure English)
# =============================================================================
def build_v1_tablets():
    W, H = 1600, 1040

    # --- V1 Tablet 1: Dark Obsidian Code Studio ---
    for state in ("idle", "active"):
        im = Image.new("RGB", (W, H), (22, 24, 34))
        d = ImageDraw.Draw(im)
        d.rectangle([(0, 0), (W, 88)], fill=(30, 33, 46))
        for i, c in enumerate(((242, 104, 92), (244, 189, 79), (87, 201, 104))):
            d.ellipse([(42 + i * 36, 34), (62 + i * 36, 54)], fill=c)
        d.text((190, 44), "STUDIO / RENDERMARK_ENGINE.PY", fill=(166, 178, 212), font=font(28, mono=True), anchor="lm")
        d.rounded_rectangle([(W - 290, 20), (W - 36, 68)], radius=24, fill=(44, 96, 255))
        d.text((W - 163, 44), "32-BIT ENGINE", fill=(255, 255, 255), font=font(24, bold=True, mono=True), anchor="mm")

        d.rectangle([(0, 88), (310, H)], fill=(26, 29, 41))
        d.text((38, 134), "WORKSPACE", fill=(120, 134, 170), font=font(24, bold=True, mono=True))
        for idx, fn in enumerate(("scene_3d.py", "carrier.py", "clock_ch1.py", "verify.py")):
            by = 195 + idx * 72
            if idx == 0:
                d.rounded_rectangle([(24, by - 12), (286, by + 44)], radius=12, fill=(42, 52, 82))
            d.text((46, by + 16), fn, fill=(232, 238, 255) if idx == 0 else (142, 154, 186), font=font(26, mono=True), anchor="lm")

        lines = [
            ("01", "scene = Blender3D(fps=30, frames=320)", (152, 184, 242)),
            ("02", "key   = TemporalCarrier(bits=32, id=0x66A1)", (250, 182, 108)),
            ("03", "scene.inject(key, flat_var=0.0000)", (118, 232, 180)),
            ("04", "export_master(blind_verify=True)", (214, 224, 250)),
        ]
        for idx, (ln, txt, col) in enumerate(lines):
            y = 190 + idx * 92
            d.text((360, y), ln, fill=(84, 96, 130), font=font(34, mono=True))
            d.text((435, y), txt, fill=col, font=font(34, mono=True))

        d.rounded_rectangle([(355, 650), (W - 64, 870)], radius=28, fill=(30, 36, 56), outline=(74, 128, 255), width=4)
        d.text((405, 760), '> render("3D_world")', fill=(246, 248, 255), font=font(46, bold=True, mono=True), anchor="lm")
        btn_col = (52, 206, 136) if state == "active" else (232, 114, 78)
        d.rounded_rectangle([(W - 360, 692), (W - 96, 828)], radius=24, fill=btn_col)
        d.text((W - 228, 760), "RUNNING" if state == "active" else "RUN  ->", fill=(255, 255, 255), font=font(38, bold=True, mono=True), anchor="mm")
        im.save(TEX_DIR / f"v1_t1_{state}.png")

    # --- V1 Tablet 2: Bright Warm-Alabaster Carrier Tablet ---
    for state in ("idle", "active"):
        im = Image.new("RGB", (W, H), (242, 239, 234))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([(46, 42), (372, 112)], radius=35, fill=(255, 255, 255), outline=(218, 212, 204), width=3)
        d.ellipse([(74, 62), (104, 92)], fill=(232, 114, 78))
        d.text((124, 77), "CARRIER INJECTOR", fill=(36, 40, 52), font=font(24, bold=True, mono=True), anchor="lm")
        d.text((W - 60, 77), "RenderMark v7 · Zero Grain", fill=(120, 126, 142), font=font(28, mono=True), anchor="rm")

        dz_col = (34, 186, 120) if state == "active" else (64, 120, 255)
        dz_bg = (224, 248, 236) if state == "active" else (232, 238, 250)
        d.rounded_rectangle([(74, 190), (720, 860)], radius=36, fill=dz_bg)
        draw_dashed_box(d, (96, 212, 698, 838), dz_col, width=6, dash=26, gap=16)
        if state == "active":
            d.ellipse([(312, 370), (482, 540)], fill=(34, 186, 120))
            draw_check(d, 397, 455, 78, (255, 255, 255), w=12)
            d.text((397, 635), "32-BIT CARRIER LOCKED", fill=(22, 134, 86), font=font(38, bold=True), anchor="mm")
            d.text((397, 710), "FLATVAR = 0.0000", fill=(54, 152, 108), font=font(32, bold=True, mono=True), anchor="mm")
        else:
            d.text((397, 495), "DROP 32-BIT KEY CHIP", fill=(58, 96, 210), font=font(38, bold=True), anchor="mm")
            d.text((397, 575), "TEMPORAL PHASE BINDING", fill=(116, 142, 212), font=font(26, mono=True), anchor="mm")

        d.rounded_rectangle([(776, 190), (W - 74, 860)], radius=36, fill=(255, 255, 255), outline=(220, 216, 208), width=3)
        d.text((824, 252), "CH1 VIRTUAL CLOCK + CH2 Y/Cb/Cr", fill=(32, 36, 48), font=font(28, bold=True, mono=True))
        pts1 = [(830 + i * 11, 515 + int(math.sin(i * 0.28) * (110 if state == "active" else 22))) for i in range(60)]
        pts2 = [(830 + i * 11, 515 + int(math.cos(i * 0.34) * (76 if state == "active" else 16))) for i in range(60)]
        d.line(pts1, fill=(44, 102, 255), width=10)
        d.line(pts2, fill=(234, 118, 78), width=7)
        d.rounded_rectangle([(824, 725), (W - 122, 796)], radius=20, fill=(242, 240, 236))
        fill_w = int((W - 122 - 824) * (1.0 if state == "active" else 0.22))
        d.rounded_rectangle([(824, 725), (824 + fill_w, 796)], radius=20, fill=(44, 102, 255))
        d.text((W - 134, 682), "100% LOCKED" if state == "active" else "WAITING...", fill=(44, 102, 255), font=font(28, bold=True, mono=True), anchor="rm")
        im.save(TEX_DIR / f"v1_t2_{state}.png")

    # --- V1 Tablet 3: Dark Telemetry Attack Defense Tablet ---
    for state in ("idle", "active"):
        im = Image.new("RGB", (W, H), (20, 23, 34))
        d = ImageDraw.Draw(im)
        d.rectangle([(0, 0), (W, 88)], fill=(28, 32, 46))
        d.text((48, 44), "BLIND ATTACK STRESS TEST  ·  FROZEN 1%-FPR CUTOFF", fill=(182, 198, 238), font=font(28, bold=True, mono=True), anchor="lm")

        cards = [
            ("CRF 28", "H.264 Re-Encoding"),
            ("ROT 180", "Full Upside-Down Flip"),
            ("HEVC 30", "Cross-Codec Transcode"),
            ("480P CROP", "10% Crop & Downscale"),
        ]
        for i, (t_en, t_sub) in enumerate(cards):
            cx = 64 + (i % 2) * 752
            cy = 136 + (i // 2) * 265
            ok = state == "active"
            bor = (46, 204, 134) if ok else (240, 82, 96)
            d.rounded_rectangle([(cx, cy), (cx + 716, cy + 232)], radius=28, fill=(28, 34, 52), outline=bor, width=5)
            d.text((cx + 42, cy + 68), t_en, fill=(248, 250, 255), font=font(48, bold=True, mono=True), anchor="lm")
            d.text((cx + 42, cy + 148), t_sub, fill=(154, 170, 206), font=font(30), anchor="lm")
            badge_bg = (34, 186, 120) if ok else (238, 72, 86)
            d.rounded_rectangle([(cx + 470, cy + 74), (cx + 676, cy + 158)], radius=24, fill=badge_bg)
            d.text((cx + 573, cy + 116), "PASS" if ok else "SCAN", fill=(255, 255, 255), font=font(34, bold=True, mono=True), anchor="mm")

        bits = "11010001101011011011011111001001"
        d.rounded_rectangle([(64, 700), (W - 64, 960)], radius=30, fill=(25, 30, 46), outline=(66, 94, 156), width=3)
        d.text((104, 748), "32-BIT TBCC SPECTRUM", fill=(138, 172, 240), font=font(28, bold=True, mono=True))
        d.text((W - 104, 748), "32 / 32 LOCKED" if state == "active" else "VERIFYING...", fill=(248, 182, 78), font=font(30, bold=True, mono=True), anchor="rm")
        for i, b in enumerate(bits):
            bx = 104 + i * 44
            bh = (118 if b == "1" else 56) if state == "active" else 28
            col = ((248, 178, 76) if b == "1" else (62, 126, 255)) if state == "active" else (64, 78, 114)
            d.rounded_rectangle([(bx, 922 - bh), (bx + 28, 922)], radius=7, fill=col)
        im.save(TEX_DIR / f"v1_t3_{state}.png")

    # --- V1 Tablet 4: Obsidian Keynote Verification Lockup ---
    for state in ("idle", "active"):
        im = Image.new("RGB", (W, H), (16, 19, 30))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([(48, 48), (W - 48, H - 48)], radius=40, outline=(66, 118, 255) if state == "active" else (46, 56, 84), width=5)
        d.text((W // 2, 200), "RENDERER-INTEGRATED PROVENANCE", fill=(124, 174, 255), font=font(32, bold=True, mono=True), anchor="mm")
        d.text((W // 2, 365), "RENDERMARK", fill=(248, 250, 255), font=font(152, bold=True), anchor="mm")
        d.line([(200, 500), (W - 200, 500)], fill=(76, 140, 255), width=4)
        pill_c = (32, 186, 120) if state == "active" else (46, 78, 182)
        d.rounded_rectangle([(W // 2 - 420, 580), (W // 2 + 420, 706)], radius=63, fill=pill_c)
        d.text((W // 2 - 36, 643), "32 / 32 BITS VERIFIED" if state == "active" else "VERIFYING PAYLOAD...", fill=(255, 255, 255), font=font(44, bold=True, mono=True), anchor="mm")
        if state == "active":
            draw_check(d, W // 2 + 324, 643, 44, (255, 255, 255), w=9)
        d.text((W // 2, 825), "Z = 3.84 > 2.2662   ·   PSNR 48+ dB   ·   ZERO SPATIAL GRAIN", fill=(166, 184, 224), font=font(32, mono=True), anchor="mm")
        im.save(TEX_DIR / f"v1_t4_{state}.png")


# =============================================================================
# VIDEO 2 TABLETS (Operational Workflow — 100% Pure English)
# =============================================================================
def build_v2_tablets():
    W, H = 1600, 1040

    # --- V2 Tablet 1: Warm-White AI Chat Tablet ---
    for state in ("idle", "active"):
        im = Image.new("RGB", (W, H), (244, 241, 236))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([(46, 40), (356, 108)], radius=34, fill=(255, 255, 255), outline=(220, 215, 206), width=3)
        d.ellipse([(72, 58), (104, 90)], fill=(230, 114, 78))
        d.text((124, 74), "CLAUDE · ONLINE", fill=(40, 44, 56), font=font(24, bold=True, mono=True), anchor="lm")
        d.text((W - 60, 74), "RenderMark AI Studio", fill=(138, 142, 156), font=font(28, mono=True), anchor="rm")

        d.text((W // 2, 336), "What shall we render today?", fill=(34, 38, 50), font=font(68, bold=True), anchor="mm")
        d.text((W // 2, 434), "Drop one prompt — code, 3D scene & invisible provenance in seconds.", fill=(122, 128, 144), font=font(34), anchor="mm")

        d.rounded_rectangle([(110, 620), (W - 110, 820)], radius=40, fill=(255, 255, 255), outline=(230, 114, 78) if state == "active" else (214, 210, 204), width=5)
        d.text((168, 720), '"Build a 3D code film with RenderMark"', fill=(28, 32, 44), font=font(44, bold=True), anchor="lm")
        send_col = (34, 186, 120) if state == "active" else (42, 108, 255)
        d.ellipse([(W - 246, 662), (W - 138, 770)], fill=send_col)
        if state == "active":
            draw_check(d, W - 192, 716, 42, (255, 255, 255), w=8)
        else:
            d.line([(W - 192, 742), (W - 192, 690)], fill=(255, 255, 255), width=8)
            d.line([(W - 216, 714), (W - 192, 690), (W - 168, 714)], fill=(255, 255, 255), width=8)
        im.save(TEX_DIR / f"v2_t1_{state}.png")

    # --- V2 Tablet 2: Dark Code Orchestration Tablet ---
    for state in ("idle", "active"):
        im = Image.new("RGB", (W, H), (22, 25, 36))
        d = ImageDraw.Draw(im)
        d.rectangle([(0, 0), (W, 86)], fill=(30, 34, 48))
        d.text((48, 43), "CODE / STUDIO   ·   3D SCENE ORCHESTRATOR", fill=(204, 214, 240), font=font(28, bold=True, mono=True), anchor="lm")
        d.text((W - 48, 43), "0:10.67 · 30 FPS", fill=(130, 146, 186), font=font(28, mono=True), anchor="rm")

        dz_col = (48, 212, 142) if state == "active" else (82, 140, 255)
        d.rounded_rectangle([(68, 148), (690, 910)], radius=32, fill=(28, 35, 52))
        draw_dashed_box(d, (92, 172, 666, 886), dz_col, width=6, dash=24, gap=14)
        if state == "active":
            d.text((379, 468), "SCENE.PY GENERATED", fill=(104, 244, 180), font=font(40, bold=True, mono=True), anchor="mm")
            d.text((379, 556), "4 TABLETS · 320 FRAMES", fill=(168, 214, 255), font=font(30, mono=True), anchor="mm")
        else:
            d.text((379, 490), "DROP PROMPT CARD", fill=(138, 176, 255), font=font(38, bold=True, mono=True), anchor="mm")
            d.text((379, 566), "AUTO-COMPILE TO BPY 3D", fill=(94, 122, 186), font=font(26, mono=True), anchor="mm")

        nodes = [
            ("CAMERA", "43mm · DOF 2.8 · MOTION BLUR", (66, 134, 255)),
            ("MASCOT", "3D VOXEL RIG · 120 BPM", (236, 120, 82)),
            ("CARRIER", "CH1 CLOCK + CH2 Y/Cb/Cr", (142, 102, 248)),
        ]
        for i, (k, v, c) in enumerate(nodes):
            ny = 160 + i * 246
            d.rounded_rectangle([(748, ny), (W - 68, ny + 210)], radius=26, fill=(30, 36, 54), outline=c if state == "active" else (58, 68, 98), width=4)
            d.rounded_rectangle([(780, ny + 32), (968, ny + 88)], radius=16, fill=c)
            d.text((874, ny + 60), k, fill=(255, 255, 255), font=font(28, bold=True, mono=True), anchor="mm")
            d.text((780, ny + 144), v, fill=(236, 242, 255), font=font(32, bold=True, mono=True), anchor="lm")
        im.save(TEX_DIR / f"v2_t2_{state}.png")

    # --- V2 Tablet 3: Dark Metal Render + 32-BIT Watermark Progress Tablet ---
    for state in ("idle", "active"):
        im = Image.new("RGB", (W, H), (20, 22, 32))
        d = ImageDraw.Draw(im)
        d.rectangle([(0, 0), (W, 86)], fill=(28, 31, 44))
        d.text((48, 43), "BLENDER EEVEE METAL  ·  LIVE RENDER & WATERMARK", fill=(208, 218, 242), font=font(28, bold=True, mono=True), anchor="lm")

        d.rounded_rectangle([(68, 150), (790, 910)], radius=34, fill=(28, 32, 48), outline=(74, 128, 255) if state == "active" else (62, 68, 92), width=4)
        d.text((118, 230), "RENDERING 1080P · AgX PUNCHY", fill=(138, 174, 246), font=font(28, bold=True, mono=True))
        pct = "100%" if state == "active" else "24%"
        d.text((118, 360), pct, fill=(246, 134, 88) if state == "active" else (240, 244, 255), font=font(148, bold=True, mono=True))
        d.rounded_rectangle([(118, 560), (740, 616)], radius=28, fill=(40, 46, 68))
        bw = 622 if state == "active" else 160
        d.rounded_rectangle([(118, 560), (118 + bw, 616)], radius=28, fill=(48, 206, 138) if state == "active" else (238, 120, 82))
        d.text((118, 690), "Ch1 Virtual Clock · Ch2 Zero-Grain LUT", fill=(182, 198, 234), font=font(24, mono=True))
        d.text((118, 765), "PSNR 47.5 dB   |   FLATVAR 0.0000", fill=(104, 232, 176), font=font(28, bold=True, mono=True))

        d.rounded_rectangle([(840, 150), (W - 68, 910)], radius=34, fill=(28, 32, 48), outline=(56, 64, 88), width=3)
        d.text((888, 224), "WATERMARK PAYLOAD", fill=(238, 136, 92), font=font(28, bold=True, mono=True))
        d.rounded_rectangle([(888, 290), (W - 116, 404)], radius=20, fill=(20, 24, 36))
        d.text((926, 347), "0x8FEB9200  (32 BIT)", fill=(248, 250, 255), font=font(38, bold=True, mono=True), anchor="lm")
        d.text((888, 476), "ACCENT PALETTE", fill=(154, 168, 204), font=font(26, bold=True, mono=True))
        for i, c in enumerate(((232, 118, 82), (62, 126, 255), (46, 204, 134), (246, 182, 78), (150, 112, 248))):
            sx = 928 + i * 116
            d.ellipse([(sx - 38, 540), (sx + 38, 616)], fill=c, outline=(255, 255, 255) if i == 2 else None, width=5)
        d.rounded_rectangle([(888, 710), (W - 116, 836)], radius=26, fill=(36, 186, 120) if state == "active" else (48, 92, 240))
        d.text(((888 + W - 116) // 2 - (22 if state == "active" else 0), 773), "EXPORT MP4" if state == "active" else "ENCODING...", fill=(255, 255, 255), font=font(38, bold=True, mono=True), anchor="mm")
        if state == "active":
            draw_check(d, (888 + W - 116) // 2 + 138, 773, 34, (255, 255, 255), w=7)
        im.save(TEX_DIR / f"v2_t3_{state}.png")

    # --- V2 Tablet 4: Bright Clean Final Player + Verified Stamp ---
    for state in ("idle", "active"):
        im = Image.new("RGB", (W, H), (244, 241, 236))
        d = ImageDraw.Draw(im)
        d.text((64, 58), "FINAL DELIVERABLE  ·  BLIND PROVENANCE PLAYER", fill=(40, 44, 58), font=font(28, bold=True, mono=True))
        d.rounded_rectangle([(64, 126), (W - 64, 790)], radius=34, fill=(18, 24, 42))
        cx, cy = W // 2, 440
        d.ellipse([(cx - 120, cy - 120), (cx + 120, cy + 120)], fill=(238, 122, 82))
        d.arc([(cx - 260, cy - 82), (cx + 260, cy + 82)], start=175, end=375, fill=(92, 168, 255), width=8)
        d.arc([(cx - 260, cy - 82), (cx + 260, cy + 82)], start=-10, end=190, fill=(140, 212, 255), width=6)
        for k in range(-6, 7):
            d.line([(cx + k * 64, cy + 150), (cx + k * 240, 780)], fill=(66, 98, 168), width=2)
        if state == "active":
            d.rounded_rectangle([(110, 174), (690, 260)], radius=43, fill=(32, 186, 120))
            d.text((370, 217), "RENDERMARK 32/32", fill=(255, 255, 255), font=font(38, bold=True, mono=True), anchor="mm")
            draw_check(d, 636, 217, 34, (255, 255, 255), w=7)
        d.rounded_rectangle([(64, 850), (W - 64, 960)], radius=28, fill=(255, 255, 255), outline=(218, 214, 206), width=3)
        d.text((112, 905), "1080P · 30FPS · 10.67S", fill=(46, 52, 66), font=font(32, bold=True, mono=True), anchor="lm")
        d.rounded_rectangle([(W - 440, 872), (W - 96, 938)], radius=33, fill=(32, 186, 120) if state == "active" else (44, 102, 255))
        d.text((W - 268, 905), "VERIFIED 100%" if state == "active" else "READY", fill=(255, 255, 255), font=font(30, bold=True, mono=True), anchor="mm")
        im.save(TEX_DIR / f"v2_t4_{state}.png")


def build_shared_cards():
    make_step_card("v1_step_1.png", "1", "STEP 01", "Code-Driven 3D Render", (236, 134, 88))
    make_step_card("v1_step_2.png", "2", "STEP 02", "Inject 32-Bit Temporal Key", (74, 140, 255))
    make_step_card("v1_step_3.png", "3", "STEP 03", "Survive Real-World Attacks", (246, 182, 78))
    make_step_card("v1_step_4.png", "4", "STEP 04", "Zero-Grain Verification", (46, 204, 134))

    make_step_card("v2_step_1.png", "1", "STEP 01", "Drop a Single Prompt", (236, 134, 88))
    make_step_card("v2_step_2.png", "2", "STEP 02", "Orchestrate 3D Code Scene", (74, 140, 255))
    make_step_card("v2_step_3.png", "3", "STEP 03", "Render & Embed Watermark", (158, 118, 250))
    make_step_card("v2_step_4.png", "4", "STEP 04", "Export Verified 1080p MP4", (46, 204, 134))

    make_file_chip("chip_32bit.png", "KEY", "32-Bit Carrier", (22, 30, 52), (74, 140, 255))
    make_file_chip("chip_pass.png", "OK", "32/32 Verified", (18, 38, 34), (46, 204, 134))
    make_file_chip("chip_prompt.png", "TXT", "Film Prompt", (34, 24, 28), (236, 126, 86))
    make_file_chip("chip_scene.png", "PY", "scene_3d.py", (22, 30, 52), (74, 140, 255))
    make_file_chip("chip_mp4.png", "MP4", "1080p Master", (20, 38, 34), (46, 204, 134))


if __name__ == "__main__":
    build_v1_tablets()
    build_v2_tablets()
    build_shared_cards()
    print("Generated ALL 100% PURE ENGLISH textures in", TEX_DIR)
