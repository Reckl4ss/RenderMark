"""Generate crisp tactile Bauhaus letterpress, drafting mat, and exhibition poster textures for Demo 09 3D: XIAOKE ATELIER 3D."""
from __future__ import annotations
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)


def font(size: int, bold: bool = True):
    cands = (
        ["/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"]
        if bold
        else ["/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf"]
    )
    for p in cands:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size, index=1 if (bold and p.endswith(".ttc")) else 0)
            except Exception:
                pass
    return ImageFont.load_default()


def mono(size: int):
    for p in ("/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/SFNSMono.ttf"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size, index=1 if p.endswith(".ttc") else 0)
            except Exception:
                pass
    return font(size, True)


def make_letter_blocks():
    specs = [
        ("C", (34, 86, 214), (255, 255, 255), "01"),
        ("O", (238, 170, 36), (22, 27, 36), "02"),
        ("D", (224, 74, 56), (255, 255, 255), "03"),
        ("E", (16, 163, 114), (255, 255, 255), "04"),
    ]
    S = 768
    for ch, bg, fg, num in specs:
        im = Image.new("RGB", (S, S), bg)
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([24, 24, S - 24, S - 24], radius=40, outline=fg, width=8)
        for cx, cy in [(74, 74), (S - 74, 74)]:
            d.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=fg)
        d.text((S // 2, S // 2 - 18), ch, font=font(440, True), fill=fg, anchor="mm")
        d.text((S - 64, S - 64), num, font=mono(44), fill=fg, anchor="rm")
        d.text((64, S - 64), "RM", font=mono(36), fill=fg, anchor="lm")
        im.save(OUT / f"block_{ch}.png")


def make_cutting_mat():
    """Tactile sage-cream architectural drafting cutting mat with crisp millimeter ruler grid."""
    W, H = 2048, 1280
    im = Image.new("RGB", (W, H), (225, 232, 224))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([40, 40, W - 40, H - 40], radius=28, outline=(52, 68, 62), width=6)
    step = 80
    for x in range(120, W - 119, step):
        major = ((x - 120) % 320 == 0)
        d.line([(x, 96), (x, H - 96)], fill=(156, 172, 162) if major else (196, 206, 198), width=3 if major else 1)
    for y in range(120, H - 119, step):
        major = ((y - 120) % 320 == 0)
        d.line([(96, y), (W - 96, y)], fill=(156, 172, 162) if major else (196, 206, 198), width=3 if major else 1)
    d.text((104, 68), "XIAOKE ATELIER  ·  BAUHAUS 3D PRESS", font=mono(28), fill=(46, 62, 56), anchor="lm")
    d.text((W - 104, 68), "SCALE 1:1  ·  32-BIT PROVENANCE", font=mono(28), fill=(16, 138, 98), anchor="rm")
    im.save(OUT / "cutting_mat.png")


def make_poster_sheet(stamped: bool = True):
    """Crisp Swiss exhibition poster sheet resting beneath the 3D seal press."""
    W, H = 1280, 960
    im = Image.new("RGB", (W, H), (250, 248, 242))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([24, 24, W - 24, H - 24], radius=24, outline=(22, 27, 36), width=8)
    # Left Bauhaus color composition
    d.rounded_rectangle([64, 64, 420, H - 64], radius=16, fill=(36, 87, 214))
    d.rounded_rectangle([64, 64, 242, 260], radius=16, fill=(224, 74, 56))
    d.ellipse([264, 96, 396, 228], fill=(238, 170, 36))
    d.ellipse([104, 470, 380, 746], fill=(255, 255, 255))
    d.pieslice([104, 470, 380, 746], start=270, end=360, fill=(16, 163, 114))
    d.pieslice([104, 470, 380, 746], start=90, end=180, fill=(238, 170, 36))
    d.ellipse([204, 570, 280, 646], fill=(22, 27, 36))

    # Right Swiss typography
    d.text((476, 118), "XIAOKE ATELIER · EDITION 09", font=mono(30), fill=(16, 150, 106))
    d.text((476, 198), "CODE TO", font=font(118, True), fill=(22, 27, 36))
    d.text((476, 326), "CINEMA.", font=font(118, True), fill=(224, 74, 56))
    d.line([(476, 474), (W - 72, 474)], fill=(22, 27, 36), width=5)

    # Stamp seal area
    cx, cy = 840, 700
    if stamped:
        d.ellipse([cx - 142, cy - 142, cx + 142, cy + 142], fill=(16, 163, 114), outline=(22, 27, 36), width=7)
        d.ellipse([cx - 118, cy - 118, cx + 118, cy + 118], outline=(255, 255, 255), width=4)
        d.text((cx, cy - 16), "32 / 32", font=font(68, True), fill=(255, 255, 255), anchor="mm")
        d.text((cx, cy + 44), "VERIFIED", font=mono(28), fill=(214, 252, 236), anchor="mm")
    else:
        d.ellipse([cx - 142, cy - 142, cx + 142, cy + 142], fill=(234, 246, 240), outline=(16, 163, 114), width=5)
        d.text((cx, cy), "STAMP TARGET", font=mono(26), fill=(16, 150, 106), anchor="mm")

    im.save(OUT / ("poster_stamped.png" if stamped else "poster_blank.png"))


def make_seal_cap():
    S = 512
    im = Image.new("RGB", (S, S), (16, 163, 114))
    d = ImageDraw.Draw(im)
    d.ellipse([20, 20, S - 20, S - 20], outline=(255, 255, 255), width=10)
    d.text((S // 2, S // 2 - 22), "32-BIT", font=font(104, True), fill=(255, 255, 255), anchor="mm")
    d.text((S // 2, S // 2 + 64), "RENDERMARK", font=mono(38), fill=(214, 252, 236), anchor="mm")
    im.save(OUT / "seal_cap.png")


if __name__ == "__main__":
    make_letter_blocks()
    make_cutting_mat()
    make_poster_sheet(True)
    make_poster_sheet(False)
    make_seal_cap()
    print("Saved Demo 9 3D textures to", OUT)
