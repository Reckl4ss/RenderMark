"""Generate ultra-crisp Swiss Horology dial & plaque textures for Demo 4: Optical Calibre 32."""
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


def draw_check(draw: ImageDraw.ImageDraw, cx: int, cy: int, sz: int, color, width: int = 8):
    pts = [
        (cx - int(sz * 0.45), cy + int(sz * 0.02)),
        (cx - int(sz * 0.12), cy + int(sz * 0.36)),
        (cx + int(sz * 0.48), cy - int(sz * 0.34)),
    ]
    draw.line(pts, fill=color, width=width, joint="curve")


def make_dial_ring():
    """Transparent-center skeleton Swiss chapter ring with 60 minute ticks, 12 luminous indices & engraving!"""
    S = 2048
    cx, cy = S // 2, S // 2
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)

    # Outer dark satin chapter ring band (annulus r = 740 .. 980)
    d.ellipse([cx - 980, cy - 980, cx + 980, cy + 980], fill=(16, 20, 30, 245))
    # Clear inner skeleton aperture so real spinning 3D brass gears shine right through!
    d.ellipse([cx - 720, cy - 720, cx + 720, cy + 720], fill=(0, 0, 0, 0))
    # Thin metallic champagne inner & outer hairline rings
    d.ellipse([cx - 965, cy - 965, cx + 965, cy + 965], outline=(218, 178, 108, 220), width=6)
    d.ellipse([cx - 724, cy - 724, cx + 724, cy + 724], outline=(76, 152, 255, 220), width=6)

    # 60 precision chronometer tick marks + 12 luminous batons
    for i in range(60):
        ang = math.radians(i * 6.0 - 90.0)
        is_hr = (i % 5 == 0)
        r0 = 768 if is_hr else 865
        r1 = 935
        x0, y0 = cx + math.cos(ang) * r0, cy + math.sin(ang) * r0
        x1, y1 = cx + math.cos(ang) * r1, cy + math.sin(ang) * r1
        col = (248, 250, 255, 255) if is_hr else (150, 168, 198, 190)
        if i == 0:
            col = (68, 148, 255, 255)
        d.line([(x0, y0), (x1, y1)], fill=col, width=16 if is_hr else 5)

    # Subtle Swiss dial typography on top & bottom chapter arcs
    d.text((cx, cy - 820), "RENDERMARK", font=font(46, True), fill=(242, 246, 255, 255), anchor="mm")
    d.text((cx, cy + 818), "CALIBRE 32 · CHRONOMETER", font=mono(34), fill=(116, 224, 192, 255), anchor="mm")
    im.save(OUT / "dial_chapter_ring.png")


def make_status_plaque():
    """Minimal obsidian-and-emerald studio telemetry plaque beside the chronometer."""
    W, H = 1280, 320
    im = Image.new("RGB", (W, H), (10, 13, 21))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([10, 10, W - 10, H - 10], radius=28, outline=(56, 216, 178), width=5)
    d.text((64, 72), "CALIBRE 32 · OPTICAL HOROLOGY", font=mono(32), fill=(122, 168, 238))
    d.text((64, 132), "32-BIT PROVENANCE LOCKED", font=font(60, True), fill=(246, 249, 255))
    d.rounded_rectangle([64, 218, 495, 276], radius=29, fill=(24, 178, 128))
    d.text((254, 247), "BLIND VERIFIED", font=mono(30), fill=(255, 255, 255), anchor="mm")
    draw_check(d, 442, 247, 34, (255, 255, 255), width=8)
    d.text((532, 247), "ZERO SPATIAL GRAIN · 30 FPS", font=mono(28), fill=(154, 172, 198), anchor="lm")
    im.save(OUT / "calibre_plaque.png")


if __name__ == "__main__":
    make_dial_ring()
    make_status_plaque()
    print("Saved Demo 4 horology textures to", OUT)
