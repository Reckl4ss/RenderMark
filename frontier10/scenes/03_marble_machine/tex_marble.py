"""Generate crisp pure-English 2D signage textures for Demo 3: Xiaoke Marble Machine."""
from __future__ import annotations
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


def make_dispenser_badge():
    W, H = 960, 260
    im = Image.new("RGB", (W, H), (22, 26, 36))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([12, 12, W - 12, H - 12], radius=28, outline=(74, 134, 255), width=6)
    d.rounded_rectangle([42, 46, 250, 108], radius=31, fill=(29, 84, 255))
    d.text((70, 58), "SEED 01", font=mono(32), fill=(255, 255, 255))
    d.text((278, 56), "KINETIC PROVENANCE", font=mono(32), fill=(154, 184, 245))
    d.text((46, 136), "RENDERMARK 32-BIT DROP", font=font(56, True), fill=(246, 248, 252))
    im.save(OUT / "badge_dispenser.png")


def make_pedestal_plaque():
    W, H = 1200, 340
    im = Image.new("RGB", (W, H), (18, 22, 32))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([14, 14, W - 14, H - 14], radius=34, outline=(52, 218, 152), width=7)
    d.text((W // 2, 68), "RENDERMARK KINETIC 3D VERIFIER", font=mono(34), fill=(166, 198, 232), anchor="mm")
    # Emerald verified pill
    px0, py0, px1, py1 = 96, 132, W - 96, 278
    d.rounded_rectangle([px0, py0, px1, py1], radius=72, fill=(32, 188, 126))
    d.text((W // 2 - 42, (py0 + py1) // 2), "32 / 32 LOCKED", font=font(76, True), fill=(255, 255, 255), anchor="mm")
    draw_check(d, W - 185, (py0 + py1) // 2, 54, (255, 255, 255), width=12)
    im.save(OUT / "plaque_pedestal.png")


if __name__ == "__main__":
    make_dispenser_badge()
    make_pedestal_plaque()
    print("Saved Demo 3 signage textures to", OUT)
