"""Generate crisp Swiss industrial optical bench & spectrometer textures for Demo 8: LUMINA PRISM."""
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


def make_vernier_rail():
    """Brushed silver laser-etched millimeter optical bench ruler texture."""
    W, H = 2048, 256
    im = Image.new("RGB", (W, H), (226, 230, 236))
    d = ImageDraw.Draw(im)
    for y in range(0, H, 2):
        delta = (y * 13 % 7) - 3
        c = 224 + delta
        d.line([(0, y), (W, y)], fill=(c, c + 2, c + 4), width=1)
    d.rectangle([0, 0, W, 22], fill=(32, 38, 48))
    d.rectangle([0, H - 22, W, H], fill=(32, 38, 48))
    margin = 104
    span = W - 2 * margin
    for i in range(101):
        x = margin + (i / 100.0) * span
        major = (i % 10 == 0)
        mid = (i % 5 == 0)
        h = 66 if major else (44 if mid else 26)
        d.line([(x, 26), (x, 26 + h)], fill=(20, 26, 38), width=4 if major else 2)
        d.line([(x, H - 26), (x, H - 26 - h)], fill=(20, 26, 38), width=4 if major else 2)
        if major:
            d.text((x, H // 2), f"{i:03d}", font=mono(30), fill=(22, 28, 40), anchor="mm")
    d.text((46, H // 2), "MM", font=mono(26), fill=(196, 48, 38), anchor="mm")
    d.text((W - 46, H // 2), "RM", font=mono(26), fill=(10, 146, 108), anchor="mm")
    im.save(OUT / "vernier_rail.png")


def make_spectrometer_screen():
    """Matte white porcelain optical spectrometer scale with 6 horizontal wavelength bands matching vertical prism fan."""
    W, H = 1600, 1000
    im = Image.new("RGB", (W, H), (250, 251, 253))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([24, 24, W - 24, H - 24], radius=24, outline=(24, 32, 46), width=5)
    d.line([(68, 122), (W - 68, 122)], fill=(206, 212, 222), width=3)

    d.text((72, 76), "LUMINA SPECTROMETER  ·  DISPERSION 32", font=mono(28), fill=(20, 28, 42), anchor="lm")
    d.text((W - 72, 76), "FLATVAR = 0.00000", font=mono(28), fill=(8, 142, 102), anchor="rm")

    # 6 horizontal spectral bands from top (435 nm Indigo) to bottom (635 nm Coral)
    bands = [
        ("435 nm", "INDIGO",  (79, 70, 229)),
        ("475 nm", "COBALT",  (37, 99, 235)),
        ("510 nm", "CYAN",    (6, 182, 212)),
        ("545 nm", "EMERALD", (16, 185, 129)),
        ("585 nm", "AMBER",   (245, 158, 11)),
        ("635 nm", "CORAL",   (239, 68, 68)),
    ]
    top_y, bot_y = 164, 868
    row_h = (bot_y - top_y) / len(bands)
    for idx, (wl, nm, col) in enumerate(bands):
        y0 = top_y + idx * row_h
        cy = y0 + row_h * 0.5
        d.text((76, cy), wl, font=mono(30), fill=(22, 30, 44), anchor="lm")
        # Luminous horizontal calibration slot
        d.rounded_rectangle([260, y0 + 22, W - 260, y0 + row_h - 22], radius=16, fill=col)
        hi = tuple(min(255, int(c * 0.45 + 255 * 0.55)) for c in col)
        d.rounded_rectangle([288, cy - 12, W - 288, cy + 12], radius=8, fill=hi)
        # Central alignment diamond dot
        d.ellipse([W // 2 - 14, cy - 14, W // 2 + 14, cy + 14], fill=(255, 255, 255))
        d.text((W - 76, cy), nm, font=mono(26), fill=(72, 84, 102), anchor="rm")

    d.line([(68, 898), (W - 68, 898)], fill=(206, 212, 222), width=2)
    d.text((72, 944), "FLINT GLASS PRISM  ·  n_d = 1.620", font=mono(24), fill=(92, 104, 122), anchor="lm")
    d.text((W - 72, 944), "32-BIT CARRIER LOCKED", font=mono(26), fill=(8, 142, 102), anchor="rm")
    im.save(OUT / "spectrometer_screen.png")


def make_plaque():
    """Minimal Swiss porcelain & emerald studio telemetry plinth."""
    W, H = 1480, 320
    im = Image.new("RGB", (W, H), (252, 253, 255))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([10, 10, W - 10, H - 10], radius=24, outline=(22, 30, 44), width=6)
    d.rectangle([10, 10, 32, H - 10], fill=(10, 150, 110))
    d.text((72, 74), "LUMINA BENCH 32  ·  SWISS DAYLIGHT OPTICS", font=mono(30), fill=(30, 88, 212))
    d.text((72, 138), "32-BIT PROVENANCE LOCKED", font=font(62, True), fill=(16, 22, 34))
    d.rounded_rectangle([72, 220, 540, 278], radius=29, fill=(10, 150, 110))
    d.text((306, 249), "32 / 32 BLIND VERIFIED", font=mono(28), fill=(255, 255, 255), anchor="mm")
    d.text((578, 249), "ZERO FLAT-FIELD GRAIN · 1080P", font=mono(28), fill=(76, 88, 108), anchor="lm")
    im.save(OUT / "lumina_plaque.png")


if __name__ == "__main__":
    make_vernier_rail()
    make_spectrometer_screen()
    make_plaque()
    print("Saved Demo 8 v2 textures to", OUT)
