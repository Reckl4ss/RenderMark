"""Generate crisp 100% Pure English 3D architectural signage textures for Demo 2: Xiaoke Sky Run."""
from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
TEX_DIR = ROOT / "tex"
TEX_DIR.mkdir(parents=True, exist_ok=True)


def font(size: int, bold: bool = False, mono: bool = False):
    cands = []
    if mono:
        cands += ["/System/Library/Fonts/SFNSMono.ttf", "/System/Library/Fonts/Menlo.ttc"]
    cands += ["/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/SFNS.ttf"]
    for p in cands:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size, index=1 if (bold and p.endswith(".ttc")) else 0)
            except Exception:
                try:
                    return ImageFont.truetype(p, size=size)
                except Exception:
                    pass
    return ImageFont.load_default()


def draw_check(d, cx, cy, sz, col, w=10):
    d.line(
        [(cx - sz * 0.42, cy + sz * 0.04), (cx - sz * 0.10, cy + sz * 0.36), (cx + sz * 0.48, cy - sz * 0.36)],
        fill=col,
        width=w,
        joint="curve",
    )


def build_signs():
    # 1. Attack Gate Overhead Sign ("ATTACK GATE · CRF28 / ROT180")
    W, H = 1280, 320
    im = Image.new("RGB", (W, H), (26, 28, 40))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([(14, 14), (W - 14, H - 14)], radius=36, fill=(28, 30, 44), outline=(245, 68, 84), width=10)
    d.rounded_rectangle([(46, 54), (350, 126)], radius=36, fill=(245, 68, 84))
    d.text((198, 90), "STRESS GATE", fill=(255, 255, 255), font=font(34, bold=True, mono=True), anchor="mm")
    d.text((388, 90), "BLIND ATTACK BARRIER", fill=(255, 160, 170), font=font(34, bold=True, mono=True), anchor="lm")
    d.text((W // 2, 214), "CRF 28  ·  ROT 180  ·  HEVC 30", fill=(250, 252, 255), font=font(64, bold=True, mono=True), anchor="mm")
    im.save(TEX_DIR / "sign_attack.png")

    # 2. Finish Portal Overhead Sign ("RENDERMARK · 32 / 32 VERIFIED ✓")
    W, H = 1440, 380
    im = Image.new("RGB", (W, H), (22, 28, 46))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([(14, 14), (W - 14, H - 14)], radius=44, fill=(22, 28, 46), outline=(44, 214, 140), width=12)
    d.text((W // 2, 92), "RENDERMARK 3D PROVENANCE", fill=(128, 184, 255), font=font(36, bold=True, mono=True), anchor="mm")
    d.rounded_rectangle([(160, 156), (W - 160, 308)], radius=76, fill=(32, 192, 124))
    d.text((W // 2 - 42, 232), "32 / 32 VERIFIED", fill=(255, 255, 255), font=font(78, bold=True, mono=True), anchor="mm")
    draw_check(d, W // 2 + 412, 232, 64, (255, 255, 255), w=14)
    im.save(TEX_DIR / "sign_finish.png")

    # 3. Spring Boost Pad Top Decal ("BOOST >>")
    W, H = 640, 640
    im = Image.new("RGB", (W, H), (242, 114, 72))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([(20, 20), (W - 20, H - 20)], radius=70, fill=(242, 114, 72), outline=(255, 224, 140), width=18)
    for k in range(3):
        cy = 440 - k * 120
        d.line([(170, cy + 55), (320, cy - 35), (470, cy + 55)], fill=(255, 252, 244), width=28, joint="curve")
    im.save(TEX_DIR / "pad_boost.png")


if __name__ == "__main__":
    build_signs()
    print("Generated pure-English Sky Run signage textures in", TEX_DIR)
