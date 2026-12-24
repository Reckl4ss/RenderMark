"""Capture 4 deterministic 1920x1080 keyframes for Demo 09 (ATLAS TELEMETRY Swiss Editorial)
and verify zero console errors + exact SHA-256 determinism."""
from __future__ import annotations

import hashlib
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
HTML_PATH = ROOT / "src/atlas_editorial.html"
OUT_DIR = ROOT / "previews"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SHOTS = [
    ("s1", 1.25),
    ("s2", 4.05),
    ("s3", 6.70),
    ("s4", 9.45),
]


def main():
    errors = []
    url = HTML_PATH.resolve().as_uri()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
        page.goto(url, wait_until="load")

        hashes = {}
        for name, t in SHOTS:
            page.evaluate(f"window.__setDemoTime({t})")
            out_path = OUT_DIR / f"{name}.png"
            raw = page.screenshot(path=str(out_path))
            hashes[name] = hashlib.sha256(raw).hexdigest()
            print(f"[Demo 09] {name} (t={t:.2f}s) -> {out_path.name} sha256={hashes[name][:16]}...")

        # Determinism check: reload fresh page and re-capture t=4.05s
        page.reload(wait_until="load")
        page.evaluate("window.__setDemoTime(4.05)")
        raw_re = page.screenshot()
        h_re = hashlib.sha256(raw_re).hexdigest()
        assert h_re == hashes["s2"], f"Non-deterministic! {h_re} != {hashes['s2']}"
        print(f"[Demo 09] Determinism PASS sha256={h_re} | errors={len(errors)}")
        browser.close()

    if errors:
        raise RuntimeError("Console/page errors: " + "; ".join(errors))


if __name__ == "__main__":
    main()
