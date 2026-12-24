"""Render 4 deterministic 1920x1080 static keyframes (s1..s4) for Demo 10: SPECTRAL FLOW (Manim/Cairo)."""
from __future__ import annotations

import sys
from pathlib import Path
from PIL import Image

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
OUT_DIR = ROOT / "previews"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SRC_DIR))

from manim import config
import spectral_flow as sf

SHOTS = [
    ("s1", 1.25),
    ("s2", 4.05),
    ("s3", 6.70),
    ("s4", 9.45),
]


def main():
    config.pixel_width = 1920
    config.pixel_height = 1080
    config.frame_rate = 30
    config.background_color = sf.BG
    config.media_dir = str(ROOT / "media")
    config.write_to_movie = False
    config.save_last_frame = False

    # Construct scene once and seek the internal ValueTracker directly to each beat timestamp!
    class KeyframeProbeScene(sf.SpectralFlowScene):
        def construct(self):
            # Override play so we capture exact timestamps without encoding 320 frames yet
            orig_play = self.play
            captured_tracker = []

            def intercept_play(*args, **kwargs):
                for a in args:
                    mob = getattr(a, "mobject", None)
                    if mob is not None and hasattr(mob, "set_value"):
                        captured_tracker.append(mob)

            self.play = intercept_play
            super().construct()
            self.play = orig_play

            assert captured_tracker, "Could not locate t_tracker!"
            tracker = captured_tracker[0]
            for name, t in SHOTS:
                tracker.set_value(t)
                self.update_mobjects(0)
                self.camera.reset()
                self.camera.capture_mobjects(self.mobjects)
                arr = self.camera.get_image()
                out_path = OUT_DIR / f"{name}.png"
                arr.save(out_path)
                print(f"[Demo 10] {name} (t={t:.2f}s) -> {out_path.name} ({arr.size})")

    sc = KeyframeProbeScene()
    sc.render()


if __name__ == "__main__":
    main()
