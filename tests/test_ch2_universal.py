"""Regression tests for universal compositor Ch2 coverage (opaque Canvas & pure CSS gradient)."""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from rendermark.extractors import extract_blind_features, score_extracted_features
from rendermark.metrics import compute_flat_region_noise_variance
from rendermark.renderer import decode_mp4_to_frames, render_html_shot
from rendermark.schedule import WatermarkConfig


class UniversalCh2HookTests(unittest.TestCase):
    def _assert_ch2_survives_crop(self, html: str, label: str) -> None:
        cfg = WatermarkConfig(
            key=f"universal-ch2-{label}",
            duration_sec=2.4,
            width=640,
            height=360,
            enable_ch1=False,
        )
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            shot = Path(tmp) / f"{label}.html"
            master = Path(tmp) / "master.mp4"
            attacked = Path(tmp) / "crop.mp4"
            shot.write_text(html, encoding="utf-8")

            clean_frames = render_html_shot(shot, cfg, watermarked=False)
            wm_frames = render_html_shot(shot, cfg, watermarked=True, out_mp4=master)

            flat_var = compute_flat_region_noise_variance(clean_frames, wm_frames)
            self.assertLess(flat_var, 1e-4, f"{label} injected flat-region noise: {flat_var}")

            subprocess.run(
                [
                    "ffmpeg", "-loglevel", "error", "-i", str(master),
                    "-vf", "crop=iw*0.9:ih*0.9:iw*0.05:ih*0.05,scale=-2:240",
                    "-c:v", "libx264", "-crf", "28", "-pix_fmt", "yuv420p", str(attacked),
                ],
                check=True,
            )
            decoded, fps = decode_mp4_to_frames(attacked)
            feat = extract_blind_features(decoded, fps, cfg)
            score = score_extracted_features(feat, cfg, cfg.key, allow_lag_search=False)
            self.assertGreater(score.ch2_z, 2.5, f"{label} Ch2 failed under crop+scale: {score.ch2_z}")

    def test_opaque_full_viewport_canvas_ch2_survives(self) -> None:
        html = """<!doctype html>
        <body style="margin:0;overflow:hidden;background:#000">
        <canvas id="c" width="640" height="360"></canvas>
        <script>
          const ctx = document.getElementById('c').getContext('2d');
          function draw() {
            ctx.fillStyle = '#142038';
            ctx.fillRect(0, 0, 640, 360);
            ctx.fillStyle = '#38bdf8';
            ctx.fillRect(220, 120, 200, 120);
            requestAnimationFrame(draw);
          }
          requestAnimationFrame(draw);
        </script>
        </body>"""
        self._assert_ch2_survives_crop(html, "opaque_canvas")

    def test_pure_css_gradient_no_cards_ch2_survives(self) -> None:
        html = """<!doctype html>
        <html style="width:640px;height:360px;margin:0;background:linear-gradient(135deg,#0f172a,#1e3a8a,#312e81)">
        <body style="margin:0;width:640px;height:360px;"></body>
        </html>"""
        self._assert_ch2_survives_crop(html, "pure_gradient")


if __name__ == "__main__":
    unittest.main()
