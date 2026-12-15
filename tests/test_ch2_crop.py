"""Run with .venv/bin/python -m unittest discover -s tests."""

import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from rendermark.extractors import extract_blind_features, score_extracted_features
from rendermark.renderer import decode_mp4_to_frames, render_html_shot
from rendermark.schedule import WatermarkConfig, build_flat_luminance_shifts


class Channel2CropTest(unittest.TestCase):
    def test_large_white_cards_on_dark_and_near_white_backdrops(self):
        cfg = WatermarkConfig(
            key="ch2-crop-regression", duration_sec=2.4, width=960, height=600, enable_ch1=False,
        )
        shifts, _ = build_flat_luminance_shifts(cfg.key, cfg.num_frames, cfg.ch2_beta, cfg.ch2_chip_frames)

        for theme, color in (("dark CSS", "rgb(24,30,44)"), ("light SVG", "rgb(244,246,250)")):
            with self.subTest(theme=theme), TemporaryDirectory(dir=Path(__file__).parent) as tmp:
                shot = Path(tmp) / "cards.html"
                master = Path(tmp) / "master.mp4"
                attacked = Path(tmp) / "crop.mp4"
                if theme == "dark CSS":
                    cards = "".join(
                        f'<div style="position:absolute;left:{x}%;top:21%;width:27%;height:58%;'
                        'border-radius:14px;background:white"></div>'
                        for x in (7, 36.5, 66)
                    )
                else:
                    rects = "".join(
                        f'<rect x="{x}%" y="21%" width="27%" height="58%" rx="14" fill="white"/>'
                        for x in (7, 36.5, 66)
                    )
                    cards = f'<svg width="100%" height="100%">{rects}</svg>'
                shot.write_text(
                    f'<!doctype html><body style="margin:0;height:100vh;background:{color}">{cards}</body>',
                    encoding="utf-8",
                )
                frames = render_html_shot(shot, cfg, out_mp4=master)
                card = frames[:, cfg.height // 2, cfg.width // 2]
                np.testing.assert_array_equal(card[shifts > 0], 255)
                np.testing.assert_array_equal(card[shifts < 0], 253)

                subprocess.run(
                    [
                        "ffmpeg", "-loglevel", "error", "-i", str(master),
                        "-vf", "crop=iw*0.9:ih*0.9:iw*0.05:ih*0.05,scale=-2:480",
                        "-c:v", "libx264", "-crf", "28", "-pix_fmt", "yuv420p", str(attacked),
                    ],
                    check=True,
                )
                decoded, fps = decode_mp4_to_frames(attacked)
                self.assertEqual(decoded.shape[1], 480)
                features = extract_blind_features(decoded, fps, cfg)
                score = score_extracted_features(features, cfg, cfg.key, allow_lag_search=False)
                self.assertGreater(score.ch2_z, 2.5)
                self.assertEqual(score.joint_z, score.ch2_z)

    def test_fixed_support_with_unmodulated_cards(self):
        cfg = WatermarkConfig(key="ch2-support-regression", duration_sec=4, enable_ch1=False)
        shifts, _ = build_flat_luminance_shifts(cfg.key, cfg.num_frames, cfg.ch2_beta, cfg.ch2_chip_frames)
        frames = np.broadcast_to(
            (246 + shifts[:, None, None, None]).astype(np.uint8), (cfg.num_frames, 64, 64, 3),
        ).copy()
        frames[:, :, 16:60] = 255

        features = extract_blind_features(frames, cfg.fps, cfg)
        score = score_extracted_features(features, cfg, cfg.key, allow_lag_search=False)
        self.assertGreater(score.ch2_z, 3.5)

        # Include lag maximization for each wrong key. Its joint score should
        # still be centered with approximately unit scale under the null.
        null = [
            score_extracted_features(features, cfg, f"regression-null-{i}").joint_z
            for i in range(512)
        ]
        self.assertLess(abs(np.mean(null)), 0.15)
        self.assertTrue(0.85 < np.std(null) < 1.15)
