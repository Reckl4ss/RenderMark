"""Integration and regression tests for RenderMark v3 (32-bit payload + arbitrary cyclic sync)."""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from rendermark.codec import derive_payload_bits
from rendermark.extractors import _extract_ch1_signal, rgb_to_luma
from rendermark.metrics import compute_flat_region_noise_variance
from rendermark.multibit_extractor import (
    _extract_ch1_from_rgb,
    detect_and_decode_multibit,
    extract_multibit_features,
    decode_extracted_features,
)
from rendermark.packet import (
    MultiBitPacketConfig,
    YCBCR_TO_RGB_DELTA,
    build_multibit_schedule,
)
from rendermark.renderer import decode_mp4_to_frames, render_html_shot_multibit


def _make_synthetic_rgb_video(
    delta_rgb: np.ndarray,
    h: int = 120,
    w: int = 160,
    base_rgb: tuple[int, int, int] = (140, 145, 155),
) -> np.ndarray:
    """Create a clean flat uint8 RGB video perturbed by per-frame delta_rgb."""
    n = len(delta_rgb)
    base = np.broadcast_to(np.array(base_rgb, dtype=np.float64), (n, h, w, 3)).copy()
    vid = np.clip(np.rint(base + delta_rgb[:, None, None, :]), 0, 255).astype(np.uint8)
    return vid


class MultiBitSyntheticTests(unittest.TestCase):
    def test_local_support_across_full_screen_opening_transition(self) -> None:
        cfg = MultiBitPacketConfig(key="v3-local-flash", duration_sec=6.0, enable_ch1=False)
        payload = derive_payload_bits("v3-local-flash-payload", 32)
        _, delta_rgb, _ = build_multibit_schedule(cfg, payload, watermarked=True)
        background = np.repeat(np.array([[140.0, 145, 155]]), cfg.num_frames, axis=0)
        background[:15] = np.linspace([210, 45, 70], background[15], 15, endpoint=False)
        clean = np.broadcast_to(np.rint(background)[:, None, None, :], (cfg.num_frames, 48, 64, 3))
        marked = np.rint(clean + delta_rgb[:, None, None, :]).astype(np.uint8)

        features = extract_multibit_features(marked, cfg.fps, cfg)
        self.assertTrue(features.chroma_active)
        self.assertFalse(np.all(features.ch2_valid[:15]))
        self.assertTrue(np.all(features.ch2_valid[20:]))
        result = decode_extracted_features(features, cfg, cfg.key)
        self.assertGreater(result.joint_z, 3.09)
        np.testing.assert_array_equal(result.decoded_bits, payload)

        clean_result = detect_and_decode_multibit(clean.astype(np.uint8), cfg.fps, cfg, cfg.key)
        self.assertLessEqual(clean_result.joint_z, 2.33)

    def test_rgb_rail_exclusion_keeps_unclipped_dark_carrier(self) -> None:
        cfg = MultiBitPacketConfig(key="v3-dark-rgb-rail", duration_sec=6.0, enable_ch1=False)
        payload = derive_payload_bits("v3-dark-rail-payload", 32)
        _, delta_rgb, _ = build_multibit_schedule(cfg, payload, watermarked=True)
        # The background's red channel clips despite its luma being far from black.
        video = _make_synthetic_rgb_video(delta_rgb, 48, 80, (0, 45, 84))
        patch = _make_synthetic_rgb_video(delta_rgb, 48, 20, (22, 45, 84))
        video[:, :, -20:] = patch
        mixed = extract_multibit_features(video, cfg.fps, cfg)
        reference = extract_multibit_features(patch, cfg.fps, cfg)
        for channel in ("y_res", "cb_res", "cr_res"):
            np.testing.assert_allclose(getattr(mixed, channel), getattr(reference, channel), atol=1e-10)
        result = decode_extracted_features(mixed, cfg, cfg.key)
        self.assertGreater(result.joint_z, 3.09)
        np.testing.assert_array_equal(result.decoded_bits, payload)

    def test_motion_batches_match_global_filter(self) -> None:
        frames = np.random.default_rng(21).integers(0, 256, (51, 21, 29, 3), dtype=np.uint8)
        for chip in (1, 2, 4):
            actual, valid = _extract_ch1_from_rgb(frames, chip)
            expected, expected_valid = _extract_ch1_signal(rgb_to_luma(frames), chip)
            np.testing.assert_allclose(actual, expected, atol=1e-12)
            np.testing.assert_array_equal(valid, expected_valid)

    def test_arbitrary_start_cyclic_phase_and_32bit_decode(self) -> None:
        cfg = MultiBitPacketConfig(key="v3-synth-key", duration_sec=12.0, fps=30)
        payload = derive_payload_bits("v3-msg-alpha", 32)
        _, delta_rgb, _ = build_multibit_schedule(cfg, payload, watermarked=True)
        full_vid = _make_synthetic_rgb_video(delta_rgb)

        # Test arbitrary start frames across packet boundaries
        for start_frame in (0, 17, 83, 159, 211):
            clip = full_vid[start_frame : start_frame + 160]
            res = detect_and_decode_multibit(clip, decoded_fps=30.0, cfg=cfg, test_key=cfg.key)
            self.assertEqual(res.best_phase, start_frame % cfg.packet_frames)
            self.assertGreater(res.joint_z, 3.8)
            np.testing.assert_array_equal(res.decoded_bits, payload)

    def test_sub_packet_4sec_clip_recovers_32bit_via_erasures(self) -> None:
        cfg = MultiBitPacketConfig(key="v3-short-clip", duration_sec=10.0, fps=30)
        payload = derive_payload_bits("v3-msg-short", 32)
        _, delta_rgb, _ = build_multibit_schedule(cfg, payload, watermarked=True)
        full_vid = _make_synthetic_rgb_video(delta_rgb)

        # 4.0s clip (120 frames = 75% of 160-frame packet) cut from arbitrary start frame 97
        clip = full_vid[97 : 97 + 120]
        res = detect_and_decode_multibit(clip, decoded_fps=30.0, cfg=cfg, test_key=cfg.key)
        self.assertEqual(res.best_phase, 97 % cfg.packet_frames)
        self.assertLess(res.observed_payload_slots, 64)
        bit_acc = float(np.mean(res.decoded_bits == payload))
        self.assertGreaterEqual(bit_acc, 0.96, f"Expected >=96% BitAcc on 4s clip, got {bit_acc:.3f}")

    def test_hue_rotation_recovery_and_32bit_decode(self) -> None:
        cfg = MultiBitPacketConfig(key="v3-hue-test", duration_sec=8.0, fps=30)
        payload = derive_payload_bits("v3-msg-hue", 32)
        _, delta_rgb, _ = build_multibit_schedule(cfg, payload, watermarked=True)

        # Rotate (Cb, Cr) by +28 degrees directly in YCbCr delta space
        theta = np.radians(28.0)
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        from rendermark.packet import RGB_TO_YCBCR_DELTA

        ycc = delta_rgb @ RGB_TO_YCBCR_DELTA.T
        ycc[:, 1:] = ycc[:, 1:] @ rot.T
        rot_rgb = ycc @ YCBCR_TO_RGB_DELTA.T

        vid = _make_synthetic_rgb_video(rot_rgb[45 : 45 + 165])
        res = detect_and_decode_multibit(vid, decoded_fps=30.0, cfg=cfg, test_key=cfg.key)
        self.assertEqual(res.best_phase, 45)
        self.assertAlmostEqual(res.estimated_hue_deg, 28.0, delta=10.0)
        np.testing.assert_array_equal(res.decoded_bits, payload)

    def test_grayscale_attack_preserves_1bit_presence(self) -> None:
        cfg = MultiBitPacketConfig(key="v3-gray-test", duration_sec=8.0, fps=30)
        payload = derive_payload_bits("v3-msg-gray", 32)
        _, delta_rgb, _ = build_multibit_schedule(cfg, payload, watermarked=True)
        vid = _make_synthetic_rgb_video(delta_rgb[31 : 31 + 170])
        # Convert to pure grayscale (R = G = B = Y)
        y = np.rint(0.299 * vid[..., 0] + 0.587 * vid[..., 1] + 0.114 * vid[..., 2]).astype(np.uint8)
        gray_vid = np.stack([y, y, y], axis=-1)

        res = detect_and_decode_multibit(gray_vid, decoded_fps=30.0, cfg=cfg, test_key=cfg.key)
        self.assertFalse(res.chroma_active)
        self.assertEqual(res.best_phase, 31)
        self.assertGreater(res.ch2_y_z, 3.0)

    def test_wrong_key_null_calibration_and_chance_bit_acc(self) -> None:
        cfg = MultiBitPacketConfig(key="v3-true-key", duration_sec=8.0, fps=30)
        payload = derive_payload_bits("v3-msg-null", 32)
        _, delta_rgb, _ = build_multibit_schedule(cfg, payload, watermarked=True)
        vid = _make_synthetic_rgb_video(delta_rgb[20 : 20 + 180])
        feat = extract_multibit_features(vid, 30.0, cfg)

        true_res = decode_extracted_features(feat, cfg, test_key=cfg.key)
        self.assertGreater(true_res.joint_z, 3.8)
        np.testing.assert_array_equal(true_res.decoded_bits, payload)

        wrong_zs = []
        wrong_accs = []
        for i in range(30):
            r = decode_extracted_features(feat, cfg, test_key=f"wrong-key-{i}")
            wrong_zs.append(r.joint_z)
            wrong_accs.append(float(np.mean(r.decoded_bits == payload)))

        self.assertLess(float(np.mean(wrong_zs)), 0.8)
        self.assertGreater(float(np.mean(wrong_accs)), 0.35)
        self.assertLess(float(np.mean(wrong_accs)), 0.65)

    def test_highlight_clipped_white_card_recovers_32bit(self) -> None:
        """95% clipped white backdrop + 5% mid-tone chart bars still recovers 32-bit payload."""
        cfg = MultiBitPacketConfig(key="v3-clip-key", duration_sec=8.0, fps=30)
        payload = derive_payload_bits("v3-msg-clip", 32)
        _, delta_rgb, _ = build_multibit_schedule(cfg, payload, watermarked=True)
        n = 180
        h, w = 120, 160
        base = np.full((n, h, w, 3), 248.0, dtype=np.float64)
        # Small 5% unclipped mid-tone chart bar region
        base[:, 30:55, 20:60, :] = np.array([70.0, 110.0, 165.0])
        # Simulate brightness=+0.04, contrast=1.08 highlight clipping (clips 248 -> 255 solid!)
        shifted = base + delta_rgb[:n, None, None, :]
        jittered = np.clip(np.rint((shifted - 128.0) * 1.08 + 128.0 + 10.2), 0, 255).astype(np.uint8)

        res = detect_and_decode_multibit(jittered, decoded_fps=30.0, cfg=cfg, test_key=cfg.key)
        self.assertGreater(res.joint_z, 3.8)
        self.assertEqual(res.best_phase, 0)
        np.testing.assert_array_equal(res.decoded_bits, payload)


class MultiBitEndToEndChromiumTests(unittest.TestCase):
    def test_end_to_end_canvas_render_and_attacks(self) -> None:
        """Render a 9.5s opaque moving <canvas> shot, apply FFmpeg attacks, verify 32-bit decode."""
        cfg = MultiBitPacketConfig(
            key="v3-e2e-canvas",
            duration_sec=9.5,
            fps=30,
            width=480,
            height=270,
        )
        payload = derive_payload_bits("v3-e2e-msg-42", 32)
        html = """<!doctype html>
        <body style="margin:0;overflow:hidden;background:#0f172a">
        <canvas id="c" width="480" height="270"></canvas>
        <script>
          const ctx = document.getElementById('c').getContext('2d');
          function draw(tMs) {
            const t = tMs / 1000.0;
            ctx.fillStyle = '#1e293b';
            ctx.fillRect(0, 0, 480, 270);
            ctx.fillStyle = '#38bdf8';
            const x = 60 + 300 * (0.5 + 0.45 * Math.sin(t * 2.3));
            ctx.fillRect(x, 95, 70, 70);
            requestAnimationFrame(draw);
          }
          requestAnimationFrame(draw);
        </script>
        </body>"""

        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            tmp_dir = Path(tmp)
            shot = tmp_dir / "canvas_v3.html"
            master = tmp_dir / "master.mp4"
            shot.write_text(html, encoding="utf-8")

            clean_frames = render_html_shot_multibit(shot, cfg, payload, watermarked=False)
            wm_frames = render_html_shot_multibit(shot, cfg, payload, watermarked=True, out_mp4=master)

            flat_var = compute_flat_region_noise_variance(clean_frames, wm_frames)
            self.assertLess(flat_var, 1e-4, f"Flat-region noise variance too high: {flat_var}")

            attacks = {
                "crf28": ["-c:v", "libx264", "-crf", "28", "-pix_fmt", "yuv420p"],
                "midclip_t27_58s": [
                    "-vf", "trim=start_frame=81:end_frame=255,setpts=PTS-STARTPTS",
                    "-c:v", "libx264", "-crf", "28", "-pix_fmt", "yuv420p",
                ],
                "midclip_odd65_fps15": [
                    "-vf", "trim=start_frame=65:end_frame=245,setpts=PTS-STARTPTS,fps=15",
                    "-c:v", "libx264", "-crf", "28", "-pix_fmt", "yuv420p",
                ],
                "crop_scale_hue25": [
                    "-vf", "crop=iw*0.9:ih*0.9:iw*0.05:ih*0.05,scale=-2:240,hue=h=25",
                    "-c:v", "libx264", "-crf", "28", "-pix_fmt", "yuv420p",
                ],
            }

            expected_phases = {
                "crf28": 0,
                "midclip_t27_58s": 81,
                "midclip_odd65_fps15": 65,
                "crop_scale_hue25": 0,
            }

            for name, ff_args in attacks.items():
                out_mp4 = tmp_dir / f"{name}.mp4"
                cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(master)] + ff_args + [str(out_mp4)]
                subprocess.run(cmd, check=True)
                dec, fps = decode_mp4_to_frames(out_mp4)
                res = detect_and_decode_multibit(dec, fps, cfg, test_key=cfg.key)
                bit_acc = float(np.mean(res.decoded_bits == payload))
                if name == "midclip_odd65_fps15":
                    # At 15fps starting on odd source frame 65, Ch1 spans straddling half-chips
                    # (cancelling dt), while Ch2's even-width chips map phases 64 and 65 to the
                    # exact same symbol template; thus 64 and 65 form an exact equivalence pair.
                    self.assertIn(
                        res.best_phase,
                        (64, 65),
                        f"{name} locked wrong phase: got {res.best_phase}, expected 64 or 65",
                    )
                else:
                    self.assertEqual(
                        res.best_phase,
                        expected_phases[name],
                        f"{name} locked wrong phase: got {res.best_phase}, expected {expected_phases[name]}",
                    )
                self.assertGreater(res.joint_z, 3.5, f"{name} failed presence z: {res.joint_z:.2f}")
                self.assertGreaterEqual(
                    bit_acc, 0.96, f"{name} failed 32-bit decode: BitAcc={bit_acc:.3f}, z={res.joint_z:.2f}"
                )


if __name__ == "__main__":
    unittest.main()
