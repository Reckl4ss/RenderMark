# RenderMark

**Render-time provenance for code-generated video · ACL 2027 draft v3**

[Paper (PDF)](paper/RenderMark_ACL2027_Draft_v3.pdf) · [LaTeX source](paper/acl2027_v3.tex) · [Reproduction map](docs/REPRODUCE_MAP.md) · [Frozen results](results/)

RenderMark embeds a keyed 32-bit identifier while rendering HTML or Manim scenes. It gives two groups of foreground objects opposing color shifts. Where foreground coverage is too low, it modulates the whole frame. The blind receiver reads the distributed video using the key. RenderMark+Sync also searches for playback-speed changes.

## Results

The benchmark contains 16 generated HTML scenes (8 GLM and 8 Qwen) and 14 Manim scenes. Verified recovery requires all 32 bits correct and a score strictly above the calibrated threshold.

| Experiment | Finding |
| --- | --- |
| Visual purity and calibration | RenderMark had lower flat-region variance than both neural baselines on **28/29** eligible scenes (two-sided p = 1.12 × 10⁻⁷), with **24/29** exact zeros. Leaving out each of **24 story groups** preserved **28/28** fixed-scale counts. RenderMark produced 208/21,000 wrong-key positives and 0/30 clean positives. |
| Object access | In the eight-scene 2 × 2 ablation with clock modulation off, object modulation raised clock-matched PSNR by **6.18 dB**, reduced background temporal color change by **95.1%** and raised deflicker recovery from **1/8 to 7/8**. |
| Blind synchronization | At 1.05×, fixed speed, asymmetric search and symmetric search verified **0/30, 13/30 and 27/30**. Across all 30 scenes, unseen speeds 0.95×, 1.03× and 1.08× yielded **28, 26 and 23** recoveries, totaling **77/90** unseen and **104/120** overall. Clean positives were **0/30**. |
| CUDA timing | Warm single-key search and decoding on cached traces averaged **0.71 s/clip** over 30 clips (41.79× against 29.64 s CPU). The six matched clips averaged 0.76 s (38.97×). All 48 audited winners agreed with zero score drift. |
| Removal stress | **30 scenes × 11 attacks × 7 methods = 2,310 pairs.** Verified out of 330 per method were RenderMark **291**, RM-Global **295**, TrustMark-Q 226, PixelSeal 207, VideoSeal 110, DWT-DCT-SVD 50 and RivaGAN 4. RenderMark retained 29/30 under Real-ESRGAN and 28/30 under picture-in-picture (RM-Global 20/30). |
| End-to-end rendering | Six paired scenes (1,155 frames) took **33.92 s** marked and **26.01 s** clean, or **+6.85 ms/frame** including route selection. |

Local temporal smoothing reduced recovery to 1/30. The separate adapted 720p UnMarker experiment verified 3/6 for RenderMark. The eleven-attack matrix uses a Spectral-LPIPS proxy for this attack family. See the [protocol notes](docs/REPRODUCE_MAP.md) for calibration, dependencies and limits.

## Quickstart

From the repository root, Python 3.9+ can verify all 21 files and recompute the main results using only the standard library.

```sh
python3 experiments/verify_results.py
```

For the [core CLI](rendermark/__main__.py), use an environment with NumPy, SciPy, Pillow, Playwright with Chromium, FFmpeg with libx264rgb, and FFprobe. This six-second example uses a public demonstration key and the fixed-speed receiver. Compare the displayed payload with the input. The score alone does not establish ownership.

```sh
export RENDERMARK_KEY=demo-key
python -m rendermark render samples/html/static_chart_demo.html outputs_demo/chart.mp4 --payload 1234abcd
python -m rendermark decode outputs_demo/chart.mp4
```

Tests also use libx264 and libvmaf. The main environment skips four Cairo integration tests. Run them separately with Manim Community in an environment named `.venv_manim`. Tectonic builds the paper from the supplied figures and bibliography.

```sh
export PYTHONPATH=.:experiments
python -m unittest discover -s tests -p 'test_*.py'
.venv_manim/bin/python -m unittest tests/test_manim_hook_v5.py
(cd paper && tectonic -C acl2027_v3.tex)
```

The build uses locally cached TeX resources and writes `paper/acl2027_v3.pdf`. Full experiment replay requires external video masters, model weights and renderer environments. The [reproduction map](docs/REPRODUCE_MAP.md) separates these steps from the offline checks.
