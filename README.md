# RenderMark

**Preserving Provenance from LLM-Generated Code to Video**

[Project Page](https://reckl4ss.github.io/rendermark-page/) · [Paper (PDF)](paper/RenderMark.pdf) · [Cross-Engine 1080p Suite](frontier10/) · [Videos & Figure Assets (Release)](https://github.com/Reckl4ss/rendermark-page/releases/tag/frontier-10-pack) · [Reproducibility Map](docs/REPRODUCE_MAP.md) · [Frozen Results](results/)

RenderMark is a training-free, render-time watermarking framework for code-rendered video. During rendering (HTML/SVG/JS via Playwright or vector scenes via Manim/Cairo), RenderMark assigns foreground objects by identity to two area-balanced groups and shifts their paint colors in opposite directions with a keyed periodic 32-bit packet, leaving constant-color backdrops untouched. When foreground coverage is too low—or for external 3D engines without an object-paint hook such as Blender and Three.js—an automatic router falls back to a frame-wide carrier. At verification time, a blind two-branch split-pilot detector recovers the 32-bit identifier from the exported video and the secret key alone, without access to source code, clean videos, or object masks. `RenderMark+Sync` further recovers playback-speed changes via blind 1D period search.

## Benchmark Summary

The primary benchmark consists of 30 code-rendered scenes at `1280×720 @ 30 fps`: 16 HTML/SVG/JS scenes generated from VibeVideoBench stories (8 GLM, 8 Qwen) and 14 Manim scenes (18 object-routed, 12 global-routed). A clip counts as **verified** only when all 32 bits match and the blind score strictly exceeds the frozen 1%-FPR wrong-key cutoff (`z > 2.26622680921`). We also evaluate 10 cross-engine `1920×1080` scenes (`frontier10/`: 6 Blender EEVEE 3D, 3 Three.js WebGL PBR+GLSL, 1 Manim/Cairo) at the same frozen cutoff without recalibration.

| Evaluation | Headline Result |
| --- | --- |
| Flat-region purity & calibration | Lower `FlatVar` than both VideoSeal and PixelSeal on **28/29** eligible scenes (two-sided sign test, *p* = 1.12 × 10⁻⁷), with **24/29** exact zeros. Leave-one-story-out calibration across **24** story groups preserved fixed-scale counts (**28/28**), with **208/21,000** wrong-key positives (0.99%) and **0/30** clean positives. |
| Object-access ablation (2×2) | On 8 object-routed scenes (clock pilots off), opposed object modulation raised clock-matched PSNR by **+6.18 dB**, cut backdrop temporal color shift (`BG dtLab`) by **95.1%**, and lifted 9-frame global deflicker verification from **1/8 to 7/8**. |
| Blind speed synchronization | At 1.05× speed, fixed-speed, 4,095-draw, and 32,768-draw symmetric search verified **0/30, 13/30, and 27/30** clips. On three unseen speeds (0.95×, 1.03×, 1.08×), `RenderMark+Sync` verified **28, 26, and 23** clips (**77/90** unseen; **104/120** across all four speeds; **0/30** clean positives). |
| CUDA sync acceleration | Warm single-key speed search and decoding on cached traces averaged **0.71 s/clip** across 30 clips on an RTX 4090 D (**41.79×** vs. 29.64 s CPU; **38.97×** on 6 matched clips) with zero score drift across all 48 audited winners. |
| 11-attack removal stress test | **30 scenes × 11 attacks × 7 methods = 2,310 clips.** Verified out of 330: RenderMark **291** (318 detected), RM-Global **295** (327 detected), TrustMark-Q **226**, PixelSeal **207**, VideoSeal **110**, DWT-DCT-SVD **50**, RivaGAN **4**. RenderMark verified **29/30** under Real-ESRGAN (≤2/30 for post-hoc baselines) and **28/30** under picture-in-picture (RM-Global 20/30). |
| Cross-engine 1080p suite (`frontier10/`) | **10 scenes × 8 conditions = 80 clips** at the frozen cutoff: **80/80** detected (**100.0%**), **77/80** exact 32/32 verified (**96.2%**), **1/50** wrong-key positives, **47.07 dB** mean clock-matched PSNR. |
| End-to-end rendering overhead | Six paired scenes (1,155 frames on Apple M4) took **33.92 s** marked vs. **26.01 s** clean (**+6.85 ms/frame** including coverage routing). |

**Known limitations**: Because RenderMark carries its signal along time and places 56 of 64 payload symbols on chrominance, 5-frame per-pixel temporal smoothing reduces 720p verification to **1/30** and low-bitrate HEVC CRF 30 reduces it to **13/30** (25/30 detected). In a separate adapted 720p UnMarker evaluation (6 scenes), RenderMark verified **3/6**. See the [Reproducibility Map](docs/REPRODUCE_MAP.md) and the paper for full experimental protocols and limitations.

## Quickstart

### 1. Offline Verification of Frozen Benchmark Results
Using only the Python 3.9+ standard library, verify all 21 frozen SHA-256-checked JSON files and recompute the headline benchmark metrics:

```sh
python3 experiments/verify_results.py
```

### 2. Render and Blind-Decode a Demo Video
Requires NumPy, SciPy, Pillow, Playwright with Chromium, FFmpeg (`libx264rgb`), and FFprobe:

```sh
export RENDERMARK_KEY=demo-key
python -m rendermark render samples/html/static_chart_demo.html outputs_demo/chart.mp4 --payload 1234abcd
python -m rendermark decode outputs_demo/chart.mp4
```

### 3. Run Unit Tests
Tests additionally require `libx264` and `libvmaf`. Four Manim/Cairo integration tests are skipped unless Manim Community is installed in the active environment:

```sh
export PYTHONPATH=.:experiments
python -m unittest discover -s tests -p "test_*.py"
```

## Repository Structure

- `rendermark/` — Core packet codec, HTML/SVG and Manim render-time modulators, coverage router, blind two-branch extractor, and CPU/CUDA speed-sync detector.
- `frontier10/` — Source code and frozen results for the 10-scene `1080p` cross-engine suite (Blender EEVEE, Three.js WebGL, Manim/Cairo) plus the HTML/SVG visual-purity specimen.
- `experiments/` — Benchmark, ablation, speed-search, stress-test, and offline verification drivers.
- `results/` — 21 frozen JSON records with SHA-256 manifests (`results/SHA256SUMS`).
- `samples/` — Minimal HTML and Manim example inputs for the CLI quickstart.
- `tests/` — Unit and integration tests.
- `docs/REPRODUCE_MAP.md` — Detailed mapping from paper tables to frozen JSON records and experiment drivers.
- `paper/RenderMark.pdf` — Preprint manuscript.

## Citation

If you find RenderMark useful in your research, please cite our preprint:

```bibtex
@article{rendermark2026,
  title   = {RenderMark: Preserving Provenance from LLM-Generated Code to Video},
  author  = {RenderMark Authors},
  year    = {2026},
  note    = {Preprint. Project page: https://reckl4ss.github.io/rendermark-page/}
}
```

## License

This project is released under the [MIT License](LICENSE).
