# RenderMark

**Render-time provenance for code-generated video** · ACL 2027 research draft

[Read the draft](paper/RenderMark_ACL2027_Draft_v2.pdf) · [Trace the evidence](docs/REPRODUCE_MAP.md) · [Browse the results](results/)

A chart may begin as HTML or Manim, but viewers usually receive only a video. RenderMark embeds a keyed 32-bit identifier while the renderer still knows which shapes belong to the foreground. The decoder needs only the video and the key.

**RenderMark** assigns opposing color shifts to balanced groups of foreground objects. Their shifts largely cancel in the frame average, which helps the signal survive global deflickering. Where foreground coverage is insufficient, the renderer falls back to brightness-adaptive global modulation. **RenderMark-Global** (RM-Global) uses this global policy throughout. **RenderMark+Sync** adds a blind one-dimensional playback-speed search at decoding time.

## Check the evidence

Run this command from the repository root with Python. It checks the release hashes and recomputes the headline comparisons from the frozen JSON files using only the standard library.

```sh
python3 experiments/verify_results.py
```

**Verified recovery** requires both an exact payload match and a detection score strictly above the calibrated cutoff. A detector may fire even when some payload bits are wrong.

| Research question | Result |
| --- | --- |
| **RQ1 · Visual purity and redistribution** | RenderMark had lower flat-region variance (FlatVar) than both VideoSeal and PixelSeal on **28/29** eligible scenes. It reached exact zero on **24/29**, versus **0/29** for each baseline. After cropping, resizing to 480p and color adjustment, verified recovery was **25/30**, **3/30** and **23/30**, respectively. |
| **RQ2 · Value of object access** | In a 2 × 2 ablation on 8 shared scenes with clock modulation off, replacing global shifts with balanced object modulation raised PSNR by **6.18 dB** against a clock-matched reference and **5.95 dB** against the nominal reference. Background temporal color change (BG dtLab) fell **95.1%**, from **0.6384** to **0.0311**. Global-deflicker recovery rose from **1/8** to **7/8**. |
| **RQ3 · Blind speed synchronization** | At **1.05×**, verified recovery rose from **0/30** at fixed speed to **13/30** with 4,095 object null draws and **27/30 (90.0%)** with 32,768 draws per branch. The symmetric setting yielded **0/30** fixed-key positives on clean clips. |
| **RQ4 · Removal stress test** | Across 6 scenes and 11 attacks, RenderMark detected **66/66** and verified **61/66**. RM-Global verified **60/66**, TrustMark-Q **47/66**, PixelSeal **44/66**, VideoSeal **30/66**, DWT-DCT-SVD **9/66** and RivaGAN **2/66**. |

The main benchmark covers 16 LLM-generated HTML scenes (8 GLM and 8 Qwen) and 14 Manim scenes. RenderMark+Sync verified **7/8 GLM**, **7/8 Qwen** and **13/14 Manim** clips at 1.05×. On the smaller held-out speed tests, recovery was **6/6 at 0.95×**, **6/6 at 1.03×** and **5/6 at 1.08×**.

## Where the results apply

- **Temporal editing matters.** Global deflickering preserved verification on all **18/18** object-routed clips (**18/30** overall). Local temporal smoothing reduced recovery to **1/30**.
- **The stress test uses a subset.** Both RenderMark variants verified **6/6** under Real-ESRGAN and **6/6** under 180° rotation. The five pixel baselines ranged from **0–2/6** and **0–3/6**, respectively. RivaGAN and DWT-DCT-SVD detection uses the registered payload.
- **Attack implementations differ.** Spectral-LPIPS is a spectral and bilateral filtering proxy. The paper's SD-VAE clips were generated on a cloud RTX 4090 D.
- **Timing covers different work.** RenderMark's **0.00072 ms/frame** measures packet scheduling alone. Rendering, route probing and paint edits are excluded. Post-hoc encoders time frame encoding.

## Code and tests

The [core package](rendermark/) implements rendering hooks, packet coding and blind extraction. [Experiments](experiments/) contains the evaluation drivers. [Samples](samples/) includes HTML, Manim and stress examples. The [CUDA runner](scripts/cloud_sd_vae_runner.py) has separate [dependencies](scripts/requirements.txt).

Run the tests with NumPy, SciPy, Pillow, Playwright with Chromium, and FFmpeg with FFprobe, libx264 and libvmaf available. Use a separate Manim Community environment named `.venv_manim` for Cairo integration.

```sh
export PYTHONPATH=.:experiments
python -m unittest discover -s tests -p 'test_*.py' -v
.venv_manim/bin/python -m unittest tests/test_manim_hook_v5.py -v
```

The repository includes numerical results and example inputs. Re-rendering the paper corpus requires external benchmark assets, RGB masters and model weights. The [reproduction map](docs/REPRODUCE_MAP.md) identifies these dependencies and explains the path normalization in the release.
