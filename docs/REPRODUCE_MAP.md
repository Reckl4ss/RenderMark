# Reproducing the ACL 2027 results

Run `python3 experiments/verify_results.py` from the repository root. The [verification script](../experiments/verify_results.py) checks every released JSON against [SHA256SUMS](../results/SHA256SUMS) and recomputes the main comparisons. It reads the recorded scores and frozen thresholds without loading a renderer, model or video.

In the records, `unified` denotes RenderMark and `legacy` denotes RenderMark-Global (RM-Global). The encoder route is a property of the scene. The winning decoder branch can change with the attack. Keep those fields separate when grouping clips.

## Tables

| Paper item | Evidence and calculation |
| --- | --- |
| **Table 1 · RQ1** | In the [matched benchmark](../results/benchmark_30scene/p0_fairness_v8.json), start at `scenes[].quality`. Compare `flat_var_mean` within scene, omitting missing measurements and retaining real zeros. Of 29 eligible scenes, 28 favor RenderMark over both neural baselines and 24 have exactly zero RenderMark variance. Use `groups.all.attacks` for the full 30-scene denominator and `groups.object_zero_mean` for the 18 object-routed scenes. |
| **Table 2 · RQ2** | In the same file, `factorial.scenes` contains the 8 paired scenes. Hold the clock off and subtract `global_ch1_off` from `object_ch1_off`. Mean PSNR rises by 6.18 dB under `quality.clock_matched` and 5.95 dB under `quality.nominal`. BG dtLab falls from 0.6384 to 0.0311 (95.1%). Use the pooled `factorial.wrong_key_calibration.unified` cutoff for the 1/8 to 7/8 deflicker comparison. The contrast includes the full color policy, including its amplitude settings. |
| **Table 3 · RQ3** | Compare the fixed-speed `crf28_speed_105` row in Table 1's source with [asymmetric calibration](../results/speed_sync/speed_search_results_v9.json) and [symmetric calibration](../results/speed_sync/speed_search_results_v9b.json). Select RenderMark records at 1.05×. Both searches decode 27/30 exactly. Increasing the object null bank from 4,095 to 32,768 changes verification from 13/30 to 27/30. Group by `scene` prefix for GLM and Qwen, then join the remaining identifiers to the Manim catalog. Use `clean` for fixed-key false positives and `true_speed` for the held-out ratios. |
| **Table 4 · RQ4** | Group [stress records](../results/stress_test/killer_results_v9.json) by method and exclude `native`. The 6 scenes × 11 attacks yield 66 pairs per method. Count `detected` and `verified_exact` separately. RenderMark detects 66/66 and verifies 61/66. For Real-ESRGAN and rotation, average `post_ecc_bit_accuracy` within attack for the table and count verified clips for the scorecards. Use `quality` for native FlatVar and latency. |

A verified result requires `exact` and `round(score, 12) > threshold`. Ties fail. Thresholds are fitted to wrong-key scores within each protocol. The fixed-key clean count is a separate observation. Repeated attacks on one scene share content, so the scene–attack pairs are dependent.

## Figures

Figures follow their order in the manuscript. The [paper directory](../paper/) holds the typeset panels. Numerical records identify clips and outcomes. Reconstructing frame crops and residual images also requires the corresponding RGB masters and attacked videos.

| Figure | How to trace the panel |
| --- | --- |
| **1 · Visual purity** | Join the matched benchmark's `scenes` with stress-test `quality` by scene and method. Use the GLM shots `vvb_D0088/shot_03` and `vvb_W0052/shot_02` and the Manim scene `black_pythagorean_proof`. The `clean` and `marked` hashes identify the source videos. Compare aligned RGB frames and absolute residuals. |
| **2 · Pipeline and ablation** | Follow the renderer and route selection in [hybrid extraction and routing](../rendermark/hybrid_v7.py), [packet construction](../rendermark/packet.py) and [coding](../rendermark/codec.py). The ablation panel uses the nominal clean reference. Table 2 uses the clock-matched reference. |
| **3 · Attack matrix, speed and latency** | Read `summary[attack][method].verified_exact` from the stress results. Join the speed conditions from Table 3. Average `schedule_ms_per_frame` for RenderMark (0.00072 ms/frame) and `ms_per_frame` for pixel encoders. Scheduling excludes renderer work and cannot establish end-to-end speedup. |
| **4 · Specialist attacks** | For the bright GLM shot and the Pythagorean scene, use the clean reference in `quality` and the attacked RenderMark `input` in `records`. Read `psnr_db` per attack. Each badge represents a full-clip outcome for that method. A single displayed frame cannot determine verification. |

## Appendices

- **A · Benchmark and calibration.** Use the matched benchmark's `protocol`, `calibration`, `groups` and `factorial`. For the separate 269-clip fixed-key check use [clean rows and audit](../results/benchmark_30scene/robustness_v7.json), which give 0/269 above 2.33. [Visual measurements](../results/benchmark_30scene/visual_metrics_v7.json) and [stride diagnostics](../results/benchmark_30scene/stride_diagnostic_v7.json) provide supporting measurements. The [perceptual](../results/clean_audit/perceptual_results_v4.json) and [Manim](../results/clean_audit/manim_eval_v5.json) checks use distinct protocols. Keep them separate from the matched benchmark.
- **B · Synchronization.** Inspect `protocol`, `calibration`, `records` and `clean` in the speed files. Compare [initial timing](../results/speed_sync/single_key_timing_v9.json) and [symmetric timing](../results/speed_sync/single_key_timing_v9b.json) for single-key costs. The [input inventory](../results/speed_sync/v9_sha256.json) fingerprints the original working files, including intermediate traces outside this release.
- **C · Stress protocol.** Use `protocol`, `calibration`, `clean`, `independent_checks` and `mp4` alongside the [model manifest](../results/stress_test/download_manifest_v9.json), [BM3D timing](../results/stress_test/bm3d_benchmark_v9.json) and [RivaGAN numerical check](../results/stress_test/riva_check_v9.json). The `unmarker_wash_crf28` label denotes a Spectral-LPIPS proxy. RivaGAN and DWT-DCT-SVD use registered-payload detection. The manuscript and [CUDA runner](../scripts/cloud_sd_vae_runner.py) document the cloud RTX 4090 D setup for SD-VAE.

## Re-running the experiments

The verification command above is self-contained. A full replay also requires the original VibeVideoBench shot index and assets, frozen clean and marked masters, render metadata, model checkpoints, and the original software environments. [Sample inputs](../samples/) illustrate the supported renderers and do not replace those assets.

Run drivers from the root with `export PYTHONPATH=.:experiments`. Inspect each entry point with `--help` before starting a phase. Generated outputs are separate from `results/`.

1. **Prepare the benchmark.** [Scene and video helpers](../experiments/benchmark_io.py) read `data/vibevideobench-probe2-assets/shots_index.csv`. The [scene catalog](../experiments/run_stage7_full_v7.py) resolves the external HTML and Manim masters through `PROBE2` and `MANIM`. Use its render, scoring and audit phases, followed by the [visual suite](../experiments/eval_visual_suite_v7.py).
2. **Match payloads.** Run the [benchmark driver](../experiments/run_p0_fairness_v8.py) with phases `neural`, `rendermark`, `factor-render`, `factor-score`, `visual` and `factor-visual`. Run [attack-strength measurement](../experiments/measure_attack_strength_v8.py) before `summarize`. Manim rendering runs serially. The neural and visual phases require their own model environment and cached weights.
3. **Search speed.** Run the [initial search](../experiments/run_speed_search_v9.py) first. The symmetric driver in [experiments](../experiments/) reuses its trace cache, validates input hashes and evaluates the larger object null bank. Identify it by the `run_speed_search_*` filename and the `--phase` choices `all`, `score`, `benchmark` and `report`.
4. **Evaluate removal.** The [pilot](../experiments/run_stage9_pilot_v9.py) prepares control clips. The [stress driver](../experiments/run_stage9_killer_v9.py) uses those clips, neural weights in `ckpts/` and specialist weights in `ckpts_v9/`. Local model paths target Apple MPS. For the paper's CUDA regeneration, supply the separate runner with a directory containing `manifest.json`, `masters/` and `ckpts/`. The runner writes clips and metadata to `out/`.

## File integrity

[Release checksums](../results/SHA256SUMS) cover all 15 JSON files. Twelve retain their original bytes. In the matched benchmark, BM3D timing and download manifest, machine-specific path prefixes were replaced with repository-relative paths or a home-cache shorthand. Numeric values and embedded provenance hashes are unchanged. [Original checksums](../results/ORIGINAL_SHA256SUMS) identify the pre-normalization files referenced by upstream records. Use the release checksums to validate this copy.
