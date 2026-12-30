# Frontier-10 Multi-Engine 1080p Scene Suite

Pure-code scene sources and frozen evaluation tables for the 10-scene `1920×1080 @ 30 fps` (`320 frames = 10.67 s = 2P`) cross-engine generalization suite reported in Section 5.5 and Table 5 of the paper, plus the bright HTML/SVG visual-purity specimen used in Fig. 1 and Fig. 3.

- **Rendered 1080p MP4s & uncompressed paper PNGs (GitHub Release)**:
  [Release `frontier-10-pack`](https://github.com/Reckl4ss/rendermark-page/releases/tag/frontier-10-pack)
- **Frozen metrics & LaTeX table**: [`results/frontier10_benchmark.json`](results/frontier10_benchmark.json), [`results/frontier10_table.csv`](results/frontier10_table.csv), [`results/frontier10_table.tex`](results/frontier10_table.tex)

## Scene Roster

| # | Directory | Scene | Engine | Route Mode | PSNR (dB) | Detected | Exact 32/32 | Wrong Keys |
|---|---|---|---|---|---:|---|---|---|
| 01 | `scenes/01_concept_launch/` | Concept Launch | Blender EEVEE 3D | `global_adaptive` | 47.93 | 8/8 | 8/8 | 0/5 |
| 02 | `scenes/02_sky_run/` | Sky Run | Blender EEVEE 3D | `global_adaptive` | 45.64 | 8/8 | 8/8 | 0/5 |
| 03 | `scenes/03_marble_machine/` | Marble Machine | Blender EEVEE 3D | `global_adaptive` | 45.65 | 8/8 | 8/8 | 0/5 |
| 04 | `scenes/04_optical_calibre/` | Optical Calibre | Blender EEVEE 3D | `global_adaptive` | 48.72 | 8/8 | 7/8 (`PiP 18/32`) | 0/5 |
| 05 | `scenes/05_stormwake/` | Stormwake | Three.js WebGL PBR+GLSL | `global_adaptive` | 47.90 | 8/8 | 7/8 (`PiP 28/32`) | 0/5 |
| 06 | `scenes/06_aerovane/` | Aerovane | Three.js WebGL PBR+GLSL | `global_adaptive` | 45.70 | 8/8 | 8/8 | 0/5 |
| 07 | `scenes/07_solaris_pavilion/` | Solaris Pavilion | Three.js WebGL PBR+GLSL | `global_adaptive` | 45.61 | 8/8 | 7/8 (`PiP 14/32`) | 0/5 |
| 08 | `scenes/08_lumina_prism/` | Lumina Prism | Blender EEVEE 3D | `global_adaptive` | 45.66 | 8/8 | 8/8 | 0/5 |
| 09 | `scenes/09_letter_atelier/` | Letter Atelier | Blender EEVEE 3D | `global_adaptive` | 45.70 | 8/8 | 8/8 | 0/5 |
| 10 | `scenes/10_spectral_flow/` | Spectral Flow | Manim / Cairo | `object_zero_mean` | 52.17 | 8/8 | 8/8 | 1/5 |
| — | `scenes/fig1_atlas_html/` | Bright Editorial Specimen (Fig. 1 / Fig. 3) | HTML / SVG | `object_zero_mean` | 51.83 | — | — | — |

Shared Blender EEVEE helpers live in [`shared/world_kit.py`](shared/world_kit.py) and [`shared/tablet_world_kit.py`](shared/tablet_world_kit.py).

## Summary (Frozen 1%-FPR Cutoff `z > 2.26622680921`)

- **Blind detection**: `80 / 80` (`100.0%`) across 10 scenes × 8 conditions (`Export CRF17`, `H.264 CRF28`, `HEVC CRF30`, `HQDN3D`, `5-frame Deflicker`, `Rotation 180°`, `Crop 480p`, `Picture-in-picture`)
- **Exact 32/32-bit recovery**: `77 / 80` (`96.2%`)
- **Wrong-key false positives**: `1 / 50` (`2.0%`)
- **Clock-matched PSNR**: `47.07 dB` mean (`45.61–52.17 dB`)
