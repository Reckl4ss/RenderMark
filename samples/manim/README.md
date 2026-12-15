# Manim scenes

These 14 original micro-lessons each run for 210 frames (7.0 seconds at 1280×720, 30 fps) on Manim Community's Cairo renderer. The scenes use Pango `Text`, Unicode math, and Manim geometry. All fonts, code, and drawing inputs are local. The catalog assigns the exact canvas color externally, so the same `construct()` runs in all capture variants.

| Scene | Bucket and canvas | Animation and provenance |
| --- | --- | --- |
| `black_pythagorean_proof` | Pure-Black `#000000` | Four right triangles rearrange to expose two smaller square areas. A visual-proof archetype from [TheoremExplainAgent / TheoremExplainBench](https://tiger-ai-lab.github.io/TheoremExplainAgent/). |
| `black_unit_circle_sine` | Pure-Black `#000000` | A radius sweeps the circle while its vertical projection traces one period. Inspired by `SineCurveUnitCircle` in the [Manim example gallery](https://docs.manim.community/en/stable/examples.html#sinecurveunitcircle). |
| `black_sorting_bars` | Pure-Black `#000000` | Insertion sort swaps adjacent bars and tracks the moving item. Original computer-science visualization. |
| `dark_gradient_descent` | Dark-Studio `#121826` | A ball takes four descending steps on a parabola with a tangent. Uses graph-and-tangent primitives from the [Manim example gallery](https://docs.manim.community/en/stable/examples.html). |
| `dark_matrix_transform` | Dark-Studio `#1A1E2E` | A shear and rotation move a grid, basis vectors, and a unit parallelogram. Inspired by [3Blue1Brown's linear transformations lesson](https://www.3blue1brown.com/lessons/linear-transformations/). |
| `dark_neural_forward` | Dark-Studio `#161B22` | Animated pulses traverse four layers of a small network. Inspired by the neural-network explainer format in the [MMMC benchmark](https://openreview.net/pdf?id=iuTUbkZO75#page=4). |
| `dark_graph_bfs` | Dark-Studio `#121826` | Directed edge pulses expand the frontier across three depths. Original computer-science visualization. |
| `light_binary_search` | Light-White `#FFFFFF` | Three pointers narrow the search over a sorted array. Original paper-slide visualization. |
| `light_data_barchart` | Light-White `#F7F9FC` | Four transit bars grow and reveal value labels. Inspired by the bar-chart primitives in the [Manim example gallery](https://docs.manim.community/en/stable/examples.html). |
| `light_polygon_morph` | Light-White `#F5EFE4` | A circle morphs into a square, triangle, and star as the area expression changes. Inspired by shape transformations in the [Manim example gallery](https://docs.manim.community/en/stable/examples.html). |
| `light_static_architecture` | Light-White `#FFFFFF` | A mostly static request-flow diagram with small pulses on three connectors. Original low-motion control. |
| `rich_fourier_epicycles` | Rich-Motion `#18112B` | Four signed-frequency circles trace a closed curve. Inspired by [3Blue1Brown's Fourier series animation](https://www.youtube.com/watch?v=r6sGWTCMz2k). |
| `rich_orbital_particles` | Rich-Motion `#191743` | Three analytic orbits carry contrasting moving tails across a seeded star field. Original geometry and physics-style illustration. |
| `rich_split_dashboard` | Rich-Motion `#1C2135` + `#F0F3FB` | A dark moving-average pseudocode panel advances alongside a light animated chart. Original two-panel tutorial layout. |

The cited materials informed subject and presentation choices. The benchmark assets are independent local implementations with their own geometry, timings, artwork, and text.
