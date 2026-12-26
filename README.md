# svg-madness

**SVG-native geometric reasoning, spatial analysis, and precision editing engine in zero-dependency Python.**

Instead of treating SVGs as images that must be rasterized to be understood, `svg-madness` treats every SVG as structured XML + exact computational geometry:

1. **Parse Paths & Primitives**: Full SVG path grammar (`M`, `L`, `H`, `V`, `C`, `S`, `Q`, `T`, `A`, `Z`, relative & absolute, compact arc flags) plus `<rect>`, `<circle>`, `<ellipse>`, `<line>`, `<polyline>`, `<polygon>`.
2. **Resolve Coordinate Systems**: Nested `<g transform="...">`, `<svg viewBox>` + `preserveAspectRatio`, `<use href="#...">` / `<symbol>`, and affine matrix decomposition.
3. **Exact Computational Geometry**: Gauss-Legendre arc lengths, analytical tight bounding boxes (solving $B'(t)=0$ for Béziers & elliptical arcs), Green's theorem area & centroids, corner angles, signed curvature $\kappa(t)$, point-in-path winding, and analytical/subdivision intersections.
4. **Deterministic Shape Recognition**: Rotation-invariant recognition of `square`, `rectangle`, `rounded_rectangle`, `triangle` subtypes, `rhombus`, `parallelogram`, `trapezoid`, `regular_polygon`, `star_polygon`, `circle` (both arc & 4-cubic-Bézier), `ellipse`, `annulus`, and `compound_path`.
5. **Spatial Relationships & Composition**: Containment trees, overlap/touching/disjoint topology, multi-axis alignments, bilateral & rotational symmetry detection, repeated-shape detection, and connected composition assemblies.
6. **Direct Mathematical Editing**: World-space `translate`, `scale`, `rotate`, `mirror`, `resize`, `align`, `place_relative`, `flatten_transforms`, and `convert_to_path` without rasterizing.
7. **AI-Ready Interfaces**: CLI (`svg-madness`), stdio MCP servers (`svg-madness-mcp`, `svg-cleanup-mcp`), and agent skills + plugin under `plugins/svg-tools/`.

## Quickstart

```bash
# Run tests
PYTHONPATH=src python -m unittest discover -s tests -v

# Analyze a raw path string
PYTHONPATH=src python -m svg_madness path "M 10 10 H 110 V 110 H 10 Z"

# Inspect a full SVG document
PYTHONPATH=src python -m svg_madness inspect drawing.svg
PYTHONPATH=src python -m svg_madness inspect drawing.svg --json

# Edit geometry mathematically
PYTHONPATH=src python -m svg_madness edit drawing.svg -o out.svg --rotate sq 45 center --flatten

# Start the stdio MCP server
PYTHONPATH=src python -m svg_madness.mcp_server
```


## Install

```bash
pip install svg-madness
# or one-shot without installing into your env:
uvx --from svg-madness svg-madness --help