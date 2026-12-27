---
name: svg-geometric-reasoning
description: SVG-native geometric reasoning workflow. Treats SVGs strictly as structured XML + exact computational geometry without rasterization.
---

# SVG-Native Geometric Reasoning Workflow

When inspecting, reasoning about, validating, or editing an SVG, **always treat the SVG strictly as structured geometric data** — never rasterize to PNGs or guess dimensions, containment, alignment, or path shapes when deterministic computational geometry gives exact answers.

## 1. Extract Structured Geometry First

Run `svg-madness` (CLI or MCP tools) on the SVG file or raw path `d` string:

```bash
python -m svg_madness inspect path/to/file.svg
python -m svg_madness inspect path/to/file.svg --json
python -m svg_madness path "M 10 10 H 110 V 110 H 10 Z"
```

## 2. Core MCP Tools (`svg-madness`)

Run over stdio via `python -m svg_madness.mcp_server`:
- `svg_inspect_document` — parse XML, resolve nested `<g transform>`, `viewBox`, `<use>`, CSS rules, classify shapes, and optionally analyze relations/symmetry.
- `svg_analyze_path` — classify a single `d` string and measure length, area, tight bbox, corners, curvature, and self-intersections.
- `svg_measure_pair` — exact topological containment, overlap area, IoU, intersections, alignment, and concentricity between two shapes.
- `svg_find_intersections` — exact segment/curve intersection coordinates across shapes.
- `svg_edit_geometry` — exact non-rasterized edits (`translate`, `scale`, `rotate`, `mirror`, `resize`, `align`, `place_relative`, `flatten_transforms`, `convert_to_path`, `boolean_combine`, `set_style`, `remove`, `strip_images`, `dedupe_layers`, `remove_out_of_viewbox`).
- `svg_validate_geometry` — audit self-intersections, thin slivers/AA fringes, dense traces, unflattened transforms, embedded `<image>` rasters, duplicate geometry layers, out-of-viewBox shapes, and occluding full-canvas layers.
- `svg_clean_traced` — single-pass Inkscape/Potrace cleanup with optional `target_ids`, `strip_images`, `dedupe`, and `max_split_parts` safety cap.
- `svg_recognize` — extensible pure-SVG vector OCR (`modes`: `symbols`, `barcodes`, `connectors`, `glyphs`, `fractals`, `polytopes`, `shading`) with paginated output.

For heavy mesh dissolving, large-file paginated querying, or layer sanitization, use the companion **`svg-vector-cleanup`** skill & MCP (`python -m svg_madness.cleanup_mcp_server`).
