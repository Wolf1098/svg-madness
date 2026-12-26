---
name: svg-vector-cleanup
description: General-purpose pure-SVG cleanup workflow for triangle soups, overlapping meshes, stacked color layers, embedded rasters, and large multi-thousand-shape documents. Never rasterizes.
---

# SVG Vector Cleanup & Mesh Dissolve Workflow

Use this companion workflow (via `python -m svg_madness.cleanup_mcp_server` or `svg_madness.SVGEditor`) when working on large, noisy, auto-traced, or mesh-projected SVGs strictly in vector XML/geometry.

## Tools (`svg-vector-cleanup` MCP)

1. **`svg_query_shapes`** — Never dump thousands of raw paths into context. Query shapes filtered by `tag`, `fill`, `kind`, `group_id`, or `min_area`/`max_area` (`sort_by`, `limit`, `offset`) and inspect the compact `fill_layers` summary (`similar_color_ramp_pairs` + `duplicate_geometry_groups`).
2. **`svg_dissolve_meshes`** — Collapse triangle-soup or overlapping polygon layers into unified closed 2D rings (holes preserved) using planar DCEL union, dropping edge-on vertical wall slivers (`min_thickness`) and optionally splitting components into clean `<rect>` primitives and `<path fill-rule="evenodd">` elements (`split_and_classify`).
3. **`svg_sanitize_layers`** — Batch-strip embedded `<image>` elements (`strip_images`), remove duplicate stacked geometry layers (`dedupe_layers`), prune out-of-viewBox outliers (`remove_out_of_viewbox`), or prune by `tag`/`fill`/area filter.

## Pure-SVG Verification Rule

Verify every cleanup and edit deterministically with `svg_validate_geometry` and `svg_query_shapes` / vector probing (`point_in_path`, `subpath_signed_area`, `intersect_paths`) — never convert SVGs to PNG or rasterize for inspection.
