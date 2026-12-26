# SVG Tools - SVG Madness -  Agent Rules

Use the `svg-madness` MCP server for geometric analysis, relations, transforms, boolean ops, and precision edits.

Use the `svg-vector-cleanup` MCP server for traced/noisy path cleanup, simplification, and node reduction.

Prefer MCP tools over inventing SVG path math by hand. Load the matching skill (`svg-geometric-reasoning` or `svg-vector-cleanup`) when the task is primarily analysis/edit vs cleanup.

## SVG Geometric Reasoning

- Treat every SVG strictly as structured XML + deterministic computational geometry (via `svg-madness` MCP tools).
- Never rasterize SVGs to PNG or rely on rendered images to understand, clean, or verify SVG geometry.

## SVG Vector Cleanup

- Never rasterize SVGs to PNG during cleanup or validation.
- Use `svg_query_shapes` for paginated/fill-grouped inspection on large SVGs, `svg_dissolve_meshes` for triangle/polygon soup flattening, and `svg_sanitize_layers` for embedded image/duplicate/viewBox pruning.