"""Zero-dependency stdio MCP (Model Context Protocol) server for svg-madness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .cli import analyze_d_string
from .editor import SVGEditor
from .geometry import intersect_paths
from .parser import parse_svg
from .recognizers import list_recognizers, run_recognizers
from .relations import analyze_pair, should_analyze_relations
from .report import build_scene_report, format_report_summary, validate_document

_TOOLS: list[dict[str, Any]] = [
    {
        "name": "svg_inspect_document",
        "description": "Parse an SVG XML document (inline `svg` or file `svg_path`), resolve all nested transforms and viewBoxes, classify every shape, and optionally analyze containment, alignment, symmetry, and composition without rasterizing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "svg": {"type": "string", "description": "Full SVG XML content (optional if svg_path is given)."},
                "svg_path": {"type": "string", "description": "Path to a local .svg file (recommended for large SVGs)."},
                "tol": {"type": "number", "default": 0.5},
                "format": {"type": "string", "enum": ["json", "summary"], "default": "json"},
                "include_relations": {"type": "boolean", "description": "Analyze pairwise spatial relations/symmetry (defaults to true for <=100 shapes)."},
            },
        },
    },
    {
        "name": "svg_analyze_path",
        "description": "Parse an SVG path d-string (M, L, H, V, C, S, Q, T, A, Z), recognize its geometric shape, and compute length, area, tight bbox, corners, curvature, and self-intersections.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "d": {"type": "string", "description": "SVG path d attribute string."},
            },
            "required": ["d"],
        },
    },
    {
        "name": "svg_measure_pair",
        "description": "Analyze exact topological containment, overlap, intersections, alignment, concentricity, and relative positioning between two shape IDs in an SVG.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "svg": {"type": "string"},
                "svg_path": {"type": "string"},
                "id1": {"type": "string"},
                "id2": {"type": "string"},
                "tol": {"type": "number", "default": 0.5},
            },
            "required": ["id1", "id2"],
        },
    },
    {
        "name": "svg_find_intersections",
        "description": "Compute exact geometric intersection coordinates between shapes in an SVG document.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "svg": {"type": "string"},
                "svg_path": {"type": "string"},
                "id1": {"type": "string"},
                "id2": {"type": "string"},
            },
        },
    },
    {
        "name": "svg_edit_geometry",
        "description": "Apply mathematically precise non-rasterized edits to an SVG document (translate, scale, rotate, mirror, resize, align, place_relative, flatten_transforms, convert_to_path, boolean_combine, set_style, remove). Supports `svg_path` and `output_path` for large files.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "svg": {"type": "string"},
                "svg_path": {"type": "string"},
                "output_path": {"type": "string", "description": "If set, writes the updated SVG to this file path instead of returning full XML inline."},
                "operations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": {
                                "type": "string",
                                "enum": [
                                    "translate",
                                    "scale",
                                    "rotate",
                                    "mirror",
                                    "resize",
                                    "align",
                                    "place_relative",
                                    "flatten_transforms",
                                    "convert_to_path",
                                    "boolean_combine",
                                    "set_style",
                                    "remove",
                                    "strip_images",
                                    "dedupe_layers",
                                    "remove_out_of_viewbox",
                                ],
                            },
                            "target_id": {"type": "string"},
                            "other_id": {"type": "string"},
                            "boolean_op": {"type": "string", "enum": ["union", "intersection", "difference", "xor"]},
                            "target_ids": {"type": "array", "items": {"type": "string"}},
                            "dx": {"type": "number"},
                            "dy": {"type": "number"},
                            "sx": {"type": "number"},
                            "sy": {"type": "number"},
                            "angle_deg": {"type": "number"},
                            "axis": {"type": "string"},
                            "axis_pos": {"type": "number"},
                            "width": {"type": "number"},
                            "height": {"type": "number"},
                            "mode": {"type": "string"},
                            "reference": {"type": "string"},
                            "anchor_id": {"type": "string"},
                            "relation": {"type": "string"},
                            "gap": {"type": "number"},
                            "margin": {"type": "number"},
                            "same_fill_only": {"type": "boolean"},
                            "origin": {"type": "string"},
                            "bake": {"type": "boolean"},
                            "styles": {"type": "object"},
                        },
                        "required": ["op"],
                    },
                },
            },
            "required": ["operations"],
        },
    },
    {
        "name": "svg_validate_geometry",
        "description": "Audit an SVG for self-intersecting paths, thin AA fringe slivers, unsmoothed dense traces, zero-area shapes, nested transforms, embedded <image> rasters, duplicate geometry layers, out-of-viewBox outliers, and occluding full-canvas shapes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "svg": {"type": "string"},
                "svg_path": {"type": "string"},
                "check_self_intersections": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "svg_clean_traced",
        "description": "Clean an Inkscape/Potrace auto-traced SVG by flattening layer transforms, removing dust speckles/AA slivers, smoothing dense curves, optionally stripping embedded rasters or duplicate layers, and splitting compound paths with a safety cap. Supports `svg_path`, `output_path`, and `target_ids`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "svg": {"type": "string"},
                "svg_path": {"type": "string"},
                "output_path": {"type": "string"},
                "target_ids": {"type": "array", "items": {"type": "string"}, "description": "Optional subset of shape IDs to clean while preserving everything else."},
                "flatten": {"type": "boolean", "default": True},
                "strip_images": {"type": "boolean", "default": False},
                "dedupe": {"type": "boolean", "default": False},
                "despeckle_min_area": {"type": "number", "default": 4.0},
                "min_thickness": {"type": "number", "default": 0.0, "description": "Drop thin smeared AA fringe slivers (2*area/perimeter < min_thickness)."},
                "simplify_tolerance": {"type": "number", "default": 0.0},
                "smooth_tolerance": {"type": "number", "default": 0.0, "description": "Refit noisy curves into minimal smooth cubic Beziers (e.g. 0.75)."},
                "corner_angle_deg": {"type": "number", "default": 38.0},
                "split_compound": {"type": "boolean", "default": True},
                "max_split_parts": {"type": "integer", "description": "Skip splitting compound paths that would produce more than this many parts."},
                "include_relations": {"type": "boolean"},
            },
        },
    },
    {
        "name": "svg_recognize",
        "description": "Run extensible pure-SVG vector OCR / recognition plugins (symbols, barcodes/QR, connectors, outlined glyphs, fractals/spirals/waves, higher-dimensional polytopes/grids, shaders/alpha/transparency) with paginated output and zero rasterization.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "svg": {"type": "string"},
                "svg_path": {"type": "string"},
                "modes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Recognizer modes to run (default all): 'symbols', 'barcodes', 'connectors', 'glyphs', 'fractals', 'polytopes', 'shading'.",
                },
                "target_ids": {"type": "array", "items": {"type": "string"}},
                "limit": {"type": "integer", "default": 50},
                "offset": {"type": "integer", "default": 0},
                "options": {"type": "object", "description": "Optional recognizer-specific options (e.g. max_gap, min_confidence)."},
            },
        },
    },
]


def _load_svg_arg(args: dict[str, Any]) -> str:
    if args.get("svg_path"):
        return Path(args["svg_path"]).read_text(encoding="utf-8")
    if "svg" in args and args["svg"] is not None:
        return str(args["svg"])
    raise ValueError("Either 'svg' or 'svg_path' must be provided")


def _call_tool(name: str, args: dict[str, Any]) -> str:
    if name == "svg_inspect_document":
        doc = parse_svg(_load_svg_arg(args))
        tol = float(args.get("tol", 0.5))
        inc_rel = args.get("include_relations")
        if inc_rel is None:
            inc_rel = should_analyze_relations(doc)
        if args.get("format") == "summary":
            return format_report_summary(doc, tol=tol, include_relations=bool(inc_rel))
        return json.dumps(build_scene_report(doc, tol=tol, include_relations=bool(inc_rel)), indent=2)

    if name == "svg_analyze_path":
        return json.dumps(analyze_d_string(args["d"]), indent=2)

    if name == "svg_measure_pair":
        doc = parse_svg(_load_svg_arg(args))
        s1 = doc.get_shape(args["id1"])
        s2 = doc.get_shape(args["id2"])
        if not s1 or not s2:
            raise ValueError("One or both shape IDs not found")
        return json.dumps(analyze_pair(s1, s2, tol=float(args.get("tol", 0.5))).to_dict(), indent=2)

    if name == "svg_find_intersections":
        doc = parse_svg(_load_svg_arg(args))
        id1, id2 = args.get("id1"), args.get("id2")
        out: list[dict[str, Any]] = []
        if id1 and id2:
            s1, s2 = doc.get_shape(id1), doc.get_shape(id2)
            if not s1 or not s2:
                raise ValueError("One or both shape IDs not found")
            hits = intersect_paths(s1.world_path, s2.world_path)
            out.append({"a": s1.node_id, "b": s2.node_id, "points": [{"x": h.point.x, "y": h.point.y} for h in hits]})
        else:
            for i in range(len(doc.shapes)):
                for j in range(i + 1, len(doc.shapes)):
                    hits = intersect_paths(doc.shapes[i].world_path, doc.shapes[j].world_path)
                    if hits:
                        out.append(
                            {
                                "a": doc.shapes[i].node_id,
                                "b": doc.shapes[j].node_id,
                                "points": [{"x": h.point.x, "y": h.point.y} for h in hits],
                            }
                        )
        return json.dumps(out, indent=2)

    if name == "svg_edit_geometry":
        ed = SVGEditor(_load_svg_arg(args))
        for op_spec in args.get("operations", []):
            op = op_spec["op"]
            if op == "translate":
                ed.translate(op_spec["target_id"], float(op_spec.get("dx", 0.0)), float(op_spec.get("dy", 0.0)), bake=bool(op_spec.get("bake", True)))
            elif op == "scale":
                ed.scale(op_spec["target_id"], float(op_spec["sx"]), op_spec.get("sy"), origin=op_spec.get("origin", "center"), bake=bool(op_spec.get("bake", True)))
            elif op == "rotate":
                ed.rotate(op_spec["target_id"], float(op_spec["angle_deg"]), origin=op_spec.get("origin", "center"), bake=bool(op_spec.get("bake", True)))
            elif op == "mirror":
                ed.mirror(op_spec["target_id"], axis=op_spec.get("axis", "x"), axis_pos=op_spec.get("axis_pos"), bake=bool(op_spec.get("bake", True)))
            elif op == "resize":
                ed.resize(op_spec["target_id"], width=op_spec.get("width"), height=op_spec.get("height"), anchor=op_spec.get("origin", "center"), bake=bool(op_spec.get("bake", True)))
            elif op == "align":
                ed.align(op_spec["target_ids"], mode=op_spec.get("mode", "center_x"), reference=op_spec.get("reference", "first"))
            elif op == "place_relative":
                ed.place_relative(op_spec["target_id"], op_spec["anchor_id"], relation=op_spec.get("relation", "right_of"), gap=float(op_spec.get("gap", 0.0)))
            elif op == "flatten_transforms":
                ed.flatten_transforms()
            elif op == "convert_to_path":
                ed.convert_to_path(op_spec["target_id"])
            elif op == "boolean_combine":
                ed.boolean_combine(op_spec["target_id"], op_spec["other_id"], op=op_spec.get("boolean_op", "union"))
            elif op == "set_style":
                ed.set_style(op_spec["target_id"], **{k: str(v) for k, v in op_spec.get("styles", {}).items()})
            elif op == "remove":
                ed.remove(op_spec["target_id"])
            elif op == "strip_images":
                ed.strip_images()
            elif op == "dedupe_layers":
                ed.dedupe_layers(same_fill_only=bool(op_spec.get("same_fill_only", False)))
            elif op == "remove_out_of_viewbox":
                ed.remove_out_of_viewbox(margin=float(op_spec.get("margin", 0.0)), mode=op_spec.get("mode", "completely_outside"))
            else:
                raise ValueError(f"Unsupported op: {op!r}")
        return _emit_editor_output(ed, args)

    if name == "svg_validate_geometry":
        doc = parse_svg(_load_svg_arg(args))
        check_si = bool(args.get("check_self_intersections", True))
        return json.dumps(validate_document(doc, check_self_intersections=check_si), indent=2)

    if name == "svg_clean_traced":
        ed = SVGEditor(_load_svg_arg(args))
        stats = ed.clean_traced(
            target_ids=args.get("target_ids"),
            flatten=bool(args.get("flatten", True)),
            strip_images=bool(args.get("strip_images", False)),
            despeckle_min_area=float(args.get("despeckle_min_area", 4.0)),
            min_thickness=float(args.get("min_thickness", 0.0)),
            simplify_tolerance=float(args.get("simplify_tolerance", 0.0)),
            smooth_tolerance=float(args.get("smooth_tolerance", 0.0)),
            corner_angle_deg=float(args.get("corner_angle_deg", 38.0)),
            dedupe=bool(args.get("dedupe", False)),
            split_compound=bool(args.get("split_compound", True)),
            max_split_parts=args.get("max_split_parts"),
        )
        return _emit_editor_output(ed, args, extra={"cleanup_stats": stats})

    if name == "svg_recognize":
        doc = parse_svg(_load_svg_arg(args))
        res = run_recognizers(
            doc,
            modes=args.get("modes"),
            target_ids=args.get("target_ids"),
            limit=int(args.get("limit", 50)),
            offset=int(args.get("offset", 0)),
            options=args.get("options"),
        )
        return json.dumps(res, indent=2)

    raise ValueError(f"Unknown tool: {name!r}")


def _emit_editor_output(ed: SVGEditor, args: dict[str, Any], extra: dict[str, Any] | None = None) -> str:
    out_xml = ed.to_xml()
    inc_rel = args.get("include_relations")
    if inc_rel is None:
        inc_rel = len(ed.doc.shapes) <= 100
    rep = build_scene_report(ed.doc, include_relations=bool(inc_rel))
    payload: dict[str, Any] = {}
    if extra:
        payload.update(extra)
    if args.get("output_path"):
        out_p = Path(args["output_path"])
        out_p.write_text(out_xml, encoding="utf-8")
        payload.update({"output_path": str(out_p), "bytes_written": len(out_xml.encode("utf-8")), "report": rep})
        return json.dumps(payload, indent=2)
    payload.update({"svg": out_xml, "report": rep})
    return json.dumps(payload, indent=2)


def make_rpc_handler(
    server_name: str,
    tools: list[dict[str, Any]],
    call_tool_fn: Any,
) -> Any:
    """Build a JSON-RPC 2.0 request handler for any MCP server toolset."""

    def _handler(req: dict[str, Any]) -> dict[str, Any] | None:
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "notifications/initialized":
            return None

        try:
            if method == "initialize":
                result: dict[str, Any] = {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": server_name, "version": "0.1.0"},
                }
            elif method == "tools/list":
                result = {"tools": tools}
            elif method == "tools/call":
                text = call_tool_fn(params["name"], params.get("arguments") or {})
                result = {"content": [{"type": "text", "text": text}]}
            elif method == "ping":
                result = {}
            else:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            if req_id is None:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": f"Error: {exc}"}], "isError": True},
            }

    return _handler


handle_rpc_request = make_rpc_handler("svg-madness", _TOOLS, _call_tool)


def run_stdio_server(
    handler: Any,
    *,
    prog: str | None = None,
    description: str | None = None,
    argv: list[str] | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=description or "Stdio MCP JSON-RPC server (reads JSON-RPC lines from stdin).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s 0.1.0")
    parser.parse_args(argv)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        resp = handler(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    return run_stdio_server(
        handle_rpc_request,
        prog="svg-madness-mcp",
        description="Stdio MCP server for SVG geometric reasoning, analysis, validation, and precision editing.",
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
