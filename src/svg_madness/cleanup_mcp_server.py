"""Companion stdio MCP server for heavy SVG mesh dissolving, shape querying, and layer sanitization."""

from __future__ import annotations

import json
from typing import Any

from .editor import SVGEditor
from .mcp_server import _emit_editor_output, _load_svg_arg, make_rpc_handler, run_stdio_server
from .parser import parse_svg
from .report import query_shapes

_CLEANUP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "svg_query_shapes",
        "description": "Filter, sort, and paginate shapes in large SVG documents by tag, fill color, geometric kind, group ID, or area, and return compact per-fill layer summaries (detecting similar color-ramp siblings and duplicate geometry layers).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "svg": {"type": "string"},
                "svg_path": {"type": "string"},
                "tag": {"type": "string"},
                "fill": {"type": "string"},
                "kind": {"type": "string"},
                "group_id": {"type": "string"},
                "min_area": {"type": "number"},
                "max_area": {"type": "number"},
                "sort_by": {"type": "string", "enum": ["dom", "area_desc", "area_asc", "length_desc", "segments_desc"], "default": "dom"},
                "limit": {"type": "integer", "default": 50},
                "offset": {"type": "integer", "default": 0},
                "group_summary_by_fill": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "svg_dissolve_meshes",
        "description": "Dissolve triangle soups or overlapping polygon collections inside SVG <path> elements into clean unified 2D rings (holes preserved) using planar DCEL union, optionally splitting components into clean <rect> primitives and <path fill-rule='evenodd'> elements.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "svg": {"type": "string"},
                "svg_path": {"type": "string"},
                "output_path": {"type": "string"},
                "target_ids": {"type": "array", "items": {"type": "string"}, "description": "Optional <path> IDs to dissolve (defaults to all paths with >= min_subpaths_auto subpaths)."},
                "min_area": {"type": "number", "default": 0.25},
                "min_thickness": {"type": "number", "default": 0.05, "description": "Drop edge-on projected sliver faces (2*area/perimeter < min_thickness)."},
                "simplify_tol": {"type": "number", "default": 0.25},
                "split_and_classify": {"type": "boolean", "default": False, "description": "Split dissolved rings into individual <rect> / <path> elements inside a group."},
                "min_subpaths_auto": {"type": "integer", "default": 8},
                "precision": {"type": "integer", "default": 3},
                "include_relations": {"type": "boolean"},
            },
        },
    },
    {
        "name": "svg_sanitize_layers",
        "description": "Remove embedded <image> rasters, duplicate stacked geometry layers, out-of-viewBox outliers, or filtered shapes in a single pure-SVG batch.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "svg": {"type": "string"},
                "svg_path": {"type": "string"},
                "output_path": {"type": "string"},
                "strip_images": {"type": "boolean", "default": False},
                "dedupe_layers": {"type": "boolean", "default": False},
                "same_fill_only": {"type": "boolean", "default": False},
                "keep_duplicate": {"type": "string", "enum": ["last", "first"], "default": "last"},
                "remove_out_of_viewbox": {"type": "boolean", "default": False},
                "viewbox_margin": {"type": "number", "default": 0.0},
                "viewbox_mode": {"type": "string", "enum": ["completely_outside", "exceeds"], "default": "completely_outside"},
                "remove_filter": {
                    "type": "object",
                    "properties": {
                        "tag": {"type": "string"},
                        "fill": {"type": "string"},
                        "min_area": {"type": "number"},
                        "max_area": {"type": "number"},
                    },
                },
                "include_relations": {"type": "boolean"},
            },
        },
    },
]


def _call_cleanup_tool(name: str, args: dict[str, Any]) -> str:
    if name == "svg_query_shapes":
        doc = parse_svg(_load_svg_arg(args))
        res = query_shapes(
            doc,
            tag=args.get("tag"),
            fill=args.get("fill"),
            kind=args.get("kind"),
            group_id=args.get("group_id"),
            min_area=args.get("min_area"),
            max_area=args.get("max_area"),
            sort_by=args.get("sort_by", "dom"),
            limit=int(args.get("limit", 50)),
            offset=int(args.get("offset", 0)),
            group_summary_by_fill=bool(args.get("group_summary_by_fill", True)),
        )
        return json.dumps(res, indent=2)

    if name == "svg_dissolve_meshes":
        ed = SVGEditor(_load_svg_arg(args))
        stats = ed.dissolve_meshes(
            target_ids=args.get("target_ids"),
            min_area=float(args.get("min_area", 0.25)),
            min_thickness=float(args.get("min_thickness", 0.05)),
            simplify_tol=float(args.get("simplify_tol", 0.25)),
            split_and_classify=bool(args.get("split_and_classify", False)),
            min_subpaths_auto=int(args.get("min_subpaths_auto", 8)),
            precision=int(args.get("precision", 3)),
        )
        return _emit_editor_output(ed, args, extra={"dissolve_stats": stats})

    if name == "svg_sanitize_layers":
        ed = SVGEditor(_load_svg_arg(args))
        summary: dict[str, Any] = {}
        if args.get("strip_images", False):
            summary["images_removed"] = ed.strip_images()
        if args.get("dedupe_layers", False):
            summary["duplicates_removed"] = ed.dedupe_layers(
                same_fill_only=bool(args.get("same_fill_only", False)),
                keep=str(args.get("keep_duplicate", "last")),
            )
        if args.get("remove_out_of_viewbox", False):
            summary["out_of_viewbox_removed"] = ed.remove_out_of_viewbox(
                margin=float(args.get("viewbox_margin", 0.0)),
                mode=str(args.get("viewbox_mode", "completely_outside")),
            )
        rf = args.get("remove_filter")
        if isinstance(rf, dict) and rf:
            summary["filter_removed"] = ed.remove_by_filter(
                tag=rf.get("tag"),
                fill=rf.get("fill"),
                min_area=rf.get("min_area"),
                max_area=rf.get("max_area"),
            )
        return _emit_editor_output(ed, args, extra={"sanitize_stats": summary})

    raise ValueError(f"Unknown cleanup tool: {name!r}")


handle_cleanup_rpc_request = make_rpc_handler("svg-vector-cleanup", _CLEANUP_TOOLS, _call_cleanup_tool)


def main(argv: list[str] | None = None) -> int:
    return run_stdio_server(
        handle_cleanup_rpc_request,
        prog="svg-cleanup-mcp",
        description="Stdio MCP server for pure-SVG vector cleanup, shape querying, and mesh dissolving.",
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
