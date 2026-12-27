"""Command-line interface for svg-madness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .editor import SVGEditor
from .geometry import (
    intersect_paths,
    path_area,
    path_bbox,
    path_centroid,
    path_length,
    path_self_intersections,
    segment_curvature_stats,
    subpath_corners,
)
from .parser import parse_svg
from .path import SVGPath
from .recognizers import run_recognizers
from .relations import analyze_pair, should_analyze_relations
from .report import build_scene_report, format_report_summary


def _read_svg_input(source: str) -> str:
    if source == "-":
        return sys.stdin.read()
    return Path(source).read_text(encoding="utf-8")


def analyze_d_string(d: str) -> dict[str, object]:
    """Parse and analyze a single SVG path `d` string."""
    from .shapes import classify_path

    path = SVGPath.from_d(d)
    cls = classify_path(path)
    bb = path_bbox(path)
    centroid = path_centroid(path)
    corners = [
        {
            "vertex": {"x": round(c.vertex.x, 4), "y": round(c.vertex.y, 4)},
            "interior_angle_deg": round(c.interior_angle_deg, 3),
            "turn_angle_deg": round(c.turn_angle_deg, 3),
            "smooth": c.is_smooth,
        }
        for sp in path.subpaths
        for c in subpath_corners(sp)
    ]
    curvatures = [
        {
            "segment_index": idx,
            "type": type(seg).__name__,
            "max_abs_k": round(st.max_abs_k, 6),
            "is_constant": st.is_constant,
        }
        for idx, seg in enumerate(path.segments)
        for st in (segment_curvature_stats(seg),)
    ]
    return {
        "subpath_count": len(path.subpaths),
        "segment_count": len(path.segments),
        "shape": cls.to_dict(),
        "length": round(path_length(path), 4),
        "area": round(path_area(path), 4),
        "bbox": bb.to_dict() if bb else None,
        "centroid": {"x": round(centroid.x, 4), "y": round(centroid.y, 4)} if centroid else None,
        "corners": corners,
        "segment_curvatures": curvatures,
        "self_intersections": [
            {"x": round(h.point.x, 4), "y": round(h.point.y, 4)}
            for h in path_self_intersections(path)
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="svg-madness",
        description="SVG-native geometric reasoning, inspection, and precision editing CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # inspect
    p_inspect = sub.add_parser("inspect", help="Inspect an SVG file (shapes, transforms, relations, composition).")
    p_inspect.add_argument("source", help="Path to SVG file or '-' for stdin.")
    p_inspect.add_argument("--json", action="store_true", help="Output structured JSON.")
    p_inspect.add_argument("--tol", type=float, default=0.5, help="Spatial tolerance (default 0.5).")
    rel_grp = p_inspect.add_mutually_exclusive_group()
    rel_grp.add_argument("--relations", dest="include_relations", action="store_true", default=None, help="Force O(N^2) pairwise relation analysis even for >100 shapes.")
    rel_grp.add_argument("--no-relations", dest="include_relations", action="store_false", help="Skip pairwise relation analysis.")

    # path
    p_path = sub.add_parser("path", help="Analyze a raw SVG path d-string directly.")
    p_path.add_argument("d", help="SVG path d attribute string.")
    p_path.add_argument("--json", action="store_true", help="Output structured JSON.")

    # intersections
    p_inter = sub.add_parser("intersections", help="Compute exact intersections between SVG shapes.")
    p_inter.add_argument("source", help="Path to SVG file or '-' for stdin.")
    p_inter.add_argument("--id1", help="First shape ID (optional; checks all pairs if omitted).")
    p_inter.add_argument("--id2", help="Second shape ID.")

    # pair
    p_pair = sub.add_parser("pair", help="Analyze spatial relationship between two shapes.")
    p_pair.add_argument("source", help="Path to SVG file or '-' for stdin.")
    p_pair.add_argument("id1", help="First shape ID.")
    p_pair.add_argument("id2", help="Second shape ID.")

    # edit
    p_edit = sub.add_parser("edit", help="Apply exact mathematical edits to an SVG without rasterization.")
    p_edit.add_argument("source", help="Path to SVG file or '-' for stdin.")
    p_edit.add_argument("-o", "--output", help="Output SVG file (defaults to stdout).")
    p_edit.add_argument("--translate", nargs=3, metavar=("ID", "DX", "DY"), action="append", default=[])
    p_edit.add_argument("--scale", nargs=4, metavar=("ID", "SX", "SY", "ORIGIN"), action="append", default=[])
    p_edit.add_argument("--rotate", nargs=3, metavar=("ID", "DEG", "ORIGIN"), action="append", default=[])
    p_edit.add_argument("--resize", nargs=3, metavar=("ID", "W", "H"), action="append", default=[])
    p_edit.add_argument("--place", nargs=4, metavar=("ID", "REL", "ANCHOR", "GAP"), action="append", default=[])
    p_edit.add_argument("--align", nargs="+", metavar="ARG", action="append", default=[])
    p_edit.add_argument("--flatten", action="store_true", help="Bake nested transforms into geometry.")

    # clean
    p_clean = sub.add_parser("clean", help="Clean, despeckle, simplify, and split auto-traced (Inkscape/Potrace) SVGs.")
    p_clean.add_argument("source", help="Path to SVG file or '-' for stdin.")
    p_clean.add_argument("-o", "--output", help="Output SVG file (defaults to stdout).")
    p_clean.add_argument("--despeckle", type=float, default=0.0, metavar="MIN_AREA", help="Drop subpaths smaller than MIN_AREA.")
    p_clean.add_argument("--min-thickness", type=float, default=0.0, metavar="PX", help="Drop thin smeared AA fringe slivers with 2*area/perimeter < PX.")
    p_clean.add_argument("--simplify", type=float, default=0.0, metavar="TOL", help="Simplify noisy segments with tolerance TOL.")
    p_clean.add_argument("--smooth", type=float, default=0.0, metavar="TOL", help="Refit dense/jagged curves into minimal smooth cubic Beziers.")
    p_clean.add_argument("--corner-angle", type=float, default=38.0, metavar="DEG", help="Corner detection threshold in degrees for --smooth.")
    p_clean.add_argument("--split", action="store_true", help="Split compound paths into separate shapes (keeping holes with outer shells).")
    p_clean.add_argument("--flatten", action="store_true", help="Bake nested layer/group transforms into coordinates.")

    # recognize
    p_rec = sub.add_parser("recognize", help="Run pure-SVG vector OCR recognizers (symbols, barcodes, connectors, glyphs).")
    p_rec.add_argument("source", help="Path to SVG file or '-' for stdin.")
    p_rec.add_argument("--modes", help="Comma-separated modes (e.g. symbols,barcodes,connectors,glyphs). Defaults to all.")
    p_rec.add_argument("--limit", type=int, default=50, help="Max detections to return (default 50).")
    p_rec.add_argument("--offset", type=int, default=0, help="Pagination offset (default 0).")

    args = parser.parse_args(argv)

    if args.command == "inspect":
        doc = parse_svg(_read_svg_input(args.source))
        inc_rel = should_analyze_relations(doc) if args.include_relations is None else args.include_relations
        if args.json:
            print(json.dumps(build_scene_report(doc, tol=args.tol, include_relations=inc_rel), indent=2))
        else:
            print(format_report_summary(doc, tol=args.tol, include_relations=inc_rel))
            if args.include_relations is None and not inc_rel:
                print(
                    f"\n(Skipped O(N^2) relation analysis for {len(doc.shapes)} shapes; "
                    f"pass --relations to force.)"
                )
        return 0

    if args.command == "path":
        data = analyze_d_string(args.d)
        if args.json:
            print(json.dumps(data, indent=2))
        else:
            sh = data["shape"]
            print(f"Shape: {sh['kind']}" + (f" ({sh.get('subtype')})" if sh.get("subtype") else ""))
            print(f"Properties: {sh['properties']}")
            print(f"Length: {data['length']} | Area: {data['area']}")
            print(f"BBox: {data['bbox']} | Centroid: {data['centroid']}")
            print(f"Corners ({len(data['corners'])}): {data['corners']}")
        return 0

    if args.command == "intersections":
        doc = parse_svg(_read_svg_input(args.source))
        results: list[dict[str, object]] = []
        if args.id1 and args.id2:
            s1 = doc.get_shape(args.id1)
            s2 = doc.get_shape(args.id2)
            if not s1 or not s2:
                raise SystemExit("Shape ID not found")
            hits = intersect_paths(s1.world_path, s2.world_path)
            results.append(
                {
                    "a": s1.node_id,
                    "b": s2.node_id,
                    "points": [{"x": round(h.point.x, 4), "y": round(h.point.y, 4)} for h in hits],
                }
            )
        else:
            for i in range(len(doc.shapes)):
                for j in range(i + 1, len(doc.shapes)):
                    hits = intersect_paths(doc.shapes[i].world_path, doc.shapes[j].world_path)
                    if hits:
                        results.append(
                            {
                                "a": doc.shapes[i].node_id,
                                "b": doc.shapes[j].node_id,
                                "points": [{"x": round(h.point.x, 4), "y": round(h.point.y, 4)} for h in hits],
                            }
                        )
        print(json.dumps(results, indent=2))
        return 0

    if args.command == "pair":
        doc = parse_svg(_read_svg_input(args.source))
        s1 = doc.get_shape(args.id1)
        s2 = doc.get_shape(args.id2)
        if not s1 or not s2:
            raise SystemExit("Shape ID not found")
        print(json.dumps(analyze_pair(s1, s2).to_dict(), indent=2))
        return 0

    if args.command == "edit":
        ed = SVGEditor(_read_svg_input(args.source))
        for tid, dx, dy in args.translate:
            ed.translate(tid, float(dx), float(dy))
        for tid, sx, sy, origin in args.scale:
            ed.scale(tid, float(sx), float(sy), origin=origin)
        for tid, deg, origin in args.rotate:
            ed.rotate(tid, float(deg), origin=origin)
        for tid, w, h in args.resize:
            ed.resize(
                tid,
                width=None if w == "-" else float(w),
                height=None if h == "-" else float(h),
            )
        for tid, rel, anchor, gap in args.place:
            ed.place_relative(tid, anchor, relation=rel, gap=float(gap))
        for al in args.align:
            if len(al) < 2:
                raise SystemExit("--align requires MODE and at least one ID")
            ed.align(al[1:], mode=al[0], reference="first")
        if args.flatten:
            ed.flatten_transforms()

        out_xml = ed.to_xml()
        if args.output:
            Path(args.output).write_text(out_xml, encoding="utf-8")
        else:
            print(out_xml)
        return 0

    if args.command == "clean":
        ed = SVGEditor(_read_svg_input(args.source))
        if args.flatten:
            ed.flatten_transforms()
        if args.despeckle > 0 or args.min_thickness > 0:
            ed.despeckle(min_area=args.despeckle, min_length=args.despeckle, min_thickness=args.min_thickness)
        if args.simplify > 0:
            ed.simplify(tolerance=args.simplify)
        if args.smooth > 0:
            ed.smooth(tolerance=args.smooth, corner_angle_deg=args.corner_angle)
        if args.split:
            for shape in list(ed.doc.shapes):
                if len(shape.local_path.subpaths) > 1:
                    ed.split_subpaths(shape.node_id)
        out_xml = ed.to_xml()
        if args.output:
            Path(args.output).write_text(out_xml, encoding="utf-8")
        else:
            print(out_xml)
        return 0

    if args.command == "recognize":
        doc = parse_svg(_read_svg_input(args.source))
        modes = [m.strip() for m in args.modes.split(",") if m.strip()] if args.modes else None
        res = run_recognizers(doc, modes=modes, limit=args.limit, offset=args.offset)
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
