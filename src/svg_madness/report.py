"""Structured JSON and human/AI-readable geometric reports for SVG documents."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from typing import Any

from .cleanup import find_duplicate_layers, normalized_fill, summarize_fill_layers
from .geometry import path_self_intersections
from .parser import SVGDocument, _local_tag, parse_svg
from .relations import SceneAnalysis, analyze_scene
from .transform import BBox


def build_scene_report(
    doc: SVGDocument,
    tol: float = 0.5,
    include_relations: bool = True,
) -> dict[str, Any]:
    """Produce a complete structured geometric & relational report of an SVG document."""
    scene_bb = doc.scene_bbox()
    out: dict[str, Any] = {
        "document": {
            "width": doc.width,
            "height": doc.height,
            "viewBox": list(doc.viewbox) if doc.viewbox else None,
            "preserveAspectRatio": doc.preserve_aspect_ratio,
            "shape_count": len(doc.shapes),
            "group_count": len(doc.groups),
            "scene_bbox": scene_bb.to_dict() if scene_bb else None,
        },
        "groups": [
            {
                "id": g.group_id,
                "element_id": g.element_id,
                "tag": g.tag,
                "local_transform": g.local_matrix.to_svg() or "identity",
                "world_transform": g.world_matrix.to_svg() or "identity",
                "children": g.child_shape_ids,
            }
            for g in doc.groups
        ],
        "shapes": [s.to_dict() for s in doc.shapes],
    }
    if include_relations:
        analysis: SceneAnalysis = analyze_scene(doc, tol=tol)
        out["analysis"] = analysis.to_dict()
    return out


def format_report_summary(
    doc: SVGDocument,
    tol: float = 0.5,
    include_relations: bool = True,
) -> str:
    """Format a concise text summary optimized for AI geometric reasoning."""
    report = build_scene_report(doc, tol=tol, include_relations=include_relations)
    d = report["document"]
    lines: list[str] = []
    lines.append(
        f"SVG Document: {d['shape_count']} shapes, {d['group_count']} groups, "
        f"viewBox={d['viewBox']}, scene_bbox={d['scene_bbox']}"
    )
    lines.append("")
    lines.append("Shapes (world coordinates):")
    for s in report["shapes"]:
        sh = s["shape"]
        kind = sh["kind"] + (f" ({sh['subtype']})" if "subtype" in sh else "")
        props = ", ".join(f"{k}={v}" for k, v in sh["properties"].items())
        bb = s["bbox"]
        bb_str = (
            f"[{bb['min_x']:.2f}, {bb['min_y']:.2f} .. {bb['max_x']:.2f}, {bb['max_y']:.2f}]"
            if bb
            else "none"
        )
        lines.append(
            f"  - {s['id']} <{s['tag']}> -> {kind} | {props} | bbox={bb_str} | len={s['length']} | area={s['area']}"
        )

    an = report.get("analysis")
    if not an:
        return "\n".join(lines)
    if an["containment_tree"]:
        lines.append("")
        lines.append("Containment Hierarchy:")
        for parent, children in an["containment_tree"].items():
            lines.append(f"  - {parent} contains {children}")

    if an["alignment_groups"]:
        lines.append("")
        lines.append("Alignments:")
        for axis, grps in an["alignment_groups"].items():
            lines.append(f"  - {axis}: {grps}")

    sym = an["symmetry"]
    lines.append("")
    lines.append(
        f"Symmetry: vertical_mirror={sym['vertical_mirror']['score']} (axis x={sym['vertical_mirror']['axis_x']}), "
        f"horizontal_mirror={sym['horizontal_mirror']['score']} (axis y={sym['horizontal_mirror']['axis_y']}), "
        f"rotational_order={sym['rotational']['order']}"
    )

    if an["compositions"]:
        lines.append("")
        lines.append("Composition Assemblies:")
        for comp in an["compositions"]:
            lines.append(f"  - {comp['cluster_id']} [{comp['motif']}]: {comp['summary']} -> {comp['members']}")

    if an.get("arrays_and_grids"):
        lines.append("")
        lines.append("Arrays & Grids:")
        for pat in an["arrays_and_grids"]:
            lines.append(f"  - {pat['pattern']}: {pat}")

    if an.get("connectors"):
        lines.append("")
        lines.append("Connectors:")
        for conn in an["connectors"]:
            lines.append(f"  - {conn['connector_id']}: {conn['from']} -> {conn['to']} (len={conn['length']})")

    return "\n".join(lines)


def inspect_svg_json(xml_text: str, tol: float = 0.5, indent: int = 2) -> str:
    return json.dumps(build_scene_report(parse_svg(xml_text), tol=tol), indent=indent)


def query_shapes(
    doc: SVGDocument,
    *,
    tag: str | None = None,
    fill: str | None = None,
    kind: str | None = None,
    group_id: str | None = None,
    min_area: float | None = None,
    max_area: float | None = None,
    sort_by: str = "dom",
    limit: int = 50,
    offset: int = 0,
    group_summary_by_fill: bool = True,
) -> dict[str, Any]:
    """Filter, sort, and paginate shapes in large SVGs without flooding context."""
    fill_norm = fill.strip().lower() if fill is not None else None
    matched = []
    for s in doc.shapes:
        if tag is not None and s.tag != tag:
            continue
        if fill_norm is not None and normalized_fill(s) != fill_norm:
            continue
        if kind is not None and s.shape.kind != kind:
            continue
        if group_id is not None and not any(
            g == group_id or g.endswith(f"/{group_id}") for g in s.parent_groups
        ):
            continue
        if min_area is not None and s.area < min_area:
            continue
        if max_area is not None and s.area > max_area:
            continue
        matched.append(s)

    if sort_by == "area_desc":
        matched.sort(key=lambda s: -s.area)
    elif sort_by == "area_asc":
        matched.sort(key=lambda s: s.area)
    elif sort_by == "length_desc":
        matched.sort(key=lambda s: -s.length)
    elif sort_by == "segments_desc":
        matched.sort(key=lambda s: -len(s.world_path.segments))
    elif sort_by != "dom":
        raise ValueError(f"Unsupported sort_by: {sort_by!r}")

    total = len(matched)
    page = matched[max(0, offset) : max(0, offset) + max(1, limit)]
    out: dict[str, Any] = {
        "document_shape_count": len(doc.shapes),
        "matched_count": total,
        "offset": max(0, offset),
        "limit": max(1, limit),
        "shapes": [
            {
                "id": s.node_id,
                "tag": s.tag,
                "fill": normalized_fill(s),
                "kind": s.shape.kind,
                "area": round(s.area, 3),
                "length": round(s.length, 3),
                "subpaths": len(s.world_path.subpaths),
                "segments": len(s.world_path.segments),
                "bbox": s.bbox.to_dict() if s.bbox else None,
                "centroid": (
                    {"x": round(s.centroid.x, 4), "y": round(s.centroid.y, 4)}
                    if s.centroid
                    else None
                ),
                "groups": list(s.parent_groups),
            }
            for s in page
        ],
    }
    if group_summary_by_fill:
        out["fill_layers"] = summarize_fill_layers(doc)
    return out


def validate_document(doc: SVGDocument, check_self_intersections: bool = True) -> dict[str, Any]:
    """Audit an SVG for geometric, viewBox, duplication, and embedded raster defects."""
    issues: list[dict[str, Any]] = []

    # Embedded raster <image> detection from source XML
    if doc.source_xml:
        try:
            root = ET.fromstring(doc.source_xml)
            for idx, el in enumerate(root.iter()):
                if _local_tag(el.tag) == "image":
                    href = el.get("href") or el.get("{http://www.w3.org/1999/xlink}href") or ""
                    issues.append(
                        {
                            "id": el.get("id") or f"image[{idx}]",
                            "issue": "embedded_raster_image",
                            "embedded_data_uri": href.startswith("data:"),
                            "bytes": len(href),
                        }
                    )
        except ET.ParseError:
            pass

    # Duplicate stacked geometry layers
    for dup_group in find_duplicate_layers(doc.shapes):
        issues.append(
            {
                "id": dup_group[0],
                "issue": "duplicate_geometry_layer",
                "duplicate_ids": dup_group,
            }
        )

    vb: BBox | None = None
    vb_area = 0.0
    if doc.viewbox is not None:
        vx, vy, vw, vh = doc.viewbox
        vb = BBox(vx, vy, vx + vw, vy + vh)
        vb_area = max(0.0, vw * vh)

    for idx, s in enumerate(doc.shapes):
        if check_self_intersections and len(s.world_path.segments) <= 2000:
            si = path_self_intersections(s.world_path)
            if si:
                issues.append({"id": s.node_id, "issue": "self_intersection", "count": len(si)})
        if s.length <= 1e-6:
            issues.append({"id": s.node_id, "issue": "degenerate_zero_length"})
        if s.area > 0 and s.length > 1e-6 and (2.0 * s.area / s.length) < 2.0:
            issues.append(
                {
                    "id": s.node_id,
                    "issue": "thin_sliver_or_aa_fringe",
                    "hydraulic_thickness": round(2.0 * s.area / s.length, 3),
                }
            )
        if len(s.world_path.segments) > 64 and s.shape.kind in ("closed_curve", "compound_path"):
            issues.append(
                {
                    "id": s.node_id,
                    "issue": "dense_unsmoothed_trace",
                    "segment_count": len(s.world_path.segments),
                }
            )
        if not s.local_matrix.is_identity():
            issues.append({"id": s.node_id, "issue": "unflattened_element_transform"})

        if vb is not None and s.bbox is not None:
            if not s.bbox.overlaps(vb):
                issues.append({"id": s.node_id, "issue": "out_of_viewbox", "outside": "completely"})
            elif not vb.contains_bbox(s.bbox, tol=1.0):
                margin = max(
                    vb.min_x - s.bbox.min_x,
                    s.bbox.max_x - vb.max_x,
                    vb.min_y - s.bbox.min_y,
                    s.bbox.max_y - vb.max_y,
                )
                if margin > 0.05 * max(vb.width, vb.height, 1.0):
                    issues.append(
                        {
                            "id": s.node_id,
                            "issue": "out_of_viewbox",
                            "outside": "partial",
                            "overflow": round(margin, 2),
                        }
                    )
            if (
                idx > 0
                and vb_area > 0
                and s.area >= 0.90 * vb_area
                and normalized_fill(s) not in ("none", "(unspecified)")
                and float(s.styles.get("opacity", "1") or "1") >= 0.95
            ):
                issues.append(
                    {
                        "id": s.node_id,
                        "issue": "occluding_full_canvas",
                        "coverage_ratio": round(s.area / vb_area, 3),
                    }
                )

    return {"shape_count": len(doc.shapes), "issue_count": len(issues), "issues": issues}
