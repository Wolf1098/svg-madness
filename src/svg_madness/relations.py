"""Spatial relationships, alignment, symmetry, and composition reasoning for SVG scenes."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from .boolean import overlap_area, overlap_iou
from .geometry import (
    distance_point_to_path,
    intersect_paths,
    path_to_polygons,
    point_in_path,
)
from .parser import SVGDocument, SVGShapeNode
from .transform import EPS, BBox, Point


def _sample_boundary_points(node: SVGShapeNode, max_per_seg: int = 4) -> list[Point]:
    pts: list[Point] = []
    for sp in node.world_path.subpaths:
        pts.append(sp.start)
        for seg in sp.segments:
            for k in range(1, max_per_seg + 1):
                pts.append(seg.point_at(k / max_per_seg))
    return pts


def _is_closed_shape(node: SVGShapeNode) -> bool:
    return any(sp.closed for sp in node.world_path.subpaths) and node.area > 1e-6


def _path_contains_path(outer: SVGShapeNode, inner: SVGShapeNode, tol: float = 1e-2) -> bool:
    """Determine if closed outer shape geometrically contains inner shape."""
    if not _is_closed_shape(outer):
        return False
    if outer.bbox is None or inner.bbox is None:
        return False
    if not outer.bbox.contains_bbox(inner.bbox, tol=tol):
        return False
    if outer.area + tol < inner.area:
        return False

    pts = _sample_boundary_points(inner, max_per_seg=4)
    if not pts:
        return False
    # Every sampled point must either be strictly inside outer or right on boundary
    for p in pts:
        if not point_in_path(p, outer.world_path):
            if distance_point_to_path(p, outer.world_path) > tol:
                return False
    # Ensure at least centroid or one point is genuinely inside (not identical boundaries)
    if inner.centroid is not None and not point_in_path(inner.centroid, outer.world_path):
        # For hollow shapes like an annulus, centroid might be in a hole; check sample point
        if not any(point_in_path(p, outer.world_path) and distance_point_to_path(p, outer.world_path) > tol for p in pts):
            return False
    return True


@dataclass(frozen=True, slots=True)
class PairRelation:
    """Geometric and topological relationships between two SVGShapeNodes."""

    a_id: str
    b_id: str
    topology: str  # contains | contained_by | overlaps | touches | disjoint
    alignments: tuple[str, ...]
    directions: tuple[str, ...]  # relative position of a with respect to b
    concentric: bool
    centroid_distance: float
    bbox_gap_x: float
    bbox_gap_y: float
    intersection_count: int
    overlap_area: float = 0.0
    iou: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "a": self.a_id,
            "b": self.b_id,
            "topology": self.topology,
            "alignments": list(self.alignments),
            "a_relative_to_b": list(self.directions),
            "concentric": self.concentric,
            "centroid_distance": round(self.centroid_distance, 4),
            "bbox_gap_x": round(self.bbox_gap_x, 4),
            "bbox_gap_y": round(self.bbox_gap_y, 4),
            "intersection_count": self.intersection_count,
            "overlap_area": round(self.overlap_area, 4),
            "iou": round(self.iou, 4),
        }


def analyze_pair(
    a: SVGShapeNode,
    b: SVGShapeNode,
    tol: float = 0.5,
    exact_curves: bool = True,
) -> PairRelation:
    """Compute exact topological, alignment, and relative-position relationships between a and b."""
    ba, bb = a.bbox, b.bbox
    ca, cb = a.centroid, b.centroid

    centroid_dist = ca.distance_to(cb) if (ca and cb) else 0.0
    concentric = centroid_dist <= tol and a.shape.kind not in ("line_segment", "polyline") and b.shape.kind not in ("line_segment", "polyline")

    # Alignments
    alignments: list[str] = []
    if ba and bb:
        if abs(ba.min_x - bb.min_x) <= tol:
            alignments.append("left")
        if abs(ba.max_x - bb.max_x) <= tol:
            alignments.append("right")
        if abs(ba.min_y - bb.min_y) <= tol:
            alignments.append("top")
        if abs(ba.max_y - bb.max_y) <= tol:
            alignments.append("bottom")
        if abs(ba.center.x - bb.center.x) <= tol:
            alignments.append("center_x")
        if abs(ba.center.y - bb.center.y) <= tol:
            alignments.append("center_y")

    # Directional relative positioning (where is `a` relative to `b`?)
    directions: list[str] = []
    gap_x = 0.0
    gap_y = 0.0
    if ba and bb:
        if ba.max_x < bb.min_x - tol:
            directions.append("left_of")
            gap_x = bb.min_x - ba.max_x
        elif ba.min_x > bb.max_x + tol:
            directions.append("right_of")
            gap_x = ba.min_x - bb.max_x
        if ba.max_y < bb.min_y - tol:
            directions.append("above")
            gap_y = bb.min_y - ba.max_y
        elif ba.min_y > bb.max_y + tol:
            directions.append("below")
            gap_y = ba.min_y - bb.max_y

    # Topology
    topology = "disjoint"
    inter_count = 0
    ov_area = 0.0
    iou_val = 0.0
    if ba and bb and ba.overlaps(bb, tol=tol):
        if not exact_curves:
            # Broad-phase LOD mode for dense traced paths: use bbox containment/overlap without O(M^2) curve intersection
            if ba.contains_bbox(bb, tol=tol) and a.area >= b.area:
                topology = "contains"
                ov_area = b.area
                iou_val = b.area / max(a.area, EPS)
            elif bb.contains_bbox(ba, tol=tol) and b.area >= a.area:
                topology = "contained_by"
                ov_area = a.area
                iou_val = a.area / max(b.area, EPS)
            else:
                topology = "overlaps"
                ix0 = max(ba.min_x, bb.min_x)
                iy0 = max(ba.min_y, bb.min_y)
                ix1 = min(ba.max_x, bb.max_x)
                iy1 = min(ba.max_y, bb.max_y)
                ov_area = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                union_area = max(ba.area + bb.area - ov_area, EPS)
                iou_val = ov_area / union_area
        else:
            hits = intersect_paths(a.world_path, b.world_path)
            inter_count = len(hits)
            if _path_contains_path(a, b, tol=max(tol, 1e-2)):
                topology = "contains"
                ov_area = b.area
                iou_val = b.area / max(a.area, EPS)
            elif _path_contains_path(b, a, tol=max(tol, 1e-2)):
                topology = "contained_by"
                ov_area = a.area
                iou_val = a.area / max(b.area, EPS)
            elif inter_count > 0:
                # Distinguish tangent touching vs crossing overlap by checking interior points
                a_pts = _sample_boundary_points(a, max_per_seg=4)
                b_pts = _sample_boundary_points(b, max_per_seg=4)
                a_in_b = any(point_in_path(p, b.world_path) and distance_point_to_path(p, b.world_path) > tol for p in a_pts)
                b_in_a = any(point_in_path(p, a.world_path) and distance_point_to_path(p, a.world_path) > tol for p in b_pts)
                if a_in_b or b_in_a or inter_count >= 2:
                    topology = "overlaps"
                    ov_area = overlap_area(a.world_path, b.world_path)
                    iou_val = overlap_iou(a.world_path, b.world_path)
                else:
                    topology = "touches"

    return PairRelation(
        a_id=a.node_id,
        b_id=b.node_id,
        topology=topology,
        alignments=tuple(alignments),
        directions=tuple(directions),
        concentric=concentric,
        centroid_distance=centroid_dist,
        bbox_gap_x=gap_x,
        bbox_gap_y=gap_y,
        intersection_count=inter_count,
        overlap_area=ov_area,
        iou=iou_val,
    )


@dataclass(frozen=True, slots=True)
class SymmetryReport:
    vertical_mirror_score: float
    vertical_axis_x: float | None
    vertical_pairs: tuple[tuple[str, str], ...]
    horizontal_mirror_score: float
    horizontal_axis_y: float | None
    horizontal_pairs: tuple[tuple[str, str], ...]
    rotational_symmetry_order: int | None
    rotational_center: dict[str, float] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "vertical_mirror": {
                "score": round(self.vertical_mirror_score, 3),
                "axis_x": round(self.vertical_axis_x, 4) if self.vertical_axis_x is not None else None,
                "pairs": [list(p) for p in self.vertical_pairs],
            },
            "horizontal_mirror": {
                "score": round(self.horizontal_mirror_score, 3),
                "axis_y": round(self.horizontal_axis_y, 4) if self.horizontal_axis_y is not None else None,
                "pairs": [list(p) for p in self.horizontal_pairs],
            },
            "rotational": {
                "order": self.rotational_symmetry_order,
                "center": self.rotational_center,
            },
        }


def _detect_mirror_symmetry(
    shapes: list[SVGShapeNode],
    axis: str,
    axis_val: float,
    tol: float,
) -> tuple[float, tuple[tuple[str, str], ...]]:
    if not shapes:
        return (0.0, ())
    matched: set[int] = set()
    pairs: list[tuple[str, str]] = []

    for i, si in enumerate(shapes):
        if i in matched or si.centroid is None or si.bbox is None:
            continue
        target_c = (
            Point(2.0 * axis_val - si.centroid.x, si.centroid.y)
            if axis == "x"
            else Point(si.centroid.x, 2.0 * axis_val - si.centroid.y)
        )
        # Self-symmetric on axis
        if si.centroid.almost_equal(target_c, tol=tol):
            matched.add(i)
            pairs.append((si.node_id, si.node_id))
            continue

        best_j = -1
        best_dist = tol
        for j, sj in enumerate(shapes):
            if j <= i or j in matched or sj.centroid is None or sj.bbox is None:
                continue
            d = sj.centroid.distance_to(target_c)
            if d <= best_dist and si.shape.kind == sj.shape.kind:
                if abs(si.bbox.width - sj.bbox.width) <= tol and abs(si.bbox.height - sj.bbox.height) <= tol:
                    best_dist = d
                    best_j = j
        if best_j >= 0:
            matched.add(i)
            matched.add(best_j)
            pairs.append((si.node_id, shapes[best_j].node_id))

    return (len(matched) / len(shapes), tuple(pairs))


def _detect_rotational_symmetry(shapes: list[SVGShapeNode], center: Point, tol: float) -> int | None:
    if len(shapes) < 2:
        return None
    # Check candidate orders 2..12 where non-center shapes can match rotated partners
    non_center = [s for s in shapes if s.centroid is not None and s.centroid.distance_to(center) > tol]
    if len(non_center) < 2:
        return None
    for order in (6, 8, 5, 4, 3, 2):
        if len(non_center) % order != 0 and len(non_center) < order:
            continue
        angle = 2.0 * math.pi / order
        all_ok = True
        for s in non_center:
            assert s.centroid is not None
            rot_c = center + (s.centroid - center).rotated(angle)
            found = any(
                other.centroid is not None
                and other.centroid.distance_to(rot_c) <= tol
                and other.shape.kind == s.shape.kind
                and abs(other.area - s.area) <= max(1.0, 0.05 * max(s.area, 1.0))
                for other in non_center
            )
            if not found:
                all_ok = False
                break
        if all_ok:
            return order
    return None


@dataclass(frozen=True, slots=True)
class CompositionGroup:
    """A cluster of spatially connected/related shapes forming a higher-level structural unit."""

    cluster_id: str
    member_ids: tuple[str, ...]
    motif: str
    bbox: BBox | None
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "members": list(self.member_ids),
            "motif": self.motif,
            "bbox": self.bbox.to_dict() if self.bbox else None,
            "summary": self.summary,
        }


def _detect_arrays_and_grids(shapes: list[SVGShapeNode], tol: float) -> list[dict[str, Any]]:
    """Detect evenly spaced linear arrays (rows/columns) and 2D grids."""
    patterns: list[dict[str, Any]] = []
    candidates = [s for s in shapes if s.centroid is not None and s.shape.kind not in ("line_segment", "polyline")]
    if len(candidates) < 3:
        return patterns

    # Group by (shape kind, approx size)
    by_type: dict[tuple[str, float, float], list[SVGShapeNode]] = defaultdict(list)
    for s in candidates:
        if s.bbox is None:
            continue
        by_type[(s.shape.kind, round(s.bbox.width, 0), round(s.bbox.height, 0))].append(s)

    for (kind, _, _), group in by_type.items():
        if len(group) < 3:
            continue
        # Cluster into horizontal rows by center_y
        rows: list[list[SVGShapeNode]] = []
        for s in sorted(group, key=lambda n: n.centroid.y):  # type: ignore[union-attr]
            assert s.centroid is not None
            placed = False
            for r in rows:
                assert r[0].centroid is not None
                if abs(s.centroid.y - r[0].centroid.y) <= tol:
                    r.append(s)
                    placed = True
                    break
            if not placed:
                rows.append([s])

        uniform_rows: list[tuple[list[SVGShapeNode], float]] = []
        for r in rows:
            if len(r) < 2:
                continue
            r.sort(key=lambda n: n.centroid.x)  # type: ignore[union-attr]
            steps = [r[i + 1].centroid.x - r[i].centroid.x for i in range(len(r) - 1)]  # type: ignore[union-attr]
            mean_step = sum(steps) / len(steps)
            if mean_step > tol and all(abs(st - mean_step) <= max(tol, 1.0) for st in steps):
                uniform_rows.append((r, mean_step))

        # Check 2D grid (>= 2 uniform rows with same column count & same x-step)
        if len(uniform_rows) >= 2:
            cols_0 = len(uniform_rows[0][0])
            step_0 = uniform_rows[0][1]
            if all(len(r) == cols_0 and abs(st - step_0) <= max(tol, 1.0) for r, st in uniform_rows):
                y_centers = [r[0].centroid.y for r, _ in uniform_rows]  # type: ignore[union-attr]
                y_steps = [y_centers[i + 1] - y_centers[i] for i in range(len(y_centers) - 1)]
                y_mean = sum(y_steps) / len(y_steps)
                if y_mean > tol and all(abs(ys - y_mean) <= max(tol, 1.0) for ys in y_steps):
                    patterns.append(
                        {
                            "pattern": "grid",
                            "rows": len(uniform_rows),
                            "cols": cols_0,
                            "spacing_x": round(step_0, 3),
                            "spacing_y": round(y_mean, 3),
                            "shape_kind": kind,
                            "ids": [n.node_id for r, _ in uniform_rows for n in r],
                        }
                    )
                    continue

        for r, st in uniform_rows:
            if len(r) >= 3:
                patterns.append(
                    {
                        "pattern": "horizontal_array",
                        "count": len(r),
                        "spacing": round(st, 3),
                        "shape_kind": kind,
                        "ids": [n.node_id for n in r],
                    }
                )

        # Check vertical columns (>= 3) if not already reported as grid
        cols: list[list[SVGShapeNode]] = []
        for s in sorted(group, key=lambda n: n.centroid.x):  # type: ignore[union-attr]
            assert s.centroid is not None
            placed = False
            for c in cols:
                assert c[0].centroid is not None
                if abs(s.centroid.x - c[0].centroid.x) <= tol:
                    c.append(s)
                    placed = True
                    break
            if not placed:
                cols.append([s])
        for c in cols:
            if len(c) >= 3:
                c.sort(key=lambda n: n.centroid.y)  # type: ignore[union-attr]
                steps = [c[i + 1].centroid.y - c[i].centroid.y for i in range(len(c) - 1)]  # type: ignore[union-attr]
                mean_step = sum(steps) / len(steps)
                if mean_step > tol and all(abs(st - mean_step) <= max(tol, 1.0) for st in steps):
                    patterns.append(
                        {
                            "pattern": "vertical_array",
                            "count": len(c),
                            "spacing": round(mean_step, 3),
                            "shape_kind": kind,
                            "ids": [n.node_id for n in c],
                        }
                    )

    return patterns


def _detect_connectors(shapes: list[SVGShapeNode], tol: float) -> list[dict[str, Any]]:
    """Detect open lines/curves whose start and end touch/connect two distinct closed shapes."""
    closed_shapes = [s for s in shapes if _is_closed_shape(s)]
    connectors: list[dict[str, Any]] = []
    if len(closed_shapes) < 2:
        return connectors

    snap_tol = max(tol * 4.0, 2.5)
    for s in shapes:
        if s.shape.kind not in ("line_segment", "polyline", "open_curve") or not s.world_path.subpaths:
            continue
        sp = s.world_path.subpaths[0]
        p_start = sp.start
        p_end = sp.end
        if p_start.almost_equal(p_end, tol=1.0):
            continue

        start_hits = [
            (distance_point_to_path(p_start, c.world_path), c.node_id)
            for c in closed_shapes
            if c.node_id != s.node_id
        ]
        end_hits = [
            (distance_point_to_path(p_end, c.world_path), c.node_id)
            for c in closed_shapes
            if c.node_id != s.node_id
        ]
        best_start = min(start_hits, key=lambda x: x[0])
        best_end = min(end_hits, key=lambda x: x[0])
        if best_start[0] <= snap_tol and best_end[0] <= snap_tol and best_start[1] != best_end[1]:
            connectors.append(
                {
                    "connector_id": s.node_id,
                    "from": best_start[1],
                    "to": best_end[1],
                    "length": round(s.length, 3),
                }
            )
    return connectors


@dataclass(frozen=True, slots=True)
class SceneAnalysis:
    """Complete spatial relationship and composition report for an SVGDocument."""

    pair_relations: tuple[PairRelation, ...]
    alignment_groups: dict[str, list[list[str]]]
    containment_tree: dict[str, list[str]]
    symmetry: SymmetryReport
    compositions: tuple[CompositionGroup, ...]
    repeated_shapes: list[dict[str, Any]]
    arrays_and_grids: list[dict[str, Any]] = field(default_factory=list)
    connectors: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "non_disjoint_relations": [
                r.to_dict()
                for r in self.pair_relations
                if r.topology != "disjoint" or r.alignments or r.concentric
            ],
            "alignment_groups": self.alignment_groups,
            "containment_tree": self.containment_tree,
            "symmetry": self.symmetry.to_dict(),
            "compositions": [c.to_dict() for c in self.compositions],
            "repeated_shapes": self.repeated_shapes,
            "arrays_and_grids": self.arrays_and_grids,
            "connectors": self.connectors,
        }


def should_analyze_relations(doc: SVGDocument, max_shapes: int = 100) -> bool:
    """Return True if automatic pairwise scene relation analysis is within shape-count budget."""
    return len(doc.shapes) <= max_shapes


def analyze_scene(
    doc: SVGDocument,
    tol: float = 0.5,
    exact_curves: bool | None = None,
) -> SceneAnalysis:
    """Analyze pairwise relationships, alignment, symmetry, containment, and composition."""
    shapes = doc.shapes
    if exact_curves is None:
        total_segs = sum(len(s.world_path.segments) for s in shapes)
        exact_curves = total_segs <= 5000
    pairs: list[PairRelation] = []
    for i in range(len(shapes)):
        for j in range(i + 1, len(shapes)):
            pairs.append(analyze_pair(shapes[i], shapes[j], tol=tol, exact_curves=exact_curves))

    # Alignment groups (buckets by coordinate within tol)
    alignment_axes = ("left", "right", "top", "bottom", "center_x", "center_y")
    alignment_groups: dict[str, list[list[str]]] = {}

    def coord_val(s: SVGShapeNode, axis: str) -> float | None:
        if s.bbox is None:
            return None
        return {
            "left": s.bbox.min_x,
            "right": s.bbox.max_x,
            "top": s.bbox.min_y,
            "bottom": s.bbox.max_y,
            "center_x": s.bbox.center.x,
            "center_y": s.bbox.center.y,
        }[axis]

    for axis in alignment_axes:
        items = [(coord_val(s, axis), s.node_id) for s in shapes]
        items = [(v, nid) for v, nid in items if v is not None]
        items.sort(key=lambda x: x[0])  # type: ignore[arg-type]
        groups: list[list[str]] = []
        curr: list[str] = []
        anchor: float | None = None
        for v, nid in items:
            assert v is not None
            if anchor is None or abs(v - anchor) <= tol:
                if anchor is None:
                    anchor = v
                curr.append(nid)
            else:
                if len(curr) >= 2:
                    groups.append(curr)
                curr = [nid]
                anchor = v
        if len(curr) >= 2:
            groups.append(curr)
        if groups:
            alignment_groups[axis] = groups

    # Containment tree (direct parent -> children, preferring tightest enclosing parent)
    contains_map: dict[str, list[str]] = defaultdict(list)
    contained_by: dict[str, list[str]] = defaultdict(list)
    shape_by_id = {s.node_id: s for s in shapes}
    for r in pairs:
        if r.topology == "contains":
            contains_map[r.a_id].append(r.b_id)
            contained_by[r.b_id].append(r.a_id)
        elif r.topology == "contained_by":
            contains_map[r.b_id].append(r.a_id)
            contained_by[r.a_id].append(r.b_id)

    containment_tree: dict[str, list[str]] = defaultdict(list)
    for child_id, parents in contained_by.items():
        # Immediate parent is the smallest-area container
        direct_parent = min(parents, key=lambda pid: shape_by_id[pid].area)
        containment_tree[direct_parent].append(child_id)

    # Symmetry
    s_bbox = doc.scene_bbox()
    if s_bbox is not None:
        sym_tol = max(tol, 0.01 * max(s_bbox.width, s_bbox.height, 1.0))
        vx = s_bbox.center.x
        hy = s_bbox.center.y
        v_score, v_pairs = _detect_mirror_symmetry(shapes, "x", vx, sym_tol)
        h_score, h_pairs = _detect_mirror_symmetry(shapes, "y", hy, sym_tol)
        rot_order = _detect_rotational_symmetry(shapes, s_bbox.center, sym_tol)
        rot_center = {"x": round(s_bbox.center.x, 4), "y": round(s_bbox.center.y, 4)} if rot_order else None
    else:
        vx = hy = None
        v_score = h_score = 0.0
        v_pairs = h_pairs = ()
        rot_order = None
        rot_center = None

    symmetry = SymmetryReport(
        vertical_mirror_score=v_score,
        vertical_axis_x=vx,
        vertical_pairs=v_pairs,
        horizontal_mirror_score=h_score,
        horizontal_axis_y=hy,
        horizontal_pairs=h_pairs,
        rotational_symmetry_order=rot_order,
        rotational_center=rot_center,
    )

    # Connected components by non-disjoint topology -> composition clusters
    adj: dict[str, set[str]] = {s.node_id: set() for s in shapes}
    pair_lookup: dict[tuple[str, str], PairRelation] = {}
    for r in pairs:
        pair_lookup[(r.a_id, r.b_id)] = r
        pair_lookup[(r.b_id, r.a_id)] = r
        if r.topology != "disjoint":
            adj[r.a_id].add(r.b_id)
            adj[r.b_id].add(r.a_id)

    visited: set[str] = set()
    compositions: list[CompositionGroup] = []
    c_idx = 0
    for s in shapes:
        if s.node_id in visited:
            continue
        stack = [s.node_id]
        comp: list[str] = []
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.append(cur)
            stack.extend(adj[cur] - visited)
        if len(comp) < 2:
            continue
        c_idx += 1
        comp_shapes = [shape_by_id[cid] for cid in comp]
        comp_boxes = [cs.bbox for cs in comp_shapes if cs.bbox is not None]
        c_bbox = comp_boxes[0]
        for b in comp_boxes[1:]:
            c_bbox = c_bbox.union(b)

        kinds = [cs.shape.kind for cs in comp_shapes]
        # Infer structural motif
        all_concentric = all(
            pair_lookup[(comp[0], comp[k])].concentric for k in range(1, len(comp))
        )
        if all_concentric and all(k == "circle" for k in kinds):
            motif = "concentric_circles"
        elif any(cid in containment_tree for cid in comp):
            motif = "nested_container_group"
        else:
            motif = "connected_assembly"

        kind_counts: dict[str, int] = defaultdict(int)
        for k in kinds:
            kind_counts[k] += 1
        summary = ", ".join(f"{cnt} {k}" for k, cnt in sorted(kind_counts.items()))
        compositions.append(
            CompositionGroup(
                cluster_id=f"assembly_{c_idx}",
                member_ids=tuple(comp),
                motif=motif,
                bbox=c_bbox,
                summary=summary,
            )
        )

    # Repeated / congruent shapes (same kind + matching dimensions/area)
    buckets: dict[tuple[str, float, float, float], list[str]] = defaultdict(list)
    for s in shapes:
        w = round(s.bbox.width, 1) if s.bbox else 0.0
        h = round(s.bbox.height, 1) if s.bbox else 0.0
        a = round(s.area, 1)
        buckets[(s.shape.kind, w, h, a)].append(s.node_id)
    repeated = [
        {"shape_kind": k[0], "count": len(ids), "ids": ids, "area": k[3]}
        for k, ids in buckets.items()
        if len(ids) >= 2
    ]

    return SceneAnalysis(
        pair_relations=tuple(pairs),
        alignment_groups=alignment_groups,
        containment_tree=dict(containment_tree),
        symmetry=symmetry,
        compositions=tuple(compositions),
        repeated_shapes=repeated,
        arrays_and_grids=_detect_arrays_and_grids(shapes, tol=tol),
        connectors=_detect_connectors(shapes, tol=tol),
    )
