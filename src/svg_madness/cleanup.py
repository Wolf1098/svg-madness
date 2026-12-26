"""Cleanup, simplification, despeckling, and hole-aware decomposition for traced/noisy SVGs."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

from .geometry import (
    path_area,
    path_to_polygons,
    point_in_path,
    segment_length,
    subpath_bbox,
    subpath_length,
    subpath_signed_area,
)
from .path import ArcSegment, CubicBezier, LineSegment, QuadraticBezier, Segment, Subpath, SVGPath
from .transform import EPS, BBox, Point

if TYPE_CHECKING:
    from .parser import SVGDocument, SVGShapeNode


def _rdp(pts: list[Point], epsilon: float) -> list[Point]:
    """Ramer-Douglas-Peucker polyline simplification."""
    if len(pts) <= 2 or epsilon <= 0:
        return list(pts)
    start, end = pts[0], pts[-1]
    line_vec = end - start
    line_len = line_vec.norm()

    max_dist = -1.0
    max_idx = -1
    for i in range(1, len(pts) - 1):
        p = pts[i]
        if line_len <= EPS:
            d = p.distance_to(start)
        else:
            d = abs((p - start).cross(line_vec)) / line_len
        if d > max_dist:
            max_dist = d
            max_idx = i

    if max_dist > epsilon and max_idx > 0:
        left = _rdp(pts[: max_idx + 1], epsilon)
        right = _rdp(pts[max_idx:], epsilon)
        return left[:-1] + right
    return [start, end]


def simplify_subpath(sp: Subpath, tolerance: float = 0.5, min_segment_len: float = 1e-3) -> Subpath:
    """Simplify a noisy/traced subpath while preserving closed topology and curved fidelity."""
    # First drop zero-length micro-segments
    kept: list[Segment] = []
    for seg in sp.segments:
        if segment_length(seg) > min_segment_len:
            kept.append(seg)
    if not kept:
        return Subpath(start=sp.start, segments=(), closed=sp.closed)

    # Re-stitch endpoints after dropping micro-segments
    stitched: list[Segment] = []
    cur = sp.start
    for idx, seg in enumerate(kept):
        end_pt = sp.start if (sp.closed and idx == len(kept) - 1) else seg.end
        if isinstance(seg, LineSegment):
            stitched.append(LineSegment(cur, end_pt, is_close=seg.is_close))
        elif isinstance(seg, QuadraticBezier):
            stitched.append(QuadraticBezier(cur, seg.control, end_pt))
        elif isinstance(seg, CubicBezier):
            stitched.append(CubicBezier(cur, seg.control1, seg.control2, end_pt))
        else:
            stitched.append(
                ArcSegment(
                    cur,
                    seg.rx,
                    seg.ry,
                    seg.x_axis_rotation_deg,
                    seg.large_arc,
                    seg.sweep,
                    end_pt,
                )
            )
        cur = end_pt

    if tolerance <= 0:
        return Subpath(start=sp.start, segments=tuple(stitched), closed=sp.closed)

    # Simplify consecutive runs of LineSegments (or nearly-flat curves) via RDP
    def is_nearly_flat(seg: Segment) -> bool:
        if isinstance(seg, LineSegment):
            return True
        if isinstance(seg, QuadraticBezier):
            chord = seg.end - seg.start
            cl = chord.norm()
            d = seg.control.distance_to(seg.start) if cl <= EPS else abs((seg.control - seg.start).cross(chord)) / cl
            return d <= tolerance * 0.5
        if isinstance(seg, CubicBezier):
            chord = seg.end - seg.start
            cl = chord.norm()
            if cl <= EPS:
                d = max(seg.control1.distance_to(seg.start), seg.control2.distance_to(seg.start))
            else:
                d = max(
                    abs((seg.control1 - seg.start).cross(chord)) / cl,
                    abs((seg.control2 - seg.start).cross(chord)) / cl,
                )
            return d <= tolerance * 0.5
        return False

    out_segs: list[Segment] = []
    line_run: list[Point] = []

    def flush_line_run(is_final_close: bool = False) -> None:
        nonlocal line_run
        if len(line_run) >= 2:
            simplified = _rdp(line_run, tolerance)
            for i in range(len(simplified) - 1):
                is_c = is_final_close and (i == len(simplified) - 2) and sp.closed
                out_segs.append(LineSegment(simplified[i], simplified[i + 1], is_close=is_c))
        line_run = []

    for idx, seg in enumerate(stitched):
        if is_nearly_flat(seg):
            if not line_run:
                line_run.append(seg.start)
            line_run.append(seg.end)
        else:
            flush_line_run(False)
            out_segs.append(seg)
    flush_line_run(is_final_close=True)

    # Also simplify closed corner if first and last segments are collinear lines
    if sp.closed and len(out_segs) >= 3 and isinstance(out_segs[0], LineSegment) and isinstance(out_segs[-1], LineSegment):
        v1 = out_segs[-1].end - out_segs[-1].start
        v2 = out_segs[0].end - out_segs[0].start
        if v1.norm() > EPS and v2.norm() > EPS:
            # Perpendicular distance from shared vertex out_segs[0].start to chord (out_segs[-1].start -> out_segs[0].end)
            chord = out_segs[0].end - out_segs[-1].start
            cl = chord.norm()
            if cl > EPS:
                perp = abs((out_segs[0].start - out_segs[-1].start).cross(chord)) / cl
                if perp <= tolerance and v1.dot(v2) > 0:
                    merged = LineSegment(out_segs[-1].start, out_segs[0].end)
                    out_segs = [merged] + out_segs[1:-1]
                    return Subpath(start=merged.start, segments=tuple(out_segs), closed=True)

    if not out_segs:
        return Subpath(start=sp.start, segments=(), closed=sp.closed)
    return Subpath(start=out_segs[0].start, segments=tuple(out_segs), closed=sp.closed)


def simplify_path(path: SVGPath, tolerance: float = 0.5, min_segment_len: float = 1e-3) -> SVGPath:
    """Simplify all subpaths in an SVGPath."""
    subpaths = tuple(
        s
        for sp in path.subpaths
        if (s := simplify_subpath(sp, tolerance=tolerance, min_segment_len=min_segment_len)).segments
    )
    return SVGPath(subpaths=subpaths)


def despeckle_path(
    path: SVGPath,
    min_area: float = 4.0,
    min_length: float = 4.0,
    min_thickness: float = 0.0,
) -> tuple[SVGPath, int]:
    """Remove tiny dust speckles and thin anti-aliased fringe slivers from traced paths.

    `min_thickness` drops thin closed ribbons whose hydraulic thickness (2 * area / perimeter)
    is below threshold—effective for smeared AA halos from rasterized alpha edges.
    Returns (cleaned_path, removed_count).
    """
    kept: list[Subpath] = []
    removed = 0
    for sp in path.subpaths:
        if sp.closed:
            area = abs(subpath_signed_area(sp))
            if area < min_area:
                # Only compute full arc length if needed for length fallback
                if subpath_length(sp) < min_length * 4.0:
                    removed += 1
                    continue
            if min_thickness > 0.0:
                length = subpath_length(sp)
                if length > EPS and (2.0 * area / length) < min_thickness:
                    removed += 1
                    continue
        else:
            if subpath_length(sp) < min_length:
                removed += 1
                continue
        kept.append(sp)
    return (SVGPath(subpaths=tuple(kept)), removed)


def split_compound_path_with_holes(path: SVGPath) -> list[SVGPath]:
    """Split a multi-subpath compound SVGPath into standalone islands, keeping holes with their enclosing outer shell.

    Uses containment depth (even depth = outer shell, odd depth = hole) so traced glyphs/silhouettes
    with cutouts stay intact as single shapes while disconnected islands become separate SVGPaths.
    """
    if len(path.subpaths) <= 1:
        return [path] if path.subpaths else []

    n = len(path.subpaths)
    single_paths = [SVGPath(subpaths=(sp,)) for sp in path.subpaths]
    bboxes = [subpath_bbox(sp) for sp in path.subpaths]
    areas = [abs(subpath_signed_area(sp)) if sp.closed else 0.0 for sp in path.subpaths]

    # For each subpath i, find all closed subpaths j that strictly contain i
    parents: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        sp_i = path.subpaths[i]
        probe = sp_i.start
        if sp_i.segments:
            probe = sp_i.segments[0].point_at(0.5)
        bi = bboxes[i]
        for j in range(n):
            if i == j or not path.subpaths[j].closed:
                continue
            bj = bboxes[j]
            if bi is None or bj is None or not bj.contains_bbox(bi, tol=1e-3):
                continue
            if areas[j] <= areas[i] + 1e-6:
                continue
            if point_in_path(probe, single_paths[j]):
                parents[i].append(j)

    # Group odd-depth holes with their immediate even-depth outer ancestor
    groups: dict[int, list[Subpath]] = {}
    for i in range(n):
        depth = len(parents[i])
        if depth % 2 == 0 or not path.subpaths[i].closed:
            groups.setdefault(i, []).append(path.subpaths[i])

    for i in range(n):
        depth = len(parents[i])
        if depth % 2 == 1 and path.subpaths[i].closed:
            # Immediate enclosing shell is smallest-area parent
            direct_parent = min(parents[i], key=lambda j: areas[j])
            groups.setdefault(direct_parent, []).append(path.subpaths[i])

    return [SVGPath(subpaths=tuple(sps)) for _, sps in sorted(groups.items())]


def _chord_length_params(pts: list[Point]) -> list[float]:
    u = [0.0]
    for i in range(1, len(pts)):
        u.append(u[-1] + pts[i].distance_to(pts[i - 1]))
    total = u[-1]
    if total <= EPS:
        return [i / max(1, len(pts) - 1) for i in range(len(pts))]
    return [x / total for x in u]


def _generate_cubic_from_params(
    pts: list[Point],
    u: list[float],
    t_hat1: Point,
    t_hat2: Point,
) -> CubicBezier:
    p0, pn = pts[0], pts[-1]
    c = [[0.0, 0.0], [0.0, 0.0]]
    x = [0.0, 0.0]
    for p, ui in zip(pts, u):
        mt = 1.0 - ui
        b0 = mt * mt * mt
        b1 = 3.0 * mt * mt * ui
        b2 = 3.0 * mt * ui * ui
        b3 = ui * ui * ui
        a1 = t_hat1 * b1
        a2 = t_hat2 * b2
        c[0][0] += a1.dot(a1)
        c[0][1] += a1.dot(a2)
        c[1][0] = c[0][1]
        c[1][1] += a2.dot(a2)
        tmp = p - (p0 * (b0 + b1) + pn * (b2 + b3))
        x[0] += a1.dot(tmp)
        x[1] += a2.dot(tmp)

    det_c = c[0][0] * c[1][1] - c[0][1] * c[1][0]
    alpha1 = alpha2 = 0.0
    if abs(det_c) > 1e-12:
        alpha1 = (x[0] * c[1][1] - x[1] * c[0][1]) / det_c
        alpha2 = (c[0][0] * x[1] - c[1][0] * x[0]) / det_c

    seg_len = p0.distance_to(pn)
    min_alpha = 1e-6 * max(seg_len, 1.0)
    if alpha1 < min_alpha or alpha2 < min_alpha:
        alpha1 = alpha2 = seg_len / 3.0

    return CubicBezier(p0, p0 + t_hat1 * alpha1, pn + t_hat2 * alpha2, pn)


def _reparameterize(pts: list[Point], u: list[float], bez: CubicBezier) -> list[float]:
    out = [0.0]
    for i in range(1, len(pts) - 1):
        ui = u[i]
        q = bez.point_at(ui)
        d1 = bez.derivative_at(ui)
        d2 = bez.second_derivative_at(ui)
        diff = q - pts[i]
        denom = d1.norm_sq() + diff.dot(d2)
        if abs(denom) > 1e-12:
            nxt = ui - diff.dot(d1) / denom
            out.append(max(0.0, min(1.0, nxt)))
        else:
            out.append(ui)
    out.append(1.0)
    return out


def _fit_cubic_recursive(
    pts: list[Point],
    t_hat1: Point,
    t_hat2: Point,
    tol: float,
    depth: int = 0,
) -> list[Segment]:
    if len(pts) <= 1:
        return []
    if len(pts) == 2:
        return [LineSegment(pts[0], pts[1])]

    # Check if all intermediate points already lie within tol*0.5 of straight chord
    chord = pts[-1] - pts[0]
    cl = chord.norm()
    if cl > EPS:
        max_line_err = max(abs((p - pts[0]).cross(chord)) / cl for p in pts[1:-1])
        if max_line_err <= tol * 0.5:
            return [LineSegment(pts[0], pts[-1])]

    u = _chord_length_params(pts)
    bez = _generate_cubic_from_params(pts, u, t_hat1, t_hat2)

    tol_sq = tol * tol
    iter_tol_sq = (4.0 * tol) ** 2

    def max_err(b: CubicBezier, params: list[float]) -> tuple[float, int]:
        best_e = 0.0
        best_idx = len(pts) // 2
        for i in range(1, len(pts) - 1):
            e = (b.point_at(params[i]) - pts[i]).norm_sq()
            if e > best_e:
                best_e = e
                best_idx = i
        return (best_e, best_idx)

    err, split_idx = max_err(bez, u)
    if err <= tol_sq or depth >= 10:
        return [bez]

    if err < iter_tol_sq:
        for _ in range(4):
            u = _reparameterize(pts, u, bez)
            bez = _generate_cubic_from_params(pts, u, t_hat1, t_hat2)
            err, split_idx = max_err(bez, u)
            if err <= tol_sq:
                return [bez]

    split_idx = max(1, min(len(pts) - 2, split_idx))
    t_center = (pts[split_idx - 1] - pts[split_idx + 1]).normalized()
    if t_center.norm() <= EPS:
        t_center = (pts[split_idx - 1] - pts[split_idx]).normalized()
    left = _fit_cubic_recursive(pts[: split_idx + 1], t_hat1, t_center, tol, depth + 1)
    right = _fit_cubic_recursive(pts[split_idx:], -t_center, t_hat2, tol, depth + 1)
    return left + right


def fit_cubic_beziers(
    pts: list[Point],
    tolerance: float = 0.75,
    corner_angle_deg: float = 38.0,
    closed: bool = False,
) -> list[Segment]:
    """Fit minimal corner-preserving smooth CubicBeziers & LineSegments (Schneider algorithm)."""
    if len(pts) < 2:
        return []
    if closed and len(pts) > 2 and not pts[-1].almost_equal(pts[0], tol=1e-6):
        pts = pts + [pts[0]]

    # Deduplicate tiny consecutive steps
    deduped = [pts[0]]
    for p in pts[1:]:
        if p.distance_to(deduped[-1]) > 1e-4:
            deduped.append(p)
    if closed and len(deduped) > 2 and not deduped[-1].almost_equal(deduped[0], tol=1e-4):
        deduped.append(deduped[0])
    if len(deduped) < 2:
        return []

    # Identify sharp corner indices to break into smooth spans
    n = len(deduped)
    corners: list[int] = [0]
    if closed and n >= 4:
        # Rotate start to a real corner if any exists so smooth curves aren't split mid-arc
        ring = deduped[:-1]
        m = len(ring)
        corner_flags = [False] * m
        for i in range(m):
            v1 = (ring[i] - ring[(i - 1) % m]).normalized()
            v2 = (ring[(i + 1) % m] - ring[i]).normalized()
            if v1.norm() > EPS and v2.norm() > EPS:
                ang = math.degrees(math.acos(max(-1.0, min(1.0, v1.dot(v2)))))
                if ang >= corner_angle_deg:
                    corner_flags[i] = True
        if any(corner_flags):
            first_c = corner_flags.index(True)
            ring = ring[first_c:] + ring[:first_c]
            deduped = ring + [ring[0]]
            n = len(deduped)

    for i in range(1, n - 1):
        v1 = (deduped[i] - deduped[i - 1]).normalized()
        v2 = (deduped[i + 1] - deduped[i]).normalized()
        if v1.norm() > EPS and v2.norm() > EPS:
            ang = math.degrees(math.acos(max(-1.0, min(1.0, v1.dot(v2)))))
            if ang >= corner_angle_deg:
                corners.append(i)
    corners.append(n - 1)

    out: list[Segment] = []
    is_smooth_closed = closed and len(corners) == 2 and len(deduped) >= 4
    for k in range(len(corners) - 1):
        span = deduped[corners[k] : corners[k + 1] + 1]
        if len(span) < 2:
            continue
        if is_smooth_closed:
            # Continuous centered tangent across the closed start/end seam
            seam_t = (span[1] - span[-2]).normalized()
            t1 = seam_t if seam_t.norm() > EPS else (span[1] - span[0]).normalized()
            t2 = -t1
        else:
            t1 = (span[1] - span[0]).normalized()
            t2 = (span[-2] - span[-1]).normalized()
        if t1.norm() <= EPS or t2.norm() <= EPS:
            continue
        out.extend(_fit_cubic_recursive(span, t1, t2, tolerance))

    if closed and out and isinstance(out[-1], LineSegment):
        last = out[-1]
        out[-1] = LineSegment(last.start, last.end, is_close=True)
    return out


def smooth_subpath(sp: Subpath, tolerance: float = 0.75, corner_angle_deg: float = 38.0) -> Subpath:
    """Refit noisy/jagged traced subpath segments into minimal smooth cubic Beziers & straight lines."""
    if not sp.segments:
        return sp
    # Adaptive flatten first so noisy micro-beziers become sample points, then refit
    flat_tol = max(0.05, tolerance * 0.25)
    polys = path_to_polygons(SVGPath(subpaths=(sp,)), flatness=flat_tol)
    if not polys or len(polys[0]) < 2:
        return sp
    fitted = fit_cubic_beziers(
        polys[0],
        tolerance=tolerance,
        corner_angle_deg=corner_angle_deg,
        closed=sp.closed,
    )
    if not fitted:
        return sp
    return Subpath(start=fitted[0].start, segments=tuple(fitted), closed=sp.closed)


def smooth_path(path: SVGPath, tolerance: float = 0.75, corner_angle_deg: float = 38.0) -> SVGPath:
    """Smooth and compress all subpaths in a traced/noisy SVGPath."""
    subpaths = tuple(
        s
        for sp in path.subpaths
        if (s := smooth_subpath(sp, tolerance=tolerance, corner_angle_deg=corner_angle_deg)).segments
    )
    return SVGPath(subpaths=subpaths)


_HEX_COLOR_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
_RGB_COLOR_RE = re.compile(r"^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*[\d.]+)?\s*\)$")
_NAMED_RGB = {
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "red": (255, 0, 0),
    "green": (0, 128, 0),
    "blue": (0, 0, 255),
    "yellow": (255, 255, 0),
    "cyan": (0, 255, 255),
    "magenta": (255, 0, 255),
    "gray": (128, 128, 128),
    "grey": (128, 128, 128),
}


def parse_rgb_color(color: str | None) -> tuple[int, int, int] | None:
    """Parse common CSS/SVG color strings (#rgb, #rrggbb, rgb(...)) into (r, g, b)."""
    if not color:
        return None
    s = color.strip().lower()
    if s in ("none", "transparent", "currentcolor"):
        return None
    if s in _NAMED_RGB:
        return _NAMED_RGB[s]
    m_hex = _HEX_COLOR_RE.match(s)
    if m_hex:
        h = m_hex.group(1)
        if len(h) in (3, 4):
            return (int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16))
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    m_rgb = _RGB_COLOR_RE.match(s)
    if m_rgb:
        return (
            min(255, int(m_rgb.group(1))),
            min(255, int(m_rgb.group(2))),
            min(255, int(m_rgb.group(3))),
        )
    return None


def normalized_fill(node: SVGShapeNode) -> str:
    """Return normalized lowercase fill value for a parsed shape node."""
    raw = node.styles.get("fill")
    if raw is None:
        return "(unspecified)"
    return raw.strip().lower() or "(unspecified)"


def shapes_are_geometric_duplicates(
    a: SVGShapeNode,
    b: SVGShapeNode,
    rel_tol: float = 1e-3,
    abs_tol: float = 1e-2,
) -> bool:
    """Return True when two shapes occupy essentially identical world geometry."""
    if len(a.world_path.subpaths) != len(b.world_path.subpaths):
        return False
    if a.bbox is None or b.bbox is None:
        return False
    area_tol = max(abs_tol, max(a.area, b.area) * rel_tol)
    if abs(a.area - b.area) > area_tol:
        return False
    len_tol = max(abs_tol, max(a.length, b.length) * rel_tol)
    if abs(a.length - b.length) > len_tol:
        return False
    span = max(a.bbox.width, a.bbox.height, b.bbox.width, b.bbox.height, 0.0)
    bb_tol = max(abs_tol, span * rel_tol)
    return (
        abs(a.bbox.min_x - b.bbox.min_x) <= bb_tol
        and abs(a.bbox.min_y - b.bbox.min_y) <= bb_tol
        and abs(a.bbox.max_x - b.bbox.max_x) <= bb_tol
        and abs(a.bbox.max_y - b.bbox.max_y) <= bb_tol
    )


def find_duplicate_layers(
    shapes: Sequence[SVGShapeNode],
    rel_tol: float = 1e-3,
    abs_tol: float = 1e-2,
    same_fill_only: bool = False,
) -> list[list[str]]:
    """Group shape IDs (in DOM order) that share identical/near-identical world geometry."""
    indexed = sorted(
        [(idx, s) for idx, s in enumerate(shapes) if s.bbox is not None and (s.area > EPS or s.length > EPS)],
        key=lambda item: item[1].area,
    )
    parent = list(range(len(shapes)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a_idx: int, b_idx: int) -> None:
        ra, rb = find(a_idx), find(b_idx)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for pos, (i, si) in enumerate(indexed):
        max_area = si.area + max(abs_tol, si.area * rel_tol)
        fill_i = normalized_fill(si) if same_fill_only else ""
        for pos2 in range(pos + 1, len(indexed)):
            j, sj = indexed[pos2]
            if sj.area > max_area:
                break
            if same_fill_only and normalized_fill(sj) != fill_i:
                continue
            if shapes_are_geometric_duplicates(si, sj, rel_tol=rel_tol, abs_tol=abs_tol):
                union(i, j)

    groups_by_root: dict[int, list[str]] = defaultdict(list)
    for idx, s in enumerate(shapes):
        groups_by_root[find(idx)].append(s.node_id)
    return [ids for ids in groups_by_root.values() if len(ids) >= 2]


def summarize_fill_layers(
    doc: SVGDocument,
    color_distance_tol: float = 18.0,
    max_ids_per_layer: int = 20,
) -> dict[str, Any]:
    """Summarize shapes grouped by fill color, flagging near-duplicate color ramps and geometry layers."""
    by_fill: dict[str, list[SVGShapeNode]] = defaultdict(list)
    for s in doc.shapes:
        by_fill[normalized_fill(s)].append(s)

    layers: list[dict[str, Any]] = []
    parsed_colors: dict[str, tuple[int, int, int]] = {}
    for fill, items in sorted(
        by_fill.items(),
        key=lambda kv: (-sum(n.area for n in kv[1]), -len(kv[1]), kv[0]),
    ):
        rgb = parse_rgb_color(fill)
        if rgb is not None:
            parsed_colors[fill] = rgb
        subpaths = sum(len(n.world_path.subpaths) for n in items)
        segments = sum(len(n.world_path.segments) for n in items)
        tags = sorted({n.tag for n in items})
        sample_ids = [n.node_id for n in items[:max_ids_per_layer]]
        layers.append(
            {
                "fill": fill,
                "rgb": list(rgb) if rgb is not None else None,
                "shape_count": len(items),
                "subpath_count": subpaths,
                "segment_count": segments,
                "total_area": round(sum(n.area for n in items), 3),
                "total_length": round(sum(n.length for n in items), 3),
                "tags": tags,
                "sample_ids": sample_ids,
                "truncated_ids": len(items) > max_ids_per_layer,
            }
        )

    ramp_pairs: list[dict[str, Any]] = []
    rgb_keys = list(parsed_colors.keys())
    for i in range(len(rgb_keys)):
        c1 = parsed_colors[rgb_keys[i]]
        for j in range(i + 1, len(rgb_keys)):
            c2 = parsed_colors[rgb_keys[j]]
            dist = math.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2 + (c1[2] - c2[2]) ** 2)
            if dist <= color_distance_tol:
                ramp_pairs.append(
                    {
                        "fill_a": rgb_keys[i],
                        "fill_b": rgb_keys[j],
                        "rgb_distance": round(dist, 2),
                    }
                )
    ramp_pairs.sort(key=lambda item: item["rgb_distance"])

    dup_groups = find_duplicate_layers(doc.shapes)
    return {
        "layer_count": len(layers),
        "layers": layers,
        "similar_color_ramp_pairs": ramp_pairs,
        "duplicate_geometry_groups": dup_groups,
    }
