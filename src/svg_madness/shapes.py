"""Deterministic geometric shape recognition from SVG paths."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .geometry import (
    path_area,
    path_bbox,
    path_centroid,
    path_length,
    path_self_intersections,
    path_to_polygons,
    segment_curvature_stats,
    segment_length,
    subpath_bbox,
    subpath_length,
)
from .path import ArcSegment, CubicBezier, LineSegment, QuadraticBezier, Segment, Subpath, SVGPath
from .transform import EPS, Point


@dataclass(frozen=True, slots=True)
class ShapeClassification:
    """Result of deterministic geometric shape recognition."""

    kind: str
    subtype: str | None = None
    confidence: float = 1.0
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "confidence": round(self.confidence, 4),
            "properties": self.properties,
        }
        if self.subtype is not None:
            out["subtype"] = self.subtype
        return out


def _simplify_polygon_vertices(sp: Subpath, tol: float = 1e-4) -> list[Point] | None:
    """If subpath consists solely of straight LineSegments, return simplified corner vertices."""
    if not sp.segments:
        return None
    if not all(isinstance(s, LineSegment) for s in sp.segments):
        return None

    raw: list[Point] = [sp.start]
    for s in sp.segments:
        if not s.end.almost_equal(raw[-1], tol=tol):
            raw.append(s.end)

    if sp.closed and len(raw) > 1 and raw[-1].almost_equal(raw[0], tol=tol):
        raw.pop()

    if len(raw) < 2:
        return raw

    # Merge collinear consecutive vertices
    changed = True
    pts = raw
    while changed and len(pts) >= 3:
        changed = False
        nxt_pts: list[Point] = []
        n = len(pts)
        for i in range(n):
            if not sp.closed and (i == 0 or i == n - 1):
                nxt_pts.append(pts[i])
                continue
            prev_p = pts[(i - 1) % n]
            curr_p = pts[i]
            next_p = pts[(i + 1) % n]
            v1 = curr_p - prev_p
            v2 = next_p - curr_p
            l1, l2 = v1.norm(), v2.norm()
            if l1 <= tol or l2 <= tol:
                changed = True
                continue
            # Collinear in same direction
            if abs(v1.cross(v2)) <= tol * (l1 * l2) and v1.dot(v2) > 0:
                changed = True
                continue
            nxt_pts.append(curr_p)
        pts = nxt_pts
    return pts


def _angle_deg_at(prev_p: Point, curr_p: Point, next_p: Point) -> float:
    u = prev_p - curr_p
    v = next_p - curr_p
    nu, nv = u.norm(), v.norm()
    if nu <= EPS or nv <= EPS:
        return 0.0
    c = max(-1.0, min(1.0, u.dot(v) / (nu * nv)))
    return math.degrees(math.acos(c))


def _is_convex_polygon(pts: list[Point]) -> bool:
    n = len(pts)
    if n < 3:
        return False
    sign = 0
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        c = pts[(i + 2) % n]
        cross = (b - a).cross(c - b)
        if abs(cross) > 1e-6:
            s = 1 if cross > 0 else -1
            if sign == 0:
                sign = s
            elif sign != s:
                return False
    return sign != 0


def _classify_polygon(pts: list[Point], area: float, perimeter: float) -> ShapeClassification:
    n = len(pts)
    if n < 3:
        return ShapeClassification("degenerate_polygon", properties={"vertex_count": n})

    sides = [pts[i].distance_to(pts[(i + 1) % n]) for i in range(n)]
    angles = [_angle_deg_at(pts[(i - 1) % n], pts[i], pts[(i + 1) % n]) for i in range(n)]
    mean_side = sum(sides) / n
    rel_tol = max(1e-4, 1e-3 * mean_side)
    ang_tol = 0.25  # degrees

    cx = sum(p.x for p in pts) / n
    cy = sum(p.y for p in pts) / n
    center = Point(cx, cy)

    if n == 3:
        s_sorted = sorted(sides)
        eq_01 = abs(s_sorted[0] - s_sorted[1]) <= rel_tol
        eq_12 = abs(s_sorted[1] - s_sorted[2]) <= rel_tol
        has_right = any(abs(a - 90.0) <= ang_tol for a in angles)
        if eq_01 and eq_12:
            subtype = "equilateral_triangle"
        elif has_right and (eq_01 or eq_12):
            subtype = "right_isosceles_triangle"
        elif has_right:
            subtype = "right_triangle"
        elif eq_01 or eq_12:
            subtype = "isosceles_triangle"
        else:
            subtype = "scalene_triangle"
        return ShapeClassification(
            kind="triangle",
            subtype=subtype,
            properties={
                "vertex_count": 3,
                "side_lengths": [round(s, 4) for s in sides],
                "interior_angles_deg": [round(a, 3) for a in angles],
                "area": round(area, 4),
                "perimeter": round(perimeter, 4),
                "center": {"x": round(center.x, 4), "y": round(center.y, 4)},
            },
        )

    if n == 4:
        all_right = all(abs(a - 90.0) <= ang_tol for a in angles)
        all_equal_sides = all(abs(s - mean_side) <= rel_tol for s in sides)
        opp_equal = abs(sides[0] - sides[2]) <= rel_tol and abs(sides[1] - sides[3]) <= rel_tol

        # Edge direction angle of first side in [0, 180)
        e0 = pts[1] - pts[0]
        rot_deg = math.degrees(math.atan2(e0.y, e0.x))

        if all_right and all_equal_sides:
            return ShapeClassification(
                kind="square",
                properties={
                    "side": round(mean_side, 4),
                    "area": round(area, 4),
                    "perimeter": round(perimeter, 4),
                    "rotation_deg": round(rot_deg % 90.0, 4),
                    "center": {"x": round(center.x, 4), "y": round(center.y, 4)},
                },
            )
        if all_right and opp_equal:
            w, h = sides[0], sides[1]
            return ShapeClassification(
                kind="rectangle",
                properties={
                    "width": round(w, 4),
                    "height": round(h, 4),
                    "aspect_ratio": round(max(w, h) / max(min(w, h), EPS), 4),
                    "area": round(area, 4),
                    "perimeter": round(perimeter, 4),
                    "rotation_deg": round(rot_deg, 4),
                    "center": {"x": round(center.x, 4), "y": round(center.y, 4)},
                },
            )
        if all_equal_sides:
            return ShapeClassification(
                kind="rhombus",
                properties={
                    "side": round(mean_side, 4),
                    "interior_angles_deg": [round(a, 3) for a in angles],
                    "area": round(area, 4),
                    "perimeter": round(perimeter, 4),
                    "center": {"x": round(center.x, 4), "y": round(center.y, 4)},
                },
            )

        # Check parallel edges
        e1 = pts[2] - pts[1]
        e2 = pts[3] - pts[2]
        e3 = pts[0] - pts[3]
        p02 = abs(e0.cross(e2)) <= rel_tol * max(e0.norm(), e2.norm(), 1.0)
        p13 = abs(e1.cross(e3)) <= rel_tol * max(e1.norm(), e3.norm(), 1.0)
        if p02 and p13:
            return ShapeClassification(
                kind="parallelogram",
                properties={
                    "side_lengths": [round(s, 4) for s in sides],
                    "interior_angles_deg": [round(a, 3) for a in angles],
                    "area": round(area, 4),
                    "perimeter": round(perimeter, 4),
                    "center": {"x": round(center.x, 4), "y": round(center.y, 4)},
                },
            )
        if p02 or p13:
            return ShapeClassification(
                kind="trapezoid",
                properties={
                    "side_lengths": [round(s, 4) for s in sides],
                    "interior_angles_deg": [round(a, 3) for a in angles],
                    "area": round(area, 4),
                    "perimeter": round(perimeter, 4),
                    "center": {"x": round(center.x, 4), "y": round(center.y, 4)},
                },
            )
        return ShapeClassification(
            kind="quadrilateral",
            properties={
                "side_lengths": [round(s, 4) for s in sides],
                "interior_angles_deg": [round(a, 3) for a in angles],
                "convex": _is_convex_polygon(pts),
                "area": round(area, 4),
                "perimeter": round(perimeter, 4),
            },
        )

    # n >= 5
    expected_reg_angle = 180.0 * (n - 2) / n
    all_eq_sides = all(abs(s - mean_side) <= rel_tol for s in sides)
    all_eq_angles = all(abs(a - expected_reg_angle) <= ang_tol for a in angles)
    if all_eq_sides and all_eq_angles:
        poly_names = {
            5: "regular_pentagon",
            6: "regular_hexagon",
            7: "regular_heptagon",
            8: "regular_octagon",
            10: "regular_decagon",
            12: "regular_dodecagon",
        }
        radius = sum(p.distance_to(center) for p in pts) / n
        return ShapeClassification(
            kind="regular_polygon",
            subtype=poly_names.get(n, f"regular_{n}_gon"),
            properties={
                "sides": n,
                "side_length": round(mean_side, 4),
                "circumradius": round(radius, 4),
                "area": round(area, 4),
                "perimeter": round(perimeter, 4),
                "center": {"x": round(center.x, 4), "y": round(center.y, 4)},
            },
        )

    # Check star polygon (even vertex count >= 6, alternating radii from centroid)
    if n >= 6 and n % 2 == 0:
        radii = [p.distance_to(center) for p in pts]
        even_r = radii[0::2]
        odd_r = radii[1::2]
        even_mean = sum(even_r) / len(even_r)
        odd_mean = sum(odd_r) / len(odd_r)
        if abs(even_mean - odd_mean) > 0.1 * max(even_mean, odd_mean):
            even_ok = all(abs(r - even_mean) <= max(1e-3, 0.02 * even_mean) for r in even_r)
            odd_ok = all(abs(r - odd_mean) <= max(1e-3, 0.02 * odd_mean) for r in odd_r)
            if even_ok and odd_ok:
                outer_r = max(even_mean, odd_mean)
                inner_r = min(even_mean, odd_mean)
                return ShapeClassification(
                    kind="star_polygon",
                    subtype=f"{n // 2}_pointed_star",
                    properties={
                        "points": n // 2,
                        "outer_radius": round(outer_r, 4),
                        "inner_radius": round(inner_r, 4),
                        "area": round(area, 4),
                        "perimeter": round(perimeter, 4),
                        "center": {"x": round(center.x, 4), "y": round(center.y, 4)},
                    },
                )

    return ShapeClassification(
        kind="polygon",
        properties={
            "vertex_count": n,
            "convex": _is_convex_polygon(pts),
            "area": round(area, 4),
            "perimeter": round(perimeter, 4),
            "center": {"x": round(center.x, 4), "y": round(center.y, 4)},
        },
    )


def _check_arc_circle_or_ellipse(sp: Subpath, area: float, perimeter: float) -> ShapeClassification | None:
    if not sp.closed or not sp.segments:
        return None
    arcs = [s for s in sp.segments if isinstance(s, ArcSegment)]
    if len(arcs) != len(sp.segments):
        return None
    cps = [a.center_parameterization() for a in arcs]
    if any(cp is None for cp in cps):
        return None

    c0, rx0, ry0, phi0, _, dtheta0 = cps[0]  # type: ignore[misc]
    tol = max(1e-4, 1e-3 * max(rx0, ry0))
    total_dtheta = dtheta0
    for cp in cps[1:]:
        c, rx, ry, phi, _, dtheta = cp  # type: ignore[misc]
        if not c.almost_equal(c0, tol=tol):
            return None
        # Check same radii (or swapped if phi rotated by 90 deg)
        same = abs(rx - rx0) <= tol and abs(ry - ry0) <= tol
        if not same:
            return None
        total_dtheta += dtheta

    if abs(abs(total_dtheta) - 2.0 * math.pi) > 1e-2:
        return None

    if abs(rx0 - ry0) <= tol:
        r = 0.5 * (rx0 + ry0)
        return ShapeClassification(
            kind="circle",
            properties={
                "radius": round(r, 4),
                "diameter": round(2.0 * r, 4),
                "center": {"x": round(c0.x, 4), "y": round(c0.y, 4)},
                "area": round(area, 4),
                "circumference": round(perimeter, 4),
            },
        )
    return ShapeClassification(
        kind="ellipse",
        properties={
            "rx": round(rx0, 4),
            "ry": round(ry0, 4),
            "rotation_deg": round(math.degrees(phi0), 4),
            "center": {"x": round(c0.x, 4), "y": round(c0.y, 4)},
            "area": round(area, 4),
            "perimeter": round(perimeter, 4),
        },
    )


def _check_bezier_circle_or_ellipse(sp: Subpath, area: float, perimeter: float) -> ShapeClassification | None:
    """Detect circles and ellipses built from Cubic/Quadratic Bezier curves (e.g. 4-segment circles)."""
    if not sp.closed or len(sp.segments) < 3:
        return None
    if not any(isinstance(s, (CubicBezier, QuadraticBezier)) for s in sp.segments):
        return None

    # Sample uniformly along segments
    pts: list[Point] = []
    for seg in sp.segments:
        for k in range(8):
            pts.append(seg.point_at(k / 8.0))
    if len(pts) < 12:
        return None

    n = len(pts)
    cx = sum(p.x for p in pts) / n
    cy = sum(p.y for p in pts) / n
    center = Point(cx, cy)

    # Covariance / inertia matrix of boundary points to fit ellipse axes
    sxx = sum((p.x - cx) ** 2 for p in pts) / n
    syy = sum((p.y - cy) ** 2 for p in pts) / n
    sxy = sum((p.x - cx) * (p.y - cy) for p in pts) / n

    # Eigenvalues of 2x2 symmetric covariance matrix
    trace = sxx + syy
    diff = sxx - syy
    disc = math.sqrt(max(0.0, diff * diff + 4.0 * sxy * sxy))
    lam1 = 0.5 * (trace + disc)
    lam2 = 0.5 * (trace - disc)
    if lam2 <= EPS:
        return None

    # For points uniformly sampled on ellipse, E[x'^2] = rx^2 / 2, E[y'^2] = ry^2 / 2
    # Wait: Bezier arc parameterization isn't uniform angle, so estimate rx, ry along principal axes!
    phi = 0.5 * math.atan2(2.0 * sxy, diff)
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    local_pts = [
        Point(cos_p * (p.x - cx) + sin_p * (p.y - cy), -sin_p * (p.x - cx) + cos_p * (p.y - cy))
        for p in pts
    ]
    rx_est = max(abs(lp.x) for lp in local_pts)
    ry_est = max(abs(lp.y) for lp in local_pts)
    if rx_est <= EPS or ry_est <= EPS:
        return None

    # Check normalized ellipse equation (x/rx)^2 + (y/ry)^2 == 1
    errs = [abs(math.hypot(lp.x / rx_est, lp.y / ry_est) - 1.0) for lp in local_pts]
    max_err = max(errs)
    if max_err > 0.015:
        return None

    # Also verify no sharp corners (smooth G1 everywhere)
    for i in range(len(sp.segments)):
        s_in = sp.segments[i]
        s_out = sp.segments[(i + 1) % len(sp.segments)]
        d_in = s_in.derivative_at(1.0)
        d_out = s_out.derivative_at(0.0)
        if d_in.norm() > EPS and d_out.norm() > EPS:
            cos_a = d_in.dot(d_out) / (d_in.norm() * d_out.norm())
            if cos_a < 0.98:
                return None

    if abs(rx_est - ry_est) <= 0.01 * max(rx_est, ry_est):
        r = 0.5 * (rx_est + ry_est)
        return ShapeClassification(
            kind="circle",
            confidence=max(0.9, 1.0 - max_err * 5.0),
            properties={
                "radius": round(r, 4),
                "diameter": round(2.0 * r, 4),
                "center": {"x": round(center.x, 4), "y": round(center.y, 4)},
                "area": round(area, 4),
                "circumference": round(perimeter, 4),
                "representation": "bezier_approximation",
            },
        )
    return ShapeClassification(
        kind="ellipse",
        confidence=max(0.9, 1.0 - max_err * 5.0),
        properties={
            "rx": round(rx_est, 4),
            "ry": round(ry_est, 4),
            "rotation_deg": round(math.degrees(phi), 4),
            "center": {"x": round(center.x, 4), "y": round(center.y, 4)},
            "area": round(area, 4),
            "perimeter": round(perimeter, 4),
            "representation": "bezier_approximation",
        },
    )


def _check_rounded_rectangle(sp: Subpath, area: float, perimeter: float) -> ShapeClassification | None:
    if not sp.closed or len(sp.segments) != 8:
        return None
    # Rotate list so index 0 is a LineSegment if possible
    segs = list(sp.segments)
    if not isinstance(segs[0], LineSegment):
        segs = segs[1:] + segs[:1]
    if not all(isinstance(segs[i], LineSegment) for i in (0, 2, 4, 6)):
        return None
    if not all(isinstance(segs[i], (ArcSegment, CubicBezier)) for i in (1, 3, 5, 7)):
        return None

    # Opposite straight sides must be parallel and equal length, adjacent perpendicular
    lines: list[LineSegment] = [segs[i] for i in (0, 2, 4, 6)]  # type: ignore[misc]
    vecs = [l.end - l.start for l in lines]
    lens = [v.norm() for v in vecs]
    if any(l <= EPS for l in lens):
        return None
    tol = max(1e-3, 1e-3 * max(lens))
    if abs(lens[0] - lens[2]) > tol or abs(lens[1] - lens[3]) > tol:
        return None
    # Adjacent orthogonal
    if abs(vecs[0].dot(vecs[1])) > 1e-2 * lens[0] * lens[1]:
        return None

    # Corner radii estimated from arc or bounding distance
    bb = subpath_bbox(sp)
    center = bb.center if bb is not None else Point(0.0, 0.0)
    corner_rx = segs[0].end.distance_to(segs[2].start)
    # Better estimate from arc rx/ry if ArcSegment
    if isinstance(segs[1], ArcSegment):
        rx = segs[1].rx
        ry = segs[1].ry
    else:
        # Chord of quarter-circle = r * sqrt(2)
        rx = ry = segs[1].start.distance_to(segs[1].end) / math.sqrt(2.0)

    w = lens[0] + 2.0 * rx
    h = lens[1] + 2.0 * ry
    rot_deg = math.degrees(vecs[0].angle())
    return ShapeClassification(
        kind="rounded_rectangle",
        properties={
            "width": round(w, 4),
            "height": round(h, 4),
            "corner_rx": round(rx, 4),
            "corner_ry": round(ry, 4),
            "rotation_deg": round(rot_deg, 4),
            "area": round(area, 4),
            "perimeter": round(perimeter, 4),
            "center": {"x": round(center.x, 4), "y": round(center.y, 4)},
        },
    )


def classify_subpath(
    sp: Subpath,
    area: float | None = None,
    length: float | None = None,
) -> ShapeClassification:
    """Classify a single Subpath into a deterministic geometric shape."""
    segs = [s for s in sp.segments if segment_length(s) > EPS]
    if not segs:
        return ShapeClassification("empty")

    sp_clean = Subpath(start=sp.start, segments=tuple(segs), closed=sp.closed)
    sub_path_obj = SVGPath(subpaths=(sp_clean,))
    if length is None:
        length = subpath_length(sp_clean)

    # Open subpaths
    if not sp.closed:
        if all(isinstance(s, LineSegment) for s in segs):
            pts = _simplify_polygon_vertices(sp_clean)
            if pts and len(pts) == 2:
                v = pts[1] - pts[0]
                return ShapeClassification(
                    kind="line_segment",
                    properties={
                        "start": {"x": round(pts[0].x, 4), "y": round(pts[0].y, 4)},
                        "end": {"x": round(pts[1].x, 4), "y": round(pts[1].y, 4)},
                        "length": round(length, 4),
                        "angle_deg": round(math.degrees(v.angle()), 4),
                    },
                )
            return ShapeClassification(
                kind="polyline",
                properties={
                    "vertex_count": len(pts) if pts else len(segs) + 1,
                    "length": round(length, 4),
                },
            )
        if len(segs) == 1 and isinstance(segs[0], ArcSegment):
            cp = segs[0].center_parameterization()
            if cp is not None:
                c, rx, ry, phi, theta1, dtheta = cp
                is_circ = abs(rx - ry) <= max(1e-4, 1e-3 * rx)
                return ShapeClassification(
                    kind="circular_arc" if is_circ else "elliptical_arc",
                    properties={
                        "rx": round(rx, 4),
                        "ry": round(ry, 4),
                        "sweep_deg": round(math.degrees(dtheta), 4),
                        "length": round(length, 4),
                        "center": {"x": round(c.x, 4), "y": round(c.y, 4)},
                    },
                )
        return ShapeClassification(
            kind="open_curve",
            properties={"segment_count": len(segs), "length": round(length, 4)},
        )

    # Closed subpath
    if area is None:
        area = path_area(sub_path_obj)
    if (circ := _check_arc_circle_or_ellipse(sp_clean, area, length)) is not None:
        return circ
    if (bez := _check_bezier_circle_or_ellipse(sp_clean, area, length)) is not None:
        return bez
    if (rr := _check_rounded_rectangle(sp_clean, area, length)) is not None:
        return rr

    poly_pts = _simplify_polygon_vertices(sp_clean)
    if poly_pts is not None:
        return _classify_polygon(poly_pts, area, length)

    # Curved closed loop — check if it is a traced/noisy approximation of a circle, ellipse, rect/square, or triangle
    xs_rough = [sp_clean.start.x] + [s.end.x for s in segs]
    ys_rough = [sp_clean.start.y] + [s.end.y for s in segs]
    rough_span = max(max(xs_rough) - min(xs_rough), max(ys_rough) - min(ys_rough))
    adaptive_flatness = max(0.25, 0.005 * rough_span)
    poly_approx = path_to_polygons(sub_path_obj, flatness=adaptive_flatness)[0]
    if len(poly_approx) > 1 and poly_approx[-1].almost_equal(poly_approx[0], tol=1e-6):
        poly_approx.pop()

    if len(poly_approx) >= 6 and area > EPS:
        cx = sum(p.x for p in poly_approx) / len(poly_approx)
        cy = sum(p.y for p in poly_approx) / len(poly_approx)
        center = Point(cx, cy)

        # 1) Traced circle
        radii = [p.distance_to(center) for p in poly_approx]
        mean_r = sum(radii) / len(radii)
        if mean_r > EPS:
            max_rel = max(abs(r - mean_r) / mean_r for r in radii)
            if max_rel <= 0.045:
                return ShapeClassification(
                    kind="circle",
                    confidence=max(0.7, 1.0 - max_rel * 5.0),
                    properties={
                        "radius": round(mean_r, 4),
                        "diameter": round(2.0 * mean_r, 4),
                        "center": {"x": round(cx, 4), "y": round(cy, 4)},
                        "area": round(area, 4),
                        "circumference": round(length, 4),
                        "representation": "traced_approximation",
                    },
                )

        # 2) Traced ellipse via covariance PCA
        n_p = len(poly_approx)
        sxx = sum((p.x - cx) ** 2 for p in poly_approx) / n_p
        syy = sum((p.y - cy) ** 2 for p in poly_approx) / n_p
        sxy = sum((p.x - cx) * (p.y - cy) for p in poly_approx) / n_p
        phi = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
        cp_a, sp_a = math.cos(phi), math.sin(phi)
        loc_pts = [
            Point(cp_a * (p.x - cx) + sp_a * (p.y - cy), -sp_a * (p.x - cx) + cp_a * (p.y - cy))
            for p in poly_approx
        ]
        rx_est = max(abs(lp.x) for lp in loc_pts)
        ry_est = max(abs(lp.y) for lp in loc_pts)
        if rx_est > EPS and ry_est > EPS:
            ell_err = max(abs(math.hypot(lp.x / rx_est, lp.y / ry_est) - 1.0) for lp in loc_pts)
            if ell_err <= 0.045:
                return ShapeClassification(
                    kind="ellipse",
                    confidence=max(0.7, 1.0 - ell_err * 5.0),
                    properties={
                        "rx": round(rx_est, 4),
                        "ry": round(ry_est, 4),
                        "rotation_deg": round(math.degrees(phi), 4),
                        "center": {"x": round(cx, 4), "y": round(cy, 4)},
                        "area": round(area, 4),
                        "perimeter": round(length, 4),
                        "representation": "traced_approximation",
                    },
                )

        # 3) Traced oriented rectangle / square using O(H) rotating calipers on convex hull
        from .boolean import convex_hull

        hull = convex_hull(poly_approx)
        if len(hull) >= 3:
            best_box: tuple[float, float, float, float] | None = None
            n_h = len(hull)
            # Ensure CCW order for rotating calipers
            signed_h = sum(
                hull[k].x * hull[(k + 1) % n_h].y - hull[(k + 1) % n_h].x * hull[k].y
                for k in range(n_h)
            )
            if signed_h < 0:
                hull = list(reversed(hull))

            j_top = 1
            j_right = 1
            j_left = 1
            for idx in range(n_h):
                p0 = hull[idx]
                p1 = hull[(idx + 1) % n_h]
                ex, ey = p1.x - p0.x, p1.y - p0.y
                el = math.hypot(ex, ey)
                if el <= EPS:
                    continue
                ux, uy = ex / el, ey / el  # edge unit tangent
                nx, ny = -uy, ux           # inward normal (CCW)

                def proj_u(pt: Point) -> float:
                    return (pt.x - p0.x) * ux + (pt.y - p0.y) * uy

                def proj_n(pt: Point) -> float:
                    return (pt.x - p0.x) * nx + (pt.y - p0.y) * ny

                if idx == 0:
                    j_top = max(range(n_h), key=lambda k: proj_n(hull[k]))
                    j_right = max(range(n_h), key=lambda k: proj_u(hull[k]))
                    j_left = min(range(n_h), key=lambda k: proj_u(hull[k]))
                else:
                    while proj_n(hull[(j_top + 1) % n_h]) >= proj_n(hull[j_top]):
                        j_top = (j_top + 1) % n_h
                    while proj_u(hull[(j_right + 1) % n_h]) >= proj_u(hull[j_right]):
                        j_right = (j_right + 1) % n_h
                    while proj_u(hull[(j_left + 1) % n_h]) <= proj_u(hull[j_left]):
                        j_left = (j_left + 1) % n_h

                w = proj_u(hull[j_right]) - proj_u(hull[j_left])
                h = proj_n(hull[j_top])
                b_area = w * h
                if best_box is None or b_area < best_box[0]:
                    best_box = (b_area, math.atan2(ey, ex), w, h)
            if best_box is not None and best_box[0] > EPS:
                b_area, ang, w, h = best_box
                fill_ratio = area / b_area
                if 0.92 <= fill_ratio <= 1.05:
                    ca, sa = math.cos(ang), math.sin(ang)
                    rxs = [ca * p.x + sa * p.y for p in poly_approx]
                    rys = [-sa * p.x + ca * p.y for p in poly_approx]
                    min_rx, max_rx = min(rxs), max(rxs)
                    min_ry, max_ry = min(rys), max(rys)
                    max_edge_dev = max(
                        min(abs(px - min_rx), abs(px - max_rx), abs(py - min_ry), abs(py - max_ry))
                        for px, py in zip(rxs, rys)
                    )
                    if max_edge_dev <= 0.05 * min(w, h):
                        is_sq = abs(w - h) <= 0.05 * max(w, h)
                        return ShapeClassification(
                            kind="square" if is_sq else "rectangle",
                            confidence=min(0.95, fill_ratio),
                            properties=(
                                {
                                    "side": round(0.5 * (w + h), 4),
                                    "area": round(area, 4),
                                    "perimeter": round(length, 4),
                                    "rotation_deg": round(math.degrees(ang) % 90.0, 4),
                                    "center": {"x": round(cx, 4), "y": round(cy, 4)},
                                    "representation": "traced_approximation",
                                }
                                if is_sq
                                else {
                                    "width": round(w, 4),
                                    "height": round(h, 4),
                                    "area": round(area, 4),
                                    "perimeter": round(length, 4),
                                    "rotation_deg": round(math.degrees(ang), 4),
                                    "center": {"x": round(cx, 4), "y": round(cy, 4)},
                                    "representation": "traced_approximation",
                                }
                            ),
                        )

            # 4) Traced triangle via simplified 3-corner hull check
            if len(hull) >= 3:
                # Find max-area triangle among hull vertices
                # Approximate using 3 farthest corners: p0 = hull[0], p1 = farthest from p0, p2 = max triangle area with p0,p1
                p0 = hull[0]
                p1 = max(hull, key=lambda p: p.distance_to(p0))
                p2 = max(hull, key=lambda p: abs((p1 - p0).cross(p - p0)))
                tri_area = 0.5 * abs((p1 - p0).cross(p2 - p0))
                if tri_area > EPS and 0.90 <= area / tri_area <= 1.08:
                    # Also pick better p0 opposite p1,p2
                    p0b = max(hull, key=lambda p: abs((p2 - p1).cross(p - p1)))
                    tri_area2 = 0.5 * abs((p2 - p1).cross(p0b - p1))
                    if tri_area2 > tri_area:
                        p0, tri_area = p0b, tri_area2
                    tri_sides = [p0.distance_to(p1), p1.distance_to(p2), p2.distance_to(p0)]
                    if min(tri_sides) > EPS and 0.90 <= area / tri_area <= 1.08:
                        return ShapeClassification(
                            kind="triangle",
                            confidence=min(0.95, area / tri_area),
                            properties={
                                "vertex_count": 3,
                                "side_lengths": [round(s, 4) for s in tri_sides],
                                "area": round(area, 4),
                                "perimeter": round(length, 4),
                                "center": {"x": round(cx, 4), "y": round(cy, 4)},
                                "representation": "traced_approximation",
                            },
                        )

    return ShapeClassification(
        kind="closed_curve",
        properties={
            "segment_count": len(segs),
            "area": round(area, 4),
            "perimeter": round(length, 4),
            "convex": _is_convex_polygon(poly_approx),
        },
    )


def classify_path(
    path: SVGPath,
    area: float | None = None,
    length: float | None = None,
) -> ShapeClassification:
    """Classify a full SVGPath (single or multi-subpath)."""
    if not path.subpaths:
        return ShapeClassification("empty")
    if len(path.subpaths) == 1:
        return classify_subpath(path.subpaths[0], area=area, length=length)

    if len(path.subpaths) > 8:
        total_area = area if area is not None else path_area(path)
        return ShapeClassification(
            kind="compound_path",
            properties={
                "subpath_count": len(path.subpaths),
                "segment_count": sum(len(sp.segments) for sp in path.subpaths),
                "area": round(total_area, 4),
            },
        )

    sub_classes = [classify_subpath(sp) for sp in path.subpaths]
    kinds = [sc.kind for sc in sub_classes]

    # Check annulus / ring (2 concentric circles)
    if len(sub_classes) == 2 and kinds == ["circle", "circle"]:
        c0 = sub_classes[0].properties["center"]
        c1 = sub_classes[1].properties["center"]
        r0 = sub_classes[0].properties["radius"]
        r1 = sub_classes[1].properties["radius"]
        dist = math.hypot(c0["x"] - c1["x"], c0["y"] - c1["y"])
        if dist <= max(1e-2, 1e-2 * max(r0, r1)):
            outer_r, inner_r = max(r0, r1), min(r0, r1)
            total_area = area if area is not None else path_area(path)
            return ShapeClassification(
                kind="annulus",
                properties={
                    "outer_radius": round(outer_r, 4),
                    "inner_radius": round(inner_r, 4),
                    "thickness": round(outer_r - inner_r, 4),
                    "center": c0,
                    "area": round(total_area, 4),
                },
            )

    # Check hollow rectangle/square frame
    if len(sub_classes) == 2 and all(k in ("square", "rectangle") for k in kinds):
        c0 = sub_classes[0].properties["center"]
        c1 = sub_classes[1].properties["center"]
        if math.hypot(c0["x"] - c1["x"], c0["y"] - c1["y"]) <= 1e-2:
            total_area = area if area is not None else path_area(path)
            return ShapeClassification(
                kind="hollow_rectangle",
                properties={
                    "center": c0,
                    "area": round(total_area, 4),
                    "subshapes": kinds,
                },
            )

    total_area = area if area is not None else path_area(path)
    total_length = length if length is not None else path_length(path)
    return ShapeClassification(
        kind="compound_path",
        properties={
            "subpath_count": len(path.subpaths),
            "subshapes": kinds,
            "area": round(total_area, 4),
            "length": round(total_length, 4),
        },
    )
