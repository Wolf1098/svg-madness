"""Exact analytical & numerical computational geometry for SVG paths and segments."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from .path import ArcSegment, CubicBezier, LineSegment, QuadraticBezier, Segment, Subpath, SVGPath
from .transform import EPS, BBox, Matrix2D, Point

# 16-point Gauss-Legendre quadrature nodes and weights on [-1, 1]
_GL16_NODES_WEIGHTS: tuple[tuple[float, float], ...] = (
    (-0.9894009349916499, 0.0271524594117541),
    (-0.9445750230732326, 0.0622535239386479),
    (-0.8656312023878318, 0.0951585116824928),
    (-0.7554044083550030, 0.1246289712555339),
    (-0.6178762444026438, 0.1495959888165767),
    (-0.4580167776572274, 0.1691565193950025),
    (-0.2816035507792589, 0.1826034150449236),
    (-0.0950125098376374, 0.1894506104550685),
    (0.0950125098376374, 0.1894506104550685),
    (0.2816035507792589, 0.1826034150449236),
    (0.4580167776572274, 0.1691565193950025),
    (0.6178762444026438, 0.1495959888165767),
    (0.7554044083550030, 0.1246289712555339),
    (0.8656312023878318, 0.0951585116824928),
    (0.9445750230732326, 0.0622535239386479),
    (0.9894009349916499, 0.0271524594117541),
)

# Pre-mapped [0, 1] Gauss-Legendre (t, half_weight) tables for adaptive/exact quadrature
_GL16_UNIT: tuple[tuple[float, float], ...] = tuple((0.5 * (n + 1.0), 0.5 * w) for n, w in _GL16_NODES_WEIGHTS)

# Exact up to polynomial degree 5 (QuadraticBezier area/moments)
_GL3_UNIT: tuple[tuple[float, float], ...] = (
    (0.5 * (1.0 - 0.7745966692414834), 0.5 * 0.5555555555555556),
    (0.5, 0.5 * 0.8888888888888888),
    (0.5 * (1.0 + 0.7745966692414834), 0.5 * 0.5555555555555556),
)

# Exact up to polynomial degree 7 (fast adaptive arc-length for low-curvature cubics/quadratics)
_GL4_UNIT: tuple[tuple[float, float], ...] = (
    (0.5 * (1.0 - 0.8611363115940526), 0.5 * 0.3478548451374538),
    (0.5 * (1.0 - 0.3399810435848563), 0.5 * 0.6521451548625461),
    (0.5 * (1.0 + 0.3399810435848563), 0.5 * 0.6521451548625461),
    (0.5 * (1.0 + 0.8611363115940526), 0.5 * 0.3478548451374538),
)

# Exact up to polynomial degree 9 (CubicBezier area/moments have degree <= 8)
_GL5_UNIT: tuple[tuple[float, float], ...] = (
    (0.5 * (1.0 - 0.9061798459386640), 0.5 * 0.2369268850561891),
    (0.5 * (1.0 - 0.5384693101056831), 0.5 * 0.4786286704993665),
    (0.5, 0.5 * 0.5688888888888889),
    (0.5 * (1.0 + 0.5384693101056831), 0.5 * 0.4786286704993665),
    (0.5 * (1.0 + 0.9061798459386640), 0.5 * 0.2369268850561891),
)


def _solve_quadratic_real(a: float, b: float, c: float) -> list[float]:
    """Solve a*t^2 + b*t + c = 0 for real roots."""
    if abs(a) <= 1e-12:
        if abs(b) <= 1e-12:
            return []
        return [-c / b]
    disc = b * b - 4.0 * a * c
    if disc < -1e-12:
        return []
    if disc <= 1e-12:
        return [-b / (2.0 * a)]
    sqrt_d = math.sqrt(max(0.0, disc))
    return [(-b - sqrt_d) / (2.0 * a), (-b + sqrt_d) / (2.0 * a)]


def _solve_cubic_real(a: float, b: float, c: float, d: float) -> list[float]:
    """Solve a*t^3 + b*t^2 + c*t + d = 0 for real roots using Cardano/trigonometric form."""
    if abs(a) <= 1e-12:
        return _solve_quadratic_real(b, c, d)

    # Depress: t = u - b/(3a)
    inv_a = 1.0 / a
    b1 = b * inv_a
    c1 = c * inv_a
    d1 = d * inv_a

    p = (3.0 * c1 - b1 * b1) / 3.0
    q = (2.0 * b1 * b1 * b1 - 9.0 * b1 * c1 + 27.0 * d1) / 27.0
    shift = -b1 / 3.0

    disc = (q * 0.5) ** 2 + (p / 3.0) ** 3

    if disc > 1e-12:
        sqrt_d = math.sqrt(disc)
        u = math.copysign(abs(-q * 0.5 + sqrt_d) ** (1.0 / 3.0), -q * 0.5 + sqrt_d)
        v = math.copysign(abs(-q * 0.5 - sqrt_d) ** (1.0 / 3.0), -q * 0.5 - sqrt_d)
        return [u + v + shift]
    if abs(disc) <= 1e-12:
        if abs(q) <= 1e-12:
            return [shift]
        u = math.copysign(abs(-q * 0.5) ** (1.0 / 3.0), -q * 0.5)
        return [2.0 * u + shift, -u + shift]

    # Three distinct real roots
    r = math.sqrt(max(0.0, -(p / 3.0) ** 3))
    phi = math.acos(max(-1.0, min(1.0, (-q * 0.5) / r)))
    m = 2.0 * math.sqrt(-p / 3.0)
    return [
        m * math.cos(phi / 3.0) + shift,
        m * math.cos((phi + 2.0 * math.pi) / 3.0) + shift,
        m * math.cos((phi + 4.0 * math.pi) / 3.0) + shift,
    ]


def segment_length(seg: Segment) -> float:
    """Compute exact or adaptive-precision arc length of a segment."""
    if isinstance(seg, LineSegment):
        return math.hypot(seg.end.x - seg.start.x, seg.end.y - seg.start.y)

    if isinstance(seg, QuadraticBezier):
        p0, p1, p2 = seg.start, seg.control, seg.end
        cx = p2.x - p0.x
        cy = p2.y - p0.y
        chord = math.hypot(cx, cy)
        if chord <= 1e-12:
            dev = math.hypot(p1.x - p0.x, p1.y - p0.y)
            if dev <= 1e-12:
                return 0.0
            table = _GL16_UNIT
        else:
            dev = abs((p1.x - p0.x) * cy - (p1.y - p0.y) * cx) / chord
            if dev <= 1e-5 * max(1.0, chord):
                return chord
            table = _GL4_UNIT if dev <= 0.05 * max(1.0, chord) else _GL16_UNIT
        ax = 2.0 * (p1.x - p0.x)
        ay = 2.0 * (p1.y - p0.y)
        bx = 2.0 * (p2.x - p1.x)
        by = 2.0 * (p2.y - p1.y)
        total = 0.0
        for t, hw in table:
            u = 1.0 - t
            dx = u * ax + t * bx
            dy = u * ay + t * by
            total += hw * math.hypot(dx, dy)
        return total

    if isinstance(seg, CubicBezier):
        p0, p1, p2, p3 = seg.start, seg.control1, seg.control2, seg.end
        cx = p3.x - p0.x
        cy = p3.y - p0.y
        chord = math.hypot(cx, cy)
        if chord <= 1e-12:
            dev = max(math.hypot(p1.x - p0.x, p1.y - p0.y), math.hypot(p2.x - p0.x, p2.y - p0.y))
            if dev <= 1e-12:
                return 0.0
            table = _GL16_UNIT
        else:
            d1 = abs((p1.x - p0.x) * cy - (p1.y - p0.y) * cx) / chord
            d2 = abs((p2.x - p0.x) * cy - (p2.y - p0.y) * cx) / chord
            dev = d1 if d1 >= d2 else d2
            if dev <= 1e-5 * max(1.0, chord):
                # Also verify control points lie within [0, chord] projection (no foldback)
                dot1 = (p1.x - p0.x) * cx + (p1.y - p0.y) * cy
                dot2 = (p2.x - p0.x) * cx + (p2.y - p0.y) * cy
                c2 = chord * chord
                if 0.0 <= dot1 <= c2 and 0.0 <= dot2 <= c2:
                    return chord
            table = _GL4_UNIT if dev <= 0.05 * max(1.0, chord) else _GL16_UNIT
        ax = 3.0 * (p1.x - p0.x)
        ay = 3.0 * (p1.y - p0.y)
        bx = 3.0 * (p2.x - p1.x)
        by = 3.0 * (p2.y - p1.y)
        dx_c = 3.0 * (p3.x - p2.x)
        dy_c = 3.0 * (p3.y - p2.y)
        total = 0.0
        for t, hw in table:
            u = 1.0 - t
            uu = u * u
            tt = t * t
            ut2 = 2.0 * u * t
            vx = uu * ax + ut2 * bx + tt * dx_c
            vy = uu * ay + ut2 * by + tt * dy_c
            total += hw * math.hypot(vx, vy)
        return total

    total = 0.0
    for t, hw in _GL16_UNIT:
        total += hw * seg.derivative_at(t).norm()
    return total


def subpath_length(sp: Subpath) -> float:
    return sum(segment_length(s) for s in sp.segments)


def path_length(path: SVGPath) -> float:
    return sum(subpath_length(sp) for sp in path.subpaths)


def segment_bbox(seg: Segment) -> BBox:
    """Compute the exact tight axis-aligned bounding box of a segment."""
    if isinstance(seg, LineSegment):
        return BBox.from_points((seg.start, seg.end))

    if isinstance(seg, QuadraticBezier):
        pts = [seg.start, seg.end]
        # B'(t) = 2*((1-t)(P1-P0) + t(P2-P1)) = 0 -> t = (P0 - P1)/(P0 - 2P1 + P2)
        denom_x = seg.start.x - 2.0 * seg.control.x + seg.end.x
        denom_y = seg.start.y - 2.0 * seg.control.y + seg.end.y
        if abs(denom_x) > 1e-12:
            tx = (seg.start.x - seg.control.x) / denom_x
            if 0.0 < tx < 1.0:
                pts.append(seg.point_at(tx))
        if abs(denom_y) > 1e-12:
            ty = (seg.start.y - seg.control.y) / denom_y
            if 0.0 < ty < 1.0:
                pts.append(seg.point_at(ty))
        return BBox.from_points(pts)

    if isinstance(seg, CubicBezier):
        pts = [seg.start, seg.end]
        # Derivative coefficients: 3*(a*t^2 + b*t + c) = 0
        # a = -P0 + 3P1 - 3P2 + P3, b = 2(P0 - 2P1 + P2), c = P1 - P0
        for coord in ("x", "y"):
            p0 = getattr(seg.start, coord)
            p1 = getattr(seg.control1, coord)
            p2 = getattr(seg.control2, coord)
            p3 = getattr(seg.end, coord)
            a = -p0 + 3.0 * p1 - 3.0 * p2 + p3
            b = 2.0 * (p0 - 2.0 * p1 + p2)
            c = p1 - p0
            for t in _solve_quadratic_real(a, b, c):
                if 0.0 < t < 1.0:
                    pts.append(seg.point_at(t))
        return BBox.from_points(pts)

    # ArcSegment
    cp = seg.center_parameterization()
    if cp is None:
        return BBox.from_points((seg.start, seg.end))
    center, rx, ry, phi, theta1, dtheta = cp
    pts = [seg.start, seg.end]
    cos_phi, sin_phi = math.cos(phi), math.sin(phi)

    # dx/dtheta = -rx*cos_phi*sin(theta) - ry*sin_phi*cos(theta) = 0
    # dy/dtheta = -rx*sin_phi*sin(theta) + ry*cos_phi*cos(theta) = 0
    candidates = [
        math.atan2(-ry * sin_phi, rx * cos_phi),
        math.atan2(ry * cos_phi, rx * sin_phi),
    ]
    theta_min = min(theta1, theta1 + dtheta)
    theta_max = max(theta1, theta1 + dtheta)
    for base in candidates:
        for k in range(-4, 5):
            ang = base + k * math.pi
            if theta_min - 1e-12 <= ang <= theta_max + 1e-12:
                xl = rx * math.cos(ang)
                yl = ry * math.sin(ang)
                pts.append(
                    Point(
                        center.x + cos_phi * xl - sin_phi * yl,
                        center.y + sin_phi * xl + cos_phi * yl,
                    )
                )
    return BBox.from_points(pts)


def subpath_bbox(sp: Subpath) -> BBox | None:
    if not sp.segments:
        return BBox.from_points((sp.start,))
    bbox = segment_bbox(sp.segments[0])
    for seg in sp.segments[1:]:
        bbox = bbox.union(segment_bbox(seg))
    return bbox


def path_bbox(path: SVGPath) -> BBox | None:
    bboxes = [b for sp in path.subpaths if (b := subpath_bbox(sp)) is not None]
    if not bboxes:
        return None
    out = bboxes[0]
    for b in bboxes[1:]:
        out = out.union(b)
    return out


def segment_curvature_at(seg: Segment, t: float) -> float:
    """Signed curvature kappa(t) = (x'y'' - y'x'') / (x'^2 + y'^2)^(3/2)."""
    if isinstance(seg, LineSegment):
        return 0.0
    d1 = seg.derivative_at(t)
    d2 = seg.second_derivative_at(t)
    speed_sq = d1.norm_sq()
    if speed_sq <= 1e-18:
        return 0.0
    return d1.cross(d2) / (speed_sq * math.sqrt(speed_sq))


@dataclass(frozen=True, slots=True)
class CurvatureStats:
    min_k: float
    max_k: float
    mean_abs_k: float
    max_abs_k: float
    is_constant: bool


def segment_curvature_stats(seg: Segment, samples: int = 17) -> CurvatureStats:
    if isinstance(seg, LineSegment):
        return CurvatureStats(0.0, 0.0, 0.0, 0.0, True)
    ks = [segment_curvature_at(seg, i / (samples - 1)) for i in range(samples)]
    abs_ks = [abs(k) for k in ks]
    min_k, max_k = min(ks), max(ks)
    mean_abs = sum(abs_ks) / len(abs_ks)
    max_abs = max(abs_ks)
    tol = max(1e-5, 1e-3 * max_abs)
    return CurvatureStats(
        min_k=min_k,
        max_k=max_k,
        mean_abs_k=mean_abs,
        max_abs_k=max_abs,
        is_constant=(max_k - min_k) <= tol,
    )


@dataclass(frozen=True, slots=True)
class CornerInfo:
    vertex: Point
    incoming_angle_deg: float
    outgoing_angle_deg: float
    turn_angle_deg: float
    interior_angle_deg: float
    is_smooth: bool


def _vec_angle_between_deg(v1: Point, v2: Point) -> float:
    """Unsigned angle in [0, 180] between two vectors."""
    n1, n2 = v1.norm(), v2.norm()
    if n1 <= EPS or n2 <= EPS:
        return 0.0
    cos_a = max(-1.0, min(1.0, v1.dot(v2) / (n1 * n2)))
    return math.degrees(math.acos(cos_a))


def subpath_corners(sp: Subpath) -> list[CornerInfo]:
    """Compute turning & interior angles at every vertex between segments in a subpath."""
    segs = [s for s in sp.segments if segment_length(s) > EPS]
    if len(segs) < 2:
        return []
    corners: list[CornerInfo] = []
    n = len(segs)
    limit = n if sp.closed else n - 1
    for i in range(limit):
        s_in = segs[i]
        s_out = segs[(i + 1) % n]
        t_in = s_in.derivative_at(1.0)
        t_out = s_out.derivative_at(0.0)
        if t_in.norm() <= EPS or t_out.norm() <= EPS:
            continue
        in_deg = math.degrees(t_in.angle())
        out_deg = math.degrees(t_out.angle())
        # Signed turn angle in (-180, 180]
        turn_rad = math.atan2(t_in.cross(t_out), t_in.dot(t_out))
        turn_deg = math.degrees(turn_rad)
        # Interior angle between (-t_in) and t_out in [0, 180]
        interior_deg = _vec_angle_between_deg(-t_in, t_out)
        corners.append(
            CornerInfo(
                vertex=s_in.end,
                incoming_angle_deg=in_deg,
                outgoing_angle_deg=out_deg,
                turn_angle_deg=turn_deg,
                interior_angle_deg=interior_deg,
                is_smooth=abs(turn_deg) <= 1e-2,
            )
        )
    return corners


def _segment_signed_area2(seg: Segment) -> float:
    """Exact 2*signed_area contribution (int (x y' - y x') dt) for a segment."""
    if isinstance(seg, LineSegment):
        return seg.start.x * seg.end.y - seg.end.x * seg.start.y
    if isinstance(seg, QuadraticBezier):
        p0, p1, p2 = seg.start, seg.control, seg.end
        return (
            2.0 * (p0.x * p1.y - p0.y * p1.x)
            + (p0.x * p2.y - p0.y * p2.x)
            + 2.0 * (p1.x * p2.y - p1.y * p2.x)
        ) / 3.0
    if isinstance(seg, CubicBezier):
        p0, p1, p2, p3 = seg.start, seg.control1, seg.control2, seg.end
        return (
            6.0 * (p0.x * p1.y - p0.y * p1.x)
            + 3.0 * (p0.x * p2.y - p0.y * p2.x)
            + (p0.x * p3.y - p0.y * p3.x)
            + 3.0 * (p1.x * p2.y - p1.y * p2.x)
            + 3.0 * (p1.x * p3.y - p1.y * p3.x)
            + 6.0 * (p2.x * p3.y - p2.y * p3.x)
        ) / 10.0
    a2 = 0.0
    for node, weight in _GL16_NODES_WEIGHTS:
        t = 0.5 * (node + 1.0)
        p = seg.point_at(t)
        dp = seg.derivative_at(t)
        a2 += weight * (p.x * dp.y - p.y * dp.x)
    return 0.5 * a2


def _segment_area_moment(seg: Segment) -> tuple[float, float, float]:
    """Return (2*signed_area, 6*Mx, 6*My) via Green's theorem integrals over segment."""
    if isinstance(seg, LineSegment):
        x0, y0 = seg.start.x, seg.start.y
        x1, y1 = seg.end.x, seg.end.y
        cross = x0 * y1 - x1 * y0
        mx6 = (y1 - y0) * (x0 * x0 + x0 * x1 + x1 * x1)
        my6 = -(x1 - x0) * (y0 * y0 + y0 * y1 + y1 * y1)
        return (cross, mx6, my6)

    if isinstance(seg, QuadraticBezier):
        p0, p1, p2 = seg.start, seg.control, seg.end
        x0, y0 = p0.x, p0.y
        x1, y1 = p1.x, p1.y
        x2, y2 = p2.x, p2.y
        ax = 2.0 * (x1 - x0)
        ay = 2.0 * (y1 - y0)
        bx = 2.0 * (x2 - x1)
        by = 2.0 * (y2 - y1)
        a2 = 0.0
        mx6 = 0.0
        my6 = 0.0
        # Degree <= 5 integrand: 3-point Gauss-Legendre is mathematically exact
        for t, hw in _GL3_UNIT:
            u = 1.0 - t
            uu = u * u
            ut2 = 2.0 * u * t
            tt = t * t
            px = uu * x0 + ut2 * x1 + tt * x2
            py = uu * y0 + ut2 * y1 + tt * y2
            dpx = u * ax + t * bx
            dpy = u * ay + t * by
            a2 += hw * (px * dpy - py * dpx)
            mx6 += hw * (3.0 * px * px * dpy)
            my6 += hw * (-3.0 * py * py * dpx)
        return (a2, mx6, my6)

    if isinstance(seg, CubicBezier):
        p0, p1, p2, p3 = seg.start, seg.control1, seg.control2, seg.end
        x0, y0 = p0.x, p0.y
        x1, y1 = p1.x, p1.y
        x2, y2 = p2.x, p2.y
        x3, y3 = p3.x, p3.y
        ax = 3.0 * (x1 - x0)
        ay = 3.0 * (y1 - y0)
        bx = 3.0 * (x2 - x1)
        by = 3.0 * (y2 - y1)
        cx = 3.0 * (x3 - x2)
        cy = 3.0 * (y3 - y2)
        a2 = 0.0
        mx6 = 0.0
        my6 = 0.0
        # Degree <= 8 integrand: 5-point Gauss-Legendre is mathematically exact
        for t, hw in _GL5_UNIT:
            u = 1.0 - t
            uu = u * u
            tt = t * t
            ut2 = 2.0 * u * t
            b0 = uu * u
            b1 = 3.0 * uu * t
            b2 = 3.0 * u * tt
            b3 = tt * t
            px = b0 * x0 + b1 * x1 + b2 * x2 + b3 * x3
            py = b0 * y0 + b1 * y1 + b2 * y2 + b3 * y3
            dpx = uu * ax + ut2 * bx + tt * cx
            dpy = uu * ay + ut2 * by + tt * cy
            a2 += hw * (px * dpy - py * dpx)
            mx6 += hw * (3.0 * px * px * dpy)
            my6 += hw * (-3.0 * py * py * dpx)
        return (a2, mx6, my6)

    a2 = 0.0
    mx6 = 0.0
    my6 = 0.0
    for t, hw in _GL16_UNIT:
        p = seg.point_at(t)
        dp = seg.derivative_at(t)
        a2 += hw * (p.x * dp.y - p.y * dp.x)
        mx6 += hw * (3.0 * p.x * p.x * dp.y)
        my6 += hw * (-3.0 * p.y * p.y * dp.x)
    return (a2, mx6, my6)


def subpath_signed_area(sp: Subpath) -> float:
    """Signed area of a subpath (positive for CCW in standard Cartesian, CW in SVG y-down)."""
    segs = sp.segments
    if not segs:
        return 0.0
    total = sum(_segment_signed_area2(s) for s in segs)
    if not sp.end.almost_equal(sp.start, tol=1e-9):
        total += sp.end.x * sp.start.y - sp.start.x * sp.end.y
    return 0.5 * total


def path_area(path: SVGPath) -> float:
    """Net area enclosed by path subpaths (handles holes via signed area)."""
    return abs(sum(subpath_signed_area(sp) for sp in path.subpaths))


def path_area_and_centroid(path: SVGPath) -> tuple[float, Point | None]:
    """Compute net area and centroid in a single pass over path subpaths."""
    a2_sum = 0.0
    mx6_sum = 0.0
    my6_sum = 0.0
    for sp in path.subpaths:
        segs = sp.segments
        if not segs:
            continue
        for s in segs:
            da2, dmx6, dmy6 = _segment_area_moment(s)
            a2_sum += da2
            mx6_sum += dmx6
            my6_sum += dmy6
        if not sp.end.almost_equal(sp.start, tol=1e-9):
            da2, dmx6, dmy6 = _segment_area_moment(LineSegment(sp.end, sp.start, is_close=True))
            a2_sum += da2
            mx6_sum += dmx6
            my6_sum += dmy6

    if abs(a2_sum) > 1e-9:
        signed_area = 0.5 * a2_sum
        return (abs(signed_area), Point(mx6_sum / (6.0 * signed_area), my6_sum / (6.0 * signed_area)))

    # Fallback: length-weighted centroid for open strokes / zero-area paths
    total_len = 0.0
    sx = 0.0
    sy = 0.0
    for sp in path.subpaths:
        for s in sp.segments:
            l = segment_length(s)
            if l > EPS:
                mid = s.point_at(0.5)
                sx += mid.x * l
                sy += mid.y * l
                total_len += l
    if total_len > EPS:
        return (0.0, Point(sx / total_len, sy / total_len))
    if path.subpaths:
        return (0.0, path.subpaths[0].start)
    return (0.0, None)


def path_centroid(path: SVGPath) -> Point | None:
    """Exact area centroid of closed path, or length-weighted centroid if zero area."""
    return path_area_and_centroid(path)[1]


def _flatten_segment(seg: Segment, tol: float = 0.05) -> list[Point]:
    """Adaptive flattening of a segment into polyline vertices for fast winding/distance."""
    if isinstance(seg, LineSegment):
        return [seg.start, seg.end]
    if isinstance(seg, ArcSegment):
        cubics = seg.to_cubics(max_angle_rad=math.pi / 4.0)
        pts: list[Point] = [seg.start]
        for c in cubics:
            pts.extend(_flatten_segment(c, tol=tol)[1:])
        return pts
    if isinstance(seg, QuadraticBezier):
        seg = seg.to_cubic()
    assert isinstance(seg, CubicBezier)
    pts = [seg.start]

    def recurse(c: CubicBezier, depth: int) -> None:
        # Flatness error bound: max distance of control points to chord
        chord = c.end - c.start
        chord_len = chord.norm()
        if chord_len <= 1e-9:
            d1 = c.control1.distance_to(c.start)
            d2 = c.control2.distance_to(c.start)
        else:
            d1 = abs((c.control1 - c.start).cross(chord)) / chord_len
            d2 = abs((c.control2 - c.start).cross(chord)) / chord_len
        if max(d1, d2) <= tol or depth >= 10:
            pts.append(c.end)
            return
        left, right = c.split(0.5)
        recurse(left, depth + 1)
        recurse(right, depth + 1)

    recurse(seg, 0)
    return pts


def path_to_polygons(path: SVGPath, flatness: float = 0.05) -> list[list[Point]]:
    """Flatten each subpath into a list of 2D points."""
    polys: list[list[Point]] = []
    for sp in path.subpaths:
        pts: list[Point] = [sp.start]
        for seg in sp.segments:
            pts.extend(_flatten_segment(seg, tol=flatness)[1:])
        if sp.closed and len(pts) > 1 and not pts[-1].almost_equal(pts[0], tol=1e-9):
            pts.append(pts[0])
        polys.append(pts)
    return polys


def point_in_path(pt: Point, path: SVGPath, rule: str = "nonzero", flatness: float = 0.02) -> bool:
    """Test whether point lies inside path using nonzero or evenodd winding rule."""
    bbox = path_bbox(path)
    if bbox is None or not bbox.contains_point(pt, tol=1e-6):
        return False

    winding = 0
    crossings = 0
    for poly in path_to_polygons(path, flatness=flatness):
        if len(poly) < 3:
            continue
        if not poly[-1].almost_equal(poly[0], tol=1e-9):
            poly = poly + [poly[0]]
        for i in range(len(poly) - 1):
            a, b = poly[i], poly[i + 1]
            # Standard Dan Sunday winding number test
            if a.y <= pt.y:
                if b.y > pt.y:
                    if (b - a).cross(pt - a) > 0:
                        winding += 1
                        crossings += 1
            else:
                if b.y <= pt.y:
                    if (b - a).cross(pt - a) < 0:
                        winding -= 1
                        crossings += 1

    if rule == "evenodd":
        return (crossings % 2) == 1
    return winding != 0


def distance_point_to_segment(pt: Point, seg: Segment) -> float:
    """Minimum Euclidean distance from pt to segment."""
    if isinstance(seg, LineSegment):
        v = seg.end - seg.start
        l2 = v.norm_sq()
        if l2 <= 1e-18:
            return pt.distance_to(seg.start)
        t = max(0.0, min(1.0, (pt - seg.start).dot(v) / l2))
        proj = seg.start + v * t
        return pt.distance_to(proj)

    # Coarse sample + local ternary/Newton refinement
    samples = 24
    best_t = 0.0
    best_d = pt.distance_to(seg.start)
    for i in range(1, samples + 1):
        t = i / samples
        d = pt.distance_to(seg.point_at(t))
        if d < best_d:
            best_d = d
            best_t = t

    lo = max(0.0, best_t - 1.0 / samples)
    hi = min(1.0, best_t + 1.0 / samples)
    for _ in range(28):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        if pt.distance_to(seg.point_at(m1)) < pt.distance_to(seg.point_at(m2)):
            hi = m2
        else:
            lo = m1
    return pt.distance_to(seg.point_at(0.5 * (lo + hi)))


def distance_point_to_path(pt: Point, path: SVGPath) -> float:
    dists = [distance_point_to_segment(pt, seg) for seg in path.segments]
    if not dists:
        if path.subpaths:
            return pt.distance_to(path.subpaths[0].start)
        return float("inf")
    return min(dists)


@dataclass(frozen=True, slots=True)
class SegmentIntersection:
    point: Point
    t1: float
    t2: float


@dataclass(frozen=True, slots=True)
class PathIntersection:
    point: Point
    subpath1_idx: int
    seg1_idx: int
    t1: float
    subpath2_idx: int
    seg2_idx: int
    t2: float


def _intersect_line_line(s1: LineSegment, s2: LineSegment, tol: float = 1e-7) -> list[SegmentIntersection]:
    p = s1.start
    r = s1.end - s1.start
    q = s2.start
    s = s2.end - s2.start
    denom = r.cross(s)
    qp = q - p

    if abs(denom) <= 1e-12:
        # Parallel or collinear
        if abs(qp.cross(r)) > tol * max(r.norm(), s.norm(), 1.0):
            return []
        r2 = r.norm_sq()
        if r2 <= 1e-18:
            return []
        t0 = qp.dot(r) / r2
        t1 = (qp + s).dot(r) / r2
        lo, hi = max(0.0, min(t0, t1)), min(1.0, max(t0, t1))
        if hi < -tol or lo > 1.0 + tol:
            return []
        t_mid = max(0.0, min(1.0, 0.5 * (lo + hi)))
        pt = s1.point_at(t_mid)
        s2_len2 = s.norm_sq()
        u = ((pt - s2.start).dot(s) / s2_len2) if s2_len2 > 1e-18 else 0.0
        return [SegmentIntersection(pt, t_mid, max(0.0, min(1.0, u)))]

    t = qp.cross(s) / denom
    u = qp.cross(r) / denom
    if -tol <= t <= 1.0 + tol and -tol <= u <= 1.0 + tol:
        tc = max(0.0, min(1.0, t))
        uc = max(0.0, min(1.0, u))
        return [SegmentIntersection(s1.point_at(tc), tc, uc)]
    return []


def _intersect_line_bezier(
    line: LineSegment,
    curve: QuadraticBezier | CubicBezier,
    line_is_first: bool,
    tol: float = 1e-7,
) -> list[SegmentIntersection]:
    v = line.end - line.start
    L = v.norm()
    if L <= EPS:
        return []
    # Rotate & translate so line lies on x-axis from (0,0) to (L, 0)
    ux, uy = v.x / L, v.y / L
    # Local coords: x' = dot(p - start, u), y' = cross(u, p - start)
    m = Matrix2D(ux, -uy, uy, ux, -(ux * line.start.x + uy * line.start.y), -( -uy * line.start.x + ux * line.start.y))

    if isinstance(curve, QuadraticBezier):
        c = curve.transform(m)
        # y(t) = (1-t)^2 y0 + 2(1-t)t y1 + t^2 y2 = a t^2 + b t + c0
        a = c.start.y - 2.0 * c.control.y + c.end.y
        b = 2.0 * (c.control.y - c.start.y)
        c0 = c.start.y
        roots = _solve_quadratic_real(a, b, c0)
    else:
        c = curve.transform(m)
        # y(t) = (-y0 + 3y1 - 3y2 + y3) t^3 + 3(y0 - 2y1 + y2) t^2 + 3(y1 - y0) t + y0
        a = -c.start.y + 3.0 * c.control1.y - 3.0 * c.control2.y + c.end.y
        b = 3.0 * (c.start.y - 2.0 * c.control1.y + c.control2.y)
        c1 = 3.0 * (c.control1.y - c.start.y)
        d = c.start.y
        roots = _solve_cubic_real(a, b, c1, d)

    out: list[SegmentIntersection] = []
    for t in roots:
        if -tol <= t <= 1.0 + tol:
            tc = max(0.0, min(1.0, t))
            pt_local = c.point_at(tc)
            u = pt_local.x / L
            if -tol <= u <= 1.0 + tol:
                uc = max(0.0, min(1.0, u))
                pt = curve.point_at(tc)
                if line_is_first:
                    out.append(SegmentIntersection(pt, uc, tc))
                else:
                    out.append(SegmentIntersection(pt, tc, uc))
    return out


def _intersect_line_arc(
    line: LineSegment,
    arc: ArcSegment,
    line_is_first: bool,
    tol: float = 1e-7,
) -> list[SegmentIntersection]:
    cp = arc.center_parameterization()
    if cp is None:
        return _intersect_line_line(
            line if line_is_first else LineSegment(arc.start, arc.end),
            LineSegment(arc.start, arc.end) if line_is_first else line,
            tol=tol,
        )
    center, rx, ry, phi, theta1, dtheta = cp
    # Transform line into unit circle space of the arc
    inv = Matrix2D.translate(center.x, center.y) @ Matrix2D.rotate(math.degrees(phi)) @ Matrix2D.scale(rx, ry)
    to_unit = inv.inverse()
    p0 = to_unit.apply(line.start)
    p1 = to_unit.apply(line.end)
    d = p1 - p0
    A = d.norm_sq()
    if A <= 1e-18:
        return []
    B = 2.0 * p0.dot(d)
    C = p0.norm_sq() - 1.0
    roots = _solve_quadratic_real(A, B, C)
    out: list[SegmentIntersection] = []
    for u in roots:
        if -tol <= u <= 1.0 + tol:
            uc = max(0.0, min(1.0, u))
            q = p0 + d * uc
            ang = math.atan2(q.y, q.x)
            # Check if ang lies in [theta1, theta1 + dtheta] mod 2*pi
            for k in range(-2, 3):
                cand = ang + k * 2.0 * math.pi
                if dtheta >= 0:
                    if theta1 - 1e-6 <= cand <= theta1 + dtheta + 1e-6:
                        tc = max(0.0, min(1.0, (cand - theta1) / dtheta))
                        pt = line.point_at(uc)
                        out.append(
                            SegmentIntersection(pt, uc, tc) if line_is_first else SegmentIntersection(pt, tc, uc)
                        )
                        break
                else:
                    if theta1 + dtheta - 1e-6 <= cand <= theta1 + 1e-6:
                        tc = max(0.0, min(1.0, (cand - theta1) / dtheta))
                        pt = line.point_at(uc)
                        out.append(
                            SegmentIntersection(pt, uc, tc) if line_is_first else SegmentIntersection(pt, tc, uc)
                        )
                        break
    return out


def _subdivide_cubic_pair(
    c1: CubicBezier,
    t1_a: float,
    t1_b: float,
    c2: CubicBezier,
    t2_a: float,
    t2_b: float,
    tol: float,
    depth: int,
    out: list[SegmentIntersection],
) -> None:
    b1 = segment_bbox(c1)
    b2 = segment_bbox(c2)
    if not b1.overlaps(b2, tol=tol):
        return
    if (b1.width <= tol and b1.height <= tol and b2.width <= tol and b2.height <= tol) or depth >= 22:
        t1 = 0.5 * (t1_a + t1_b)
        t2 = 0.5 * (t2_a + t2_b)
        pt = 0.5 * (c1.point_at(0.5) + c2.point_at(0.5))
        out.append(SegmentIntersection(pt, t1, t2))
        return
    c1_l, c1_r = c1.split(0.5)
    c2_l, c2_r = c2.split(0.5)
    t1_m = 0.5 * (t1_a + t1_b)
    t2_m = 0.5 * (t2_a + t2_b)
    _subdivide_cubic_pair(c1_l, t1_a, t1_m, c2_l, t2_a, t2_m, tol, depth + 1, out)
    _subdivide_cubic_pair(c1_l, t1_a, t1_m, c2_r, t2_m, t2_b, tol, depth + 1, out)
    _subdivide_cubic_pair(c1_r, t1_m, t1_b, c2_l, t2_a, t2_m, tol, depth + 1, out)
    _subdivide_cubic_pair(c1_r, t1_m, t1_b, c2_r, t2_m, t2_b, tol, depth + 1, out)


def _to_cubic_pieces(seg: Segment) -> list[tuple[CubicBezier, float, float]]:
    if isinstance(seg, CubicBezier):
        return [(seg, 0.0, 1.0)]
    if isinstance(seg, QuadraticBezier):
        return [(seg.to_cubic(), 0.0, 1.0)]
    if isinstance(seg, ArcSegment):
        cubics = seg.to_cubics(max_angle_rad=math.pi / 2.0)
        n = len(cubics)
        return [(c, i / n, (i + 1) / n) for i, c in enumerate(cubics)]
    # LineSegment as degenerate cubic
    p0, p3 = seg.start, seg.end
    return [(CubicBezier(p0, p0.lerp(p3, 1.0 / 3.0), p0.lerp(p3, 2.0 / 3.0), p3), 0.0, 1.0)]


def _dedupe_intersections(items: list[SegmentIntersection], tol: float = 1e-4) -> list[SegmentIntersection]:
    kept: list[SegmentIntersection] = []
    for item in items:
        if not any(item.point.almost_equal(k.point, tol=tol) for k in kept):
            kept.append(item)
    return kept


def intersect_segments(s1: Segment, s2: Segment, tol: float = 1e-5) -> list[SegmentIntersection]:
    """Compute all intersection points between two SVG segments."""
    if not segment_bbox(s1).overlaps(segment_bbox(s2), tol=tol):
        return []

    if isinstance(s1, LineSegment) and isinstance(s2, LineSegment):
        return _dedupe_intersections(_intersect_line_line(s1, s2), tol=tol)

    if isinstance(s1, LineSegment) and isinstance(s2, (QuadraticBezier, CubicBezier)):
        return _dedupe_intersections(_intersect_line_bezier(s1, s2, True), tol=tol)
    if isinstance(s2, LineSegment) and isinstance(s1, (QuadraticBezier, CubicBezier)):
        return _dedupe_intersections(_intersect_line_bezier(s2, s1, False), tol=tol)

    if isinstance(s1, LineSegment) and isinstance(s2, ArcSegment):
        return _dedupe_intersections(_intersect_line_arc(s1, s2, True), tol=tol)
    if isinstance(s2, LineSegment) and isinstance(s1, ArcSegment):
        return _dedupe_intersections(_intersect_line_arc(s2, s1, False), tol=tol)

    # Curve-curve intersection via Bezier subdivision
    raw: list[SegmentIntersection] = []
    for c1, a1, b1 in _to_cubic_pieces(s1):
        for c2, a2, b2 in _to_cubic_pieces(s2):
            sub: list[SegmentIntersection] = []
            _subdivide_cubic_pair(c1, 0.0, 1.0, c2, 0.0, 1.0, tol, 0, sub)
            for hit in sub:
                raw.append(
                    SegmentIntersection(
                        hit.point,
                        a1 + hit.t1 * (b1 - a1),
                        a2 + hit.t2 * (b2 - a2),
                    )
                )
    return _dedupe_intersections(raw, tol=max(tol * 10.0, 1e-3))


def intersect_paths(p1: SVGPath, p2: SVGPath, tol: float = 1e-5) -> list[PathIntersection]:
    """Find all intersection points between two SVGPaths."""
    b1, b2 = path_bbox(p1), path_bbox(p2)
    if b1 is None or b2 is None or not b1.overlaps(b2, tol=tol):
        return []
    sp1_boxes = [subpath_bbox(sp) for sp in p1.subpaths]
    sp2_boxes = [subpath_bbox(sp) for sp in p2.subpaths]
    seg1_boxes = [[segment_bbox(s) for s in sp.segments] for sp in p1.subpaths]
    seg2_boxes = [[segment_bbox(s) for s in sp.segments] for sp in p2.subpaths]
    hits: list[PathIntersection] = []
    for sp1_i, sp1 in enumerate(p1.subpaths):
        bb1 = sp1_boxes[sp1_i]
        if bb1 is None or not bb1.overlaps(b2, tol=tol):
            continue
        for sp2_i, sp2 in enumerate(p2.subpaths):
            bb2 = sp2_boxes[sp2_i]
            if bb2 is None or not bb1.overlaps(bb2, tol=tol):
                continue
            for s1_i, s1 in enumerate(sp1.segments):
                sb1 = seg1_boxes[sp1_i][s1_i]
                if not sb1.overlaps(bb2, tol=tol):
                    continue
                for s2_i, s2 in enumerate(sp2.segments):
                    if not sb1.overlaps(seg2_boxes[sp2_i][s2_i], tol=tol):
                        continue
                    for inter in intersect_segments(s1, s2, tol=tol):
                        if not any(inter.point.almost_equal(h.point, tol=1e-3) for h in hits):
                            hits.append(
                                PathIntersection(
                                    point=inter.point,
                                    subpath1_idx=sp1_i,
                                    seg1_idx=s1_i,
                                    t1=inter.t1,
                                    subpath2_idx=sp2_i,
                                    seg2_idx=s2_i,
                                    t2=inter.t2,
                                )
                            )
    return hits


def path_self_intersections(path: SVGPath, tol: float = 1e-5) -> list[PathIntersection]:
    """Find self-intersections within a single SVGPath (excluding shared adjacent endpoints)."""
    hits: list[PathIntersection] = []
    indexed = [
        (sp_i, s_i, seg, segment_bbox(seg))
        for sp_i, sp in enumerate(path.subpaths)
        for s_i, seg in enumerate(sp.segments)
    ]
    for i in range(len(indexed)):
        sp1_i, s1_i, s1, sb1 = indexed[i]
        for j in range(i + 1, len(indexed)):
            sp2_i, s2_i, s2, sb2 = indexed[j]
            if not sb1.overlaps(sb2, tol=tol):
                continue
            for inter in intersect_segments(s1, s2, tol=tol):
                # Ignore trivial shared endpoint between adjacent segments in same subpath
                if sp1_i == sp2_i:
                    n_segs = len(path.subpaths[sp1_i].segments)
                    adj_next = (s1_i + 1 == s2_i) and inter.t1 > 0.999 and inter.t2 < 0.001
                    adj_wrap = (
                        path.subpaths[sp1_i].closed
                        and s1_i == 0
                        and s2_i == n_segs - 1
                        and inter.t1 < 0.001
                        and inter.t2 > 0.999
                    )
                    if adj_next or adj_wrap:
                        continue
                if not any(inter.point.almost_equal(h.point, tol=1e-3) for h in hits):
                    hits.append(
                        PathIntersection(inter.point, sp1_i, s1_i, inter.t1, sp2_i, s2_i, inter.t2)
                    )
    return hits
