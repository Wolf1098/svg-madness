"""Scale- and rotation-invariant geometric symbol / icon / decal recognizer."""

from __future__ import annotations

import math
from typing import Any

from ..boolean import convex_hull
from ..geometry import path_to_polygons, subpath_signed_area
from ..parser import SVGDocument, SVGShapeNode
from ..transform import Point
from . import filter_shapes, register_recognizer


def _poly_area(pts: list[Point]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        j = (i + 1) % n
        s += pts[i].x * pts[j].y - pts[j].x * pts[i].y
    return abs(s) * 0.5


def _simplify_collinear(pts: list[Point], angle_tol_deg: float = 3.0) -> list[Point]:
    """Drop nearly-collinear consecutive vertices of a closed polygon."""
    if len(pts) <= 3:
        return pts
    cos_thresh = math.cos(math.radians(angle_tol_deg))
    out: list[Point] = []
    n = len(pts)
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        v1 = p_curr - p_prev
        v2 = p_next - p_curr
        l1 = v1.norm()
        l2 = v2.norm()
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        if (v1.dot(v2) / (l1 * l2)) > cos_thresh:
            continue
        out.append(p_curr)
    return out if len(out) >= 3 else pts


def _detect_arrow_polygon(pts: list[Point], centroid: Point) -> dict[str, Any] | None:
    """Detect a 7-vertex classic arrow or 5-vertex/6-vertex chevron/pointer polygon."""
    n = len(pts)
    if n not in (5, 6, 7):
        return None
    # Bilateral symmetry check: find vertex farthest from centroid as candidate tip,
    # or sharpest acute vertex pointing outward.
    best_tip_idx = -1
    best_score = -1.0
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        v1 = (p_prev - p_curr)
        v2 = (p_next - p_curr)
        l1, l2 = v1.norm(), v2.norm()
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        cos_a = max(-1.0, min(1.0, v1.dot(v2) / (l1 * l2)))
        ang = math.degrees(math.acos(cos_a))
        dist = p_curr.distance_to(centroid)
        if 15.0 <= ang <= 125.0:
            # Prefer symmetric adjacent edges & outward reach
            sym = 1.0 - abs(l1 - l2) / max(l1, l2)
            if sym > 0.8:
                score = dist * sym
                if score > best_score:
                    best_score = score
                    best_tip_idx = i
    if best_tip_idx < 0:
        return None

    tip = pts[best_tip_idx]
    axis = tip - centroid
    if axis.norm() < 1e-6:
        return None
    ux, uy = axis.x / axis.norm(), axis.y / axis.norm()
    angle_deg = math.degrees(math.atan2(uy, ux))

    # Verify mirror symmetry of all vertices across the axis through centroid
    errs: list[float] = []
    scale = max(p.distance_to(centroid) for p in pts) or 1.0
    for p in pts:
        d = p - centroid
        proj = d.x * ux + d.y * uy
        perp = -d.x * uy + d.y * ux
        reflected = Point(centroid.x + proj * ux + perp * uy, centroid.y + proj * uy - perp * ux)
        min_d = min(reflected.distance_to(q) for q in pts)
        errs.append(min_d / scale)
    if max(errs) > 0.12:
        return None

    if n == 7:
        kind = "arrow"
    elif n == 6:
        # Chevron has 1 concave reflex vertex at the rear notch; hexagon is convex
        hull = convex_hull(pts)
        kind = "chevron" if len(hull) < 6 else "polygon"
        if kind == "polygon":
            return None
    else:
        # 5-vertex home-plate / pentagon pointer
        hull = convex_hull(pts)
        if len(hull) == 5 and abs(pts[(best_tip_idx - 1) % n].distance_to(tip) - pts[(best_tip_idx + 1) % n].distance_to(tip)) < 0.15 * scale:
            kind = "pointer_pentagon"
        else:
            return None

    return {
        "symbol": kind,
        "confidence": round(max(0.7, 1.0 - max(errs) * 2.0), 3),
        "angle_deg": round(angle_deg, 2),
        "tip": {"x": round(tip.x, 3), "y": round(tip.y, 3)},
    }


def _detect_cross_plus(pts: list[Point], centroid: Point) -> dict[str, Any] | None:
    """Detect a 12-vertex orthogonal plus / cross symbol."""
    if len(pts) != 12:
        return None
    # Edge lengths should alternate or cluster into arm lengths and orthogonal 90-deg turns
    ortho_ok = 0
    for i in range(12):
        v1 = pts[i] - pts[(i - 1) % 12]
        v2 = pts[(i + 1) % 12] - pts[i]
        l1, l2 = v1.norm(), v2.norm()
        if l1 < 1e-6 or l2 < 1e-6:
            return None
        if abs(v1.dot(v2) / (l1 * l2)) <= 0.12:
            ortho_ok += 1
    if ortho_ok < 10:
        return None
    hull_a = _poly_area(convex_hull(pts))
    area = _poly_area(pts)
    solidity = area / hull_a if hull_a > 0 else 0.0
    if 0.35 <= solidity <= 0.78:
        return {
            "symbol": "cross_plus",
            "confidence": 0.9,
            "solidity": round(solidity, 3),
            "center": {"x": round(centroid.x, 3), "y": round(centroid.y, 3)},
        }
    return None


@register_recognizer(
    "symbols",
    "Detect geometric symbols/icons/decals (arrow, chevron, cross_plus, star, annulus, diamond, pointer_pentagon) with orientation.",
)
def recognize_symbols(
    doc: SVGDocument,
    *,
    target_ids: list[str] | None = None,
    **_kwargs: Any,
) -> list[dict[str, Any]]:
    shapes = filter_shapes(doc, target_ids)
    hits: list[dict[str, Any]] = []

    for s in shapes:
        if s.bbox is None or s.centroid is None or s.area <= 1e-4:
            continue
        skind = s.shape.kind
        bb = s.bbox

        if skind in ("star_polygon", "annulus", "rhombus"):
            label = "diamond" if skind == "rhombus" else skind
            hits.append(
                {
                    "symbol": label,
                    "confidence": 0.95,
                    "shape_ids": [s.node_id],
                    "bbox": bb.to_dict(),
                    "properties": dict(s.shape.properties),
                }
            )
            continue

        if len(s.world_path.subpaths) != 1 or not s.world_path.subpaths[0].closed:
            continue

        polys = path_to_polygons(s.world_path, flatness=0.35)
        if not polys or len(polys[0]) < 4:
            continue
        pts = polys[0]
        if pts[0].distance_to(pts[-1]) < 1e-5:
            pts = pts[:-1]
        pts = _simplify_collinear(pts, angle_tol_deg=3.0)

        det = _detect_arrow_polygon(pts, s.centroid) or _detect_cross_plus(pts, s.centroid)
        if det is not None:
            det["shape_ids"] = [s.node_id]
            det["bbox"] = bb.to_dict()
            hits.append(det)

    return hits
