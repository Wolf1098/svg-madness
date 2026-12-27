"""Pure-SVG recognizer for fractals, self-similar gaskets, spirals, and periodic waves."""

from __future__ import annotations

import math
from typing import Any

from ..geometry import path_to_polygons, subpath_signed_area
from ..parser import SVGDocument, SVGShapeNode
from ..transform import Point
from . import filter_shapes, register_recognizer


def _ols_r2(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    """Return (slope, intercept, r2) for ordinary least squares y ~ slope*x + intercept."""
    n = len(xs)
    if n < 2:
        return 0.0, 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 1e-12:
        return 0.0, my, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    if syy <= 1e-12:
        return slope, intercept, 1.0
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    r2 = max(0.0, 1.0 - ss_res / syy)
    return slope, intercept, r2


def _resample_polyline(pts: list[Point], max_points: int = 2048) -> list[Point]:
    """Densify or cap polyline points so box-counting has uniform coverage."""
    if len(pts) < 2:
        return pts
    total_len = sum(pts[i].distance_to(pts[i + 1]) for i in range(len(pts) - 1))
    if total_len <= 1e-9:
        return pts
    step = total_len / max(len(pts), min(max_points, 512))
    out: list[Point] = [pts[0]]
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        d = a.distance_to(b)
        if d > step * 1.5:
            k = min(64, int(math.ceil(d / step)))
            for j in range(1, k):
                t = j / k
                out.append(Point(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)))
        out.append(b)
        if len(out) >= max_points:
            break
    return out


def _box_counting_dimension(pts: list[Point]) -> tuple[float, float]:
    """Estimate Minkowski-Bouligand box-counting dimension D and fit R^2."""
    if len(pts) < 12:
        return 1.0, 0.0
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span = max(max_x - min_x, max_y - min_y)
    if span <= 1e-9:
        return 1.0, 0.0

    # Normalize into [0, 1)^2
    norm = [((p.x - min_x) / span, (p.y - min_y) / span) for p in pts]
    grids = (4, 8, 16, 32, 64)
    log_inv_eps: list[float] = []
    log_counts: list[float] = []
    for g in grids:
        boxes = {(min(g - 1, int(x * g)), min(g - 1, int(y * g))) for x, y in norm}
        if len(boxes) > 1:
            log_inv_eps.append(math.log(float(g)))
            log_counts.append(math.log(float(len(boxes))))
    if len(log_inv_eps) < 3:
        return 1.0, 0.0
    slope, _, r2 = _ols_r2(log_inv_eps, log_counts)
    return max(1.0, min(2.0, slope)), r2


def _turning_angle_histogram(pts: list[Point], closed: bool) -> dict[str, float]:
    """Compute fractions of turning angles near 60/120 deg vs 90 deg."""
    n = len(pts)
    if n < 4:
        return {"frac_60_120": 0.0, "frac_90": 0.0, "count": 0}
    angles: list[float] = []
    limit = n if closed else n - 2
    for i in range(limit):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        p2 = pts[(i + 2) % n]
        v1 = p1 - p0
        v2 = p2 - p1
        l1, l2 = v1.norm(), v2.norm()
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        cos_a = max(-1.0, min(1.0, v1.dot(v2) / (l1 * l2)))
        ang = math.degrees(math.acos(cos_a))
        if ang > 5.0:
            angles.append(ang)
    if not angles:
        return {"frac_60_120": 0.0, "frac_90": 0.0, "count": 0}
    f_60_120 = sum(1 for a in angles if abs(a - 60.0) <= 10.0 or abs(a - 120.0) <= 10.0) / len(angles)
    f_90 = sum(1 for a in angles if abs(a - 90.0) <= 10.0) / len(angles)
    return {"frac_60_120": f_60_120, "frac_90": f_90, "count": len(angles)}


def _detect_spiral(pts: list[Point]) -> dict[str, Any] | None:
    """Detect Archimedean or logarithmic spirals on open polylines."""
    if len(pts) < 16:
        return None
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    # Candidate poles: start, end, bbox center, and local grid around bbox center
    poles = [pts[0], pts[-1], Point(cx, cy)]
    if span > 1e-6:
        step = span * 0.08
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                if dx != 0 or dy != 0:
                    poles.append(Point(cx + dx * step, cy + dy * step))

    best: dict[str, Any] | None = None

    def eval_pole(pole: Point, min_inc: float = 0.80, min_r2: float = 0.92) -> dict[str, Any] | None:
        valid = [p for p in pts if p.distance_to(pole) > 1e-4]
        if len(valid) < 16:
            return None
        if valid[0].distance_to(pole) > valid[-1].distance_to(pole):
            valid = list(reversed(valid))

        rs = [p.distance_to(pole) for p in valid]
        inc_steps = sum(1 for i in range(len(rs) - 1) if rs[i + 1] >= rs[i] - 1e-2)
        if inc_steps / (len(rs) - 1) < min_inc:
            return None

        thetas: list[float] = []
        prev_raw = math.atan2(valid[0].y - pole.y, valid[0].x - pole.x)
        acc = prev_raw
        thetas.append(acc)
        for p in valid[1:]:
            raw = math.atan2(p.y - pole.y, p.x - pole.x)
            dth = raw - prev_raw
            while dth <= -math.pi:
                dth += 2.0 * math.pi
            while dth > math.pi:
                dth -= 2.0 * math.pi
            acc += dth
            thetas.append(acc)
            prev_raw = raw

        total_dth = thetas[-1] - thetas[0]
        if abs(total_dth) < 2.8 * math.pi:
            return None
        sign = 1.0 if total_dth > 0 else -1.0
        mono_th = sum(1 for i in range(len(thetas) - 1) if (thetas[i + 1] - thetas[i]) * sign >= -0.05)
        if mono_th / (len(thetas) - 1) < 0.90:
            return None

        th_norm = [abs(t - thetas[0]) for t in thetas]
        _, _, r2_arch = _ols_r2(th_norm, rs)
        log_rs = [math.log(max(r, 1e-6)) for r in rs]
        _, _, r2_log = _ols_r2(th_norm, log_rs)

        best_r2 = max(r2_arch, r2_log)
        if best_r2 < min_r2:
            return None

        kind = "logarithmic_spiral" if r2_log > r2_arch + 0.015 else "archimedean_spiral"
        turns = abs(total_dth) / (2.0 * math.pi)
        return {
            "kind": kind,
            "turns": round(turns, 2),
            "chirality": "ccw" if total_dth > 0 else "cw",
            "pole": {"x": round(pole.x, 3), "y": round(pole.y, 3)},
            "r2": round(best_r2, 4),
            "confidence": round(min(0.99, best_r2), 3),
        }

    coarse_best: tuple[Point, float] | None = None
    for pole in poles:
        cand = eval_pole(pole, min_inc=0.65, min_r2=0.75)
        if cand and (coarse_best is None or cand["r2"] > coarse_best[1]):
            coarse_best = (pole, cand["r2"])
            if cand["r2"] >= 0.92 and eval_pole(pole, min_inc=0.80, min_r2=0.92):
                if best is None or cand["r2"] > best["r2"]:
                    best = cand

    if coarse_best is not None and span > 1e-6:
        cp = coarse_best[0]
        step2 = span * 0.02
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                p2 = Point(cp.x + dx * step2, cp.y + dy * step2)
                cand = eval_pole(p2, min_inc=0.80, min_r2=0.92)
                if cand and (best is None or cand["r2"] > best["r2"]):
                    best = cand
    return best


def _detect_periodic_wave(pts: list[Point]) -> dict[str, Any] | None:
    """Detect periodic wave curves (sine, triangle, square) advancing along a principal axis."""
    if len(pts) < 12:
        return None
    p0, p1 = pts[0], pts[-1]
    axis = p1 - p0
    span = axis.norm()
    if span < 1e-3:
        return None
    ux, uy = axis.x / span, axis.y / span
    # Project onto (u, v) coordinates
    us = [(p.x - p0.x) * ux + (p.y - p0.y) * uy for p in pts]
    vs = [-(p.x - p0.x) * uy + (p.y - p0.y) * ux for p in pts]

    # Must generally advance along u (allow minor 3D helical backtracking)
    mono_u = sum(1 for i in range(len(us) - 1) if us[i + 1] >= us[i] - 1e-3)
    if mono_u / (len(us) - 1) < 0.70:
        return None

    amp = 0.5 * (max(vs) - min(vs))
    if amp < 1e-2 or amp / span > 1.0:
        return None
    mean_v = 0.5 * (max(vs) + min(vs))
    centered = [v - mean_v for v in vs]

    # Count zero crossings with hysteresis
    thresh = 0.1 * amp
    crossings: list[float] = []
    state = 0
    for u, v in zip(us, centered):
        if state == 0:
            if v > thresh:
                state = 1
            elif v < -thresh:
                state = -1
        elif state == 1 and v < -thresh:
            crossings.append(u)
            state = -1
        elif state == -1 and v > thresh:
            crossings.append(u)
            state = 1

    if len(crossings) < 4:  # At least 2 full cycles
        return None
    half_periods = [crossings[i + 1] - crossings[i] for i in range(len(crossings) - 1)]
    mean_hp = sum(half_periods) / len(half_periods)
    if mean_hp <= 1e-4:
        return None
    std_hp = math.sqrt(sum((hp - mean_hp) ** 2 for hp in half_periods) / len(half_periods))
    cv = std_hp / mean_hp
    if cv > 0.65:
        return None

    turns = _turning_angle_histogram(pts, closed=False)
    if cv > 0.25:
        wave_kind = "projected_wave"
    elif turns["frac_90"] >= 0.70:
        wave_kind = "square_wave"
    elif len(pts) <= len(crossings) * 4:
        wave_kind = "triangle_wave"
    else:
        wave_kind = "sine_wave"

    return {
        "kind": wave_kind,
        "cycles": round(len(crossings) / 2.0, 2),
        "wavelength": round(2.0 * mean_hp, 3),
        "amplitude": round(amp, 3),
        "confidence": round(max(0.55, 1.0 - 0.6 * cv), 3),
    }


def _detect_parabola_or_catenary(pts: list[Point]) -> dict[str, Any] | None:
    """Detect single-arch open curves matching a parabola or catenary."""
    if len(pts) < 10:
        return None
    p0, p1 = pts[0], pts[-1]
    axis = p1 - p0
    span = axis.norm()
    if span < 1e-3:
        return None
    ux, uy = axis.x / span, axis.y / span
    us = [(p.x - p0.x) * ux + (p.y - p0.y) * uy for p in pts]
    vs = [-(p.x - p0.x) * uy + (p.y - p0.y) * ux for p in pts]

    mono_u = sum(1 for i in range(len(us) - 1) if us[i + 1] >= us[i] - 1e-3)
    if mono_u / (len(us) - 1) < 0.95:
        return None

    amp = max(vs) - min(vs)
    if amp < 1e-2 or amp < 0.05 * span:
        return None

    # Single-arch check: endpoints near 0, interior stays mostly on one side of chord
    pos_count = sum(1 for v in vs[1:-1] if v > 0.05 * amp)
    neg_count = sum(1 for v in vs[1:-1] if v < -0.05 * amp)
    if pos_count > 2 and neg_count > 2:
        return None

    xs_n = [(2.0 * u / span) - 1.0 for u in us]
    ys_n = [v / amp for v in vs]
    _, _, r2_parab = _ols_r2([x * x for x in xs_n], ys_n)

    best_cat_r2 = 0.0
    best_alpha = 1.0
    for alpha in (0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.9, 2.3, 2.8, 3.5):
        _, _, r2_c = _ols_r2([math.cosh(alpha * x) for x in xs_n], ys_n)
        if r2_c > best_cat_r2:
            best_cat_r2 = r2_c
            best_alpha = alpha

    if max(r2_parab, best_cat_r2) < 0.985:
        return None

    if best_cat_r2 > r2_parab + 0.0004:
        return {
            "kind": "catenary",
            "alpha": best_alpha,
            "r2": round(best_cat_r2, 5),
            "confidence": round(min(0.99, best_cat_r2), 3),
        }
    return {
        "kind": "parabola",
        "r2": round(r2_parab, 5),
        "confidence": round(min(0.99, r2_parab), 3),
    }


def _count_uniform_extrema(vals: list[float], closed: bool) -> tuple[list[float], list[float]]:
    """Return (peaks, valleys) of a 1D signal with basic noise filtering."""
    n = len(vals)
    if n < 6:
        return [], []
    span = max(vals) - min(vals)
    if span <= 1e-6:
        return [], []
    peaks: list[float] = []
    valleys: list[float] = []
    indices = range(n) if closed else range(1, n - 1)
    for i in indices:
        prev_v = vals[(i - 1) % n]
        curr_v = vals[i]
        next_v = vals[(i + 1) % n]
        if curr_v >= prev_v and curr_v > next_v and (curr_v - min(vals)) > 0.75 * span:
            peaks.append(curr_v)
        elif curr_v <= prev_v and curr_v < next_v and (max(vals) - curr_v) > 0.75 * span:
            valleys.append(curr_v)
    return peaks, valleys


def _detect_lissajous(pts: list[Point], closed: bool) -> dict[str, Any] | None:
    """Detect Lissajous figures via uniform-amplitude multi-frequency x/y extrema."""
    if len(pts) < 24:
        return None
    # Drop duplicate closing point for cyclic neighbor checks
    seq = pts[:-1] if (closed and len(pts) > 2 and pts[0].almost_equal(pts[-1], tol=1e-4)) else pts
    xs = [p.x for p in seq]
    ys = [p.y for p in seq]
    w = max(xs) - min(xs)
    h = max(ys) - min(ys)
    if w < 1e-3 or h < 1e-3:
        return None

    xp, xv = _count_uniform_extrema(xs, closed)
    yp, yv = _count_uniform_extrema(ys, closed)
    if len(xp) < 2 or len(xv) < 2 or len(yp) < 2 or len(yv) < 2:
        return None
    if len(xp) != len(xv) or len(yp) != len(yv):
        return None

    def spread_ok(vals: list[float], scale: float) -> bool:
        m = sum(vals) / len(vals)
        return max(abs(v - m) for v in vals) <= 0.08 * scale

    if not (spread_ok(xp, w) and spread_ok(xv, w) and spread_ok(yp, h) and spread_ok(yv, h)):
        return None

    fx, fy = len(xp), len(yp)
    return {
        "kind": "lissajous_curve",
        "freq_x": fx,
        "freq_y": fy,
        "ratio": f"{fx}:{fy}",
        "confidence": 0.92,
    }


def _detect_sierpinski_compound(node: SVGShapeNode) -> dict[str, Any] | None:
    """Detect recursive Sierpinski triangle/carpet patterns inside a compound path."""
    subpaths = node.world_path.subpaths
    if len(subpaths) < 8:
        return None
    tri_areas: list[float] = []
    quad_areas: list[float] = []
    for sp in subpaths:
        if not sp.closed:
            continue
        pts = path_to_polygons(
            type(node.world_path)(subpaths=(sp,)),
            flatness=0.5,
        )[0]
        if len(pts) == 3:
            tri_areas.append(abs(subpath_signed_area(sp)))
        elif len(pts) == 4:
            quad_areas.append(abs(subpath_signed_area(sp)))

    if len(tri_areas) >= 9:
        # Check for power-of-3 / recursive 4-to-1 area scaling
        distinct = sorted({round(a, 2) for a in tri_areas if a > 1e-4}, reverse=True)
        if len(distinct) >= 2 and 3.5 <= distinct[0] / distinct[1] <= 4.5:
            return {
                "kind": "sierpinski_triangle",
                "subpath_count": len(tri_areas),
                "levels_detected": len(distinct),
                "confidence": 0.9,
            }
    if len(quad_areas) >= 8:
        distinct = sorted({round(a, 2) for a in quad_areas if a > 1e-4}, reverse=True)
        if len(distinct) >= 2 and 8.0 <= distinct[0] / distinct[1] <= 10.0:
            return {
                "kind": "sierpinski_carpet",
                "subpath_count": len(quad_areas),
                "levels_detected": len(distinct),
                "confidence": 0.88,
            }
    return None


@register_recognizer(
    "fractals",
    "Classify non-primitive curves: fractals (box-counting dimension, Koch, space-filling, Sierpinski), spirals, and periodic waves.",
)
def recognize_fractals(
    doc: SVGDocument,
    *,
    target_ids: list[str] | None = None,
    min_fractal_dim: float = 1.12,
    **_: Any,
) -> list[dict[str, Any]]:
    """Recognize fractals, spirals, and periodic waves across SVG shapes."""
    shapes = filter_shapes(doc, target_ids)
    detections: list[dict[str, Any]] = []

    for node in shapes:
        # 1. Compound Sierpinski / recursive gasket check
        sierp = _detect_sierpinski_compound(node)
        if sierp:
            detections.append(
                {
                    "mode": "fractals",
                    "node_id": node.node_id,
                    "element_id": node.element_id,
                    "bbox": node.bbox.to_dict(),
                    **sierp,
                }
            )
            continue

        if not node.world_path.subpaths:
            continue
        sp = node.world_path.subpaths[0]
        polys = path_to_polygons(node.world_path, flatness=0.5)
        if not polys or len(polys[0]) < 10:
            continue
        pts = polys[0]

        # 2. Spiral & periodic wave checks for open curves
        if not sp.closed:
            spiral = _detect_spiral(pts)
            if spiral:
                detections.append(
                    {
                        "mode": "fractals",
                        "node_id": node.node_id,
                        "element_id": node.element_id,
                        "bbox": node.bbox.to_dict(),
                        **spiral,
                    }
                )
                continue

            wave = _detect_periodic_wave(pts)
            if wave:
                detections.append(
                    {
                        "mode": "fractals",
                        "node_id": node.node_id,
                        "element_id": node.element_id,
                        "bbox": node.bbox.to_dict(),
                        **wave,
                    }
                )
                continue

            parab_cat = _detect_parabola_or_catenary(pts)
            if parab_cat:
                detections.append(
                    {
                        "mode": "fractals",
                        "node_id": node.node_id,
                        "element_id": node.element_id,
                        "bbox": node.bbox.to_dict(),
                        **parab_cat,
                    }
                )
                continue

        # 2b. Lissajous parametric figure check (before generic fractal box-counting)
        liss = _detect_lissajous(pts, closed=sp.closed)
        if liss:
            detections.append(
                {
                    "mode": "fractals",
                    "node_id": node.node_id,
                    "element_id": node.element_id,
                    "bbox": node.bbox.to_dict(),
                    **liss,
                }
            )
            continue

        # 3. Box-counting fractal dimension for complex paths (>= 16 segments)
        if len(pts) >= 16:
            sampled = _resample_polyline(pts + ([pts[0]] if sp.closed else []))
            dim, r2 = _box_counting_dimension(sampled)
            if dim >= float(min_fractal_dim) and r2 >= 0.96:
                turns = _turning_angle_histogram(pts, closed=sp.closed)
                if 1.15 <= dim <= 1.45 and turns["frac_60_120"] >= 0.65:
                    fkind = "koch_fractal"
                elif dim >= 1.50 and turns["frac_90"] >= 0.70:
                    fkind = "space_filling_fractal"
                else:
                    fkind = "fractal_curve"
                detections.append(
                    {
                        "mode": "fractals",
                        "node_id": node.node_id,
                        "element_id": node.element_id,
                        "kind": fkind,
                        "fractal_dimension": round(dim, 4),
                        "box_fit_r2": round(r2, 4),
                        "vertex_count": len(pts),
                        "bbox": node.bbox.to_dict(),
                        "confidence": round(min(0.98, r2), 3),
                    }
                )

    return detections
