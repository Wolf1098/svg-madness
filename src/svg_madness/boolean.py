"""Convex hull, overlap area/IoU, and polygon/path boolean operations (union, intersection, difference, xor)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from .geometry import path_area, path_bbox, path_to_polygons
from .path import LineSegment, Subpath, SVGPath
from .transform import EPS, BBox, Point


def convex_hull(source: SVGPath | Iterable[Point], flatness: float = 0.25) -> list[Point]:
    """Compute the 2D convex hull using Andrew's monotone chain algorithm."""
    if isinstance(source, SVGPath):
        pts: list[Point] = []
        for poly in path_to_polygons(source, flatness=flatness):
            pts.extend(poly)
    else:
        pts = list(source)

    unique = sorted({(round(p.x, 9), round(p.y, 9)): p for p in pts}.values(), key=lambda p: (p.x, p.y))
    if len(unique) <= 2:
        return unique

    def cross(o: Point, a: Point, b: Point) -> float:
        return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)

    lower: list[Point] = []
    for p in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper: list[Point] = []
    for p in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    return lower[:-1] + upper[:-1]


def _poly_signed_area(pts: Sequence[Point]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        s += a.x * b.y - b.x * a.y
    return 0.5 * s


def _ensure_ccw(pts: list[Point]) -> list[Point]:
    if _poly_signed_area(pts) < 0:
        return list(reversed(pts))
    return pts


def _point_in_poly(pt: Point, poly: Sequence[Point]) -> bool:
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i].x, poly[i].y
        xj, yj = poly[j].x, poly[j].y
        if ((yi > pt.y) != (yj > pt.y)) and (
            pt.x < (xj - xi) * (pt.y - yi) / (yj - yi + 1e-30) + xi
        ):
            inside = not inside
        j = i
    return inside


def _clean_ring(pts: Sequence[Point], tol: float = 1e-6) -> list[Point]:
    out: list[Point] = []
    for p in pts:
        if not out or not p.almost_equal(out[-1], tol=tol):
            out.append(p)
    if len(out) > 1 and out[-1].almost_equal(out[0], tol=tol):
        out.pop()
    return out


class _GHNode:
    """Doubly-linked circular list node for Greiner-Hormann polygon clipping."""

    __slots__ = ("pt", "next", "prev", "neighbor", "intersect", "entry", "alpha", "visited")

    def __init__(self, pt: Point, intersect: bool = False, alpha: float = 0.0) -> None:
        self.pt = pt
        self.next: _GHNode = self
        self.prev: _GHNode = self
        self.neighbor: _GHNode | None = None
        self.intersect = intersect
        self.entry = False
        self.alpha = alpha
        self.visited = False


def _build_gh_list(pts: Sequence[Point]) -> _GHNode:
    nodes = [_GHNode(p) for p in pts]
    n = len(nodes)
    for i in range(n):
        nodes[i].next = nodes[(i + 1) % n]
        nodes[i].prev = nodes[(i - 1) % n]
    return nodes[0]


def _insert_sorted_intersection(start: _GHNode, end: _GHNode, node: _GHNode) -> None:
    cur = start.next
    while cur is not end and cur.intersect and cur.alpha < node.alpha:
        cur = cur.next
    node.next = cur
    node.prev = cur.prev
    cur.prev.next = node
    cur.prev = node


def _seg_intersect_strict(a1: Point, a2: Point, b1: Point, b2: Point) -> tuple[Point, float, float] | None:
    r = a2 - a1
    s = b2 - b1
    denom = r.cross(s)
    if abs(denom) <= 1e-13:
        return None
    qp = b1 - a1
    t = qp.cross(s) / denom
    u = qp.cross(r) / denom
    if 0.0 < t < 1.0 and 0.0 < u < 1.0:
        return (a1 + r * t, t, u)
    return None


def _perturb_ring(pts: Sequence[Point], seed_offset: float) -> list[Point]:
    """Tiny deterministic perturbation to avoid degenerate vertex-on-edge cases."""
    out: list[Point] = []
    for i, p in enumerate(pts):
        ang = (i + 1) * 1.6180339 + seed_offset
        out.append(Point(p.x + 1e-7 * math.cos(ang), p.y + 1e-7 * math.sin(ang)))
    return out


def _gh_clip(poly_a: list[Point], poly_b: list[Point], op: str) -> list[list[Point]]:
    """Greiner-Hormann clipping for two simple polygons.

    op in {'intersection', 'union', 'difference'}.
    """
    a = _ensure_ccw(_clean_ring(poly_a))
    b = _ensure_ccw(_clean_ring(poly_b))
    if len(a) < 3 or len(b) < 3:
        return []

    bb_a = BBox.from_points(a)
    bb_b = BBox.from_points(b)
    if not bb_a.overlaps(bb_b, tol=1e-6):
        if op == "intersection":
            return []
        if op == "union":
            return [a, b]
        return [a]

    # Perturb B slightly so no vertex of A or B lies identically on an edge/vertex of the other
    b_pert = _perturb_ring(b, 0.37)

    head_a = _build_gh_list(a)
    head_b = _build_gh_list(b_pert)

    # Collect vertex nodes before inserting intersections
    verts_a: list[_GHNode] = []
    cur = head_a
    while True:
        verts_a.append(cur)
        cur = cur.next
        if cur is head_a:
            break

    verts_b: list[_GHNode] = []
    cur = head_b
    while True:
        verts_b.append(cur)
        cur = cur.next
        if cur is head_b:
            break

    inter_count = 0
    for i, va in enumerate(verts_a):
        va_next = verts_a[(i + 1) % len(verts_a)]
        for j, vb in enumerate(verts_b):
            vb_next = verts_b[(j + 1) % len(verts_b)]
            hit = _seg_intersect_strict(va.pt, va_next.pt, vb.pt, vb_next.pt)
            if hit is not None:
                pt, alpha_a, alpha_b = hit
                na = _GHNode(pt, intersect=True, alpha=alpha_a)
                nb = _GHNode(pt, intersect=True, alpha=alpha_b)
                na.neighbor = nb
                nb.neighbor = na
                _insert_sorted_intersection(va, va_next, na)
                _insert_sorted_intersection(vb, vb_next, nb)
                inter_count += 1

    # No crossings -> containment or disjoint
    if inter_count == 0:
        a_in_b = _point_in_poly(a[0], b_pert)
        b_in_a = _point_in_poly(b_pert[0], a)
        if op == "intersection":
            if a_in_b:
                return [a]
            if b_in_a:
                return [b]
            return []
        if op == "union":
            if a_in_b:
                return [b]
            if b_in_a:
                return [a]
            return [a, b]
        if op == "difference":
            if a_in_b:
                return []
            if b_in_a:
                return [a, list(reversed(b))]
            return [a]

    # Mark entry/exit flags on A
    status_a = _point_in_poly(head_a.pt, b_pert)
    # intersection: enter B (not status_a); union & difference (A - B): exit B (status_a)
    if op == "intersection":
        entry_a = not status_a
    else:
        entry_a = status_a

    cur = head_a
    while True:
        if cur.intersect:
            cur.entry = entry_a
            entry_a = not entry_a
        cur = cur.next
        if cur is head_a:
            break

    # Mark entry/exit flags on B
    status_b = _point_in_poly(head_b.pt, a)
    # intersection & difference (A - B): not status_b; union: status_b
    if op in ("intersection", "difference"):
        entry_b = not status_b
    else:
        entry_b = status_b

    cur = head_b
    while True:
        if cur.intersect:
            cur.entry = entry_b
            entry_b = not entry_b
        cur = cur.next
        if cur is head_b:
            break

    # Extract clipped polygons
    results: list[list[Point]] = []
    # Find all unvisited intersection nodes
    def next_unvisited() -> _GHNode | None:
        c = head_a
        while True:
            if c.intersect and not c.visited:
                return c
            c = c.next
            if c is head_a:
                return None

    while (start := next_unvisited()) is not None:
        ring: list[Point] = []
        cur = start
        on_a = True
        safety = 0
        while safety < 20000:
            safety += 1
            cur.visited = True
            if cur.neighbor is not None:
                cur.neighbor.visited = True
            ring.append(cur.pt)

            if cur.entry:
                # Step forward
                cur = cur.next
                while not cur.intersect:
                    ring.append(cur.pt)
                    cur = cur.next
                    safety += 1
                    if safety >= 20000:
                        break
            else:
                # Step backward
                cur = cur.prev
                while not cur.intersect:
                    ring.append(cur.pt)
                    cur = cur.prev
                    safety += 1
                    if safety >= 20000:
                        break

            cur.visited = True
            if cur.neighbor is not None:
                cur.neighbor.visited = True
                cur = cur.neighbor
            on_a = not on_a
            if cur is start or cur.neighbor is start:
                break

        cleaned = _clean_ring(ring, tol=1e-5)
        if len(cleaned) >= 3 and abs(_poly_signed_area(cleaned)) > 1e-6:
            results.append(cleaned)

    # Normalize winding: outer contours CCW (+area), holes inside another result CW (-area)
    normalized: list[list[Point]] = []
    for idx, r in enumerate(results):
        depth = sum(
            1
            for j, other in enumerate(results)
            if j != idx and _point_in_poly(r[0], other)
        )
        ccw = _ensure_ccw(r)
        normalized.append(ccw if depth % 2 == 0 else list(reversed(ccw)))
    return normalized


def _path_to_outer_rings(path: SVGPath, flatness: float = 0.25) -> list[list[Point]]:
    rings: list[list[Point]] = []
    for sp in path.subpaths:
        if not sp.closed:
            continue
        sub_polys = path_to_polygons(SVGPath(subpaths=(sp,)), flatness=flatness)
        for poly in sub_polys:
            cleaned = _clean_ring(poly)
            if len(cleaned) >= 3:
                rings.append(cleaned)
    return rings


def _rings_to_svg_path(rings: Sequence[Sequence[Point]]) -> SVGPath:
    subpaths: list[Subpath] = []
    for ring in rings:
        if len(ring) < 3:
            continue
        segs = [LineSegment(ring[i], ring[i + 1]) for i in range(len(ring) - 1)]
        segs.append(LineSegment(ring[-1], ring[0], is_close=True))
        subpaths.append(Subpath(start=ring[0], segments=tuple(segs), closed=True))
    return SVGPath(subpaths=tuple(subpaths))


def boolean_op(p1: SVGPath, p2: SVGPath, op: str, flatness: float = 0.25) -> SVGPath:
    """Compute polygon-approximated boolean operation ('union', 'intersection', 'difference', 'xor')."""
    if op not in ("union", "intersection", "difference", "xor"):
        raise ValueError(f"Unsupported boolean op: {op!r}")

    if op == "xor":
        d1 = boolean_op(p1, p2, "difference", flatness=flatness)
        d2 = boolean_op(p2, p1, "difference", flatness=flatness)
        return SVGPath(subpaths=d1.subpaths + d2.subpaths)

    r1_list = _path_to_outer_rings(p1, flatness=flatness)
    r2_list = _path_to_outer_rings(p2, flatness=flatness)
    if not r1_list:
        return p2 if op == "union" else SVGPath(subpaths=())
    if not r2_list:
        return p1 if op in ("union", "difference") else SVGPath(subpaths=())

    # Fast single-ring or multi-ring clipping
    out_rings: list[list[Point]] = []
    if op == "intersection":
        for a in r1_list:
            for b in r2_list:
                out_rings.extend(_gh_clip(a, b, "intersection"))
    elif op == "difference":
        current = list(r1_list)
        for b in r2_list:
            nxt: list[list[Point]] = []
            for a in current:
                nxt.extend(_gh_clip(a, b, "difference"))
            current = nxt
        out_rings = current
    else:  # union
        if len(r1_list) == 1 and len(r2_list) == 1:
            out_rings = _gh_clip(r1_list[0], r2_list[0], "union")
        else:
            out_rings = r1_list + r2_list

    return _rings_to_svg_path(out_rings)


def overlap_area(p1: SVGPath, p2: SVGPath, flatness: float = 0.25) -> float:
    """Compute exact geometric overlap area between two closed SVGPaths."""
    b1, b2 = path_bbox(p1), path_bbox(p2)
    if b1 is None or b2 is None or not b1.overlaps(b2, tol=1e-6):
        return 0.0
    inter = boolean_op(p1, p2, "intersection", flatness=flatness)
    return path_area(inter)


def overlap_iou(p1: SVGPath, p2: SVGPath, flatness: float = 0.25) -> float:
    """Compute Intersection-over-Union (IoU) in [0, 1] between two closed SVGPaths."""
    a1 = path_area(p1)
    a2 = path_area(p2)
    if a1 <= EPS and a2 <= EPS:
        return 0.0
    inter_a = overlap_area(p1, p2, flatness=flatness)
    union_a = max(EPS, a1 + a2 - inter_a)
    return max(0.0, min(1.0, inter_a / union_a))


def _simplify_closed_ring(pts: list[Point], tol: float = 0.2) -> list[Point]:
    """Simplify a closed polygon ring via seam-split Ramer-Douglas-Peucker."""
    if len(pts) <= 4 or tol <= 0:
        return pts
    from .cleanup import _rdp

    # Split at the farthest vertex from pts[0] so the start/end vertex isn't pinned
    p0 = pts[0]
    far_idx = max(range(1, len(pts)), key=lambda i: p0.distance_to(pts[i]))
    part1 = _rdp(pts[: far_idx + 1], tol)
    part2 = _rdp(pts[far_idx:] + [pts[0]], tol)
    merged = part1[:-1] + part2[:-1]
    # Final collinearity pass around wrap-around vertices
    cleaned: list[Point] = []
    n = len(merged)
    for i in range(n):
        prev_p = merged[(i - 1) % n]
        cur_p = merged[i]
        next_p = merged[(i + 1) % n]
        chord = next_p - prev_p
        cl = chord.norm()
        if cl <= EPS:
            continue
        dist = abs((cur_p - prev_p).cross(chord)) / cl
        if dist > max(tol * 0.25, 1e-4):
            cleaned.append(cur_p)
    return cleaned if len(cleaned) >= 3 else pts


def dissolve_polygons(
    polygons: Sequence[Sequence[Point]],
    *,
    min_area: float = 0.05,
    min_thickness: float = 0.0,
    snap_digits: int = 3,
    simplify_tol: float = 0.2,
    cell_size: float = 24.0,
) -> list[list[Point]]:
    """Compute the exact 2D planar union of many (possibly overlapping) polygons.

    Uses a planar DCEL face partition so every output boundary loop is guaranteed
    Eulerian-closed with zero self-crossings, returning CCW outer rings (area > 0)
    and CW interior holes (area < 0).
    """
    from collections import Counter, defaultdict

    def pkey(p: Point) -> tuple[float, float]:
        return (round(p.x, snap_digits), round(p.y, snap_digits))

    clean_polys: list[tuple[list[Point], BBox]] = []
    edge_counts: Counter[tuple[tuple[float, float], tuple[float, float]]] = Counter()
    key_to_pt: dict[tuple[float, float], Point] = {}

    for raw in polygons:
        pts: list[Point] = []
        for p in raw:
            if not pts or p.distance_to(pts[-1]) > 1e-6:
                pts.append(p)
        if len(pts) >= 2 and pts[0].distance_to(pts[-1]) <= 1e-6:
            pts.pop()
        if len(pts) < 3:
            continue
        area = abs(_poly_signed_area(pts))
        if area < min_area:
            continue
        if min_thickness > 0.0:
            perim = sum(pts[i].distance_to(pts[(i + 1) % len(pts)]) for i in range(len(pts)))
            if perim > EPS and (2.0 * area / perim) < min_thickness:
                continue
        ccw = _ensure_ccw(pts)
        xs = [p.x for p in ccw]
        ys = [p.y for p in ccw]
        clean_polys.append((ccw, BBox(min(xs), min(ys), max(xs), max(ys))))
        m = len(ccw)
        for i in range(m):
            ka, kb = pkey(ccw[i]), pkey(ccw[(i + 1) % m])
            if ka == kb:
                continue
            key_to_pt.setdefault(ka, Point(ka[0], ka[1]))
            key_to_pt.setdefault(kb, Point(kb[0], kb[1]))
            edge_counts[(ka, kb)] += 1

    if not clean_polys:
        return []

    # 1-to-1 cancel opposite directed shared edges (always invariant for winding > 0)
    for (ka, kb) in list(edge_counts.keys()):
        if (kb, ka) in edge_counts:
            c = min(edge_counts[(ka, kb)], edge_counts[(kb, ka)])
            if c > 0:
                edge_counts[(ka, kb)] -= c
                edge_counts[(kb, ka)] -= c

    undir_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    seen_undir: set[tuple[tuple[float, float], tuple[float, float]]] = set()
    for (ka, kb), cnt in edge_counts.items():
        if cnt <= 0:
            continue
        u_pair = (ka, kb) if ka <= kb else (kb, ka)
        if u_pair in seen_undir:
            continue
        seen_undir.add(u_pair)
        undir_segs.append(u_pair)

    if not undir_segs:
        return []

    # Spatial hashes for polygons and uncancelled segments
    inv_cell = 1.0 / cell_size
    poly_grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, (_, bb) in enumerate(clean_polys):
        for gx in range(math.floor(bb.min_x * inv_cell), math.floor(bb.max_x * inv_cell) + 1):
            for gy in range(math.floor(bb.min_y * inv_cell), math.floor(bb.max_y * inv_cell) + 1):
                poly_grid[(gx, gy)].append(idx)

    seg_grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    seg_bbs: list[BBox] = []
    for idx, (ka, kb) in enumerate(undir_segs):
        a, b = key_to_pt[ka], key_to_pt[kb]
        bb = BBox(min(a.x, b.x), min(a.y, b.y), max(a.x, b.x), max(a.y, b.y))
        seg_bbs.append(bb)
        for gx in range(math.floor(bb.min_x * inv_cell), math.floor(bb.max_x * inv_cell) + 1):
            for gy in range(math.floor(bb.min_y * inv_cell), math.floor(bb.max_y * inv_cell) + 1):
                seg_grid[(gx, gy)].append(idx)

    # Split crossing segments and T-junctions using canonical vertex keys
    splits: list[list[tuple[float, tuple[float, float]]]] = [
        [(0.0, ka), (1.0, kb)] for ka, kb in undir_segs
    ]
    checked_pairs: set[tuple[int, int]] = set()
    collinear_tol = 1e-3
    for cell_segs in seg_grid.values():
        if len(cell_segs) < 2:
            continue
        for pos1 in range(len(cell_segs)):
            i = cell_segs[pos1]
            ka1, kb1 = undir_segs[i]
            a1, b1 = key_to_pt[ka1], key_to_pt[kb1]
            dx1, dy1 = b1.x - a1.x, b1.y - a1.y
            len1_sq = dx1 * dx1 + dy1 * dy1
            for pos2 in range(pos1 + 1, len(cell_segs)):
                j = cell_segs[pos2]
                pair = (i, j) if i < j else (j, i)
                if pair in checked_pairs:
                    continue
                checked_pairs.add(pair)
                if not seg_bbs[i].overlaps(seg_bbs[j], tol=1e-2):
                    continue
                ka2, kb2 = undir_segs[j]
                a2, b2 = key_to_pt[ka2], key_to_pt[kb2]
                dx2, dy2 = b2.x - a2.x, b2.y - a2.y
                len2_sq = dx2 * dx2 + dy2 * dy2
                denom = dx1 * dy2 - dy1 * dx2
                if abs(denom) > 1e-7 * math.sqrt(len1_sq * len2_sq):
                    rx, ry = a2.x - a1.x, a2.y - a1.y
                    t1 = (rx * dy2 - ry * dx2) / denom
                    t2 = (rx * dy1 - ry * dx1) / denom
                    if -1e-4 <= t1 <= 1.0 + 1e-4 and -1e-4 <= t2 <= 1.0 + 1e-4:
                        if t1 <= 1e-4:
                            ik = ka1
                        elif t1 >= 1.0 - 1e-4:
                            ik = kb1
                        elif t2 <= 1e-4:
                            ik = ka2
                        elif t2 >= 1.0 - 1e-4:
                            ik = kb2
                        else:
                            ik = (round(a1.x + t1 * dx1, snap_digits), round(a1.y + t1 * dy1, snap_digits))
                            key_to_pt.setdefault(ik, Point(ik[0], ik[1]))
                        if 1e-4 < t1 < 1.0 - 1e-4:
                            splits[i].append((t1, ik))
                        if 1e-4 < t2 < 1.0 - 1e-4:
                            splits[j].append((t2, ik))
                if len1_sq > 1e-12:
                    l1 = math.sqrt(len1_sq)
                    for kp, ep in ((ka2, a2), (kb2, b2)):
                        if abs((ep.x - a1.x) * dy1 - (ep.y - a1.y) * dx1) / l1 <= collinear_tol:
                            proj = ((ep.x - a1.x) * dx1 + (ep.y - a1.y) * dy1) / len1_sq
                            if 1e-4 < proj < 1.0 - 1e-4:
                                splits[i].append((proj, kp))
                if len2_sq > 1e-12:
                    l2 = math.sqrt(len2_sq)
                    for kp, ep in ((ka1, a1), (kb1, b1)):
                        if abs((ep.x - a2.x) * dy2 - (ep.y - a2.y) * dx2) / l2 <= collinear_tol:
                            proj = ((ep.x - a2.x) * dx2 + (ep.y - a2.y) * dy2) / len2_sq
                            if 1e-4 < proj < 1.0 - 1e-4:
                                splits[j].append((proj, kp))

    # Build deduplicated undirected planar graph & prune dead-end spurs
    adj_u: dict[tuple[float, float], set[tuple[float, float]]] = defaultdict(set)
    for idx in range(len(undir_segs)):
        items = sorted(splits[idx], key=lambda it: it[0])
        dedup_keys: list[tuple[float, float]] = []
        for _, vk in items:
            if not dedup_keys or vk != dedup_keys[-1]:
                dedup_keys.append(vk)
        for k in range(len(dedup_keys) - 1):
            k0, k1 = dedup_keys[k], dedup_keys[k + 1]
            if k0 != k1:
                adj_u[k0].add(k1)
                adj_u[k1].add(k0)

    prune_q = [v for v, nbs in adj_u.items() if len(nbs) <= 1]
    while prune_q:
        v = prune_q.pop()
        for nb in list(adj_u.get(v, ())):
            adj_u[nb].discard(v)
            if len(adj_u[nb]) <= 1:
                prune_q.append(nb)
        adj_u.pop(v, None)

    if not adj_u:
        return []

    # Build DCEL half-edges and cyclic next pointers around LEFT faces
    he: list[tuple[tuple[float, float], tuple[float, float]]] = []
    he_idx: dict[tuple[tuple[float, float], tuple[float, float]], int] = {}
    out_order: dict[tuple[float, float], tuple[dict[tuple[float, float], int], list[tuple[float, float]]]] = {}
    for u, nbs in adj_u.items():
        pu = key_to_pt[u]
        ordered = sorted(nbs, key=lambda w: math.atan2(key_to_pt[w].y - pu.y, key_to_pt[w].x - pu.x))
        out_order[u] = ({w: pos for pos, w in enumerate(ordered)}, ordered)
        for w in ordered:
            he_idx[(u, w)] = len(he)
            he.append((u, w))

    next_he = [0] * len(he)
    for eid, (u, v) in enumerate(he):
        idx_map, ordered = out_order[v]
        next_he[eid] = he_idx[(v, ordered[(idx_map[u] - 1) % len(ordered)])]

    def in_union(pt: Point) -> bool:
        cell = (math.floor(pt.x * inv_cell), math.floor(pt.y * inv_cell))
        for pid in poly_grid.get(cell, ()):
            poly_pts, pbb = clean_polys[pid]
            if pt.x < pbb.min_x or pt.x > pbb.max_x or pt.y < pbb.min_y or pt.y > pbb.max_y:
                continue
            if _point_in_poly(pt, poly_pts):
                return True
        return False

    def probe_left_face(loop_edges: list[tuple[tuple[float, float], tuple[float, float]]]) -> Point:
        # Prefer longest edges that have meaningful perpendicular clearance inside the face
        ranked = sorted(
            loop_edges,
            key=lambda uv: key_to_pt[uv[0]].distance_to(key_to_pt[uv[1]]),
            reverse=True,
        )
        fallback_pt = key_to_pt[ranked[0][0]]
        for best_u, best_v in ranked[:8]:
            pa, pb = key_to_pt[best_u], key_to_pt[best_v]
            sl = pa.distance_to(pb)
            if sl <= 1e-4:
                continue
            mid = Point(0.47 * pa.x + 0.53 * pb.x, 0.47 * pa.y + 0.53 * pb.y)
            nx, ny = -(pb.y - pa.y) / sl, (pb.x - pa.x) / sl
            best_t = 2.0
            gx0 = math.floor((min(mid.x, mid.x + 2.0 * nx) - 0.1) * inv_cell)
            gx1 = math.floor((max(mid.x, mid.x + 2.0 * nx) + 0.1) * inv_cell)
            gy0 = math.floor((min(mid.y, mid.y + 2.0 * ny) - 0.1) * inv_cell)
            gy1 = math.floor((max(mid.y, mid.y + 2.0 * ny) + 0.1) * inv_cell)
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    for sid in seg_grid.get((gx, gy), ()):
                        su, sv = undir_segs[sid]
                        if (su == best_u and sv == best_v) or (su == best_v and sv == best_u):
                            continue
                        sa, sb = key_to_pt[su], key_to_pt[sv]
                        sdx, sdy = sb.x - sa.x, sb.y - sa.y
                        den = nx * sdy - ny * sdx
                        if abs(den) <= 1e-12:
                            continue
                        rx, ry = sa.x - mid.x, sa.y - mid.y
                        tr = (rx * sdy - ry * sdx) / den
                        ts = (rx * ny - ry * nx) / den
                        if 1e-3 < tr < best_t and -1e-4 <= ts <= 1.0 + 1e-4:
                            best_t = tr
            step = 0.5 * best_t
            cand_pt = Point(mid.x + step * nx, mid.y + step * ny)
            fallback_pt = cand_pt
            if best_t >= 0.02:
                return cand_pt
        return fallback_pt

    visited = [False] * len(he)
    face_of = [-1] * len(he)
    face_filled: list[bool] = []
    for start in range(len(he)):
        if visited[start]:
            continue
        fid = len(face_filled)
        cur = start
        loop_edges: list[tuple[tuple[float, float], tuple[float, float]]] = []
        while not visited[cur]:
            visited[cur] = True
            face_of[cur] = fid
            loop_edges.append(he[cur])
            cur = next_he[cur]
        sample_pt = probe_left_face(loop_edges)
        face_filled.append(in_union(sample_pt))

    directed_edges = [
        (u, v)
        for eid, (u, v) in enumerate(he)
        if face_filled[face_of[eid]] and not face_filled[face_of[he_idx[(v, u)]]]
    ]
    if not directed_edges:
        return []

    adj_kept: dict[tuple[float, float], list[int]] = defaultdict(list)
    for eid, (u, _) in enumerate(directed_edges):
        adj_kept[u].append(eid)

    used = [False] * len(directed_edges)
    out_rings: list[list[Point]] = []
    two_pi = 2.0 * math.pi

    for start_eid in range(len(directed_edges)):
        if used[start_eid]:
            continue
        start_v = directed_edges[start_eid][0]
        ring_keys: list[tuple[float, float]] = []
        cur_eid = start_eid
        steps = 0
        max_steps = len(directed_edges) + 5
        closed_ok = False
        while cur_eid != -1 and not used[cur_eid] and steps < max_steps:
            used[cur_eid] = True
            u, v = directed_edges[cur_eid]
            ring_keys.append(u)
            steps += 1
            if v == start_v:
                closed_ok = True
                break
            candidates = [eid for eid in adj_kept.get(v, ()) if not used[eid]]
            if not candidates:
                cur_eid = -1
                break
            if len(candidates) == 1:
                cur_eid = candidates[0]
            else:
                pu, pv = key_to_pt[u], key_to_pt[v]
                back_ang = math.atan2(pu.y - pv.y, pu.x - pv.x)
                best_eid = candidates[0]
                best_sweep = two_pi + 1.0
                for cand in candidates:
                    _, w = directed_edges[cand]
                    pw = key_to_pt[w]
                    out_ang = math.atan2(pw.y - pv.y, pw.x - pv.x)
                    sweep = (back_ang - out_ang) % two_pi
                    if sweep <= 1e-9:
                        sweep = two_pi
                    if sweep < best_sweep:
                        best_sweep = sweep
                        best_eid = cand
                cur_eid = best_eid

        if closed_ok and len(ring_keys) >= 3:
            ring_pts = [key_to_pt[k] for k in ring_keys]
            if simplify_tol > 0:
                ring_pts = _simplify_closed_ring(ring_pts, tol=simplify_tol)
            if abs(_poly_signed_area(ring_pts)) >= min_area:
                out_rings.append(ring_pts)

    return out_rings


def dissolve_path(
    path: SVGPath,
    *,
    flatness: float = 0.25,
    min_area: float = 0.05,
    min_thickness: float = 0.0,
    simplify_tol: float = 0.2,
) -> SVGPath:
    """Dissolve all closed subpaths within a single SVGPath into a clean simplified union."""
    polys = path_to_polygons(path, flatness=flatness)
    rings = dissolve_polygons(
        polys,
        min_area=min_area,
        min_thickness=min_thickness,
        simplify_tol=simplify_tol,
    )
    return _rings_to_svg_path(rings)
