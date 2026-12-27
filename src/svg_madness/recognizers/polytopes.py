"""Pure-SVG recognizer for higher-dimensional polytope projections and non-Euclidean planes."""

from __future__ import annotations

import math
from collections import deque
from typing import Any

from ..parser import SVGDocument, SVGShapeNode
from ..path import ArcSegment, LineSegment
from ..transform import BBox, Point
from . import filter_shapes, register_recognizer


def _cluster_vertices(
    raw_edges: list[tuple[Point, Point, str]],
    snap_tol: float,
) -> tuple[list[Point], list[set[int]], dict[int, set[str]]]:
    """Cluster edge endpoints into canonical vertices and build an undirected adjacency graph."""
    verts: list[Point] = []
    sums: list[list[float]] = []  # [sum_x, sum_y, count]
    adj: list[set[int]] = []
    vert_nodes: dict[int, set[str]] = {}

    def get_vid(p: Point, nid: str) -> int:
        best_i = -1
        best_d = snap_tol
        for i, v in enumerate(verts):
            d = v.distance_to(p)
            if d <= best_d:
                best_d = d
                best_i = i
        if best_i >= 0:
            sums[best_i][0] += p.x
            sums[best_i][1] += p.y
            sums[best_i][2] += 1.0
            c = sums[best_i][2]
            verts[best_i] = Point(sums[best_i][0] / c, sums[best_i][1] / c)
            vert_nodes[best_i].add(nid)
            return best_i
        idx = len(verts)
        verts.append(p)
        sums.append([p.x, p.y, 1.0])
        adj.append(set())
        vert_nodes[idx] = {nid}
        return idx

    for a, b, nid in raw_edges:
        if a.distance_to(b) <= snap_tol:
            continue
        u = get_vid(a, nid)
        v = get_vid(b, nid)
        if u != v:
            adj[u].add(v)
            adj[v].add(u)

    return verts, adj, vert_nodes


def _is_bipartite(comp: list[int], adj: list[set[int]]) -> bool:
    color: dict[int, int] = {}
    for start in comp:
        if start in color:
            continue
        color[start] = 0
        q: deque[int] = deque([start])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in color:
                    color[v] = 1 - color[u]
                    q.append(v)
                elif color[v] == color[u]:
                    return False
    return True


def _classify_polytope_graph(
    comp: list[int],
    adj: list[set[int]],
) -> dict[str, Any] | None:
    """Classify a connected wireframe graph by vertex count, edge count, regularity, and bipartiteness."""
    v_count = len(comp)
    if v_count < 4:
        return None
    degs = [len(adj[u]) for u in comp]
    e_count = sum(degs) // 2
    if e_count < 4:
        return None

    min_deg, max_deg = min(degs), max(degs)
    is_regular = min_deg == max_deg
    bipartite = _is_bipartite(comp, adj)

    # Check exact hypercube Q_d: |V| = 2^d, |E| = d * 2^(d-1), d-regular, bipartite
    if is_regular and bipartite and v_count >= 8 and (v_count & (v_count - 1)) == 0:
        dim = v_count.bit_length() - 1
        if min_deg == dim and e_count == dim * (v_count // 2):
            names = {
                3: "cube_3d",
                4: "tesseract_4d",
                5: "penteract_5d",
                6: "hexeract_6d",
            }
            return {
                "kind": names.get(dim, f"hypercube_{dim}d"),
                "dimension": dim,
                "family": "hypercube",
                "vertices": v_count,
                "edges": e_count,
                "degree": dim,
                "bipartite": True,
                "confidence": 0.96,
            }

    # General d-Simplex (K_{d+1}): |V| = d+1, |E| = d(d+1)/2, d-regular (d >= 3)
    if is_regular and v_count >= 4 and min_deg == v_count - 1 and e_count == v_count * (v_count - 1) // 2:
        dim = v_count - 1
        simplex_names = {
            3: "tetrahedron_3d",
            4: "pentachoron_4d",
            5: "hexateron_5d",
            6: "heptapeton_6d",
        }
        return {
            "kind": simplex_names.get(dim, f"simplex_{dim}d"),
            "dimension": dim,
            "family": "simplex",
            "vertices": v_count,
            "edges": e_count,
            "degree": dim,
            "bipartite": False,
            "confidence": 0.95,
        }

    # General d-Orthoplex / Cross-Polytope: |V| = 2d, |E| = 2d(d-1), (2d-2)-regular (d >= 3)
    if is_regular and v_count >= 6 and v_count % 2 == 0 and min_deg == v_count - 2 and e_count == v_count * (v_count - 2) // 2:
        dim = v_count // 2
        ortho_names = {
            3: "octahedron_3d",
            4: "hexadecachoron_16cell_4d",
            5: "pentacross_5d",
            6: "hexacross_6d",
        }
        return {
            "kind": ortho_names.get(dim, f"orthoplex_{dim}d"),
            "dimension": dim,
            "family": "orthoplex",
            "vertices": v_count,
            "edges": e_count,
            "degree": min_deg,
            "bipartite": False,
            "confidence": 0.94,
        }

    # 3D Platonic solids
    if is_regular:
        if v_count == 12 and e_count == 30 and min_deg == 5:
            return {
                "kind": "icosahedron_3d",
                "dimension": 3,
                "family": "platonic",
                "vertices": 12,
                "edges": 30,
                "degree": 5,
                "bipartite": False,
                "confidence": 0.94,
            }
        if v_count == 20 and e_count == 30 and min_deg == 3:
            return {
                "kind": "dodecahedron_3d",
                "dimension": 3,
                "family": "platonic",
                "vertices": 20,
                "edges": 30,
                "degree": 3,
                "bipartite": False,
                "confidence": 0.94,
            }
        # General k-gonal prism / Schlegel nested polygon projection: 2k vertices, 3k edges, 3-regular
        if min_deg == 3 and v_count % 2 == 0 and e_count == 3 * (v_count // 2):
            k = v_count // 2
            return {
                "kind": f"prism_{k}gon_projection",
                "dimension": 3,
                "family": "prism_schlegel",
                "vertices": v_count,
                "edges": e_count,
                "degree": 3,
                "bipartite": bipartite,
                "confidence": 0.88,
            }

    return None


def _arc_circle_center(p0: Point, p1: Point, rx: float, ry: float, large_arc: bool, sweep: bool) -> tuple[Point, float] | None:
    """Recover center and radius of a circular SVG arc from endpoints and radius."""
    if abs(rx - ry) > max(rx, ry) * 0.05 or rx <= 1e-6:
        return None
    r = 0.5 * (rx + ry)
    dx = p1.x - p0.x
    dy = p1.y - p0.y
    d = math.hypot(dx, dy)
    if d <= 1e-6 or d > 2.0 * r + 1e-3:
        return None
    h = math.sqrt(max(0.0, r * r - 0.25 * d * d))
    mx, my = 0.5 * (p0.x + p1.x), 0.5 * (p0.y + p1.y)
    nx, ny = -dy / d, dx / d
    sign = -1.0 if (large_arc == sweep) else 1.0
    return Point(mx + sign * h * nx, my + sign * h * ny), r


def _detect_poincare_disks(shapes: list[SVGShapeNode]) -> list[dict[str, Any]]:
    """Detect Poincare disk hyperbolic plane models (circle + orthogonal geodesic arcs)."""
    circles: list[tuple[SVGShapeNode, Point, float]] = []
    arcs: list[tuple[SVGShapeNode, Point, Point, Point, float]] = []

    for s in shapes:
        if s.shape.kind == "circle":
            c = s.bbox.center
            r = 0.25 * (s.bbox.width + s.bbox.height)
            if r > 5.0:
                circles.append((s, c, r))
        elif s.world_path.subpaths:
            sp = s.world_path.subpaths[0]
            if len(sp.segments) == 1 and isinstance(sp.segments[0], ArcSegment):
                seg = sp.segments[0]
                res = _arc_circle_center(sp.start, seg.end, seg.rx, seg.ry, seg.large_arc, seg.sweep)
                if res:
                    arcs.append((s, sp.start, seg.end, res[0], res[1]))

    detections: list[dict[str, Any]] = []
    for c_node, c_pt, c_rad in circles:
        tol = max(1.5, 0.03 * c_rad)
        ortho_arcs: list[str] = []
        for a_node, p0, p1, a_pt, a_rad in arcs:
            # Endpoints must lie on the disk boundary
            if abs(p0.distance_to(c_pt) - c_rad) > tol or abs(p1.distance_to(c_pt) - c_rad) > tol:
                continue
            # Orthogonal circle condition: d(c_disk, c_arc)^2 ~= R_disk^2 + r_arc^2
            d2 = (a_pt.x - c_pt.x) ** 2 + (a_pt.y - c_pt.y) ** 2
            ortho_err = abs(math.sqrt(d2) - math.hypot(c_rad, a_rad))
            if ortho_err <= tol * 1.5:
                ortho_arcs.append(a_node.node_id)

        if len(ortho_arcs) >= 3:
            detections.append(
                {
                    "mode": "polytopes",
                    "kind": "poincare_disk",
                    "family": "hyperbolic_plane",
                    "node_id": c_node.node_id,
                    "element_id": c_node.element_id,
                    "geodesic_arc_ids": ortho_arcs,
                    "geodesic_count": len(ortho_arcs),
                    "bbox": c_node.bbox.to_dict(),
                    "confidence": 0.94,
                }
            )
    return detections


@register_recognizer(
    "polytopes",
    "Classify 2D projections of 3D/4D/nD polytopes (tesseract, cube, pentachoron, orthoplex, prisms) and hyperbolic Poincare disk models.",
)
def recognize_polytopes(
    doc: SVGDocument,
    *,
    target_ids: list[str] | None = None,
    snap_tol: float | None = None,
    **_: Any,
) -> list[dict[str, Any]]:
    """Recognize higher-dimensional polytope wireframes and non-Euclidean models."""
    shapes = filter_shapes(doc, target_ids)
    detections: list[dict[str, Any]] = []

    # 1. Hyperbolic / Poincare disk check
    detections.extend(_detect_poincare_disks(shapes))

    # 2. Extract straight-line wireframe edges across selected shapes
    # Skip dense sampled open curves (>= 12 segments) so waves/spirals don't pollute wireframe vertices.
    raw_edges: list[tuple[Point, Point, str]] = []
    for s in shapes:
        for sp in s.world_path.subpaths:
            if not sp.closed and len(sp.segments) >= 12:
                continue
            for seg in sp.segments:
                if isinstance(seg, LineSegment):
                    raw_edges.append((seg.start, seg.end, s.node_id))

    if len(raw_edges) < 6:
        return detections

    xs = [p.x for a, b, _ in raw_edges for p in (a, b)]
    ys = [p.y for a, b, _ in raw_edges for p in (a, b)]
    scene_diag = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    tol = float(snap_tol) if snap_tol is not None else min(1.5, max(0.25, 0.002 * scene_diag))

    verts, adj, vert_nodes = _cluster_vertices(raw_edges, tol)

    # Connected components
    visited = [False] * len(verts)
    for i in range(len(verts)):
        if visited[i]:
            continue
        comp: list[int] = []
        q: deque[int] = deque([i])
        visited[i] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)

        hit = _classify_polytope_graph(comp, adj)
        if hit is None and len(comp) >= 6:
            # Fallback 1: peel attached low-degree plane/grid vertices (k-core)
            comp_set = set(comp)
            for k in (6, 5, 4, 3):
                core = set(comp_set)
                changed = True
                while changed and len(core) >= 4:
                    changed = False
                    drop = {u for u in core if sum(1 for v in adj[u] if v in core) < k}
                    if drop:
                        core -= drop
                        changed = True
                if 4 <= len(core) < len(comp):
                    sub_adj: list[set[int]] = [set() for _ in range(len(adj))]
                    for u in core:
                        sub_adj[u] = {v for v in adj[u] if v in core}
                    cand = _classify_polytope_graph(sorted(core), sub_adj)
                    if cand is not None:
                        cand["attached_extra_edges"] = True
                        cand["confidence"] = round(cand["confidence"] * 0.92, 3)
                        hit = cand
                        comp = sorted(core)
                        break

        if hit is None and len(comp) >= 8 and (len(comp) & (len(comp) - 1)) == 0:
            # Fallback 2: hypercube with extra attached plane diagonals between its own vertices
            dim = len(comp).bit_length() - 1
            degs = [sum(1 for v in adj[u] if v in comp) for u in comp]
            e_cnt = sum(degs) // 2
            exp_e = dim * (len(comp) // 2)
            if min(degs) >= dim and exp_e < e_cnt <= exp_e + (len(comp) // 2):
                names = {3: "cube_3d", 4: "tesseract_4d", 5: "penteract_5d", 6: "hexeract_6d"}
                hit = {
                    "kind": names.get(dim, f"hypercube_{dim}d"),
                    "dimension": dim,
                    "family": "hypercube",
                    "vertices": len(comp),
                    "edges": e_cnt,
                    "degree": dim,
                    "attached_extra_edges": True,
                    "extra_edges": e_cnt - exp_e,
                    "confidence": 0.86,
                }

        if hit:
            cxs = [verts[u].x for u in comp]
            cys = [verts[u].y for u in comp]
            comp_nodes = sorted({nid for u in comp for nid in vert_nodes[u]})
            detections.append(
                {
                    "mode": "polytopes",
                    "node_ids": comp_nodes,
                    "bbox": BBox(min(cxs), min(cys), max(cxs), max(cys)).to_dict(),
                    **hit,
                }
            )

    # 3. Coordinate grid (orthogonal or perspective 2D/3D lattice of intersecting line segments)
    used_nodes = {nid for d in detections for nid in d.get("node_ids", ())}
    grid_lines: list[tuple[Point, Point, str, float]] = []
    for s in shapes:
        if s.node_id in used_nodes or s.shape.kind != "line_segment":
            continue
        sp = s.world_path.subpaths[0]
        p0, p1 = sp.start, sp.segments[0].end
        ang = math.degrees(math.atan2(p1.y - p0.y, p1.x - p0.x)) % 180.0
        grid_lines.append((p0, p1, s.node_id, ang))

    if len(grid_lines) >= 6:
        # Cluster into directional families (tol 15 deg to accommodate perspective convergence)
        families: list[list[tuple[Point, Point, str, float]]] = []
        for item in grid_lines:
            placed = False
            for fam in families:
                ref_ang = fam[0][3]
                diff = abs(item[3] - ref_ang)
                if min(diff, 180.0 - diff) <= 15.0:
                    fam.append(item)
                    placed = True
                    break
            if not placed:
                families.append([item])
        families = [f for f in families if len(f) >= 3]
        if len(families) >= 2:
            families.sort(key=len, reverse=True)
            f1, f2 = families[0], families[1]

            def seg_intersects(a1: Point, a2: Point, b1: Point, b2: Point) -> bool:
                d1x, d1y = a2.x - a1.x, a2.y - a1.y
                d2x, d2y = b2.x - b1.x, b2.y - b1.y
                denom = d1x * d2y - d1y * d2x
                if abs(denom) < 1e-6:
                    return False
                t = ((b1.x - a1.x) * d2y - (b1.y - a1.y) * d2x) / denom
                u = ((b1.x - a1.x) * d1y - (b1.y - a1.y) * d1x) / denom
                return -0.02 <= t <= 1.02 and -0.02 <= u <= 1.02

            hits = sum(1 for a1, a2, _, _ in f1 for b1, b2, _, _ in f2 if seg_intersects(a1, a2, b1, b2))
            if hits >= 0.7 * len(f1) * len(f2):
                g_pts = [p for a1, a2, _, _ in (f1 + f2) for p in (a1, a2)]
                spread1 = max(x[3] for x in f1) - min(x[3] for x in f1)
                spread2 = max(x[3] for x in f2) - min(x[3] for x in f2)
                detections.append(
                    {
                        "mode": "polytopes",
                        "kind": "coordinate_grid",
                        "rows": len(f1),
                        "cols": len(f2),
                        "perspective": bool(spread1 > 1.0 or spread2 > 1.0),
                        "node_ids": [x[2] for x in (f1 + f2)],
                        "bbox": BBox(
                            min(p.x for p in g_pts),
                            min(p.y for p in g_pts),
                            max(p.x for p in g_pts),
                            max(p.y for p in g_pts),
                        ).to_dict(),
                        "confidence": 0.9,
                    }
                )

    return detections
