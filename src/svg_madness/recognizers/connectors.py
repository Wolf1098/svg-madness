"""Pure-SVG diagram / flowchart / connector graph parser."""

from __future__ import annotations

from typing import Any

from ..geometry import distance_point_to_path, point_in_path
from ..parser import SVGDocument, SVGShapeNode
from ..transform import Point
from . import filter_shapes, register_recognizer

_NODE_KINDS = {
    "square",
    "rectangle",
    "rounded_rectangle",
    "circle",
    "ellipse",
    "rhombus",
    "parallelogram",
    "trapezoid",
    "regular_polygon",
    "hexagon",
}

_CONNECTOR_KINDS = {"line_segment", "polyline", "open_curve", "circular_arc", "elliptical_arc"}


def _nearest_node(pt: Point, nodes: list[SVGShapeNode], max_gap: float) -> SVGShapeNode | None:
    best_node: SVGShapeNode | None = None
    best_d = max_gap
    for node in nodes:
        if node.bbox is None:
            continue
        expanded = node.bbox.expand(max_gap)
        if not expanded.contains_point(pt):
            continue
        if point_in_path(pt, node.world_path):
            return node
        d = distance_point_to_path(pt, node.world_path)
        if d <= best_d:
            best_d = d
            best_node = node
    return best_node


@register_recognizer(
    "connectors",
    "Parse diagrams/flowcharts into a directed or undirected node-edge graph from connector lines and arrowheads.",
)
def recognize_connectors(
    doc: SVGDocument,
    *,
    target_ids: list[str] | None = None,
    max_gap: float = 8.0,
    **_kwargs: Any,
) -> list[dict[str, Any]]:
    shapes = filter_shapes(doc, target_ids)
    nodes = [s for s in shapes if s.shape.kind in _NODE_KINDS and s.area >= 20.0]
    connectors = [
        s for s in shapes
        if s.shape.kind in _CONNECTOR_KINDS
        or (len(s.world_path.subpaths) == 1 and not s.world_path.subpaths[0].closed and s.length > 5.0)
    ]
    arrowheads = [s for s in shapes if s.shape.kind == "triangle" and s.area > 0.5]

    if not nodes or not connectors:
        return []

    edges: list[dict[str, Any]] = []
    for conn in connectors:
        sp = conn.world_path.subpaths[0]
        if not sp.segments:
            continue
        p_start = sp.start
        p_end = sp.segments[-1].end

        # Check if an arrowhead sits near p_start or p_end
        head_end = None
        head_start = None
        for ah in arrowheads:
            if ah.centroid is None:
                continue
            if ah.centroid.distance_to(p_end) <= max_gap:
                head_end = ah
            elif ah.centroid.distance_to(p_start) <= max_gap:
                head_start = ah

        src = _nearest_node(p_start, nodes, max_gap)
        dst = _nearest_node(p_end, nodes, max_gap)
        if head_end is not None and dst is None and head_end.centroid is not None:
            dst = _nearest_node(head_end.centroid, nodes, max_gap * 1.5)
        if head_start is not None and src is None and head_start.centroid is not None:
            src = _nearest_node(head_start.centroid, nodes, max_gap * 1.5)

        if src is None and dst is None:
            continue

        directed = head_end is not None or head_start is not None
        from_node = dst if (head_start is not None and head_end is None) else src
        to_node = src if (head_start is not None and head_end is None) else dst
        ah_used = head_start or head_end

        edges.append(
            {
                "connector_id": conn.node_id,
                "from_id": from_node.node_id if from_node else None,
                "to_id": to_node.node_id if to_node else None,
                "directed": directed,
                "arrowhead_id": ah_used.node_id if ah_used else None,
                "length": round(conn.length, 3),
            }
        )

    if not edges:
        return []

    return [
        {
            "graph_type": "diagram_connectors",
            "node_count": len(nodes),
            "edge_count": len(edges),
            "nodes": [{"id": n.node_id, "kind": n.shape.kind, "bbox": n.bbox.to_dict()} for n in nodes if n.bbox],
            "edges": edges,
            "confidence": 0.9,
        }
    ]
