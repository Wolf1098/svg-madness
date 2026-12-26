"""Direct mathematical geometry modification of SVG documents without rasterization."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from typing import Any, Iterable, Iterator, Sequence

from .parser import SVGDocument, SVGShapeNode, _local_tag, _parse_length, parse_svg
from .path import SVGPath, _fmt_num
from .transform import EPS, BBox, Matrix2D, Point, parse_transform

_SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", _SVG_NS)


def _ns_tag(root: ET.Element, name: str) -> str:
    if root.tag.startswith("{"):
        ns = root.tag.split("}", 1)[0][1:]
        return f"{{{ns}}}{name}"
    return name


class SVGEditor:
    """Stateful precision editor that mutates SVG XML geometry mathematically."""

    def __init__(self, xml_text: str) -> None:
        self._xml = xml_text
        self._root = ET.fromstring(xml_text)
        self._doc = parse_svg(xml_text)
        self._batch_depth = 0
        self._dirty = False

    @property
    def doc(self) -> SVGDocument:
        return self._doc

    def to_xml(self) -> str:
        return ET.tostring(self._root, encoding="unicode")

    def _refresh(self) -> None:
        if self._batch_depth > 0:
            self._dirty = True
            return
        self._xml = self.to_xml()
        self._doc = parse_svg(self._xml)
        self._dirty = False

    @contextmanager
    def batch(self) -> Iterator[SVGEditor]:
        """Defer XML re-parsing across multiple independent edits until the outermost batch exits."""
        self._batch_depth += 1
        try:
            yield self
        finally:
            self._batch_depth -= 1
            if self._batch_depth == 0 and self._dirty:
                self._refresh()

    def _find_parent(self, target_el: ET.Element) -> tuple[ET.Element, int] | None:
        for parent in self._root.iter():
            for idx, child in enumerate(list(parent)):
                if child is target_el:
                    return (parent, idx)
        return None

    def _remove_element(self, target_el: ET.Element) -> bool:
        found = self._find_parent(target_el)
        if found is None:
            return False
        parent, _ = found
        parent.remove(target_el)
        return True

    def _find_xml_element(self, target_id: str) -> tuple[ET.Element, SVGShapeNode]:
        node = self._doc.get_shape(target_id)
        if node is None:
            raise KeyError(f"Shape not found: {target_id!r}")

        # Prefer matching element_id if available
        if node.element_id:
            for el in self._root.iter():
                if el.get("id") == node.element_id:
                    return (el, node)

        # Fallback: walk structural xml_path (e.g. svg/g[0]/path[2])
        parts = node.xml_path.split("/")
        cur = self._root
        for part in parts[1:]:
            if "->" in part:
                raise ValueError(f"Cannot edit <use>-expanded virtual instance directly: {target_id!r}")
            tag_name, idx_str = part[:-1].split("[")
            idx = int(idx_str)
            matches = [c for c in cur if _local_tag(c.tag) == tag_name]
            cur = matches[idx]
        return (cur, node)

    def _parent_world_matrix(self, node: SVGShapeNode) -> Matrix2D:
        if node.local_matrix.is_invertible():
            return node.world_matrix @ node.local_matrix.inverse()
        return Matrix2D.identity()

    def _resolve_origin(
        self,
        node: SVGShapeNode,
        origin: str | tuple[float, float] | Point,
    ) -> Point:
        if isinstance(origin, Point):
            return origin
        if isinstance(origin, tuple):
            return Point(origin[0], origin[1])
        if origin == "centroid" and node.centroid is not None:
            return node.centroid
        if origin == "center" and node.bbox is not None:
            return node.bbox.center
        if origin == "top_left" and node.bbox is not None:
            return Point(node.bbox.min_x, node.bbox.min_y)
        if origin == "origin":
            return Point(0.0, 0.0)
        return node.centroid or (node.bbox.center if node.bbox else Point(0.0, 0.0))

    def _write_local_geometry(
        self,
        el: ET.Element,
        local_path: SVGPath,
        preserve_primitive: bool = True,
        precision: int = 6,
    ) -> None:
        tag = _local_tag(el.tag)
        # Update primitive attributes cleanly when geometry remains axis-aligned primitive
        if preserve_primitive and tag == "circle":
            from .shapes import classify_path

            cls = classify_path(local_path)
            if cls.kind == "circle":
                c = cls.properties["center"]
                el.set("cx", _fmt_num(c["x"], precision))
                el.set("cy", _fmt_num(c["y"], precision))
                el.set("r", _fmt_num(cls.properties["radius"], precision))
                return
            if cls.kind == "ellipse":
                el.tag = _ns_tag(self._root, "ellipse")
                for k in ("r",):
                    el.attrib.pop(k, None)
                c = cls.properties["center"]
                el.set("cx", _fmt_num(c["x"], precision))
                el.set("cy", _fmt_num(c["y"], precision))
                el.set("rx", _fmt_num(cls.properties["rx"], precision))
                el.set("ry", _fmt_num(cls.properties["ry"], precision))
                return

        if preserve_primitive and tag == "ellipse":
            from .shapes import classify_path

            cls = classify_path(local_path)
            if cls.kind in ("ellipse", "circle") and abs(cls.properties.get("rotation_deg", 0.0)) <= 1e-4:
                c = cls.properties["center"]
                rx = cls.properties.get("rx", cls.properties.get("radius"))
                ry = cls.properties.get("ry", cls.properties.get("radius"))
                el.set("cx", _fmt_num(c["x"], precision))
                el.set("cy", _fmt_num(c["y"], precision))
                el.set("rx", _fmt_num(rx, precision))
                el.set("ry", _fmt_num(ry, precision))
                return

        if preserve_primitive and tag == "line" and len(local_path.subpaths) == 1 and len(local_path.subpaths[0].segments) == 1:
            seg = local_path.subpaths[0].segments[0]
            el.set("x1", _fmt_num(seg.start.x, precision))
            el.set("y1", _fmt_num(seg.start.y, precision))
            el.set("x2", _fmt_num(seg.end.x, precision))
            el.set("y2", _fmt_num(seg.end.y, precision))
            return

        if preserve_primitive and tag == "rect":
            from .shapes import classify_path
            from .geometry import path_bbox

            cls = classify_path(local_path)
            if cls.kind in ("square", "rectangle") and abs(cls.properties.get("rotation_deg", 0.0) % 90.0) <= 1e-4:
                bb = path_bbox(local_path)
                if bb is not None:
                    el.set("x", _fmt_num(bb.min_x, precision))
                    el.set("y", _fmt_num(bb.min_y, precision))
                    el.set("width", _fmt_num(bb.width, precision))
                    el.set("height", _fmt_num(bb.height, precision))
                    return

        if preserve_primitive and tag in ("polygon", "polyline"):
            from .shapes import _simplify_polygon_vertices

            if len(local_path.subpaths) == 1:
                pts = _simplify_polygon_vertices(local_path.subpaths[0])
                if pts is not None:
                    el.set("points", " ".join(f"{_fmt_num(p.x, precision)},{_fmt_num(p.y, precision)}" for p in pts))
                    return

        # Convert to <path> cleanly preserving non-geometric attributes (id, fill, stroke, class, style...)
        el.tag = _ns_tag(self._root, "path")
        for attr in ("x", "y", "width", "height", "rx", "ry", "cx", "cy", "r", "x1", "y1", "x2", "y2", "points"):
            el.attrib.pop(attr, None)
        el.set("d", local_path.to_d(precision=precision))

    def apply_world_matrix(
        self,
        target_id: str,
        world_delta: Matrix2D,
        bake: bool = True,
        precision: int = 6,
    ) -> SVGEditor:
        """Apply an exact world-space affine matrix to target_id."""
        el, node = self._find_xml_element(target_id)
        parent_world = self._parent_world_matrix(node)

        if bake:
            # New local path in parent's frame: parent_world^-1 * world_delta * world_path
            new_world_path = node.world_path.transform(world_delta)
            new_local_path = new_world_path.transform(parent_world.inverse())
            el.attrib.pop("transform", None)
            self._write_local_geometry(el, new_local_path, preserve_primitive=True, precision=precision)
        else:
            # Update transform attribute: new_local_m = parent_world^-1 * world_delta * world_m
            new_local_m = parent_world.inverse() @ world_delta @ node.world_matrix
            t_str = new_local_m.to_svg(precision=precision)
            if t_str:
                el.set("transform", t_str)
            else:
                el.attrib.pop("transform", None)

        self._refresh()
        return self

    def translate(self, target_id: str, dx: float, dy: float, bake: bool = True) -> SVGEditor:
        return self.apply_world_matrix(target_id, Matrix2D.translate(dx, dy), bake=bake)

    def scale(
        self,
        target_id: str,
        sx: float,
        sy: float | None = None,
        origin: str | tuple[float, float] | Point = "center",
        bake: bool = True,
    ) -> SVGEditor:
        _, node = self._find_xml_element(target_id)
        org = self._resolve_origin(node, origin)
        sy_val = sx if sy is None else sy
        m = Matrix2D.translate(org.x, org.y) @ Matrix2D.scale(sx, sy_val) @ Matrix2D.translate(-org.x, -org.y)
        return self.apply_world_matrix(target_id, m, bake=bake)

    def rotate(
        self,
        target_id: str,
        angle_deg: float,
        origin: str | tuple[float, float] | Point = "center",
        bake: bool = True,
    ) -> SVGEditor:
        _, node = self._find_xml_element(target_id)
        org = self._resolve_origin(node, origin)
        m = Matrix2D.rotate(angle_deg, org.x, org.y)
        return self.apply_world_matrix(target_id, m, bake=bake)

    def mirror(
        self,
        target_id: str,
        axis: str = "x",
        axis_pos: float | None = None,
        bake: bool = True,
    ) -> SVGEditor:
        """Mirror across vertical line x=axis_pos (axis='x') or horizontal line y=axis_pos (axis='y')."""
        _, node = self._find_xml_element(target_id)
        c = node.bbox.center if node.bbox else Point(0.0, 0.0)
        if axis == "x":
            pos = c.x if axis_pos is None else axis_pos
            m = Matrix2D.translate(pos, 0.0) @ Matrix2D.scale(-1.0, 1.0) @ Matrix2D.translate(-pos, 0.0)
        elif axis == "y":
            pos = c.y if axis_pos is None else axis_pos
            m = Matrix2D.translate(0.0, pos) @ Matrix2D.scale(1.0, -1.0) @ Matrix2D.translate(0.0, -pos)
        else:
            raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")
        return self.apply_world_matrix(target_id, m, bake=bake)

    def resize(
        self,
        target_id: str,
        width: float | None = None,
        height: float | None = None,
        anchor: str = "center",
        bake: bool = True,
    ) -> SVGEditor:
        _, node = self._find_xml_element(target_id)
        if node.bbox is None:
            raise ValueError(f"Shape {target_id!r} has no bounding box")
        cur_w = node.bbox.width
        cur_h = node.bbox.height
        sx = (width / cur_w) if (width is not None and cur_w > EPS) else 1.0
        sy = (height / cur_h) if (height is not None and cur_h > EPS) else 1.0
        return self.scale(target_id, sx, sy, origin=anchor, bake=bake)

    def align(
        self,
        target_ids: Iterable[str],
        mode: str = "center_x",
        reference: str = "first",
    ) -> SVGEditor:
        ids = list(target_ids)
        if not ids:
            return self
        nodes = [self._find_xml_element(tid)[1] for tid in ids]
        bboxes = [n.bbox for n in nodes if n.bbox is not None]
        if not bboxes:
            return self

        if reference == "first":
            ref_bb = nodes[0].bbox
        elif reference == "scene":
            ref_bb = self._doc.scene_bbox()
        else:
            ref_bb = self._find_xml_element(reference)[1].bbox
        if ref_bb is None:
            return self

        with self.batch():
            for tid, node in zip(ids, nodes):
                if node.bbox is None:
                    continue
                dx = dy = 0.0
                if mode == "left":
                    dx = ref_bb.min_x - node.bbox.min_x
                elif mode == "right":
                    dx = ref_bb.max_x - node.bbox.max_x
                elif mode == "center_x":
                    dx = ref_bb.center.x - node.bbox.center.x
                elif mode == "top":
                    dy = ref_bb.min_y - node.bbox.min_y
                elif mode == "bottom":
                    dy = ref_bb.max_y - node.bbox.max_y
                elif mode == "center_y":
                    dy = ref_bb.center.y - node.bbox.center.y
                else:
                    raise ValueError(f"Unsupported alignment mode: {mode!r}")
                if abs(dx) > 1e-9 or abs(dy) > 1e-9:
                    self.translate(tid, dx, dy, bake=True)
        return self

    def place_relative(
        self,
        target_id: str,
        anchor_id: str,
        relation: str = "right_of",
        gap: float = 0.0,
    ) -> SVGEditor:
        _, target = self._find_xml_element(target_id)
        _, anchor = self._find_xml_element(anchor_id)
        if target.bbox is None or anchor.bbox is None:
            raise ValueError("Both target and anchor must have valid bounding boxes")

        tb, ab = target.bbox, anchor.bbox
        dx = dy = 0.0
        if relation == "right_of":
            dx = (ab.max_x + gap) - tb.min_x
        elif relation == "left_of":
            dx = (ab.min_x - gap) - tb.max_x
        elif relation == "below":
            dy = (ab.max_y + gap) - tb.min_y
        elif relation == "above":
            dy = (ab.min_y - gap) - tb.max_y
        elif relation == "centered_in":
            dx = ab.center.x - tb.center.x
            dy = ab.center.y - tb.center.y
        else:
            raise ValueError(f"Unsupported relation: {relation!r}")
        return self.translate(target_id, dx, dy, bake=True)

    def _resolve_targets(self, target_id: str | Sequence[str] | None) -> list[tuple[ET.Element, SVGShapeNode]]:
        """Resolve XML elements before mutating tags or removing siblings to avoid index shifts."""
        if target_id is None:
            candidates: list[SVGShapeNode | None] = list(self._doc.shapes)
        elif isinstance(target_id, str):
            candidates = [self._doc.get_shape(target_id)]
        else:
            candidates = [self._doc.get_shape(tid) for tid in target_id]
        resolved: list[tuple[ET.Element, SVGShapeNode]] = []
        seen_ids: set[str] = set()
        for node in candidates:
            if node is None or "->use" in node.xml_path or node.node_id in seen_ids:
                continue
            seen_ids.add(node.node_id)
            el, _ = self._find_xml_element(node.node_id)
            resolved.append((el, node))
        return resolved

    def flatten_transforms(self, precision: int = 6) -> SVGEditor:
        """Bake all nested <g transform=...> and element transforms into world coordinates."""
        # Resolve all elements up front before _write_local_geometry changes any tags
        targets = self._resolve_targets(None)
        for el, node in targets:
            el.attrib.pop("transform", None)
            self._write_local_geometry(el, node.world_path, preserve_primitive=True, precision=precision)
        # Remove transform from all <g> and nested <svg> groups
        for el in self._root.iter():
            tag = _local_tag(el.tag)
            if tag in ("g", "svg") and el is not self._root:
                el.attrib.pop("transform", None)
        self._refresh()
        return self

    def convert_to_path(self, target_id: str, precision: int = 6) -> SVGEditor:
        el, node = self._find_xml_element(target_id)
        self._write_local_geometry(el, node.local_path, preserve_primitive=False, precision=precision)
        self._refresh()
        return self

    def set_style(self, target_id: str, **attrs: str) -> SVGEditor:
        el, _ = self._find_xml_element(target_id)
        for k, v in attrs.items():
            el.set(k.replace("_", "-"), str(v))
        self._refresh()
        return self

    def remove(self, target_id: str) -> SVGEditor:
        target_el, _ = self._find_xml_element(target_id)
        if not self._remove_element(target_el):
            raise RuntimeError(f"Failed to remove element {target_id!r}")
        self._refresh()
        return self

    def boolean_combine(
        self,
        target_id: str,
        other_id: str,
        op: str = "union",
        remove_other: bool = True,
        precision: int = 4,
    ) -> SVGEditor:
        """Apply a non-rasterized boolean op ('union', 'intersection', 'difference', 'xor') onto target_id."""
        from .boolean import boolean_op

        el1, node1 = self._find_xml_element(target_id)
        _, node2 = self._find_xml_element(other_id)
        result_world = boolean_op(node1.world_path, node2.world_path, op=op)
        parent_world = self._parent_world_matrix(node1)
        result_local = result_world.transform(parent_world.inverse())
        el1.attrib.pop("transform", None)
        self._write_local_geometry(el1, result_local, preserve_primitive=False, precision=precision)
        if remove_other and target_id != other_id:
            el2, _ = self._find_xml_element(other_id)
            self._remove_element(el2)
        self._refresh()
        return self

    def simplify(
        self,
        target_id: str | None = None,
        tolerance: float = 0.5,
        precision: int = 4,
    ) -> SVGEditor:
        """Simplify noisy/traced paths (RDP + micro-segment removal)."""
        from .cleanup import simplify_path

        for el, node in self._resolve_targets(target_id):
            if target_id is None and node.tag in ("rect", "circle", "ellipse", "line"):
                continue
            cleaned = simplify_path(node.local_path, tolerance=tolerance)
            if cleaned.subpaths:
                self._write_local_geometry(el, cleaned, preserve_primitive=False, precision=precision)
        self._refresh()
        return self

    def _strip_image_elements(self) -> int:
        imgs = [el for el in self._root.iter() if _local_tag(el.tag) == "image"]
        removed = sum(1 for el in imgs if self._remove_element(el))
        return removed

    def strip_images(self) -> int:
        """Remove all embedded <image> elements from the SVG document."""
        removed = self._strip_image_elements()
        if removed > 0:
            self._refresh()
        return removed

    def dedupe_layers(
        self,
        rel_tol: float = 1e-3,
        abs_tol: float = 1e-2,
        same_fill_only: bool = False,
        keep: str = "last",
    ) -> list[str]:
        """Remove exact/near-duplicate stacked shape layers sharing identical world geometry."""
        from .cleanup import find_duplicate_layers

        if keep not in ("first", "last"):
            raise ValueError(f"keep must be 'first' or 'last', got {keep!r}")
        groups = find_duplicate_layers(
            self._doc.shapes,
            rel_tol=rel_tol,
            abs_tol=abs_tol,
            same_fill_only=same_fill_only,
        )
        drop_ids: list[str] = []
        for grp in groups:
            drop_ids.extend(grp[:-1] if keep == "last" else grp[1:])
        to_remove = [self._find_xml_element(tid)[0] for tid in drop_ids]
        removed_ids = [tid for tid, el in zip(drop_ids, to_remove) if self._remove_element(el)]
        if removed_ids:
            self._refresh()
        return removed_ids

    def remove_out_of_viewbox(
        self,
        margin: float = 0.0,
        mode: str = "completely_outside",
    ) -> list[str]:
        """Remove shapes falling outside the document viewBox."""
        if self._doc.viewbox is None:
            return []
        if mode not in ("completely_outside", "exceeds"):
            raise ValueError(f"mode must be 'completely_outside' or 'exceeds', got {mode!r}")
        vx, vy, vw, vh = self._doc.viewbox
        vbb = BBox(vx - margin, vy - margin, vx + vw + margin, vy + vh + margin)
        victims: list[tuple[ET.Element, str]] = []
        for el, node in self._resolve_targets(None):
            if node.bbox is None:
                continue
            hit = (not node.bbox.overlaps(vbb)) if mode == "completely_outside" else (not vbb.contains_bbox(node.bbox))
            if hit:
                victims.append((el, node.node_id))
        removed_ids = [nid for el, nid in victims if self._remove_element(el)]
        if removed_ids:
            self._refresh()
        return removed_ids

    def remove_by_filter(
        self,
        tag: str | None = None,
        fill: str | None = None,
        min_area: float | None = None,
        max_area: float | None = None,
    ) -> list[str]:
        """Remove shapes matching any provided filter criteria in a single batch."""
        from .cleanup import normalized_fill

        fill_norm = fill.strip().lower() if fill is not None else None
        victims: list[tuple[ET.Element, str]] = []
        for el, node in self._resolve_targets(None):
            if tag is not None and node.tag != tag:
                continue
            if fill_norm is not None and normalized_fill(node) != fill_norm:
                continue
            if min_area is not None and node.area < min_area:
                continue
            if max_area is not None and node.area > max_area:
                continue
            victims.append((el, node.node_id))
        removed_ids = [nid for el, nid in victims if self._remove_element(el)]
        if removed_ids:
            self._refresh()
        return removed_ids

    def despeckle(
        self,
        target_id: str | Sequence[str] | None = None,
        min_area: float = 4.0,
        min_length: float = 4.0,
        min_thickness: float = 0.0,
        precision: int = 4,
    ) -> SVGEditor:
        """Remove tiny Potrace/Inkscape speckle subpaths and thin AA fringe slivers."""
        from .cleanup import despeckle_path

        to_remove: list[ET.Element] = []
        for el, node in self._resolve_targets(target_id):
            cleaned, removed = despeckle_path(
                node.local_path,
                min_area=min_area,
                min_length=min_length,
                min_thickness=min_thickness,
            )
            if not cleaned.subpaths:
                to_remove.append(el)
            elif removed > 0:
                self._write_local_geometry(el, cleaned, preserve_primitive=False, precision=precision)
        for target_el in to_remove:
            self._remove_element(target_el)
        self._refresh()
        return self

    def _split_element_into_parent(
        self,
        el: ET.Element,
        node: SVGShapeNode,
        parts: Sequence[SVGPath],
        precision: int = 4,
    ) -> list[str]:
        found = self._find_parent(el)
        if found is None:
            return [node.node_id]
        parent_el, insert_idx = found
        base_attrib = {k: v for k, v in el.attrib.items() if k not in ("id", "d")}
        base_id = node.element_id or node.node_id
        new_ids: list[str] = []
        parent_el.remove(el)
        for i, part in enumerate(parts):
            new_el = ET.Element(_ns_tag(self._root, "path"), dict(base_attrib))
            new_id = f"{base_id}_part{i + 1}"
            new_el.set("id", new_id)
            new_el.set("d", part.to_d(precision=precision))
            parent_el.insert(insert_idx + i, new_el)
            new_ids.append(new_id)
        return new_ids

    def split_subpaths(self, target_id: str, precision: int = 4) -> list[str]:
        """Split a compound traced <path> into separate <path> elements (preserving holes with outer shells)."""
        from .cleanup import split_compound_path_with_holes

        el, node = self._find_xml_element(target_id)
        parts = split_compound_path_with_holes(node.local_path)
        if len(parts) <= 1:
            return [node.node_id]
        new_ids = self._split_element_into_parent(el, node, parts, precision=precision)
        self._refresh()
        return new_ids

    def split_all_compound(
        self,
        target_ids: Iterable[str] | None = None,
        max_parts: int | None = None,
        precision: int = 4,
    ) -> dict[str, list[str]]:
        """Split all targeted compound <path> elements in one pass with a single refresh."""
        from .cleanup import split_compound_path_with_holes

        targets = self._resolve_targets(list(target_ids) if target_ids is not None else None)
        splits: dict[str, list[str]] = {}
        for el, node in targets:
            if len(node.local_path.subpaths) <= 1:
                continue
            parts = split_compound_path_with_holes(node.local_path)
            if len(parts) <= 1:
                continue
            if max_parts is not None and len(parts) > max_parts:
                continue
            new_ids = self._split_element_into_parent(el, node, parts, precision=precision)
            splits[node.node_id] = new_ids
        if splits:
            self._refresh()
        return splits

    def smooth(
        self,
        target_id: str | Sequence[str] | None = None,
        tolerance: float = 0.75,
        corner_angle_deg: float = 38.0,
        precision: int = 4,
    ) -> SVGEditor:
        """Fit minimal smooth corner-preserving cubic Beziers across dense/jagged traced paths."""
        from .cleanup import smooth_path

        preserve_prims = target_id is None
        for el, node in self._resolve_targets(target_id):
            if preserve_prims and node.tag in ("rect", "circle", "ellipse", "line"):
                continue
            smoothed = smooth_path(node.local_path, tolerance=tolerance, corner_angle_deg=corner_angle_deg)
            if smoothed.subpaths:
                self._write_local_geometry(el, smoothed, preserve_primitive=False, precision=precision)
        self._refresh()
        return self

    def clean_traced(
        self,
        target_ids: Iterable[str] | None = None,
        flatten: bool = True,
        strip_images: bool = False,
        despeckle_min_area: float = 4.0,
        min_thickness: float = 0.0,
        simplify_tolerance: float = 0.0,
        smooth_tolerance: float = 0.0,
        corner_angle_deg: float = 38.0,
        dedupe: bool = False,
        split_compound: bool = True,
        max_split_parts: int | None = None,
        precision: int = 4,
    ) -> dict[str, Any]:
        """Run a full traced-SVG cleanup pipeline with minimal XML re-parses."""
        from .cleanup import despeckle_path, simplify_path, smooth_path

        images_removed = self._strip_image_elements() if strip_images else 0
        target_list = list(target_ids) if target_ids is not None else None
        target_set = set(target_list) if target_list is not None else None

        to_remove: list[ET.Element] = []
        changed_any = False
        despeckled_shapes = 0

        for el, node in self._resolve_targets(None):
            in_targets = (target_set is None) or (node.node_id in target_set)
            cur_path = node.world_path if flatten else node.local_path
            if flatten and "transform" in el.attrib:
                el.attrib.pop("transform", None)
                changed_any = True

            mutated = False
            if in_targets:
                is_clean_primitive = (target_set is None) and (node.tag in ("rect", "circle", "ellipse", "line"))
                if despeckle_min_area > 0 or min_thickness > 0:
                    cleaned, removed_sp = despeckle_path(
                        cur_path,
                        min_area=despeckle_min_area,
                        min_length=despeckle_min_area,
                        min_thickness=min_thickness,
                    )
                    if not cleaned.subpaths:
                        to_remove.append(el)
                        despeckled_shapes += 1
                        changed_any = True
                        continue
                    if removed_sp > 0:
                        cur_path = cleaned
                        mutated = True
                        despeckled_shapes += 1
                if simplify_tolerance > 0 and not is_clean_primitive:
                    simp = simplify_path(cur_path, tolerance=simplify_tolerance)
                    if simp.subpaths:
                        cur_path = simp
                        mutated = True
                if smooth_tolerance > 0 and not is_clean_primitive:
                    sm = smooth_path(cur_path, tolerance=smooth_tolerance, corner_angle_deg=corner_angle_deg)
                    if sm.subpaths:
                        cur_path = sm
                        mutated = True

            if flatten or mutated:
                self._write_local_geometry(el, cur_path, preserve_primitive=not mutated, precision=precision)
                changed_any = True

        for el in to_remove:
            self._remove_element(el)

        if flatten:
            for el in self._root.iter():
                tag = _local_tag(el.tag)
                if tag in ("g", "svg") and el is not self._root and "transform" in el.attrib:
                    el.attrib.pop("transform", None)
                    changed_any = True

        if changed_any or images_removed > 0:
            self._refresh()

        dupes_removed = self.dedupe_layers() if dedupe else []
        surviving_targets = (
            [tid for tid in target_list if self._doc.get_shape(tid) is not None]
            if target_list is not None
            else None
        )
        splits = (
            self.split_all_compound(target_ids=surviving_targets, max_parts=max_split_parts, precision=precision)
            if split_compound
            else {}
        )
        return {
            "images_removed": images_removed,
            "despeckled_shapes": despeckled_shapes,
            "duplicates_removed": dupes_removed,
            "split_groups": len(splits),
            "split_parts_created": sum(len(v) for v in splits.values()),
        }

    def dissolve_meshes(
        self,
        target_ids: Iterable[str] | None = None,
        *,
        min_area: float = 0.25,
        min_thickness: float = 0.05,
        simplify_tol: float = 0.25,
        split_and_classify: bool = False,
        min_subpaths_auto: int = 8,
        precision: int = 3,
    ) -> dict[str, Any]:
        """Dissolve raw triangle/polygon soups inside paths into unified 2D rings & clean rects."""
        from .boolean import dissolve_path
        from .cleanup import split_compound_path_with_holes
        from .geometry import subpath_bbox
        from .shapes import classify_subpath

        targets = self._resolve_targets(list(target_ids) if target_ids is not None else None)
        stats: dict[str, Any] = {}
        changed = False

        for el, node in targets:
            if target_ids is None and (node.tag != "path" or len(node.local_path.subpaths) < min_subpaths_auto):
                continue
            before_sp = len(node.local_path.subpaths)
            before_seg = len(node.local_path.segments)
            dissolved = dissolve_path(
                node.local_path,
                min_area=min_area,
                min_thickness=min_thickness,
                simplify_tol=simplify_tol,
            )
            if not dissolved.subpaths:
                continue

            changed = True
            if not split_and_classify:
                el.attrib.pop("transform", None)
                if "fill-rule" not in el.attrib:
                    el.set("fill-rule", "evenodd")
                self._write_local_geometry(el, dissolved, preserve_primitive=False, precision=precision)
                stats[node.node_id] = {
                    "before_subpaths": before_sp,
                    "after_subpaths": len(dissolved.subpaths),
                    "before_segments": before_seg,
                    "after_segments": len(dissolved.segments),
                    "rects": 0,
                    "paths": 1,
                }
                continue

            parts = split_compound_path_with_holes(dissolved)
            found = self._find_parent(el)
            if found is None:
                continue
            parent_el, insert_idx = found
            base_attrib = {k: v for k, v in el.attrib.items() if k not in ("id", "d", "transform", "fill-rule")}
            base_id = node.element_id or node.node_id
            grp = ET.Element(_ns_tag(self._root, "g"), base_attrib)
            grp.set("id", base_id)
            grp.set("fill-rule", "evenodd")
            rects = 0
            paths = 0
            for idx, part in enumerate(parts, start=1):
                pid = f"{base_id}_{idx}"
                if len(part.subpaths) == 1:
                    cls = classify_subpath(part.subpaths[0])
                    if cls.kind in ("square", "rectangle") and abs(cls.properties.get("rotation_deg", 0.0) % 90.0) <= 0.5:
                        bb = subpath_bbox(part.subpaths[0])
                        if bb is not None and bb.width > 0.1 and bb.height > 0.1:
                            r_el = ET.SubElement(grp, _ns_tag(self._root, "rect"))
                            r_el.set("id", pid)
                            r_el.set("x", _fmt_num(bb.min_x, precision))
                            r_el.set("y", _fmt_num(bb.min_y, precision))
                            r_el.set("width", _fmt_num(bb.width, precision))
                            r_el.set("height", _fmt_num(bb.height, precision))
                            rects += 1
                            continue
                p_el = ET.SubElement(grp, _ns_tag(self._root, "path"))
                p_el.set("id", pid)
                p_el.set("d", part.to_d(precision=precision))
                paths += 1
            parent_el.remove(el)
            parent_el.insert(insert_idx, grp)
            stats[node.node_id] = {
                "before_subpaths": before_sp,
                "after_subpaths": len(dissolved.subpaths),
                "before_segments": before_seg,
                "after_segments": len(dissolved.segments),
                "rects": rects,
                "paths": paths,
            }

        if changed:
            self._refresh()
        return stats
