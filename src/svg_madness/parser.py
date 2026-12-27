"""XML SVG document parser with nested group, transform, viewBox, and <use> resolution."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .geometry import path_area_and_centroid, path_bbox, path_length
from .path import SVGPath
from .shapes import ShapeClassification, classify_path
from .transform import BBox, Matrix2D, Point, parse_transform, parse_viewbox, viewbox_transform

_LEN_RE = re.compile(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(px|pt|pc|mm|cm|in|%)?\s*$")
_UNIT_SCALE = {
    None: 1.0,
    "": 1.0,
    "px": 1.0,
    "pt": 96.0 / 72.0,
    "pc": 16.0,
    "in": 96.0,
    "cm": 96.0 / 2.54,
    "mm": 96.0 / 25.4,
}
_POINTS_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

_GEOMETRY_TAGS = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon"}
_STYLE_ATTRS = (
    "fill",
    "stroke",
    "stroke-width",
    "opacity",
    "fill-opacity",
    "stroke-opacity",
    "fill-rule",
    "display",
    "visibility",
    "filter",
    "mix-blend-mode",
    "mask",
    "clip-path",
)


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _parse_length(val: str | None, default: float = 0.0, ref_percent: float = 100.0) -> float:
    if val is None:
        return default
    m = _LEN_RE.match(val)
    if m is None:
        return default
    num = float(m.group(1))
    unit = m.group(2)
    if unit == "%":
        return num * 0.01 * ref_percent
    return num * _UNIT_SCALE.get(unit, 1.0)


def _parse_points(points_str: str | None) -> list[Point]:
    if not points_str:
        return []
    nums = [float(m.group(0)) for m in _POINTS_NUM_RE.finditer(points_str)]
    return [Point(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]


def _parse_style_string(style_str: str | None) -> dict[str, str]:
    if not style_str:
        return {}
    out: dict[str, str] = {}
    for item in style_str.split(";"):
        if ":" in item:
            k, v = item.split(":", 1)
            k, v = k.strip(), v.strip()
            if k:
                out[k] = v
    return out


_CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_CSS_RULE_RE = re.compile(r"([^{}]+)\{([^}]*)\}")


def _parse_css_stylesheets(root: ET.Element) -> dict[str, dict[str, str]]:
    """Extract simple CSS rules (.class, #id, tag) from <style> blocks."""
    rules: dict[str, dict[str, str]] = {}
    for el in root.iter():
        if _local_tag(el.tag) != "style":
            continue
        css_text = "".join(el.itertext())
        css_text = _CSS_COMMENT_RE.sub("", css_text)
        for match in _CSS_RULE_RE.finditer(css_text):
            selectors_raw, body = match.group(1), match.group(2)
            decls = _parse_style_string(body)
            if not decls:
                continue
            for sel in selectors_raw.split(","):
                s = sel.strip()
                if s:
                    rules.setdefault(s, {}).update(decls)
    return rules


def _element_to_local_path(el: ET.Element, tag: str) -> SVGPath | None:
    if tag == "path":
        d = el.get("d", "")
        return SVGPath.from_d(d) if d.strip() else SVGPath(subpaths=())
    if tag == "rect":
        x = _parse_length(el.get("x"), 0.0)
        y = _parse_length(el.get("y"), 0.0)
        w = _parse_length(el.get("width"), 0.0)
        h = _parse_length(el.get("height"), 0.0)
        rx = _parse_length(el.get("rx"), 0.0)
        ry = _parse_length(el.get("ry"), 0.0)
        return SVGPath.from_rect(x, y, w, h, rx, ry)
    if tag == "circle":
        cx = _parse_length(el.get("cx"), 0.0)
        cy = _parse_length(el.get("cy"), 0.0)
        r = _parse_length(el.get("r"), 0.0)
        return SVGPath.from_circle(cx, cy, r)
    if tag == "ellipse":
        cx = _parse_length(el.get("cx"), 0.0)
        cy = _parse_length(el.get("cy"), 0.0)
        rx = _parse_length(el.get("rx"), 0.0)
        ry = _parse_length(el.get("ry"), 0.0)
        return SVGPath.from_ellipse(cx, cy, rx, ry)
    if tag == "line":
        x1 = _parse_length(el.get("x1"), 0.0)
        y1 = _parse_length(el.get("y1"), 0.0)
        x2 = _parse_length(el.get("x2"), 0.0)
        y2 = _parse_length(el.get("y2"), 0.0)
        return SVGPath.from_line(x1, y1, x2, y2)
    if tag in ("polyline", "polygon"):
        pts = _parse_points(el.get("points"))
        return SVGPath.from_points(pts, closed=(tag == "polygon"))
    return None


@dataclass(slots=True)
class SVGShapeNode:
    """Resolved geometric element in world coordinates with precomputed geometry and classification."""

    node_id: str
    tag: str
    xml_path: str
    element_id: str | None
    parent_groups: tuple[str, ...]
    local_matrix: Matrix2D
    world_matrix: Matrix2D
    local_path: SVGPath
    world_path: SVGPath
    bbox: BBox | None
    centroid: Point | None
    area: float
    length: float
    shape: ShapeClassification
    styles: dict[str, str] = field(default_factory=dict)
    attributes: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.node_id,
            "element_id": self.element_id,
            "tag": self.tag,
            "xml_path": self.xml_path,
            "groups": list(self.parent_groups),
            "shape": self.shape.to_dict(),
            "bbox": self.bbox.to_dict() if self.bbox else None,
            "centroid": (
                {"x": round(self.centroid.x, 4), "y": round(self.centroid.y, 4)}
                if self.centroid
                else None
            ),
            "area": round(self.area, 4),
            "length": round(self.length, 4),
            "styles": self.styles,
        }


@dataclass(slots=True)
class SVGGroupNode:
    """Group (<g> or nested <svg>) metadata."""

    group_id: str
    tag: str
    xml_path: str
    element_id: str | None
    local_matrix: Matrix2D
    world_matrix: Matrix2D
    child_shape_ids: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SVGDocument:
    """Parsed SVG scene graph with resolved world geometry and metadata."""

    width: float | None
    height: float | None
    viewbox: tuple[float, float, float, float] | None
    preserve_aspect_ratio: str
    shapes: list[SVGShapeNode]
    groups: list[SVGGroupNode]
    source_xml: str

    def get_shape(self, node_id: str) -> SVGShapeNode | None:
        for s in self.shapes:
            if s.node_id == node_id or s.element_id == node_id:
                return s
        return None

    def scene_bbox(self) -> BBox | None:
        boxes = [s.bbox for s in self.shapes if s.bbox is not None]
        if not boxes:
            return None
        out = boxes[0]
        for b in boxes[1:]:
            out = out.union(b)
        return out


def parse_svg(xml_text: str) -> SVGDocument:
    """Parse SVG XML string, resolving nested transforms, groups, viewBoxes, and <use> refs."""
    root = ET.fromstring(xml_text)
    if _local_tag(root.tag) != "svg":
        raise ValueError(f"Root XML tag must be <svg>, got <{_local_tag(root.tag)}>")

    vb = parse_viewbox(root.get("viewBox"))
    w = _parse_length(root.get("width")) if root.get("width") is not None else (vb[2] if vb else None)
    h = _parse_length(root.get("height")) if root.get("height") is not None else (vb[3] if vb else None)
    par = root.get("preserveAspectRatio", "xMidYMid meet")

    # Index elements with id for <use href="#id"> and parse <style> rules
    id_index: dict[str, ET.Element] = {}
    for el in root.iter():
        eid = el.get("id")
        if eid:
            id_index[eid] = el
    css_rules = _parse_css_stylesheets(root)

    shapes: list[SVGShapeNode] = []
    existing_ids: set[str] = set()
    groups: list[SVGGroupNode] = []
    auto_counter = 0

    def next_id(prefix: str, eid: str | None) -> str:
        nonlocal auto_counter
        if eid:
            return eid
        auto_counter += 1
        return f"{prefix}_{auto_counter}"

    def merge_styles(parent_styles: dict[str, str], el: ET.Element, tag: str) -> dict[str, str]:
        merged = dict(parent_styles)
        # CSS rules: tag < .class < #id < presentation attrs < inline style
        if tag in css_rules:
            merged.update(css_rules[tag])
        cls_attr = el.get("class")
        if cls_attr:
            for cls_name in cls_attr.split():
                key = f".{cls_name}"
                if key in css_rules:
                    merged.update(css_rules[key])
        eid = el.get("id")
        if eid and f"#{eid}" in css_rules:
            merged.update(css_rules[f"#{eid}"])
        for attr in _STYLE_ATTRS:
            if attr in el.attrib:
                merged[attr] = el.attrib[attr]
        merged.update(_parse_style_string(el.get("style")))
        return merged

    def walk(
        el: ET.Element,
        parent_world: Matrix2D,
        parent_styles: dict[str, str],
        group_stack: tuple[str, ...],
        xml_path: str,
        in_defs: bool = False,
        use_depth: int = 0,
    ) -> list[str]:
        tag = _local_tag(el.tag)
        if tag in ("defs", "clipPath", "mask", "pattern", "marker", "symbol", "style", "title", "desc", "metadata"):
            return []

        styles = merge_styles(parent_styles, el, tag)
        if styles.get("display") == "none":
            return []

        local_m = parse_transform(el.get("transform"))
        if tag == "svg" and xml_path != "svg":
            nx = _parse_length(el.get("x"), 0.0)
            ny = _parse_length(el.get("y"), 0.0)
            nw = _parse_length(el.get("width"), 0.0)
            nh = _parse_length(el.get("height"), 0.0)
            nvb = parse_viewbox(el.get("viewBox"))
            if nvb and nw > 0 and nh > 0:
                local_m = local_m @ viewbox_transform(
                    nvb, nw, nh, el.get("preserveAspectRatio", "xMidYMid meet"), nx, ny
                )
            elif nx != 0.0 or ny != 0.0:
                local_m = local_m @ Matrix2D.translate(nx, ny)

        world_m = parent_world @ local_m
        eid = el.get("id")

        if tag in ("g", "svg"):
            gid = next_id("group", eid) if xml_path != "svg" else "root"
            child_ids: list[str] = []
            new_stack = group_stack + ((gid,) if xml_path != "svg" else ())
            tag_counts: dict[str, int] = {}
            for child in el:
                ctag = _local_tag(child.tag)
                idx = tag_counts.get(ctag, 0)
                tag_counts[ctag] = idx + 1
                cpath = f"{xml_path}/{ctag}[{idx}]"
                child_ids.extend(walk(child, world_m, styles, new_stack, cpath, in_defs, use_depth))
            if xml_path != "svg":
                groups.append(
                    SVGGroupNode(
                        group_id=gid,
                        tag=tag,
                        xml_path=xml_path,
                        element_id=eid,
                        local_matrix=local_m,
                        world_matrix=world_m,
                        child_shape_ids=child_ids,
                    )
                )
            return child_ids

        if tag == "use" and use_depth < 8:
            href = el.get("href") or el.get("{http://www.w3.org/1999/xlink}href")
            if href and href.startswith("#") and href[1:] in id_index:
                target = id_index[href[1:]]
                ux = _parse_length(el.get("x"), 0.0)
                uy = _parse_length(el.get("y"), 0.0)
                use_m = world_m @ Matrix2D.translate(ux, uy)
                ttag = _local_tag(target.tag)
                # If target is <symbol>, resolve its viewBox into <use> width/height if specified
                if ttag == "symbol":
                    svb = parse_viewbox(target.get("viewBox"))
                    uw = _parse_length(el.get("width"), 0.0)
                    uh = _parse_length(el.get("height"), 0.0)
                    if svb and uw > 0 and uh > 0:
                        use_m = use_m @ viewbox_transform(svb, uw, uh, target.get("preserveAspectRatio", "xMidYMid meet"))
                    out_ids: list[str] = []
                    for idx, sub_child in enumerate(target):
                        out_ids.extend(
                            walk(sub_child, use_m, styles, group_stack, f"{xml_path}->use[{idx}]", False, use_depth + 1)
                        )
                    return out_ids
                return walk(target, use_m, styles, group_stack, f"{xml_path}->use({href})", False, use_depth + 1)
            return []

        if tag in _GEOMETRY_TAGS:
            local_p = _element_to_local_path(el, tag)
            if local_p is None or not local_p.subpaths:
                return []
            world_p = local_p.transform(world_m)
            nid = next_id(tag, eid)
            # Ensure uniqueness if <use> clones an element with id
            if nid in existing_ids:
                k = 2
                while f"{nid}#{k}" in existing_ids:
                    k += 1
                nid = f"{nid}#{k}"
            existing_ids.add(nid)

            area, centroid = path_area_and_centroid(world_p)
            length = path_length(world_p)
            node = SVGShapeNode(
                node_id=nid,
                tag=tag,
                xml_path=xml_path,
                element_id=eid,
                parent_groups=group_stack,
                local_matrix=local_m,
                world_matrix=world_m,
                local_path=local_p,
                world_path=world_p,
                bbox=path_bbox(world_p),
                centroid=centroid,
                area=area,
                length=length,
                shape=classify_path(world_p, area=area, length=length),
                styles=styles,
                attributes={k: v for k, v in el.attrib.items()},
            )
            shapes.append(node)
            return [nid]

        return []

    walk(root, Matrix2D.identity(), {}, (), "svg")
    return SVGDocument(
        width=w,
        height=h,
        viewbox=vb,
        preserve_aspect_ratio=par,
        shapes=shapes,
        groups=groups,
        source_xml=xml_text,
    )


def parse_svg_file(path: str | Path) -> SVGDocument:
    return parse_svg(Path(path).read_text(encoding="utf-8"))
