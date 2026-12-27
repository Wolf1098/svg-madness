"""Pure-SVG recognizer for shaders (gradients/filters/blends), alpha translucency, and transparency."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any

from ..parser import SVGDocument
from . import filter_shapes, register_recognizer

_URL_RE = re.compile(r"url\(\s*#([^)\s'\"]+)\s*\)")
_RGBA_RE = re.compile(r"rgba\(\s*[^,]+,\s*[^,]+,\s*[^,]+,\s*([0-9.]+%?)\s*\)", re.IGNORECASE)
_HSLA_RE = re.compile(r"hsla\(\s*[^,]+,\s*[^,]+,\s*[^,]+,\s*([0-9.]+%?)\s*\)", re.IGNORECASE)


def _local_tag(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _parse_alpha_token(val: str | None) -> float:
    if not val:
        return 1.0
    s = val.strip()
    if s.endswith("%"):
        try:
            return max(0.0, min(1.0, float(s[:-1]) / 100.0))
        except ValueError:
            return 1.0
    try:
        return max(0.0, min(1.0, float(s)))
    except ValueError:
        return 1.0


def _color_alpha(paint: str | None) -> tuple[str, float]:
    """Classify a paint string and return (paint_kind, intrinsic_alpha)."""
    if not paint:
        return "default_black", 1.0
    s = paint.strip()
    low = s.lower()
    if low in ("none", "transparent"):
        return "transparent_none", 0.0
    if low.startswith("url("):
        return "url_ref", 1.0
    if low.startswith("#"):
        hex_part = low[1:]
        if len(hex_part) == 8:
            return "hex_rgba", int(hex_part[6:8], 16) / 255.0
        if len(hex_part) == 4:
            return "hex_rgba", int(hex_part[3] * 2, 16) / 255.0
        return "solid", 1.0
    m = _RGBA_RE.match(s) or _HSLA_RE.match(s)
    if m:
        return "func_alpha", _parse_alpha_token(m.group(1))
    return "solid", 1.0


def _index_defs(source_xml: str) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    """Extract gradient and filter shader definitions from SVG XML."""
    gradients: dict[str, dict[str, Any]] = {}
    filters: dict[str, list[str]] = {}
    try:
        root = ET.fromstring(source_xml)
    except ET.ParseError:
        return gradients, filters

    for el in root.iter():
        tag = _local_tag(el.tag)
        el_id = el.get("id")
        if not el_id:
            continue
        if tag in ("linearGradient", "radialGradient"):
            stops: list[dict[str, Any]] = []
            for ch in el:
                if _local_tag(ch.tag) == "stop":
                    stops.append(
                        {
                            "offset": ch.get("offset", "0"),
                            "color": ch.get("stop-color", "#000"),
                            "opacity": _parse_alpha_token(ch.get("stop-opacity")),
                        }
                    )
            gradients[el_id] = {
                "type": tag,
                "stops": stops,
                "has_alpha_stop": any(st["opacity"] < 1.0 for st in stops),
            }
        elif tag == "filter":
            prims = [_local_tag(ch.tag) for ch in el]
            filters[el_id] = prims

    return gradients, filters


@register_recognizer(
    "shading",
    "Differentiate and label shaders (gradients, SVG filters, blend modes), alpha translucency, and transparency.",
)
def recognize_shading(
    doc: SVGDocument,
    *,
    target_ids: list[str] | None = None,
    include_opaque: bool = False,
    **_: Any,
) -> list[dict[str, Any]]:
    """Classify each shape's shader, alpha, and transparency properties."""
    gradients, filters = _index_defs(doc.source_xml)
    shapes = filter_shapes(doc, target_ids)
    detections: list[dict[str, Any]] = []

    for node in shapes:
        st = node.styles
        elem_opacity = _parse_alpha_token(st.get("opacity"))
        fill_raw = st.get("fill")
        stroke_raw = st.get("stroke")
        fill_kind, fill_color_a = _color_alpha(fill_raw)
        stroke_kind, stroke_color_a = _color_alpha(stroke_raw)

        fill_alpha = round(elem_opacity * fill_color_a * _parse_alpha_token(st.get("fill-opacity")), 4)
        stroke_alpha = round(elem_opacity * stroke_color_a * _parse_alpha_token(st.get("stroke-opacity")), 4)

        labels: list[str] = []
        shader_refs: dict[str, Any] = {}

        # 1. Gradient shaders
        for channel, raw in (("fill", fill_raw), ("stroke", stroke_raw)):
            if raw:
                m = _URL_RE.search(raw)
                if m and m.group(1) in gradients:
                    gid = m.group(1)
                    ginfo = gradients[gid]
                    labels.append(f"{channel}_gradient_shader")
                    shader_refs[f"{channel}_gradient"] = {"id": gid, **ginfo}
                    if ginfo["has_alpha_stop"]:
                        labels.append("gradient_alpha_ramp")

        # 2. Filter shaders
        flt = st.get("filter")
        if flt:
            m = _URL_RE.search(flt)
            if m:
                fid = m.group(1)
                prims = filters.get(fid, [])
                labels.append("filter_shader")
                shader_refs["filter"] = {"id": fid, "primitives": prims}

        # 3. Blend modes / masks / clip-paths
        blend = st.get("mix-blend-mode")
        if blend and blend.strip().lower() != "normal":
            labels.append("blend_mode_shader")
            shader_refs["mix_blend_mode"] = blend.strip()
        if st.get("mask"):
            labels.append("masked")
        if st.get("clip-path"):
            labels.append("clipped")

        # 4. Transparency vs Alpha translucency
        if fill_kind == "transparent_none" or fill_alpha == 0.0:
            labels.append("fill_transparent")
        elif 0.0 < fill_alpha < 1.0:
            labels.append("fill_alpha_translucent")

        if stroke_raw and (stroke_kind == "transparent_none" or stroke_alpha == 0.0):
            labels.append("stroke_transparent")
        elif stroke_raw and 0.0 < stroke_alpha < 1.0:
            labels.append("stroke_alpha_translucent")

        if not labels:
            if not include_opaque:
                continue
            labels.append("opaque")

        primary_kind = (
            "filter_shader"
            if "filter_shader" in labels
            else "gradient_shader"
            if ("fill_gradient_shader" in labels or "stroke_gradient_shader" in labels)
            else "blend_mode_shader"
            if "blend_mode_shader" in labels
            else "alpha_translucent"
            if ("fill_alpha_translucent" in labels or "stroke_alpha_translucent" in labels)
            else "transparent"
            if "fill_transparent" in labels
            else "opaque"
        )

        detections.append(
            {
                "mode": "shading",
                "node_id": node.node_id,
                "element_id": node.element_id,
                "kind": primary_kind,
                "labels": labels,
                "fill": fill_raw,
                "stroke": stroke_raw,
                "effective_fill_alpha": fill_alpha,
                "effective_stroke_alpha": stroke_alpha if stroke_raw else None,
                "shaders": shader_refs,
                "bbox": node.bbox.to_dict(),
            }
        )

    return detections
