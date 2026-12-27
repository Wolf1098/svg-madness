"""Pure-SVG outlined-glyph OCR (topological hole count + normalized 5x5 grid + word grouping)."""

from __future__ import annotations

from typing import Any

from ..geometry import point_in_path, subpath_bbox, subpath_signed_area
from ..parser import SVGDocument
from ..path import SVGPath
from ..transform import BBox, Point
from . import filter_shapes, register_recognizer

# Canonical 5x5 occupancy templates (center row/col at 50% hits crossbars & stems cleanly)
_GLYPH_TEMPLATES: dict[str, tuple[int, list[str]]] = {
    # 0 holes
    "C": (0, ["11111", "10000", "10000", "10000", "11111"]),
    "E": (0, ["11111", "10000", "11110", "10000", "11111"]),
    "F": (0, ["11111", "10000", "11110", "10000", "10000"]),
    "G": (0, ["11111", "10000", "10111", "10001", "11111"]),
    "H": (0, ["10001", "10001", "11111", "10001", "10001"]),
    "I": (0, ["11111", "00100", "00100", "00100", "11111"]),
    "J": (0, ["00001", "00001", "00001", "10001", "11111"]),
    "L": (0, ["10000", "10000", "10000", "10000", "11111"]),
    "M": (0, ["10001", "11011", "10101", "10001", "10001"]),
    "N": (0, ["10001", "11001", "10101", "10011", "10001"]),
    "S": (0, ["11111", "10000", "11111", "00001", "11111"]),
    "T": (0, ["11111", "00100", "00100", "00100", "00100"]),
    "U": (0, ["10001", "10001", "10001", "10001", "11111"]),
    "V": (0, ["10001", "10001", "01010", "01010", "00100"]),
    "X": (0, ["10001", "01010", "00100", "01010", "10001"]),
    "Y": (0, ["10001", "01010", "00100", "00100", "00100"]),
    "Z": (0, ["11111", "00010", "00100", "01000", "11111"]),
    "1": (0, ["00100", "01100", "00100", "00100", "01110"]),
    "2": (0, ["11111", "00001", "11111", "10000", "11111"]),
    "3": (0, ["11111", "00001", "01111", "00001", "11111"]),
    "5": (0, ["11111", "10000", "11111", "00001", "11111"]),
    "7": (0, ["11111", "00001", "00010", "00100", "00100"]),
    # 1 hole
    "A": (1, ["00100", "01010", "11111", "10001", "10001"]),
    "D": (1, ["11110", "10001", "10001", "10001", "11110"]),
    "O": (1, ["11111", "10001", "10001", "10001", "11111"]),
    "P": (1, ["11111", "10001", "11111", "10000", "10000"]),
    "R": (1, ["11111", "10001", "11110", "10010", "10001"]),
    "0": (1, ["11111", "10001", "10001", "10001", "11111"]),
    "4": (1, ["10001", "10001", "11111", "00001", "00001"]),
    "6": (1, ["11111", "10000", "11111", "10001", "11111"]),
    "9": (1, ["11111", "10001", "11111", "00001", "11111"]),
    # 2 holes
    "B": (2, ["11110", "10001", "11110", "10001", "11110"]),
    "8": (2, ["11111", "10001", "11111", "10001", "11111"]),
}


def register_glyph_template(char: str, holes: int, grid_5x5: list[str]) -> None:
    """Register or override a 5x5 outlined-glyph template for custom fonts."""
    if len(grid_5x5) != 5 or any(len(r) != 5 for r in grid_5x5):
        raise ValueError("grid_5x5 must be 5 rows of 5 '0'/'1' characters")
    _GLYPH_TEMPLATES[char] = (holes, grid_5x5)


def _count_holes(path: SVGPath) -> int:
    if len(path.subpaths) <= 1:
        return 0
    areas = [(abs(subpath_signed_area(sp)), i, sp) for i, sp in enumerate(path.subpaths)]
    areas.sort(reverse=True)
    outer_bb = subpath_bbox(areas[0][2])
    if outer_bb is None:
        return 0
    holes = 0
    for _, _, sp in areas[1:]:
        bb = subpath_bbox(sp)
        if bb is not None and outer_bb.contains_bbox(bb):
            holes += 1
    return holes


def _sample_5x5_grid(path: SVGPath, bb: BBox) -> list[str]:
    rows: list[str] = []
    w = max(bb.width, 1e-6)
    h = max(bb.height, 1e-6)
    for r in range(5):
        py = bb.min_y + (r + 0.5) * (h / 5.0)
        line = []
        for c in range(5):
            px = bb.min_x + (c + 0.5) * (w / 5.0)
            line.append("1" if point_in_path(Point(px, py), path) else "0")
        rows.append("".join(line))
    return rows


def _match_glyph(path: SVGPath, bb: BBox) -> tuple[str, float, int, list[str]]:
    holes = _count_holes(path)
    grid = _sample_5x5_grid(path, bb)
    best_char = "?"
    best_score = -1.0

    for ch, (t_holes, t_grid) in _GLYPH_TEMPLATES.items():
        if t_holes != holes:
            continue
        matches = sum(1 for r in range(5) for c in range(5) if grid[r][c] == t_grid[r][c])
        score = matches / 25.0
        if ch in ("I", "1") and bb.width < 0.4 * bb.height:
            score += 0.1
        if score > best_score:
            best_score = score
            best_char = ch

    return best_char, min(1.0, round(best_score, 3)), holes, grid


@register_recognizer(
    "glyphs",
    "Recognize outlined vector glyphs (converted-to-path text without <text> tags) and group them into lines/words.",
)
def recognize_glyphs(
    doc: SVGDocument,
    *,
    target_ids: list[str] | None = None,
    min_confidence: float = 0.72,
    **_kwargs: Any,
) -> list[dict[str, Any]]:
    shapes = filter_shapes(doc, target_ids)
    glyph_hits: list[dict[str, Any]] = []

    for s in shapes:
        if s.bbox is None or s.area <= 1.0:
            continue
        bb = s.bbox
        if bb.height <= 2.0 or bb.width <= 0.5:
            continue
        if doc.viewbox and bb.width > 0.5 * doc.viewbox[2] and bb.height > 0.5 * doc.viewbox[3]:
            continue
        if s.shape.kind in ("rectangle", "square", "circle") and _count_holes(s.world_path) == 0:
            if not (s.shape.kind == "rectangle" and bb.height > 2.2 * bb.width):
                continue

        ch, conf, holes, grid = _match_glyph(s.world_path, bb)
        if ch != "?" and conf >= min_confidence:
            glyph_hits.append(
                {
                    "char": ch,
                    "confidence": conf,
                    "holes": holes,
                    "grid_5x5": grid,
                    "shape_ids": [s.node_id],
                    "bbox": bb.to_dict(),
                    "_bb": bb,
                }
            )

    if not glyph_hits:
        return []

    glyph_hits.sort(key=lambda g: (g["_bb"].center.y, g["_bb"].min_x))
    lines: list[list[dict[str, Any]]] = []
    for g in glyph_hits:
        bb = g["_bb"]
        placed = False
        for line in lines:
            lbb = line[0]["_bb"]
            if abs(bb.center.y - lbb.center.y) <= 0.45 * max(bb.height, lbb.height):
                line.append(g)
                placed = True
                break
        if not placed:
            lines.append([g])

    results: list[dict[str, Any]] = []
    for line in lines:
        line.sort(key=lambda g: g["_bb"].min_x)
        text_parts: list[str] = []
        for idx, g in enumerate(line):
            if idx > 0:
                prev_bb = line[idx - 1]["_bb"]
                cur_bb = g["_bb"]
                gap = cur_bb.min_x - prev_bb.max_x
                if gap > 0.4 * max(prev_bb.height, cur_bb.height):
                    text_parts.append(" ")
            text_parts.append(g["char"])

        line_bb = line[0]["_bb"]
        for g in line[1:]:
            line_bb = line_bb.union(g["_bb"])

        results.append(
            {
                "ocr_type": "outlined_text_line",
                "text": "".join(text_parts),
                "confidence": round(sum(g["confidence"] for g in line) / len(line), 3),
                "glyphs": [
                    {"char": g["char"], "confidence": g["confidence"], "shape_ids": g["shape_ids"], "bbox": g["bbox"]}
                    for g in line
                ],
                "shape_ids": [sid for g in line for sid in g["shape_ids"]],
                "bbox": line_bb.to_dict(),
            }
        )
    return results
