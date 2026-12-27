"""Pure-vector 1D barcode and 2D QR code detector/decoder (zero rasterization)."""

from __future__ import annotations

import math
from typing import Any

from ..geometry import point_in_path, subpath_bbox
from ..parser import SVGDocument, SVGShapeNode
from ..path import SVGPath
from ..transform import BBox, Point
from . import filter_shapes, register_recognizer

_CODE39_TABLE: dict[str, str] = {
    "nnnwwnwnn": "0", "wnnwnnnnw": "1", "nnwwnnnnw": "2", "wnwwnnnnn": "3",
    "nnnwwnnnw": "4", "wnnwwnnnn": "5", "nnwwwnnnn": "6", "nnnwnnwnw": "7",
    "wnnwnnwnn": "8", "nnwwnnwnn": "9", "wnnnnwnnw": "A", "nnwnnwnnw": "B",
    "wnwnnwnnn": "C", "nnnnwwnnw": "D", "wnnnwwnnn": "E", "nnwnwwnnn": "F",
    "nnnnnwwnw": "G", "wnnnnwwnn": "H", "nnwnnwwnn": "I", "nnnnwwwnn": "J",
    "wnnnnnnww": "K", "nnwnnnnww": "L", "wnwnnnnwn": "M", "nnnnwnnww": "N",
    "wnnnwnnwn": "O", "nnwnwnnwn": "P", "nnnnnnwww": "Q", "wnnnnnwwn": "R",
    "nnwnnnwwn": "S", "nnnnwnwwn": "T", "wwnnnnnnw": "U", "nwwnnnnnw": "V",
    "wwwnnnnnn": "W", "nwnnwnnnw": "X", "wwnnwnnnn": "Y", "nwwnwnnnn": "Z",
    "nwnnnnwnw": "-", "wwnnnnwnn": ".", "nwwnnnwnn": " ", "nwnwnwnnn": "$",
    "nwnwnnnwn": "/", "nwnnnwnwn": "+", "nnnwnwnwn": "%", "nwnnwnwnn": "*",
}

_QR_ALPHANUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"


def _is_dark(shape: SVGShapeNode) -> bool:
    fill = (shape.styles.get("fill") or "#000000").strip().lower()
    if fill in ("none", "transparent", "#ffffff", "#fff", "white"):
        return False
    return True


def _detect_1d_barcodes(shapes: list[SVGShapeNode]) -> list[dict[str, Any]]:
    """Detect groups of aligned parallel rectangular bars and decode Code 39 when matched."""
    bars = [
        s for s in shapes
        if s.bbox is not None and _is_dark(s)
        and s.shape.kind in ("rectangle", "square")
        and s.bbox.height > 2.0 * s.bbox.width
        and s.bbox.height >= 10.0
        and abs(s.shape.properties.get("rotation_deg", 0.0) % 180.0) <= 2.0
    ]
    if len(bars) < 9:
        return []

    # Group bars by vertical overlap (similar y-band)
    bars.sort(key=lambda s: s.bbox.min_x)  # type: ignore[union-attr]
    groups: list[list[SVGShapeNode]] = []
    for b in bars:
        bb = b.bbox
        assert bb is not None
        placed = False
        for g in groups:
            g0 = g[0].bbox
            assert g0 is not None
            if abs(bb.min_y - g0.min_y) <= 0.15 * g0.height and abs(bb.height - g0.height) <= 0.2 * g0.height:
                gap = bb.min_x - g[-1].bbox.max_x  # type: ignore[union-attr]
                if gap <= g0.height * 0.6:
                    g.append(b)
                    placed = True
                    break
        if not placed:
            groups.append([b])

    hits: list[dict[str, Any]] = []
    for g in groups:
        if len(g) < 9:
            continue
        g.sort(key=lambda s: s.bbox.min_x)  # type: ignore[union-attr]
        runs: list[float] = []
        for idx, b in enumerate(g):
            bb = b.bbox
            assert bb is not None
            runs.append(bb.width)
            if idx + 1 < len(g):
                runs.append(max(0.0, g[idx + 1].bbox.min_x - bb.max_x))  # type: ignore[union-attr]

        min_w = min(r for r in runs if r > 1e-4)
        max_w = max(runs)
        decoded = None
        if min_w > 0 and max_w / min_w >= 1.7 and len(runs) % 10 == 9:
            # Try Code 39 narrow/wide classification (separator gaps at 9, 19, ...)
            thresh = min_w * 1.65
            pat = "".join("w" if r >= thresh else "n" for r in runs)
            chars: list[str] = []
            ok = True
            for k in range(0, len(pat), 10):
                code = pat[k : k + 9]
                if code not in _CODE39_TABLE:
                    ok = False
                    break
                chars.append(_CODE39_TABLE[code])
            if ok and len(chars) >= 3 and chars[0] == "*" and chars[-1] == "*":
                decoded = "".join(chars[1:-1])

        full_bb = g[0].bbox
        assert full_bb is not None
        for b in g[1:]:
            full_bb = full_bb.union(b.bbox)  # type: ignore[arg-type]

        hits.append(
            {
                "barcode_type": "code39" if decoded is not None else "1d_bars",
                "orientation": "vertical_bars",
                "bar_count": len(g),
                "decoded_text": decoded,
                "confidence": 0.96 if decoded is not None else 0.78,
                "shape_ids": [b.node_id for b in g],
                "bbox": full_bb.to_dict(),
            }
        )
    return hits


def _unmask_qr_bit(mask_id: int, r: int, c: int, bit: int) -> int:
    if mask_id == 0:
        cond = (r + c) % 2 == 0
    elif mask_id == 1:
        cond = r % 2 == 0
    elif mask_id == 2:
        cond = c % 3 == 0
    elif mask_id == 3:
        cond = (r + c) % 3 == 0
    elif mask_id == 4:
        cond = (r // 2 + c // 3) % 2 == 0
    elif mask_id == 5:
        cond = ((r * c) % 2 + (r * c) % 3) == 0
    elif mask_id == 6:
        cond = (((r * c) % 2) + ((r * c) % 3)) % 2 == 0
    else:
        cond = (((r + c) % 2) + ((r * c) % 3)) % 2 == 0
    return bit ^ (1 if cond else 0)


# ISO/IEC 18004 data block layout per (version, ec_level): (b1, d1, b2, d2)
# b1 blocks of d1 data codewords, followed by b2 blocks of d2 data codewords.
_QR_DATA_BLOCKS: dict[int, dict[str, tuple[int, int, int, int]]] = {
    1: {"L": (1, 19, 0, 0), "M": (1, 16, 0, 0), "Q": (1, 13, 0, 0), "H": (1, 9, 0, 0)},
    2: {"L": (1, 34, 0, 0), "M": (1, 28, 0, 0), "Q": (1, 22, 0, 0), "H": (1, 16, 0, 0)},
    3: {"L": (1, 55, 0, 0), "M": (1, 44, 0, 0), "Q": (2, 17, 0, 0), "H": (2, 13, 0, 0)},
    4: {"L": (1, 80, 0, 0), "M": (2, 32, 0, 0), "Q": (2, 24, 0, 0), "H": (4, 9, 0, 0)},
    5: {"L": (1, 108, 0, 0), "M": (2, 43, 0, 0), "Q": (2, 15, 2, 16), "H": (2, 11, 2, 12)},
    6: {"L": (2, 68, 0, 0), "M": (4, 27, 0, 0), "Q": (4, 19, 0, 0), "H": (4, 15, 0, 0)},
    7: {"L": (2, 78, 0, 0), "M": (4, 31, 0, 0), "Q": (2, 14, 4, 15), "H": (4, 13, 1, 14)},
    8: {"L": (2, 97, 0, 0), "M": (2, 38, 2, 39), "Q": (4, 18, 2, 19), "H": (4, 14, 2, 15)},
    9: {"L": (2, 116, 0, 0), "M": (3, 36, 2, 37), "Q": (4, 16, 4, 17), "H": (4, 12, 4, 13)},
    10: {"L": (2, 68, 2, 69), "M": (4, 43, 1, 44), "Q": (6, 19, 2, 20), "H": (6, 15, 2, 16)},
    11: {"L": (4, 81, 0, 0), "M": (1, 50, 4, 51), "Q": (4, 22, 4, 23), "H": (3, 12, 8, 13)},
    12: {"L": (2, 92, 2, 93), "M": (6, 36, 2, 37), "Q": (4, 20, 6, 21), "H": (7, 14, 4, 15)},
    13: {"L": (4, 107, 0, 0), "M": (8, 37, 1, 38), "Q": (8, 20, 4, 21), "H": (12, 11, 4, 12)},
    14: {"L": (3, 115, 1, 116), "M": (4, 40, 5, 41), "Q": (11, 16, 5, 17), "H": (11, 12, 5, 13)},
    15: {"L": (5, 87, 1, 88), "M": (5, 41, 5, 42), "Q": (5, 24, 7, 25), "H": (11, 12, 7, 13)},
    16: {"L": (5, 98, 1, 99), "M": (7, 45, 3, 46), "Q": (15, 19, 2, 20), "H": (3, 15, 13, 16)},
    17: {"L": (1, 107, 5, 108), "M": (10, 46, 1, 47), "Q": (1, 22, 15, 23), "H": (2, 14, 17, 15)},
    18: {"L": (5, 120, 1, 121), "M": (9, 43, 4, 44), "Q": (17, 22, 1, 23), "H": (2, 14, 19, 15)},
    19: {"L": (3, 113, 4, 114), "M": (3, 44, 11, 45), "Q": (17, 21, 4, 22), "H": (9, 13, 16, 14)},
    20: {"L": (3, 107, 5, 108), "M": (3, 41, 13, 42), "Q": (15, 24, 5, 25), "H": (15, 15, 10, 16)},
    21: {"L": (4, 116, 4, 117), "M": (17, 42, 0, 0), "Q": (17, 22, 6, 23), "H": (19, 16, 6, 17)},
    22: {"L": (2, 111, 7, 112), "M": (17, 46, 0, 0), "Q": (7, 24, 16, 25), "H": (34, 13, 0, 0)},
    23: {"L": (4, 121, 5, 122), "M": (4, 47, 14, 48), "Q": (11, 24, 14, 25), "H": (16, 15, 14, 16)},
    24: {"L": (6, 117, 4, 118), "M": (6, 45, 14, 46), "Q": (11, 24, 16, 25), "H": (30, 16, 2, 17)},
    25: {"L": (8, 106, 4, 107), "M": (8, 47, 13, 48), "Q": (7, 24, 22, 25), "H": (22, 15, 13, 16)},
    26: {"L": (10, 114, 2, 115), "M": (19, 46, 4, 47), "Q": (28, 22, 6, 23), "H": (33, 16, 4, 17)},
    27: {"L": (8, 122, 4, 123), "M": (22, 45, 3, 46), "Q": (8, 23, 26, 24), "H": (12, 15, 28, 16)},
    28: {"L": (3, 117, 10, 118), "M": (3, 45, 23, 46), "Q": (4, 24, 31, 25), "H": (11, 15, 31, 16)},
    29: {"L": (7, 116, 7, 117), "M": (21, 45, 7, 46), "Q": (1, 23, 37, 24), "H": (19, 15, 26, 16)},
    30: {"L": (5, 115, 10, 116), "M": (19, 47, 10, 48), "Q": (15, 24, 25, 25), "H": (23, 15, 25, 16)},
    31: {"L": (13, 115, 3, 116), "M": (2, 46, 29, 47), "Q": (42, 24, 1, 25), "H": (23, 15, 28, 16)},
    32: {"L": (17, 115, 0, 0), "M": (10, 46, 23, 47), "Q": (10, 24, 35, 25), "H": (19, 15, 35, 16)},
    33: {"L": (17, 115, 1, 116), "M": (14, 46, 21, 47), "Q": (29, 24, 19, 25), "H": (11, 15, 46, 16)},
    34: {"L": (13, 115, 6, 116), "M": (14, 46, 23, 47), "Q": (44, 24, 7, 25), "H": (59, 16, 1, 17)},
    35: {"L": (12, 121, 7, 122), "M": (12, 47, 26, 48), "Q": (39, 24, 14, 25), "H": (22, 15, 41, 16)},
    36: {"L": (6, 121, 14, 122), "M": (6, 47, 34, 48), "Q": (46, 24, 10, 25), "H": (2, 15, 64, 16)},
    37: {"L": (17, 122, 4, 123), "M": (29, 46, 14, 47), "Q": (49, 24, 10, 25), "H": (24, 15, 46, 16)},
    38: {"L": (4, 122, 18, 123), "M": (13, 46, 32, 47), "Q": (48, 24, 14, 25), "H": (42, 15, 32, 16)},
    39: {"L": (20, 117, 4, 118), "M": (40, 47, 7, 48), "Q": (43, 24, 22, 25), "H": (10, 15, 67, 16)},
    40: {"L": (19, 118, 6, 119), "M": (18, 47, 31, 48), "Q": (34, 24, 34, 25), "H": (20, 15, 61, 16)},
}


def _deinterleave_qr_bits(bits: list[int], ver: int, ec_level: str) -> list[int]:
    """De-interleave multi-block QR data codewords back into linear payload bits."""
    spec = _QR_DATA_BLOCKS.get(ver, {}).get(ec_level)
    if not spec:
        return bits
    b1, d1, b2, d2 = spec
    total_blocks = b1 + b2
    if total_blocks <= 1:
        return bits

    total_data_cw = b1 * d1 + b2 * d2
    n_bytes = len(bits) // 8
    if n_bytes < total_data_cw:
        return bits

    raw_bytes = [0] * n_bytes
    for i in range(n_bytes):
        val = 0
        base = i * 8
        for j in range(8):
            val = (val << 1) | bits[base + j]
        raw_bytes[i] = val

    blocks: list[list[int]] = [[] for _ in range(total_blocks)]
    idx = 0
    for _ in range(d1):
        for blk in range(total_blocks):
            blocks[blk].append(raw_bytes[idx])
            idx += 1
    if d2 > d1:
        for blk in range(b1, total_blocks):
            blocks[blk].append(raw_bytes[idx])
            idx += 1

    out_bits: list[int] = []
    for blk_bytes in blocks:
        for byte_val in blk_bytes:
            for sh in range(7, -1, -1):
                out_bits.append((byte_val >> sh) & 1)
    return out_bits


def _decode_qr_matrix(mat: list[list[int]]) -> str | None:
    """Decode standard QR bitstream (ECC ignored for clean vector SVG) for numeric/alphanumeric/byte."""
    n = len(mat)
    if n < 21 or (n - 21) % 4 != 0:
        return None
    # Read 15-bit format info around top-left finder (row 8 / col 8)
    fmt_bits = []
    for c in range(6):
        fmt_bits.append(mat[8][c])
    fmt_bits.append(mat[8][7])
    fmt_bits.append(mat[8][8])
    fmt_bits.append(mat[7][8])
    for r in range(5, -1, -1):
        fmt_bits.append(mat[r][8])
    fmt_val = 0
    for b in fmt_bits:
        fmt_val = (fmt_val << 1) | b
    fmt_val ^= 0x5412  # XOR mask 101010000010010
    ec_bits = (fmt_val >> 13) & 0x3
    ec_level = {1: "L", 0: "M", 3: "Q", 2: "H"}.get(ec_bits, "L")
    mask_id = (fmt_val >> 10) & 0x7

    ver = (n - 21) // 4 + 1
    align_centers: list[int] = []
    if ver >= 2:
        num_align = ver // 7 + 2
        last_c = n - 7
        if num_align == 2:
            align_centers = [6, last_c]
        else:
            step = (last_c - 6 + num_align - 2) // (num_align - 1)
            if step % 2 == 1:
                step += 1
            align_centers = [6] + [last_c - step * i for i in range(num_align - 2, -1, -1)]

    # Function pattern mask (versions 1..40: 3 finders + timing + alignment patterns + version info)
    def is_func(r: int, c: int) -> bool:
        if r <= 8 and c <= 8:
            return True
        if r <= 8 and c >= n - 8:
            return True
        if r >= n - 8 and c <= 8:
            return True
        if r == 6 or c == 6:
            return True
        if ver >= 7 and ((r < 6 and n - 11 <= c <= n - 9) or (c < 6 and n - 11 <= r <= n - 9)):
            return True
        for ar in align_centers:
            for ac in align_centers:
                if (ar == 6 and ac == 6) or (ar == 6 and ac == n - 7) or (ar == n - 7 and ac == 6):
                    continue
                if abs(r - ar) <= 2 and abs(c - ac) <= 2:
                    return True
        return False

    bits: list[int] = []
    col = n - 1
    up = True
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(n - 1, -1, -1) if up else range(n)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not is_func(r, c):
                    bits.append(_unmask_qr_bit(mask_id, r, c, mat[r][c]))
        up = not up
        col -= 2

    if len(bits) < 16:
        return None

    ver = (n - 21) // 4 + 1
    bits = _deinterleave_qr_bits(bits, ver, ec_level)

    def read_int(pos: int, k: int) -> tuple[int, int]:
        v = 0
        for i in range(k):
            v = (v << 1) | bits[pos + i]
        return v, pos + k

    mode, pos = read_int(0, 4)
    if mode == 4:  # Byte mode
        cc_bits = 8 if ver <= 9 else 16
        if pos + cc_bits > len(bits):
            return None
        count, pos = read_int(pos, cc_bits)
        if pos + count * 8 > len(bits):
            return None
        raw = bytearray()
        for _ in range(count):
            b, pos = read_int(pos, 8)
            raw.append(b)
        return raw.decode("utf-8", errors="replace")
    if mode == 2:  # Alphanumeric
        cc_bits = 9 if ver <= 9 else 11
        if pos + cc_bits > len(bits):
            return None
        count, pos = read_int(pos, cc_bits)
        out: list[str] = []
        while count >= 2 and pos + 11 <= len(bits):
            val, pos = read_int(pos, 11)
            out.append(_QR_ALPHANUM[val // 45] + _QR_ALPHANUM[val % 45])
            count -= 2
        if count == 1 and pos + 6 <= len(bits):
            val, pos = read_int(pos, 6)
            if val < len(_QR_ALPHANUM):
                out.append(_QR_ALPHANUM[val])
        return "".join(out)
    if mode == 1:  # Numeric
        cc_bits = 10 if ver <= 9 else 12
        if pos + cc_bits > len(bits):
            return None
        count, pos = read_int(pos, cc_bits)
        out = []
        while count >= 3 and pos + 10 <= len(bits):
            val, pos = read_int(pos, 10)
            out.append(f"{val:03d}")
            count -= 3
        if count == 2 and pos + 7 <= len(bits):
            val, pos = read_int(pos, 7)
            out.append(f"{val:02d}")
        elif count == 1 and pos + 4 <= len(bits):
            val, pos = read_int(pos, 4)
            out.append(str(val))
        return "".join(out)
    return None


def _detect_qr_codes(shapes: list[SVGShapeNode]) -> list[dict[str, Any]]:
    """Detect QR finder patterns (3 concentric squares) and sample exact module grid via point_in_path."""
    # Collect square candidates (including subpaths of compound dark paths & individual square shapes)
    squares: list[tuple[BBox, str]] = []
    dark_shapes = [s for s in shapes if s.bbox is not None and _is_dark(s)]
    for s in dark_shapes:
        if len(s.world_path.subpaths) == 1 and s.shape.kind == "square":
            squares.append((s.bbox, s.node_id))  # type: ignore[arg-type]
        elif len(s.world_path.subpaths) > 1:
            for sp in s.world_path.subpaths:
                bb = subpath_bbox(sp)
                if bb and bb.width > 1.0 and abs(bb.width - bb.height) <= 0.08 * max(bb.width, bb.height):
                    squares.append((bb, s.node_id))

    # A QR finder has concentric 7u outer & 3u core dark squares (~2.33x ratio, centers within 0.25u)
    finders: list[tuple[BBox, float]] = []
    for bb_out, _ in squares:
        for bb_in, _ in squares:
            if bb_out.width <= bb_in.width * 1.5:
                continue
            ratio = bb_out.width / bb_in.width
            if 2.0 <= ratio <= 2.7:
                dist = bb_out.center.distance_to(bb_in.center)
                if dist <= 0.1 * bb_out.width:
                    finders.append((bb_out, bb_out.width / 7.0))
                    break

    # Deduplicate overlapping finder hits
    uniq: list[tuple[BBox, float]] = []
    for fbb, m in finders:
        if not any(fbb.center.distance_to(ubb.center) < 0.5 * fbb.width for ubb, _ in uniq):
            uniq.append((fbb, m))

    # Fallback for naive per-module <rect> QR SVGs (no merged 7u/3u finder paths)
    if len(uniq) < 3 and len(squares) >= 33:
        buckets: dict[float, list[BBox]] = {}
        for bb, _ in squares:
            placed = False
            for k, lst in buckets.items():
                if abs(bb.width - k) <= 0.1 * k:
                    lst.append(bb)
                    placed = True
                    break
            if not placed:
                buckets[bb.width] = [bb]
        best_bucket = max(buckets.values(), key=len)
        if len(best_bucket) >= 33:
            m_mod = sum(b.width for b in best_bucket) / len(best_bucket)
            x0_min = min(b.min_x for b in best_bucket)
            y0_min = min(b.min_y for b in best_bucket)
            occ = {
                (int(round((b.min_y - y0_min) / m_mod)), int(round((b.min_x - x0_min) / m_mod)))
                for b in best_bucket
            }
            for r0, c0 in sorted(occ):
                if (r0 + 6, c0 + 6) not in occ or (r0 + 3, c0 + 3) not in occ or (r0 + 1, c0 + 1) in occ:
                    continue
                ok = True
                for dr in range(7):
                    for dc in range(7):
                        want = (dr in (0, 6) or dc in (0, 6)) or (2 <= dr <= 4 and 2 <= dc <= 4)
                        if ((r0 + dr, c0 + dc) in occ) != want:
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    fbb = BBox(
                        x0_min + c0 * m_mod,
                        y0_min + r0 * m_mod,
                        x0_min + (c0 + 7) * m_mod,
                        y0_min + (r0 + 7) * m_mod,
                    )
                    if not any(fbb.center.distance_to(ubb.center) < 0.5 * fbb.width for ubb, _ in uniq):
                        uniq.append((fbb, m_mod))

    if len(uniq) < 3:
        return []

    # Check triples forming an axis-aligned L (TL, TR, BL) with matching module size m
    hits: list[dict[str, Any]] = []
    used: set[int] = set()
    for i in range(len(uniq)):
        if i in used:
            continue
        for j in range(len(uniq)):
            if j == i or j in used:
                continue
            for k in range(len(uniq)):
                if k in (i, j) or k in used:
                    continue
                b_tl, m_tl = uniq[i]
                b_tr, m_tr = uniq[j]
                b_bl, m_bl = uniq[k]
                m_avg = (m_tl + m_tr + m_bl) / 3.0
                if max(abs(m_tl - m_avg), abs(m_tr - m_avg), abs(m_bl - m_avg)) > 0.15 * m_avg:
                    continue
                # TL -> TR horizontal, TL -> BL vertical, equal span
                if (
                    abs(b_tl.min_y - b_tr.min_y) <= 0.5 * m_avg
                    and abs(b_tl.min_x - b_bl.min_x) <= 0.5 * m_avg
                    and b_tr.min_x > b_tl.max_x
                    and b_bl.min_y > b_tl.max_y
                ):
                    span_x = b_tr.max_x - b_tl.min_x
                    span_y = b_bl.max_y - b_tl.min_y
                    if abs(span_x - span_y) > 1.5 * m_avg:
                        continue
                    n_mod = int(round(span_x / m_avg))
                    if n_mod < 21 or (n_mod - 21) % 4 != 0:
                        continue
                    x0, y0 = b_tl.min_x, b_tl.min_y
                    mod_w = span_x / n_mod
                    mod_h = span_y / n_mod
                    qr_bb = BBox(x0 - 1.0, y0 - 1.0, x0 + span_x + 1.0, y0 + span_y + 1.0)
                    cand_shapes = [s for s in dark_shapes if s.bbox is not None and s.bbox.overlaps(qr_bb)]
                    mat: list[list[int]] = []
                    for r in range(n_mod):
                        row: list[int] = []
                        py = y0 + (r + 0.5) * mod_h
                        for c in range(n_mod):
                            px = x0 + (c + 0.5) * mod_w
                            pt = Point(px, py)
                            dark = 0
                            for cs in cand_shapes:
                                if cs.bbox.contains_point(pt) and point_in_path(pt, cs.world_path):  # type: ignore[union-attr]
                                    dark = 1
                                    break
                            row.append(dark)
                        mat.append(row)
                    decoded = _decode_qr_matrix(mat)
                    used.update({i, j, k})
                    hits.append(
                        {
                            "barcode_type": "qr_code",
                            "version": (n_mod - 21) // 4 + 1,
                            "grid_size": n_mod,
                            "decoded_text": decoded,
                            "confidence": 0.98 if decoded is not None else 0.85,
                            "matrix": ["".join(str(b) for b in row) for row in mat],
                            "shape_ids": [cs.node_id for cs in cand_shapes],
                            "bbox": BBox(x0, y0, x0 + span_x, y0 + span_y).to_dict(),
                        }
                    )
                    break
            if i in used:
                break
    return hits


@register_recognizer(
    "barcodes",
    "Detect and decode 1D bar arrays (including Code 39) and 2D QR codes purely from SVG geometry.",
)
def recognize_barcodes(
    doc: SVGDocument,
    *,
    target_ids: list[str] | None = None,
    **_kwargs: Any,
) -> list[dict[str, Any]]:
    shapes = filter_shapes(doc, target_ids)
    return _detect_qr_codes(shapes) + _detect_1d_barcodes(shapes)
