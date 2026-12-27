import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from svg_madness import parse_svg, register_recognizer, run_recognizers
from svg_madness.mcp_server import handle_rpc_request


class TestRecognizers(unittest.TestCase):
    def test_symbols_arrow_chevron_cross_and_star(self) -> None:
        svg = """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 120">
          <polygon id="arr_right" points="10,25 35,25 35,15 55,30 35,45 35,35 10,35"/>
          <polygon id="chev_down" points="80,15 95,30 110,15 110,25 95,40 80,25"/>
          <polygon id="plus_icon" points="140,10 150,10 150,25 165,25 165,35 150,35 150,50 140,50 140,35 125,35 125,25 140,25"/>
        </svg>
        """
        doc = parse_svg(svg)
        res = run_recognizers(doc, modes=["symbols"])
        by_id = {d["shape_ids"][0]: d for d in res["detections"]}
        self.assertEqual(by_id["arr_right"]["symbol"], "arrow")
        self.assertAlmostEqual(by_id["arr_right"]["angle_deg"], 0.0, delta=2.0)
        self.assertEqual(by_id["chev_down"]["symbol"], "chevron")
        self.assertAlmostEqual(by_id["chev_down"]["angle_deg"], 90.0, delta=2.0)
        self.assertEqual(by_id["plus_icon"]["symbol"], "cross_plus")

    def test_barcodes_code39_and_qr_grid(self) -> None:
        # Build a valid Code 39 barcode for "*A*" (* = nwnnwnwnn, A = wnwnnwnnw? A = wnnnnwnnw)
        code39_map = {
            "*": "nwnnwnwnn",
            "A": "wnnnnwnnw",
        }
        pattern = code39_map["*"] + "n" + code39_map["A"] + "n" + code39_map["*"]
        x = 10.0
        rects = []
        for idx, ch in enumerate(pattern):
            w = 6.0 if ch == "w" else 2.0
            if idx % 2 == 0:
                rects.append(f'<rect x="{x:.1f}" y="10" width="{w:.1f}" height="40" fill="#000"/>')
            x += w
        svg_1d = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 60">{"".join(rects)}</svg>'
        doc_1d = parse_svg(svg_1d)
        res_1d = run_recognizers(doc_1d, modes=["barcodes"])
        self.assertEqual(len(res_1d["detections"]), 1)
        self.assertEqual(res_1d["detections"][0]["barcode_type"], "code39")
        self.assertEqual(res_1d["detections"][0]["decoded_text"], "A")

        # Build a 21x21 Version-1 QR code with 3 finder patterns + Byte mode "HI" (mask 0: fmt 0x5412 ^ 0x5412 -> 0)
        m = 4.0
        N = 21
        grid = [[0] * N for _ in range(N)]

        def draw_finder(r0: int, c0: int) -> None:
            for r in range(7):
                for c in range(7):
                    on = (r in (0, 6) or c in (0, 6)) or (2 <= r <= 4 and 2 <= c <= 4)
                    grid[r0 + r][c0 + c] = 1 if on else 0

        draw_finder(0, 0)
        draw_finder(0, N - 7)
        draw_finder(N - 7, 0)
        # Format bits for mask=0 (0x5412 so XOR 0x5412 -> mask_id=0)
        fmt_coords = [(8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8), (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8)]
        for i, (fr, fc) in enumerate(fmt_coords):
            grid[fr][fc] = (0x5412 >> (14 - i)) & 1
        # Encode Byte mode (0100), len=2 (00000010), 'H'=0x48, 'I'=0x49
        payload_bits = [0, 1, 0, 0] + [0, 0, 0, 0, 0, 0, 1, 0] + [int(b) for ch in b"HI" for b in f"{ch:08b}"]

        def is_func(r: int, c: int) -> bool:
            return (r <= 8 and c <= 8) or (r <= 8 and c >= N - 8) or (r >= N - 8 and c <= 8) or r == 6 or c == 6

        bi = 0
        col = N - 1
        up = True
        while col > 0 and bi < len(payload_bits):
            if col == 6:
                col -= 1
            for r in (range(N - 1, -1, -1) if up else range(N)):
                for dc in (0, -1):
                    c = col + dc
                    if not is_func(r, c) and bi < len(payload_bits):
                        bit = payload_bits[bi] ^ (1 if (r + c) % 2 == 0 else 0)
                        grid[r][c] = bit
                        bi += 1
            up = not up
            col -= 2

        # Emit clean SVG modules + 3 nested finder squares so finder detector locks onto exact 7:3 ratios
        qr_els = []
        for r0, c0 in ((0, 0), (0, N - 7), (N - 7, 0)):
            x0, y0 = c0 * m, r0 * m
            # Outer 7x7 hollow frame + 3x3 inner core
            qr_els.append(
                f'<path d="M {x0} {y0} H {x0+7*m} V {y0+7*m} H {x0} Z M {x0+m} {y0+m} V {y0+6*m} H {x0+6*m} V {y0+m} Z" fill="#000"/>'
            )
            qr_els.append(f'<rect x="{x0+2*m}" y="{y0+2*m}" width="{3*m}" height="{3*m}" fill="#000"/>')
        fmt_set = set(fmt_coords)
        for r in range(N):
            for c in range(N):
                if (not is_func(r, c) or (r, c) in fmt_set) and grid[r][c] == 1:
                    qr_els.append(f'<rect x="{c*m}" y="{r*m}" width="{m}" height="{m}" fill="#000"/>')

        svg_qr = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">{"".join(qr_els)}</svg>'
        doc_qr = parse_svg(svg_qr)
        res_qr = run_recognizers(doc_qr, modes=["barcodes"])
        self.assertEqual(len(res_qr["detections"]), 1)
        qr_hit = res_qr["detections"][0]
        self.assertEqual(qr_hit["barcode_type"], "qr_code")
        self.assertEqual(qr_hit["grid_size"], 21)
        self.assertEqual(qr_hit["decoded_text"], "HI")

    def test_qr_per_module_rects_and_version_7(self) -> None:
        # 1. Version 7 (45x45) QR with per-module <rect>s (no merged finder paths), 6 alignment patterns, and version-info blocks
        N = 45
        m = 4.0
        grid = [[0] * N for _ in range(N)]

        def draw_finder(r0: int, c0: int) -> None:
            for r in range(7):
                for c in range(7):
                    grid[r0 + r][c0 + c] = 1 if ((r in (0, 6) or c in (0, 6)) or (2 <= r <= 4 and 2 <= c <= 4)) else 0

        draw_finder(0, 0)
        draw_finder(0, N - 7)
        draw_finder(N - 7, 0)
        align_centers = (6, 22, 38)

        def is_func(r: int, c: int) -> bool:
            if (r <= 8 and c <= 8) or (r <= 8 and c >= N - 8) or (r >= N - 8 and c <= 8) or r == 6 or c == 6:
                return True
            if (r < 6 and N - 11 <= c <= N - 9) or (c < 6 and N - 11 <= r <= N - 9):
                return True
            for ar in align_centers:
                for ac in align_centers:
                    if (ar == 6 and ac == 6) or (ar == 6 and ac == 38) or (ar == 38 and ac == 6):
                        continue
                    if abs(r - ar) <= 2 and abs(c - ac) <= 2:
                        return True
            return False

        fmt_coords = [(8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8), (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8)]
        # EC=L (01), Mask=0 (000) -> 01000... XOR 0x5412 -> raw format = 0x7412? Wait:
        # Format bits before XOR: (0b01 << 13) | (0b000 << 10) = 0x2000; 0x2000 ^ 0x5412 = 0x7412
        for i, (fr, fc) in enumerate(fmt_coords):
            grid[fr][fc] = (0x7412 >> (14 - i)) & 1

        # Build full 156 data bytes (2 interleaved blocks of 78 bytes for Version 7-L)
        msg = b"ZXING_V7_INTERLEAVED_OK"
        raw_bits = [0, 1, 0, 0] + [int(b) for b in f"{len(msg):08b}"] + [int(b) for ch in msg for b in f"{ch:08b}"]
        while len(raw_bits) < 156 * 8:
            raw_bits.append(0)
        lin_bytes = [int("".join(str(raw_bits[i * 8 + j]) for j in range(8)), 2) for i in range(156)]
        b0, b1 = lin_bytes[:78], lin_bytes[78:]
        interleaved_bytes = [x for pair in zip(b0, b1) for x in pair]
        payload_bits = [(bv >> sh) & 1 for bv in interleaved_bytes for sh in range(7, -1, -1)]
        bi = 0
        col = N - 1
        up = True
        while col > 0 and bi < len(payload_bits):
            if col == 6:
                col -= 1
            for r in (range(N - 1, -1, -1) if up else range(N)):
                for dc in (0, -1):
                    c = col + dc
                    if not is_func(r, c) and bi < len(payload_bits):
                        grid[r][c] = payload_bits[bi] ^ (1 if (r + c) % 2 == 0 else 0)
                        bi += 1
            up = not up
            col -= 2

        # Emit strictly 1x1 <rect>s for EVERY dark module (including finders)
        rects = [
            f'<rect x="{c*m}" y="{r*m}" width="{m}" height="{m}" fill="#000"/>'
            for r in range(N) for c in range(N) if grid[r][c] == 1
        ]
        svg_v7 = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {N*m} {N*m}">{"".join(rects)}</svg>'
        res = run_recognizers(parse_svg(svg_v7), modes=["barcodes"])
        self.assertEqual(len(res["detections"]), 1)
        hit = res["detections"][0]
        self.assertEqual(hit["version"], 7)
        self.assertEqual(hit["grid_size"], 45)
        self.assertEqual(hit["decoded_text"], "ZXING_V7_INTERLEAVED_OK")

    def test_connectors_flowchart_graph(self) -> None:
        svg = """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 100">
          <rect id="n1" x="10" y="20" width="60" height="40" fill="none" stroke="#000"/>
          <rect id="n2" x="150" y="20" width="60" height="40" fill="none" stroke="#000"/>
          <line id="e1" x1="70" y1="40" x2="142" y2="40" stroke="#000"/>
          <polygon id="ah1" points="140,34 150,40 140,46"/>
        </svg>
        """
        doc = parse_svg(svg)
        res = run_recognizers(doc, modes=["connectors"])
        self.assertEqual(len(res["detections"]), 1)
        g = res["detections"][0]
        self.assertEqual(g["node_count"], 2)
        self.assertEqual(g["edge_count"], 1)
        edge = g["edges"][0]
        self.assertEqual(edge["from_id"], "n1")
        self.assertEqual(edge["to_id"], "n2")
        self.assertTrue(edge["directed"])

    def test_glyphs_outlined_text_and_mcp_dispatch(self) -> None:
        # Construct crisp outlined "HI" from paths without <text>
        svg = """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100">
          <path id="g_H" d="M 10 20 H 18 V 36 H 32 V 20 H 40 V 60 H 32 V 44 H 18 V 60 H 10 Z" fill="#000"/>
          <path id="g_I" d="M 52 20 H 72 V 28 H 66 V 52 H 72 V 60 H 52 V 52 H 58 V 28 H 52 Z" fill="#000"/>
        </svg>
        """
        doc = parse_svg(svg)
        res = run_recognizers(doc, modes=["glyphs"])
        self.assertEqual(len(res["detections"]), 1)
        self.assertEqual(res["detections"][0]["text"], "HI")

        # Also test MCP svg_recognize + custom recognizer registration
        @register_recognizer("custom_test", "Custom test recognizer")
        def _custom(d, **_kw):
            return [{"label": "ok", "count": len(d.shapes)}]

        rpc_resp = handle_rpc_request(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {"name": "svg_recognize", "arguments": {"svg": svg, "modes": ["glyphs", "custom_test"]}},
            }
        )
        assert rpc_resp is not None
        payload = json.loads(rpc_resp["result"]["content"][0]["text"])
        self.assertEqual(payload["counts_by_mode"]["glyphs"], 1)
        self.assertEqual(payload["counts_by_mode"]["custom_test"], 1)

    def test_fractals_koch_spiral_and_wave(self) -> None:
        import math

        # 1. Koch snowflake (depth 3 -> 192 edges)
        def koch_pts(p1, p2, depth):
            if depth == 0:
                return [p1]
            dx, dy = (p2[0] - p1[0]) / 3.0, (p2[1] - p1[1]) / 3.0
            a = (p1[0] + dx, p1[1] + dy)
            b = (p1[0] + 2 * dx, p1[1] + 2 * dy)
            # Equilateral peak rotated -60 deg
            c = (
                a[0] + dx * 0.5 - dy * math.sqrt(3) * 0.5,
                a[1] + dx * math.sqrt(3) * 0.5 + dy * 0.5,
            )
            return (
                koch_pts(p1, a, depth - 1)
                + koch_pts(a, c, depth - 1)
                + koch_pts(c, b, depth - 1)
                + koch_pts(b, p2, depth - 1)
            )

        tri = [(50.0, 20.0), (150.0, 20.0), (100.0, 20.0 + 50.0 * math.sqrt(3))]
        kpts = koch_pts(tri[0], tri[1], 3) + koch_pts(tri[1], tri[2], 3) + koch_pts(tri[2], tri[0], 3)
        koch_d = "M " + " L ".join(f"{x:.3f} {y:.3f}" for x, y in kpts) + " Z"

        # 2. Archimedean spiral (3 turns)
        sp_pts = []
        for i in range(90):
            th = i * (6.0 * math.pi / 89.0)
            r = 4.0 + 3.0 * th
            sp_pts.append((300.0 + r * math.cos(th), 100.0 + r * math.sin(th)))
        spiral_d = "M " + " L ".join(f"{x:.3f} {y:.3f}" for x, y in sp_pts)

        # 3. Sine wave (4 cycles)
        wave_pts = []
        for i in range(81):
            x = 20.0 + i * 3.0
            y = 260.0 + 20.0 * math.sin(i * (8.0 * math.pi / 80.0))
            wave_pts.append((x, y))
        wave_d = "M " + " L ".join(f"{x:.3f} {y:.3f}" for x, y in wave_pts)

        svg = f"""
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 320">
          <path id="koch" d="{koch_d}" fill="none" stroke="#000"/>
          <path id="spiral" d="{spiral_d}" fill="none" stroke="#00f"/>
          <path id="wave" d="{wave_d}" fill="none" stroke="#0a0"/>
        </svg>
        """
        res = run_recognizers(parse_svg(svg), modes=["fractals"])
        by_id = {d["element_id"]: d for d in res["detections"]}
        self.assertEqual(by_id["koch"]["kind"], "koch_fractal")
        self.assertGreater(by_id["koch"]["fractal_dimension"], 1.15)
        self.assertEqual(by_id["spiral"]["kind"], "archimedean_spiral")
        self.assertGreaterEqual(by_id["spiral"]["turns"], 2.8)
        self.assertEqual(by_id["wave"]["kind"], "sine_wave")
        self.assertGreaterEqual(by_id["wave"]["cycles"], 3.5)

    def test_polytopes_tesseract_and_poincare_disk(self) -> None:
        import math

        # 1. 4D Tesseract (Q4) projected to 2D: 16 vertices, 32 edges
        verts_2d = []
        for bits in range(16):
            x4 = 1.0 if (bits & 1) else -1.0
            y4 = 1.0 if (bits & 2) else -1.0
            z4 = 1.0 if (bits & 4) else -1.0
            w4 = 1.0 if (bits & 8) else -1.0
            # Perspective-style 4D -> 3D -> 2D projection
            s4 = 1.0 / (3.2 - w4)
            x3, y3, z3 = x4 * s4, y4 * s4, z4 * s4
            s3 = 180.0 / (3.0 - z3)
            verts_2d.append((150.0 + x3 * s3 + 0.15 * y3 * s3, 150.0 + y3 * s3 + 0.1 * x3 * s3))

        edge_lines = []
        for i in range(16):
            for bit in (1, 2, 4, 8):
                j = i ^ bit
                if i < j:
                    x1, y1 = verts_2d[i]
                    x2, y2 = verts_2d[j]
                    edge_lines.append(f'<line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" stroke="#000"/>')

        # 2. Poincare disk at (400, 150), R=80, with 3 orthogonal geodesic arcs
        cx, cy, R = 400.0, 150.0, 80.0
        geo_arcs = []
        for th_deg in (0.0, 120.0, 240.0):
            # Chord spanning alpha = 60 deg on disk; orthogonal circle has r_arc = R * tan(alpha/2), d = R / cos(alpha/2)
            a1 = math.radians(th_deg - 30.0)
            a2 = math.radians(th_deg + 30.0)
            p1x, p1y = cx + R * math.cos(a1), cy + R * math.sin(a1)
            p2x, p2y = cx + R * math.cos(a2), cy + R * math.sin(a2)
            r_arc = R * math.tan(math.radians(30.0))
            geo_arcs.append(
                f'<path d="M {p1x:.3f} {p1y:.3f} A {r_arc:.3f} {r_arc:.3f} 0 0 0 {p2x:.3f} {p2y:.3f}" fill="none" stroke="#c00"/>'
            )

        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 300">'
            + "".join(edge_lines)
            + f'<circle id="disk" cx="{cx}" cy="{cy}" r="{R}" fill="none" stroke="#000"/>'
            + "".join(geo_arcs)
            + "</svg>"
        )
        res = run_recognizers(parse_svg(svg), modes=["polytopes"])
        kinds = {d["kind"]: d for d in res["detections"]}
        self.assertIn("tesseract_4d", kinds)
        self.assertEqual(kinds["tesseract_4d"]["dimension"], 4)
        self.assertEqual(kinds["tesseract_4d"]["vertices"], 16)
        self.assertEqual(kinds["tesseract_4d"]["edges"], 32)
        self.assertIn("poincare_disk", kinds)
        self.assertEqual(kinds["poincare_disk"]["geodesic_count"], 3)

    def test_shading_shaders_alpha_and_transparency(self) -> None:
        svg = """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100">
          <defs>
            <linearGradient id="g1">
              <stop offset="0%" stop-color="#00f" stop-opacity="1"/>
              <stop offset="100%" stop-color="#0ff" stop-opacity="0.2"/>
            </linearGradient>
            <filter id="glow">
              <feGaussianBlur stdDeviation="3"/>
            </filter>
          </defs>
          <rect id="grad_box" x="10" y="10" width="40" height="40" fill="url(#g1)"/>
          <circle id="glow_orb" cx="80" cy="30" r="15" fill="rgba(255, 0, 128, 0.5)" filter="url(#glow)" style="mix-blend-mode: screen"/>
          <rect id="hollow" x="120" y="10" width="40" height="40" fill="none" stroke="#fff" stroke-opacity="0.4"/>
        </svg>
        """
        res = run_recognizers(parse_svg(svg), modes=["shading"])
        by_id = {d["element_id"]: d for d in res["detections"]}
        self.assertEqual(by_id["grad_box"]["kind"], "gradient_shader")
        self.assertIn("gradient_alpha_ramp", by_id["grad_box"]["labels"])
        self.assertEqual(by_id["glow_orb"]["kind"], "filter_shader")
        self.assertIn("blend_mode_shader", by_id["glow_orb"]["labels"])
        self.assertEqual(by_id["glow_orb"]["effective_fill_alpha"], 0.5)
        self.assertEqual(by_id["hollow"]["kind"], "alpha_translucent")
        self.assertIn("fill_transparent", by_id["hollow"]["labels"])
        self.assertEqual(by_id["hollow"]["effective_fill_alpha"], 0.0)
        self.assertEqual(by_id["hollow"]["effective_stroke_alpha"], 0.4)

    def test_non_sinusoidal_curves_5d_simplex_orthoplex_and_attached_plane(self) -> None:
        import math

        # 1. Lissajous 3:4, Catenary, Parabola
        liss_d = "M " + " L ".join(
            f"{100 + 80*math.sin(3*t):.2f} {100 + 80*math.sin(4*t + 0.4):.2f}"
            for t in [i * 2 * math.pi / 180 for i in range(181)]
        ) + " Z"
        cat_d = "M " + " L ".join(
            f"{260 + 40*x:.2f} {180 - 30*math.cosh(x):.2f}"
            for x in [-1.5 + 3.0 * i / 60 for i in range(61)]
        )
        parab_d = "M " + " L ".join(
            f"{420 + 40*x:.2f} {160 - 30*x*x:.2f}"
            for x in [-1.5 + 3.0 * i / 60 for i in range(61)]
        )
        svg_curves = f"""
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 240">
          <path id="liss" d="{liss_d}" fill="none" stroke="#000"/>
          <path id="cat" d="{cat_d}" fill="none" stroke="#00f"/>
          <path id="parab" d="{parab_d}" fill="none" stroke="#0a0"/>
        </svg>
        """
        res_c = run_recognizers(parse_svg(svg_curves), modes=["fractals"])
        by_id = {d["element_id"]: d for d in res_c["detections"]}
        self.assertEqual(by_id["liss"]["kind"], "lissajous_curve")
        self.assertEqual(by_id["liss"]["ratio"], "3:4")
        self.assertEqual(by_id["cat"]["kind"], "catenary")
        self.assertEqual(by_id["parab"]["kind"], "parabola")

        # 2. 5D Simplex (K6: 6 vertices, 15 edges) + 5D Orthoplex (10 vertices, 40 edges)
        k6_pts = [(100 + 60 * math.cos(2 * math.pi * i / 6), 100 + 60 * math.sin(2 * math.pi * i / 6)) for i in range(6)]
        k6_lines = [
            f'<line x1="{k6_pts[i][0]:.2f}" y1="{k6_pts[i][1]:.2f}" x2="{k6_pts[j][0]:.2f}" y2="{k6_pts[j][1]:.2f}" stroke="#000"/>'
            for i in range(6) for j in range(i + 1, 6)
        ]
        # 5D orthoplex: 10 vertices = 5 opposite pairs (i, i+5); edges between all pairs except opposite
        o5_pts = [(300 + 70 * math.cos(2 * math.pi * i / 10), 100 + 70 * math.sin(2 * math.pi * i / 10)) for i in range(10)]
        o5_lines = [
            f'<line x1="{o5_pts[i][0]:.2f}" y1="{o5_pts[i][1]:.2f}" x2="{o5_pts[j][0]:.2f}" y2="{o5_pts[j][1]:.2f}" stroke="#000"/>'
            for i in range(10) for j in range(i + 1, 10) if j != i + 5
        ]
        svg_5d = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 220">{"".join(k6_lines + o5_lines)}</svg>'
        res_5d = run_recognizers(parse_svg(svg_5d), modes=["polytopes"])
        kinds_5d = {d["kind"]: d for d in res_5d["detections"]}
        self.assertIn("hexateron_5d", kinds_5d)
        self.assertEqual(kinds_5d["hexateron_5d"]["dimension"], 5)
        self.assertIn("pentacross_5d", kinds_5d)
        self.assertEqual(kinds_5d["pentacross_5d"]["dimension"], 5)

        # 3. 4D Tesseract with an attached external plane wing (2 extra vertices connected to tesseract vertices)
        t_verts = []
        for bits in range(16):
            x4 = 1.0 if (bits & 1) else -1.0
            y4 = 1.0 if (bits & 2) else -1.0
            z4 = 1.0 if (bits & 4) else -1.0
            w4 = 1.0 if (bits & 8) else -1.0
            s4 = 1.0 / (3.2 - w4)
            s3 = 180.0 / (3.0 - z4 * s4)
            t_verts.append((150.0 + x4 * s4 * s3 + 0.15 * y4 * s4 * s3, 150.0 + y4 * s4 * s3 + 0.1 * x4 * s4 * s3))
        t_lines = [
            f'<line x1="{t_verts[i][0]:.2f}" y1="{t_verts[i][1]:.2f}" x2="{t_verts[i ^ b][0]:.2f}" y2="{t_verts[i ^ b][1]:.2f}" stroke="#000"/>'
            for i in range(16) for b in (1, 2, 4, 8) if i < (i ^ b)
        ]
        # Attach a plane quad directly to vertices 0 and 1 of the tesseract
        t_lines.append(f'<line x1="{t_verts[0][0]:.2f}" y1="{t_verts[0][1]:.2f}" x2="340" y2="60" stroke="#f00"/>')
        t_lines.append(f'<line x1="{t_verts[1][0]:.2f}" y1="{t_verts[1][1]:.2f}" x2="340" y2="240" stroke="#f00"/>')
        t_lines.append('<line x1="340" y1="60" x2="340" y2="240" stroke="#f00"/>')
        svg_att = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 300">{"".join(t_lines)}</svg>'
        res_att = run_recognizers(parse_svg(svg_att), modes=["polytopes"])
        kinds_att = {d["kind"]: d for d in res_att["detections"]}
        self.assertIn("tesseract_4d", kinds_att)
        self.assertTrue(kinds_att["tesseract_4d"].get("attached_extra_edges"))


if __name__ == "__main__":
    unittest.main()
