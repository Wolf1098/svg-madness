"""Tests for Inkscape/Potrace auto-traced SVG cleanup, hole-aware splitting, and traced-shape recognition."""

import json
import math
import unittest

from svg_madness.cleanup import despeckle_path, simplify_path, smooth_path, split_compound_path_with_holes
from svg_madness.editor import SVGEditor
from svg_madness.geometry import path_area
from svg_madness.mcp_server import handle_rpc_request
from svg_madness.parser import parse_svg
from svg_madness.path import SVGPath
from svg_madness.shapes import classify_path


class TestTracedInkscape(unittest.TestCase):
    def test_inkscape_traced_compound_cleanup_and_split(self) -> None:
        # Simulate an Inkscape Trace Bitmap SVG:
        # - <g> layer with transform
        # - 1 giant compound <path> containing:
        #   1) A ring (outer square [10..90] + inner hole [30..70])
        #   2) A separate noisy polygon island at [120..180] with extra collinear points
        #   3) Two tiny 1x1 dust speckles
        traced_d = (
            "m 10 10 h 80 v 80 h -80 z "
            "m 20 20 v 40 h 40 v -40 z "
            "M 120 20 L 140 20.1 L 160 20 L 180 20 L 180 80 L 120 80 Z "
            "M 5 5 h 1 v 1 h -1 z "
            "M 190 190 h 0.8 v 0.8 h -0.8 z"
        )
        svg = f"""
        <svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
             width="200mm" height="200mm" viewBox="0 0 200 200">
          <g id="layer1" inkscape:groupmode="layer" transform="translate(10, 5)">
            <path id="traced_blob" style="fill:#000000" d="{traced_d}"/>
          </g>
        </svg>
        """
        resp = handle_rpc_request(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "svg_clean_traced",
                    "arguments": {
                        "svg": svg,
                        "flatten": True,
                        "despeckle_min_area": 4.0,
                        "simplify_tolerance": 0.5,
                        "split_compound": True,
                    },
                },
            }
        )
        assert resp is not None
        payload = json.loads(resp["result"]["content"][0]["text"])
        shapes = payload["report"]["shapes"]

        # Speckles dropped, remaining 2 islands split cleanly (ring stays 1 hollow_rectangle, 60x60 island simplifies to square!)
        self.assertEqual(len(shapes), 2)
        kinds = {s["shape"]["kind"] for s in shapes}
        self.assertEqual(kinds, {"hollow_rectangle", "square"})

        # Verify world coords reflect flattened layer transform (+10, +5)
        rect_shape = next(s for s in shapes if s["shape"]["kind"] == "square")
        self.assertAlmostEqual(rect_shape["bbox"]["min_x"], 130.0, places=2)
        self.assertAlmostEqual(rect_shape["bbox"]["min_y"], 25.0, places=2)

    def test_traced_jittery_circle_recognition(self) -> None:
        # 16-point polygon/curve with slight +-1.5% radial tracing jitter around r=40
        pts = []
        for i in range(16):
            ang = 2.0 * math.pi * i / 16.0
            r = 40.0 * (1.0 + (0.015 if i % 2 == 0 else -0.015))
            pts.append((100.0 + r * math.cos(ang), 100.0 + r * math.sin(ang)))
        d = "M " + " L ".join(f"{x:.3f} {y:.3f}" for x, y in pts) + " Z"
        # Convert straight segments to cubic curves to simulate Potrace output
        c_parts = [f"M {pts[0][0]:.3f} {pts[0][1]:.3f}"]
        for i in range(16):
            p0 = pts[i]
            p3 = pts[(i + 1) % 16]
            c1 = (p0[0] + (p3[0] - p0[0]) / 3.0, p0[1] + (p3[1] - p0[1]) / 3.0)
            c2 = (p0[0] + 2.0 * (p3[0] - p0[0]) / 3.0, p0[1] + 2.0 * (p3[1] - p0[1]) / 3.0)
            c_parts.append(f"C {c1[0]:.3f} {c1[1]:.3f} {c2[0]:.3f} {c2[1]:.3f} {p3[0]:.3f} {p3[1]:.3f}")
        c_parts.append("Z")
        cls = classify_path(SVGPath.from_d(" ".join(c_parts)))
        self.assertEqual(cls.kind, "circle")
        self.assertEqual(cls.properties["representation"], "traced_approximation")
        self.assertAlmostEqual(cls.properties["radius"], 40.0, delta=1.5)

    def test_schneider_smooth_curve_compression_and_corner_preservation(self) -> None:
        # Dense 64-segment noisy circle -> compresses down to <= 12 smooth segments while keeping area & circle shape
        pts = []
        for i in range(64):
            ang = 2.0 * math.pi * i / 64.0
            r = 50.0 + (0.35 if i % 2 == 0 else -0.35)
            pts.append((100.0 + r * math.cos(ang), 100.0 + r * math.sin(ang)))
        d = "M " + " L ".join(f"{x:.3f} {y:.3f}" for x, y in pts) + " Z"
        dense = SVGPath.from_d(d)
        self.assertEqual(len(dense.segments), 64)

        smoothed = smooth_path(dense, tolerance=0.8)
        self.assertLessEqual(len(smoothed.segments), 12)
        self.assertAlmostEqual(path_area(smoothed), math.pi * 50.0 * 50.0, delta=120.0)
        cls = classify_path(smoothed)
        self.assertEqual(cls.kind, "circle")

        # D-shape (straight vertical spine + semicircle arc discretized into 24 points):
        # Schneider fitter should preserve the 2 sharp 90-deg corners AND compress the curved belly!
        d_pts = [(20.0, 20.0), (20.0, 60.0), (20.0, 120.0)]
        for i in range(1, 20):
            ang = math.pi / 2.0 - math.pi * (i / 20.0)
            d_pts.append((20.0 + 50.0 * math.cos(ang), 70.0 + 50.0 * math.sin(ang)))
        d_shape = SVGPath.from_d("M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in d_pts) + " Z")
        smoothed_d = smooth_path(d_shape, tolerance=0.6, corner_angle_deg=35.0)
        self.assertLessEqual(len(smoothed_d.segments), 6)

    def test_traced_ellipse_rect_and_triangle_recognition(self) -> None:
        # 1) Traced jittery ellipse (rx=60, ry=30, rotated 25 deg)
        phi = math.radians(25.0)
        e_pts = []
        for i in range(24):
            t = 2.0 * math.pi * i / 24.0
            jitter = 1.0 + (0.015 if i % 2 == 0 else -0.015)
            lx, ly = 60.0 * jitter * math.cos(t), 30.0 * jitter * math.sin(t)
            e_pts.append((
                100.0 + lx * math.cos(phi) - ly * math.sin(phi),
                100.0 + lx * math.sin(phi) + ly * math.cos(phi),
            ))
        e_d = "M " + " ".join(f"{x:.2f} {y:.2f}" for x, y in e_pts) + " C "
        # Make it a closed cubic curve path (simulate Potrace output)
        e_cubics = [f"M {e_pts[0][0]:.2f} {e_pts[0][1]:.2f}"]
        for i in range(24):
            p0, p3 = e_pts[i], e_pts[(i + 1) % 24]
            e_cubics.append(f"C {p0[0]:.2f} {p0[1]:.2f} {p3[0]:.2f} {p3[1]:.2f} {p3[0]:.2f} {p3[1]:.2f}")
        e_cubics.append("Z")
        e_cls = classify_path(SVGPath.from_d(" ".join(e_cubics)))
        self.assertEqual(e_cls.kind, "ellipse")
        self.assertEqual(e_cls.properties["representation"], "traced_approximation")

        # 2) Traced slightly rounded/noisy rectangle via cubics
        r_pts = [(10, 10), (50, 10.4), (110, 10), (110.3, 40), (110, 70), (50, 69.6), (10, 70), (9.8, 40)]
        r_cubics = [f"M {r_pts[0][0]} {r_pts[0][1]}"]
        for i in range(len(r_pts)):
            p0, p3 = r_pts[i], r_pts[(i + 1) % len(r_pts)]
            r_cubics.append(f"C {p0[0]} {p0[1]} {p3[0]} {p3[1]} {p3[0]} {p3[1]}")
        r_cubics.append("Z")
        r_cls = classify_path(SVGPath.from_d(" ".join(r_cubics)))
        self.assertEqual(r_cls.kind, "rectangle")
        self.assertEqual(r_cls.properties["representation"], "traced_approximation")

        # 3) Traced noisy triangle via cubics
        t_pts = [(20, 100), (60, 60), (100, 20), (120, 60), (140, 100), (80, 100.5)]
        t_cubics = [f"M {t_pts[0][0]} {t_pts[0][1]}"]
        for i in range(len(t_pts)):
            p0, p3 = t_pts[i], t_pts[(i + 1) % len(t_pts)]
            t_cubics.append(f"C {p0[0]} {p0[1]} {p3[0]} {p3[1]} {p3[0]} {p3[1]}")
        t_cubics.append("Z")
        t_cls = classify_path(SVGPath.from_d(" ".join(t_cubics)))
        self.assertEqual(t_cls.kind, "triangle")
        self.assertEqual(t_cls.properties["representation"], "traced_approximation")

    def test_aa_fringe_sliver_removal_and_validation(self) -> None:
        # Long thin 1px x 200px anti-alias halo strip (area=200 -> survives min_area=4, caught by min_thickness=2.0)
        # alongside a real 40x40 square (thickness = 2*1600/160 = 20.0)
        d = "M 0 0 H 200 V 1 H 0 Z M 20 20 H 60 V 60 H 20 Z"
        cleaned, removed = despeckle_path(SVGPath.from_d(d), min_area=4.0, min_length=4.0, min_thickness=2.0)
        self.assertEqual(removed, 1)
        self.assertEqual(len(cleaned.subpaths), 1)
        self.assertEqual(classify_path(cleaned).kind, "square")

        svg = '<svg xmlns="http://www.w3.org/2000/svg"><rect id="halo" x="0" y="0" width="200" height="1"/></svg>'
        resp = handle_rpc_request(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {"name": "svg_validate_geometry", "arguments": {"svg": svg}},
            }
        )
        assert resp is not None
        payload = json.loads(resp["result"]["content"][0]["text"])
        self.assertEqual(payload["issues"][0]["issue"], "thin_sliver_or_aa_fringe")

    def test_smooth_and_despeckle_with_unided_rects_and_paths(self) -> None:
        # Regression test: mixed un-ID'd <rect>, <line>, and <path> elements must not shift indices during global smooth/despeckle
        svg = """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">
          <g>
            <rect x="10" y="10" width="30" height="20"/>
            <rect x="50" y="10" width="30" height="20"/>
            <line x1="10" y1="50" x2="80" y2="50"/>
            <path d="M 100 100 L 120 100.2 L 140 100 L 140 140 L 100 140 Z M 5 5 h 1 v 1 h -1 z"/>
          </g>
        </svg>
        """
        ed = SVGEditor(svg)
        ed.despeckle(min_area=4.0, min_length=4.0)
        ed.smooth(tolerance=0.75)
        self.assertEqual(len(ed.doc.shapes), 4)
        self.assertEqual(ed.doc.shapes[0].tag, "rect")
        self.assertEqual(ed.doc.shapes[1].tag, "rect")
        self.assertEqual(ed.doc.shapes[2].tag, "line")


if __name__ == "__main__":
    unittest.main()
