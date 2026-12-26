"""Tests for shape recognition and XML scene parsing with nested transforms."""

import math
import unittest

from svg_madness.parser import parse_svg
from svg_madness.path import SVGPath
from svg_madness.shapes import classify_path


class TestShapesAndParser(unittest.TestCase):
    def test_classify_basic_and_rotated_shapes(self) -> None:
        sq = classify_path(SVGPath.from_d("M 10 10 H 110 V 110 H 10 Z"))
        self.assertEqual(sq.kind, "square")
        self.assertAlmostEqual(sq.properties["side"], 100.0)

        # Collinear split edges should still simplify to a square
        sq_split = classify_path(SVGPath.from_d("M 0 0 L 50 0 L 100 0 V 100 H 0 Z"))
        self.assertEqual(sq_split.kind, "square")

        tri = classify_path(SVGPath.from_d("M 0 0 L 100 0 L 50 86.60254 Z"))
        self.assertEqual(tri.kind, "triangle")
        self.assertEqual(tri.subtype, "equilateral_triangle")

        hex_pts = " ".join(
            f"{50 + 30 * math.cos(i * math.pi / 3):.4f},{50 + 30 * math.sin(i * math.pi / 3):.4f}"
            for i in range(6)
        )
        svg = f'<svg xmlns="http://www.w3.org/2000/svg"><polygon points="{hex_pts}"/></svg>'
        doc = parse_svg(svg)
        self.assertEqual(doc.shapes[0].shape.kind, "regular_polygon")
        self.assertEqual(doc.shapes[0].shape.subtype, "regular_hexagon")

    def test_bezier_circle_and_rounded_rect_and_annulus(self) -> None:
        # 4-cubic-Bezier approximation of circle centered at (50, 50), r=40
        k = 0.5522847498 * 40.0
        d = (
            f"M 90 50 "
            f"C 90 {50+k} {50+k} 90 50 90 "
            f"C {50-k} 90 10 {50+k} 10 50 "
            f"C 10 {50-k} {50-k} 10 50 10 "
            f"C {50+k} 10 90 {50-k} 90 50 Z"
        )
        c = classify_path(SVGPath.from_d(d))
        self.assertEqual(c.kind, "circle")
        self.assertAlmostEqual(c.properties["radius"], 40.0, places=1)

        rr = classify_path(SVGPath.from_rect(10, 20, 120, 60, rx=10, ry=10))
        self.assertEqual(rr.kind, "rounded_rectangle")
        self.assertAlmostEqual(rr.properties["width"], 120.0, places=2)
        self.assertAlmostEqual(rr.properties["height"], 60.0, places=2)

        ring = classify_path(
            SVGPath.from_d(
                SVGPath.from_circle(50, 50, 40).to_d()
                + " "
                + SVGPath.from_circle(50, 50, 20).to_d()
            )
        )
        self.assertEqual(ring.kind, "annulus")
        self.assertAlmostEqual(ring.properties["thickness"], 20.0, places=2)

    def test_nested_transforms_and_use(self) -> None:
        svg = """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400">
          <defs>
            <rect id="unit_box" x="0" y="0" width="20" height="20"/>
          </defs>
          <g id="layer1" transform="translate(100, 50) rotate(45)">
            <rect id="sq" x="0" y="0" width="40" height="40" fill="red"/>
          </g>
          <g id="layer2" transform="translate(10, 10) scale(2, 1)">
            <circle id="stretched" cx="50" cy="50" r="25"/>
          </g>
          <use href="#unit_box" x="200" y="200"/>
        </svg>
        """
        doc = parse_svg(svg)
        self.assertEqual(len(doc.shapes), 3)

        sq = doc.get_shape("sq")
        assert sq is not None
        self.assertEqual(sq.shape.kind, "square")
        self.assertAlmostEqual(sq.shape.properties["side"], 40.0, places=3)
        self.assertAlmostEqual(sq.shape.properties["rotation_deg"], 45.0, places=2)

        stretched = doc.get_shape("stretched")
        assert stretched is not None
        # Circle scaled by (2, 1) becomes an ellipse with rx=50, ry=25!
        self.assertEqual(stretched.shape.kind, "ellipse")
        self.assertAlmostEqual(stretched.shape.properties["rx"], 50.0, places=2)
        self.assertAlmostEqual(stretched.shape.properties["ry"], 25.0, places=2)


if __name__ == "__main__":
    unittest.main()
