"""Tests for 2D points, bounding boxes, affine matrices, and SVG viewBox resolution."""

import math
import unittest

from svg_madness.transform import (
    BBox,
    Matrix2D,
    Point,
    parse_transform,
    parse_viewbox,
    viewbox_transform,
)


class TestTransform(unittest.TestCase):
    def test_point_ops(self) -> None:
        a = Point(3.0, 4.0)
        b = Point(1.0, -2.0)
        self.assertAlmostEqual(a.norm(), 5.0)
        self.assertEqual(a + b, Point(4.0, 2.0))
        self.assertEqual(a - b, Point(2.0, 6.0))
        self.assertAlmostEqual(a.dot(b), -5.0)
        self.assertAlmostEqual(a.cross(b), -10.0)
        self.assertTrue(Point(1.0, 0.0).rotated(math.pi / 2).almost_equal(Point(0.0, 1.0)))

    def test_matrix_composition_and_inverse(self) -> None:
        m = parse_transform("translate(10, 20) rotate(90) scale(2, 3)")
        p = Point(1.0, 0.0)
        # First scale(2,3) -> (2,0), then rotate(90) -> (0,2), then translate(10,20) -> (10,22)
        out = m.apply(p)
        self.assertTrue(out.almost_equal(Point(10.0, 22.0)))

        inv = m.inverse()
        self.assertTrue(inv.apply(out).almost_equal(p))
        self.assertTrue((m @ inv).is_identity())

    def test_rotate_about_center(self) -> None:
        m = parse_transform("rotate(180 50 50)")
        self.assertTrue(m.apply(Point(10.0, 10.0)).almost_equal(Point(90.0, 90.0)))
        self.assertTrue(m.apply(Point(50.0, 50.0)).almost_equal(Point(50.0, 50.0)))

    def test_decompose_and_similarity(self) -> None:
        m = parse_transform("translate(15, -5) rotate(30) scale(2)")
        self.assertTrue(m.is_similarity())
        self.assertFalse(m.is_rigid())
        info = m.decompose()
        self.assertAlmostEqual(info["tx"], 15.0)
        self.assertAlmostEqual(info["ty"], -5.0)
        self.assertAlmostEqual(info["scale_x"], 2.0)
        self.assertAlmostEqual(info["scale_y"], 2.0)
        self.assertAlmostEqual(info["rotation_deg"], 30.0)

        non_uniform = parse_transform("scale(2, 1)")
        self.assertFalse(non_uniform.is_similarity())

    def test_viewbox_transform_meet_and_slice(self) -> None:
        vb = parse_viewbox("10 20 100 50")
        self.assertEqual(vb, (10.0, 20.0, 100.0, 50.0))
        assert vb is not None
        m = viewbox_transform(vb, 200.0, 200.0, "xMidYMid meet")
        # Scale = min(200/100, 200/50) = 2.0; height becomes 100, centered in 200 -> y offset +50
        self.assertTrue(m.apply(Point(10.0, 20.0)).almost_equal(Point(0.0, 50.0)))
        self.assertTrue(m.apply(Point(110.0, 70.0)).almost_equal(Point(200.0, 150.0)))

    def test_bbox_ops(self) -> None:
        b1 = BBox(0.0, 0.0, 10.0, 10.0)
        b2 = BBox(2.0, 2.0, 8.0, 8.0)
        b3 = BBox(5.0, 5.0, 15.0, 15.0)
        self.assertTrue(b1.contains_bbox(b2))
        self.assertTrue(b1.overlaps(b3))
        self.assertEqual(b1.intersection(b3), BBox(5.0, 5.0, 10.0, 10.0))


if __name__ == "__main__":
    unittest.main()
