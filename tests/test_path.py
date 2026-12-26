"""Tests for SVG path parsing, primitives, and affine transforms on segments."""

import math
import unittest

from svg_madness.path import (
    ArcSegment,
    CubicBezier,
    LineSegment,
    QuadraticBezier,
    SVGPath,
)
from svg_madness.transform import Matrix2D, Point, parse_transform


class TestPath(unittest.TestCase):
    def test_square_path_from_prompt(self) -> None:
        p = SVGPath.from_d("M 10 10 H 110 V 110 H 10 Z")
        self.assertEqual(len(p.subpaths), 1)
        sp = p.subpaths[0]
        self.assertTrue(sp.closed)
        self.assertEqual(len(sp.segments), 4)
        self.assertEqual(sp.segments[0], LineSegment(Point(10, 10), Point(110, 10)))
        self.assertEqual(sp.segments[1], LineSegment(Point(110, 10), Point(110, 110)))
        self.assertEqual(sp.segments[2], LineSegment(Point(110, 110), Point(10, 110)))
        self.assertEqual(sp.segments[3], LineSegment(Point(10, 110), Point(10, 10), is_close=True))

    def test_relative_and_implicit_commands(self) -> None:
        p = SVGPath.from_d("m 10 20 30 0 0 40 -30 0 z")
        sp = p.subpaths[0]
        self.assertTrue(sp.closed)
        self.assertEqual(sp.start, Point(10, 20))
        self.assertEqual(sp.segments[0].end, Point(40, 20))
        self.assertEqual(sp.segments[1].end, Point(40, 60))
        self.assertEqual(sp.segments[2].end, Point(10, 60))
        self.assertEqual(sp.segments[3].end, Point(10, 20))

    def test_smooth_cubic_and_quadratic_reflection(self) -> None:
        p = SVGPath.from_d("M 0 0 C 10 20 30 20 40 0 S 70 -20 80 0 Q 90 10 100 0 T 120 0")
        segs = p.segments
        self.assertEqual(len(segs), 4)
        self.assertIsInstance(segs[0], CubicBezier)
        self.assertIsInstance(segs[1], CubicBezier)
        c2 = segs[1]
        assert isinstance(c2, CubicBezier)
        # Reflection of (30, 20) across (40, 0) is (50, -20)
        self.assertEqual(c2.control1, Point(50, -20))
        q2 = segs[3]
        assert isinstance(q2, QuadraticBezier)
        # Reflection of (90, 10) across (100, 0) is (110, -10)
        self.assertEqual(q2.control, Point(110, -10))

    def test_compact_arc_flags_and_transform(self) -> None:
        # Compact arc flags: 01 without spaces before x=100
        p = SVGPath.from_d("M 0 50 A 50 50 0 01100 50")
        arc = p.segments[0]
        assert isinstance(arc, ArcSegment)
        self.assertFalse(arc.large_arc)
        self.assertTrue(arc.sweep)
        self.assertEqual(arc.end, Point(100, 50))
        mid = arc.point_at(0.5)
        self.assertTrue(mid.almost_equal(Point(50, 0), tol=1e-6))

        # Non-uniform scale + rotation of arc preserves exact midpoint!
        m = parse_transform("translate(10, 20) rotate(30) scale(2, 1)")
        transformed = arc.transform(m)
        self.assertIsInstance(transformed, ArcSegment)
        self.assertTrue(transformed.point_at(0.5).almost_equal(m.apply(mid), tol=1e-6))

        # Reflection flips sweep
        flipped = arc.transform(Matrix2D.scale(-1, 1))
        assert isinstance(flipped, ArcSegment)
        self.assertEqual(flipped.sweep, False)
        self.assertTrue(flipped.point_at(0.5).almost_equal(Point(-50, 0), tol=1e-6))

    def test_primitives_and_roundtrip(self) -> None:
        r = SVGPath.from_rect(5, 10, 20, 30, rx=4, ry=4)
        self.assertEqual(len(r.segments), 8)
        d = r.to_d()
        r2 = SVGPath.from_d(d)
        self.assertEqual(len(r2.segments), 8)

        c = SVGPath.from_circle(50, 50, 25)
        self.assertTrue(c.segments[0].point_at(0.5).almost_equal(Point(50, 75), tol=1e-6))


if __name__ == "__main__":
    unittest.main()
