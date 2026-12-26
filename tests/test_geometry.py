"""Tests for exact geometry: lengths, tight bboxes, curvature, area, containment, intersections."""

import math
import unittest

from svg_madness.geometry import (
    distance_point_to_path,
    intersect_paths,
    intersect_segments,
    path_area,
    path_bbox,
    path_centroid,
    path_length,
    path_self_intersections,
    point_in_path,
    segment_bbox,
    segment_curvature_at,
    segment_curvature_stats,
    segment_length,
    subpath_corners,
)
from svg_madness.path import ArcSegment, CubicBezier, LineSegment, QuadraticBezier, SVGPath
from svg_madness.transform import Point


class TestGeometry(unittest.TestCase):
    def test_square_metrics(self) -> None:
        sq = SVGPath.from_d("M 10 10 H 110 V 110 H 10 Z")
        self.assertAlmostEqual(path_length(sq), 400.0)
        self.assertAlmostEqual(path_area(sq), 10000.0)
        bb = path_bbox(sq)
        assert bb is not None
        self.assertEqual((bb.min_x, bb.min_y, bb.max_x, bb.max_y), (10.0, 10.0, 110.0, 110.0))
        c = path_centroid(sq)
        assert c is not None
        self.assertTrue(c.almost_equal(Point(60.0, 60.0)))
        corners = subpath_corners(sq.subpaths[0])
        self.assertEqual(len(corners), 4)
        for corner in corners:
            self.assertAlmostEqual(corner.interior_angle_deg, 90.0)

    def test_circle_length_area_curvature(self) -> None:
        r = 50.0
        circle = SVGPath.from_circle(100, 100, r)
        self.assertAlmostEqual(path_length(circle), 2.0 * math.pi * r, places=5)
        self.assertAlmostEqual(path_area(circle), math.pi * r * r, places=3)
        arc = circle.segments[0]
        assert isinstance(arc, ArcSegment)
        stats = segment_curvature_stats(arc)
        self.assertTrue(stats.is_constant)
        self.assertAlmostEqual(stats.max_abs_k, 1.0 / r, places=6)

    def test_tight_bezier_and_arc_bbox(self) -> None:
        # Cubic Bezier whose curve bulges above/below endpoints
        c = CubicBezier(Point(0, 0), Point(0, 100), Point(100, 100), Point(100, 0))
        bb = segment_bbox(c)
        self.assertAlmostEqual(bb.min_x, 0.0)
        self.assertAlmostEqual(bb.max_x, 100.0)
        self.assertAlmostEqual(bb.min_y, 0.0)
        self.assertAlmostEqual(bb.max_y, 75.0, places=6)

        # Semicircle arc centered at (50, 50) radius 50 from (0, 50) to (100, 50)
        arc = ArcSegment(Point(0, 50), 50, 50, 0, False, True, Point(100, 50))
        abb = segment_bbox(arc)
        self.assertAlmostEqual(abb.min_x, 0.0)
        self.assertAlmostEqual(abb.max_x, 100.0)
        self.assertAlmostEqual(abb.min_y, 0.0)
        self.assertAlmostEqual(abb.max_y, 50.0)

    def test_point_in_path_and_distance(self) -> None:
        # Square with hole (donut) using opposite winding
        donut = SVGPath.from_d("M 0 0 H 100 V 100 H 0 Z M 25 25 V 75 H 75 V 25 Z")
        self.assertTrue(point_in_path(Point(10, 10), donut))
        self.assertFalse(point_in_path(Point(50, 50), donut))
        self.assertAlmostEqual(path_area(donut), 10000.0 - 2500.0)
        self.assertAlmostEqual(distance_point_to_path(Point(50, 50), donut), 25.0, places=4)

    def test_intersections(self) -> None:
        # Line x Line
        l1 = LineSegment(Point(0, 0), Point(10, 10))
        l2 = LineSegment(Point(0, 10), Point(10, 0))
        hits = intersect_segments(l1, l2)
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0].point.almost_equal(Point(5, 5)))

        # Line x Circle
        circle = SVGPath.from_circle(50, 50, 30)
        line = SVGPath.from_line(0, 50, 100, 50)
        phits = intersect_paths(line, circle)
        self.assertEqual(len(phits), 2)
        xs = sorted(h.point.x for h in phits)
        self.assertAlmostEqual(xs[0], 20.0, places=4)
        self.assertAlmostEqual(xs[1], 80.0, places=4)

        # Curve x Curve (two intersecting quadratics)
        q1 = QuadraticBezier(Point(0, 0), Point(50, 100), Point(100, 0))
        q2 = QuadraticBezier(Point(0, 50), Point(50, -50), Point(100, 50))
        qhits = intersect_segments(q1, q2)
        self.assertEqual(len(qhits), 2)

        # Self-intersecting bowtie
        bowtie = SVGPath.from_d("M 0 0 L 100 100 L 100 0 L 0 100 Z")
        self_hits = path_self_intersections(bowtie)
        self.assertEqual(len(self_hits), 1)
        self.assertTrue(self_hits[0].point.almost_equal(Point(50, 50)))


if __name__ == "__main__":
    unittest.main()
