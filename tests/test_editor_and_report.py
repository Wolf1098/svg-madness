"""Tests for direct mathematical SVG editing and structured AI reporting."""

import math
import unittest

from svg_madness.editor import SVGEditor
from svg_madness.parser import parse_svg
from svg_madness.relations import analyze_pair
from svg_madness.report import build_scene_report, format_report_summary


class TestEditorAndReport(unittest.TestCase):
    def test_translate_resize_rotate_and_flatten(self) -> None:
        svg = """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 300">
          <g id="grp" transform="translate(50, 50)">
            <path id="sq" d="M 10 10 H 110 V 110 H 10 Z" fill="blue"/>
          </g>
          <circle id="c" cx="200" cy="100" r="20"/>
        </svg>
        """
        ed = SVGEditor(svg)
        # World sq is [60..160, 60..160]; move by (+40, -10) -> [100..200, 50..150]
        ed.translate("sq", 40, -10, bake=True)
        sq = ed.doc.get_shape("sq")
        assert sq and sq.bbox
        self.assertAlmostEqual(sq.bbox.min_x, 100.0, places=4)
        self.assertAlmostEqual(sq.bbox.min_y, 50.0, places=4)
        self.assertEqual(sq.shape.kind, "square")

        # Resize circle c to width=80, height=40 -> becomes ellipse rx=40, ry=20!
        ed.resize("c", width=80, height=40)
        c = ed.doc.get_shape("c")
        assert c
        self.assertEqual(c.shape.kind, "ellipse")
        self.assertAlmostEqual(c.shape.properties["rx"], 40.0, places=3)
        self.assertAlmostEqual(c.shape.properties["ry"], 20.0, places=3)

        # Rotate sq by 45 degrees about its center; remains a square of side 100!
        ed.rotate("sq", 45.0, origin="center", bake=True)
        sq_rot = ed.doc.get_shape("sq")
        assert sq_rot
        self.assertEqual(sq_rot.shape.kind, "square")
        self.assertAlmostEqual(sq_rot.shape.properties["side"], 100.0, places=3)

        # Flatten removes group transform while preserving world geometry
        ed.flatten_transforms()
        reparsed = parse_svg(ed.to_xml())
        sq2 = reparsed.get_shape("sq")
        assert sq2
        self.assertEqual(sq2.shape.kind, "square")
        self.assertAlmostEqual(sq2.shape.properties["side"], 100.0, places=3)

    def test_align_and_place_relative(self) -> None:
        svg = """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 200">
          <rect id="a" x="20" y="30" width="50" height="50"/>
          <rect id="b" x="200" y="90" width="30" height="30"/>
        </svg>
        """
        ed = SVGEditor(svg)
        ed.place_relative("b", "a", relation="right_of", gap=15.0)
        ed.align(["a", "b"], mode="center_y", reference="first")
        a = ed.doc.get_shape("a")
        b = ed.doc.get_shape("b")
        assert a and b
        rel = analyze_pair(b, a)
        self.assertIn("right_of", rel.directions)
        self.assertIn("center_y", rel.alignments)
        self.assertAlmostEqual(rel.bbox_gap_x, 15.0, places=4)

    def test_report_generation(self) -> None:
        svg = '<svg xmlns="http://www.w3.org/2000/svg"><path id="sq" d="M 10 10 H 110 V 110 H 10 Z"/></svg>'
        doc = parse_svg(svg)
        rep = build_scene_report(doc)
        self.assertEqual(rep["document"]["shape_count"], 1)
        self.assertEqual(rep["shapes"][0]["shape"]["kind"], "square")
        text = format_report_summary(doc)
        self.assertIn("square", text)
        self.assertIn("100.0", text)


if __name__ == "__main__":
    unittest.main()
