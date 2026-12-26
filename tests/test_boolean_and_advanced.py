"""Tests for CSS styles, convex hull, overlap area/IoU, boolean ops, grids, connectors, and examples."""

import unittest
from pathlib import Path

from svg_madness.boolean import boolean_op, convex_hull, overlap_area, overlap_iou
from svg_madness.editor import SVGEditor
from svg_madness.geometry import path_area
from svg_madness.parser import parse_svg, parse_svg_file
from svg_madness.path import SVGPath
from svg_madness.relations import analyze_pair, analyze_scene

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


class TestBooleanAndAdvanced(unittest.TestCase):
    def test_css_style_resolution(self) -> None:
        svg = """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
          <style>
            .box { fill: #123456; stroke: #000; }
            .hidden { display: none; }
          </style>
          <rect id="visible" class="box" x="10" y="10" width="20" height="20"/>
          <rect id="invisible" class="hidden" x="50" y="50" width="10" height="10"/>
        </svg>
        """
        doc = parse_svg(svg)
        self.assertEqual(len(doc.shapes), 1)
        self.assertEqual(doc.shapes[0].node_id, "visible")
        self.assertEqual(doc.shapes[0].styles["fill"], "#123456")

    def test_convex_hull_and_overlap_and_booleans(self) -> None:
        a = SVGPath.from_rect(0, 0, 100, 100)
        b = SVGPath.from_rect(50, 50, 100, 100)

        # Overlap is [50..100, 50..100] -> area 2500, union 17500 -> IoU = 2500/17500
        ov = overlap_area(a, b)
        self.assertAlmostEqual(ov, 2500.0, places=2)
        self.assertAlmostEqual(overlap_iou(a, b), 2500.0 / 17500.0, places=4)

        inter = boolean_op(a, b, "intersection")
        self.assertAlmostEqual(path_area(inter), 2500.0, places=2)

        uni = boolean_op(a, b, "union")
        self.assertAlmostEqual(path_area(uni), 17500.0, places=2)

        diff = boolean_op(a, b, "difference")
        self.assertAlmostEqual(path_area(diff), 7500.0, places=2)

        xor_p = boolean_op(a, b, "xor")
        self.assertAlmostEqual(path_area(xor_p), 15000.0, places=2)

        hull = convex_hull(uni)
        self.assertEqual(len(hull), 6)

    def test_editor_boolean_combine(self) -> None:
        svg = """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">
          <rect id="r1" x="0" y="0" width="100" height="100"/>
          <rect id="r2" x="50" y="0" width="100" height="100"/>
        </svg>
        """
        ed = SVGEditor(svg)
        ed.boolean_combine("r1", "r2", op="union")
        self.assertEqual(len(ed.doc.shapes), 1)
        r1 = ed.doc.get_shape("r1")
        assert r1
        self.assertAlmostEqual(r1.area, 15000.0, places=1)

    def test_examples_wolf_and_diagram(self) -> None:
        wolf = parse_svg_file(EXAMPLES_DIR / "geometric_wolf.svg")
        wolf_analysis = analyze_scene(wolf)
        self.assertEqual(len(wolf.shapes), 9)
        self.assertAlmostEqual(wolf_analysis.symmetry.vertical_mirror_score, 1.0, places=3)
        self.assertEqual(wolf.get_shape("eye_left").styles["fill"], "#f59e0b")  # type: ignore[union-attr]

        diag = parse_svg_file(EXAMPLES_DIR / "architecture_diagram.svg")
        diag_analysis = analyze_scene(diag)
        grids = [g for g in diag_analysis.arrays_and_grids if g["pattern"] == "grid"]
        self.assertEqual(len(grids), 1)
        self.assertEqual((grids[0]["rows"], grids[0]["cols"]), (2, 3))
        self.assertAlmostEqual(grids[0]["spacing_x"], 120.0, places=3)
        self.assertAlmostEqual(grids[0]["spacing_y"], 100.0, places=3)
        self.assertEqual(len(diag_analysis.connectors), 4)
        edges = {(c["from"], c["to"]) for c in diag_analysis.connectors}
        self.assertIn(("n1", "n2"), edges)
        self.assertIn(("n1", "n4"), edges)


if __name__ == "__main__":
    unittest.main()
