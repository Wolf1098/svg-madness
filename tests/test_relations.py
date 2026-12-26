"""Tests for spatial relationships, containment, alignment, symmetry, and composition."""

import unittest

from svg_madness.parser import parse_svg
from svg_madness.relations import analyze_pair, analyze_scene


class TestRelations(unittest.TestCase):
    def test_containment_alignment_symmetry_and_composition(self) -> None:
        # Symmetric robot face: outer head rect, two symmetric eye circles, centered mouth rect
        svg = """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">
          <rect id="head" x="40" y="40" width="120" height="120"/>
          <circle id="left_eye" cx="75" cy="80" r="10"/>
          <circle id="right_eye" cx="125" cy="80" r="10"/>
          <rect id="mouth" x="75" y="120" width="50" height="15"/>
        </svg>
        """
        doc = parse_svg(svg)
        analysis = analyze_scene(doc)

        head = doc.get_shape("head")
        left_eye = doc.get_shape("left_eye")
        right_eye = doc.get_shape("right_eye")
        mouth = doc.get_shape("mouth")
        assert head and left_eye and right_eye and mouth

        rel_hl = analyze_pair(head, left_eye)
        self.assertEqual(rel_hl.topology, "contains")

        rel_eyes = analyze_pair(left_eye, right_eye)
        self.assertEqual(rel_eyes.topology, "disjoint")
        self.assertIn("center_y", rel_eyes.alignments)
        self.assertIn("left_of", rel_eyes.directions)

        # Head contains left_eye, right_eye, and mouth directly
        self.assertEqual(set(analysis.containment_tree["head"]), {"left_eye", "right_eye", "mouth"})

        # Perfect vertical mirror symmetry around x=100!
        self.assertAlmostEqual(analysis.symmetry.vertical_mirror_score, 1.0, places=3)
        self.assertAlmostEqual(analysis.symmetry.vertical_axis_x or 0.0, 100.0, places=3)

        # Repeated shapes: the 2 eyes
        self.assertEqual(len(analysis.repeated_shapes), 1)
        self.assertEqual(set(analysis.repeated_shapes[0]["ids"]), {"left_eye", "right_eye"})

        # Composition cluster groups all 4 parts as nested_container_group
        self.assertEqual(len(analysis.compositions), 1)
        self.assertEqual(analysis.compositions[0].motif, "nested_container_group")

    def test_concentric_circles_and_rotational_symmetry(self) -> None:
        svg = """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">
          <circle id="c1" cx="100" cy="100" r="60"/>
          <circle id="c2" cx="100" cy="100" r="40"/>
          <circle id="c3" cx="100" cy="100" r="20"/>
        </svg>
        """
        doc = parse_svg(svg)
        analysis = analyze_scene(doc)
        self.assertEqual(analysis.compositions[0].motif, "concentric_circles")
        self.assertEqual(analysis.containment_tree["c1"], ["c2"])
        self.assertEqual(analysis.containment_tree["c2"], ["c3"])

    def test_rotational_symmetry(self) -> None:
        svg = """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">
          <circle id="hub" cx="100" cy="100" r="10"/>
          <circle id="p1" cx="150" cy="100" r="12"/>
          <circle id="p2" cx="100" cy="150" r="12"/>
          <circle id="p3" cx="50" cy="100" r="12"/>
          <circle id="p4" cx="100" cy="50" r="12"/>
        </svg>
        """
        doc = parse_svg(svg)
        analysis = analyze_scene(doc)
        self.assertEqual(analysis.symmetry.rotational_symmetry_order, 4)


if __name__ == "__main__":
    unittest.main()
