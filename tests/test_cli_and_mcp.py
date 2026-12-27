"""Tests for CLI commands and stdio MCP server JSON-RPC interface."""

import json
import tempfile
import unittest
from pathlib import Path

from svg_madness.boolean import dissolve_path
from svg_madness.cleanup_mcp_server import handle_cleanup_rpc_request
from svg_madness.cli import analyze_d_string, main as cli_main
from svg_madness.mcp_server import handle_rpc_request
from svg_madness.path import SVGPath


class TestCLIAndMCP(unittest.TestCase):
    def test_analyze_d_string_and_cli_edit(self) -> None:
        info = analyze_d_string("M 10 10 H 110 V 110 H 10 Z")
        self.assertEqual(info["shape"]["kind"], "square")  # type: ignore[index]
        self.assertAlmostEqual(info["length"], 400.0)  # type: ignore[arg-type]
        self.assertAlmostEqual(info["area"], 10000.0)  # type: ignore[arg-type]

        with tempfile.TemporaryDirectory() as tmp:
            in_file = Path(tmp) / "in.svg"
            out_file = Path(tmp) / "out.svg"
            in_file.write_text(
                '<svg xmlns="http://www.w3.org/2000/svg"><path id="sq" d="M 10 10 H 110 V 110 H 10 Z"/></svg>',
                encoding="utf-8",
            )
            rc = cli_main(["edit", str(in_file), "-o", str(out_file), "--translate", "sq", "20", "30"])
            self.assertEqual(rc, 0)
            self.assertTrue(out_file.exists())
            out_text = out_file.read_text(encoding="utf-8")
            self.assertIn("30 40", out_text)

    def test_mcp_initialize_list_and_calls(self) -> None:
        init_resp = handle_rpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init_resp is not None
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "svg-madness")

        list_resp = handle_rpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert list_resp is not None
        tool_names = {t["name"] for t in list_resp["result"]["tools"]}
        self.assertIn("svg_inspect_document", tool_names)
        self.assertIn("svg_edit_geometry", tool_names)

        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">'
            '<rect id="outer" x="20" y="20" width="100" height="100"/>'
            '<circle id="inner" cx="70" cy="70" r="20"/>'
            "</svg>"
        )
        call_resp = handle_rpc_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "svg_measure_pair", "arguments": {"svg": svg, "id1": "outer", "id2": "inner"}},
            }
        )
        assert call_resp is not None
        payload = json.loads(call_resp["result"]["content"][0]["text"])
        self.assertEqual(payload["topology"], "contains")
        self.assertTrue(payload["concentric"])

        edit_resp = handle_rpc_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "svg_edit_geometry",
                    "arguments": {
                        "svg": svg,
                        "operations": [{"op": "resize", "target_id": "inner", "width": 80, "height": 80}],
                    },
                },
            }
        )
        assert edit_resp is not None
        edit_payload = json.loads(edit_resp["result"]["content"][0]["text"])
        inner_shape = next(s for s in edit_payload["report"]["shapes"] if s["id"] == "inner")
        self.assertAlmostEqual(inner_shape["shape"]["properties"]["radius"], 40.0, places=2)

        # File-based MCP inspection + edit (for large SVGs)
        with tempfile.TemporaryDirectory() as tmp:
            in_p = Path(tmp) / "in.svg"
            out_p = Path(tmp) / "out.svg"
            in_p.write_text(svg, encoding="utf-8")
            insp_resp = handle_rpc_request(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "svg_inspect_document", "arguments": {"svg_path": str(in_p), "format": "summary"}},
                }
            )
            assert insp_resp is not None
            self.assertIn("SVG Document: 2 shapes", insp_resp["result"]["content"][0]["text"])

            fedit_resp = handle_rpc_request(
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {
                        "name": "svg_edit_geometry",
                        "arguments": {
                            "svg_path": str(in_p),
                            "output_path": str(out_p),
                            "operations": [{"op": "translate", "target_id": "outer", "dx": 10, "dy": 0}],
                        },
                    },
                }
            )
            assert fedit_resp is not None
            fpayload = json.loads(fedit_resp["result"]["content"][0]["text"])
            self.assertTrue(out_p.exists())
            self.assertNotIn("svg", fpayload)
            self.assertGreater(fpayload["bytes_written"], 50)

    def test_validate_and_clean_traced_new_features(self) -> None:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
            '<image id="bg" href="data:image/png;base64,AAAA" width="100" height="100"/>'
            '<g id="traced" transform="translate(10,10)">'
            '<path id="dup1" fill="#112233" d="M 0 0 H 20 V 20 H 0 Z M 40 40 H 41 V 41 H 40 Z"/>'
            '<path id="dup2" fill="#112233" d="M 0 0 H 20 V 20 H 0 Z M 40 40 H 41 V 41 H 40 Z"/>'
            "</g>"
            '<rect id="outlier" x="300" y="300" width="10" height="10" fill="#ff0000"/>'
            '<rect id="cover" x="0" y="0" width="100" height="100" fill="#ffffff"/>'
            "</svg>"
        )
        v_resp = handle_rpc_request(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "svg_validate_geometry", "arguments": {"svg": svg}},
            }
        )
        assert v_resp is not None
        v_data = json.loads(v_resp["result"]["content"][0]["text"])
        issue_types = {it["issue"] for it in v_data["issues"]}
        self.assertIn("embedded_raster_image", issue_types)
        self.assertIn("duplicate_geometry_layer", issue_types)
        self.assertIn("out_of_viewbox", issue_types)
        self.assertIn("occluding_full_canvas", issue_types)

        c_resp = handle_rpc_request(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "svg_clean_traced",
                    "arguments": {
                        "svg": svg,
                        "strip_images": True,
                        "dedupe": True,
                        "despeckle_min_area": 2.0,
                        "target_ids": ["dup1", "dup2"],
                        "max_split_parts": 1,
                    },
                },
            }
        )
        assert c_resp is not None
        c_data = json.loads(c_resp["result"]["content"][0]["text"])
        self.assertEqual(c_data["cleanup_stats"]["images_removed"], 1)
        self.assertEqual(len(c_data["cleanup_stats"]["duplicates_removed"]), 1)
        self.assertNotIn("<image", c_data["svg"])

    def test_dissolve_and_cleanup_mcp_tools(self) -> None:
        # Frame made of 4 overlapping triangles around an inner courtyard hole (40..60) + zero-area sliver
        mesh_d = (
            "M 0 0 L 100 0 L 100 40 L 0 40 Z "
            "M 0 60 L 100 60 L 100 100 L 0 100 Z "
            "M 0 30 L 40 30 L 40 70 L 0 70 Z "
            "M 60 30 L 100 30 L 100 70 L 60 70 Z "
            "M 10 10 L 50 10 L 50 10.01 Z"
        )
        dissolved = dissolve_path(SVGPath.from_d(mesh_d), min_thickness=0.05, simplify_tol=0.1)
        self.assertEqual(len(dissolved.subpaths), 2)

        svg_mesh = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">'
            f'<path id="frame" fill="#dfd2b5" d="{mesh_d}"/>'
            '<rect id="sq" x="110" y="10" width="20" height="20" fill="#dfd1b4"/>'
            '<rect id="far" x="500" y="500" width="10" height="10" fill="#000000"/>'
            "</svg>"
        )
        list_resp = handle_cleanup_rpc_request({"jsonrpc": "2.0", "id": 20, "method": "tools/list"})
        assert list_resp is not None
        names = {t["name"] for t in list_resp["result"]["tools"]}
        self.assertEqual(names, {"svg_query_shapes", "svg_dissolve_meshes", "svg_sanitize_layers"})

        q_resp = handle_cleanup_rpc_request(
            {
                "jsonrpc": "2.0",
                "id": 21,
                "method": "tools/call",
                "params": {"name": "svg_query_shapes", "arguments": {"svg": svg_mesh, "sort_by": "area_desc"}},
            }
        )
        assert q_resp is not None
        q_data = json.loads(q_resp["result"]["content"][0]["text"])
        self.assertEqual(q_data["matched_count"], 3)
        self.assertEqual(len(q_data["fill_layers"]["similar_color_ramp_pairs"]), 1)

        d_resp = handle_cleanup_rpc_request(
            {
                "jsonrpc": "2.0",
                "id": 22,
                "method": "tools/call",
                "params": {
                    "name": "svg_dissolve_meshes",
                    "arguments": {"svg": svg_mesh, "target_ids": ["frame"], "split_and_classify": True},
                },
            }
        )
        assert d_resp is not None
        d_data = json.loads(d_resp["result"]["content"][0]["text"])
        self.assertEqual(d_data["dissolve_stats"]["frame"]["after_subpaths"], 2)

        s_resp = handle_cleanup_rpc_request(
            {
                "jsonrpc": "2.0",
                "id": 23,
                "method": "tools/call",
                "params": {
                    "name": "svg_sanitize_layers",
                    "arguments": {"svg": svg_mesh, "remove_out_of_viewbox": True},
                },
            }
        )
        assert s_resp is not None
        s_data = json.loads(s_resp["result"]["content"][0]["text"])
        self.assertEqual(s_data["sanitize_stats"]["out_of_viewbox_removed"], ["far"])

    def test_mcp_cli_help_and_rejects_bad_flags(self) -> None:
        from svg_madness.cleanup_mcp_server import main as cleanup_main
        from svg_madness.mcp_server import main as mcp_main

        for fn in (mcp_main, cleanup_main):
            with self.assertRaises(SystemExit) as cm_help:
                fn(["--help"])
            self.assertEqual(cm_help.exception.code, 0)
            with self.assertRaises(SystemExit) as cm_bad:
                fn(["--bogus-flag"])
            self.assertEqual(cm_bad.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
