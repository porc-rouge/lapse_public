"""Offline source/graph-preparation checks; no API, model, or Joern execution."""
import ast
import importlib.util
import json
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cvefixes.slice import build_graph_candidate_targets as graph
from cvefixes.slice import run_slices, reconstruct_slices


class SlicingValidationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.project = self.root / "revision"
        self.project.mkdir()
        (self.project / "meta.json").write_text("{}")
        self.source = self.project / "unit.c"
        self.source.write_text("int example(int n) {\n  int count = n;\n  use(count);\n  return count;\n}\n")

    def test_anchor_targets_validate_coordinates_and_deduplicate(self):
        targets = self.root / "targets.txt"
        targets.write_text("# source locations\nrevision/unit.c:3\nrevision/unit.c:3\n")
        self.assertEqual(graph.read_targets([targets], self.root), {self.project: [(self.source, 3)]})
        for line in (0, 100):
            targets.write_text("revision/unit.c:%d\n" % line)
            with self.assertRaises(ValueError):
                graph.read_targets([targets], self.root)

    def test_unknown_or_outside_sources_are_not_rebased_by_basename(self):
        for path in (Path("other/unit.c"), self.root.parent / "unit.c"):
            with self.assertRaises(ValueError):
                graph.resolve_source(path, 3, self.root)
        slices = self.project / "slices"
        slices.mkdir()
        (slices / "unit.c").write_text("copied text\n")
        with self.assertRaisesRegex(ValueError, "original-source"):
            graph.resolve_source(slices / "unit.c", 1, self.root)

    def test_graph_neighborhood_adds_original_source_roots(self):
        record = {"anchor_file": str(self.source), "anchor_line": 3,
                  "seed_lines": [3], "candidate_lines": [2, 3, 4, 999],
                  "cfg_next_lines": [4, 999], "ddg_in_lines": [2],
                  "control_lines": [],
                  "calls": [{"line": 3, "name": "use", "code": "use(count)", "args": ["count"]}]}
        args = SimpleNamespace(exclude_existing_targets=False)
        rows, summaries = graph.expand_targets(
            {self.project: [(self.source, 3)]}, args,
            miner=lambda project, anchors, options: [record])
        self.assertEqual(rows, [(self.source, 2), (self.source, 3)])
        self.assertEqual(summaries[0]["matched_anchors"], 1)
        self.assertEqual(summaries[0]["families"]["guard_def_use_sink"], 2)

    def test_graph_miner_isolated_and_rejects_wrong_source_identity(self):
        args = SimpleNamespace(joern="joern", joern_parse="joern-parse", joern_language=None,
                               out_root=self.root, joern_script=ROOT / "cvefixes/slice/mine_anchor_graph_candidates.sc",
                               search_pad=2, cfg_steps=2)
        cpg = self.project / "cpg.bin"
        def fake_joern(command, **kwargs):
            self.assertEqual(kwargs["env"]["SOURCE_ROOT"], str(self.project))
            self.assertNotEqual(Path(kwargs["cwd"]), ROOT)
            Path(kwargs["env"]["OUT_FILE"]).write_text(json.dumps(
                {"anchor_file": str(self.project / "wrong.c"), "anchor_line": 3}) + "\n")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        with patch.object(graph, "ensure_cpg", return_value=cpg), patch.object(graph.subprocess, "run", side_effect=fake_joern):
            with self.assertRaisesRegex(ValueError, "unexpected anchor identities"):
                graph.mine_graph(self.project, [(self.source, 3)], args)

    def test_juliet_entrypoint_has_valid_script_and_disables_extra_roots(self):
        with patch.object(run_slices, "main") as main:
            runpy.run_path(str(ROOT / "lapse/slice/run_anchor_slices_optimized.py"), run_name="__main__")
        options = main.call_args.kwargs
        self.assertTrue(options["default_script"].is_file())
        self.assertFalse(options["expand_anchors_default"])
        self.assertEqual(options["default_script"].read_bytes(),
                         (ROOT / "cvefixes/slice/slice_by_anchor_line.scala").read_bytes())

    def test_tool_lookup_reaches_path_without_local_install(self):
        with patch.dict(run_slices.os.environ, {}, clear=True), \
             patch.object(run_slices, "_is_executable_file", return_value=False), \
             patch.object(run_slices.shutil, "which", side_effect=lambda name: "/tools/" + name):
            self.assertEqual(run_slices.resolve_joern_tools(None, None),
                             ("/tools/joern", "/tools/joern-parse"))

    def test_juliet_anchor_cap_and_fallback_do_not_call_model(self):
        path = ROOT / "lapse/anchor/anchors_simple_parallel.py"
        tree = ast.parse(path.read_text())
        # Load only these reviewed pure helpers, avoiding optional API packages.
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in {"sanitize_anchor_lines", "build_prompt_block"}]
        namespace = {"Path": Path, "MAX_FILE_HEAD_LINES": 200, "encode": list,
                     "mask_comments_c": lambda value: value,
                     "extract_hot_windows": lambda value: [],
                     "line_numbered_head": lambda value, limit: "\n".join(value.splitlines()[:limit])}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
        self.assertEqual(namespace["sanitize_anchor_lines"]([True, 3, 3, -1, 5, 2, 1, "4"], 5), [2, 3, 5])
        self.assertEqual(namespace["sanitize_anchor_lines"]({"bad": 3}, 5), [])
        self.source.write_text("\n".join("line%d" % n for n in range(1, 251)))
        _, block, _ = namespace["build_prompt_block"](self.source)
        self.assertEqual(len(block.splitlines()), 200)

    def test_consolidation_preserves_all_locations_by_default(self):
        path = ROOT / "lapse/slice/make_all_anchor_snippets.py"
        spec = importlib.util.spec_from_file_location("lapse_snippets_validation", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch.object(sys, "argv", [str(path), str(self.root)]):
            self.assertEqual(module.parse_args().max_locs, 0)

    def test_reconstruction_preserves_nested_source_identity(self):
        nested = self.project / "nested"
        nested.mkdir()
        (nested / "unit.c").write_text("nested_original();\n")
        self.assertEqual(reconstruct_slices.resolve_source_file("nested/unit.c", self.project, self.root),
                         nested / "unit.c")
        self.assertIsNone(reconstruct_slices.resolve_source_file("missing/unit.c", self.project, self.root))
        path = ROOT / "lapse/slice/make_all_anchor_snippets.py"
        spec = importlib.util.spec_from_file_location("lapse_snippets_nested_validation", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        output = self.root / "combined.c"
        module.build_combined_snippet([("nested/unit.c", 1)], output, self.root, self.project, 0)
        self.assertIn("nested_original", output.read_text())
        self.assertNotIn("int example", output.read_text())

    def test_wrapper_uses_consolidated_input_without_wrapping_itself(self):
        path = ROOT / "lapse/slice/wrap_sink_slices.py"
        spec = importlib.util.spec_from_file_location("lapse_wrap_validation", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        snippets = self.project / "snippets"
        snippets.mkdir()
        (snippets / "combined_snippet.c").write_text("copy(dst, src, count);\n")
        (snippets / "other.c").write_text("unrelated();\n" * 20)
        module.process_dir(str(self.project))
        first = (snippets / "sink_function_slice.c").read_text()
        module.process_dir(str(self.project))
        self.assertEqual(first, (snippets / "sink_function_slice.c").read_text())
        self.assertIn("copy(dst", first)
        self.assertNotIn("unrelated", first)


if __name__ == "__main__":
    unittest.main()
