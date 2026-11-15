"""Composition integrity, conflict, provenance and protected-parent tests."""
import difflib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from serving import compose_foundations as compose

PATH = "python/sglang/a.py"
OTHER = "python/sglang/b.py"


def artifact(name, sources, *, parent=None, family="test", flags=b"# No launch overrides.\n"):
    manifest = {"name": name, "base": compose.build.BASE, "family": family,
                "patch_sha256": compose.sha256(name.encode()), "files": []}
    if parent is not None:
        manifest["comparison_parent"] = {"candidate": parent.manifest["name"],
                                         "patch_sha256": parent.manifest["patch_sha256"]}
        manifest["changed_from_parent"] = [path for path, source in sources.items()
                                           if source != parent.sources.get(path, "")]
    return compose.Artifact(manifest, sources, flags, compose.sha256((name + " manifest").encode()))


def source_patch(path, before, after):
    prefix = "diff --git a/" + path + " b/" + path + "\n"
    if before is None:
        prefix += "new file mode 100644\n"
    return prefix + "".join(difflib.unified_diff(
        (before or "").splitlines(True), after.splitlines(True),
        fromfile="/dev/null" if before is None else "a/" + path, tofile="b/" + path))


class MergeTests(unittest.TestCase):
    def test_disjoint_changes_preserve_both(self):
        parent = "first = 1\nsecond = 2\nthird = 3\n"
        a = parent.replace("first = 1", "first = 10")
        b = parent.replace("third = 3", "third = 30")
        expected = parent.replace("first = 1", "first = 10").replace("third = 3", "third = 30")
        self.assertEqual(compose.merge_sources(parent, [("A", a), ("B", b)]), expected)
        self.assertEqual(compose.merge_sources(parent, [("B", b), ("A", a)]), expected)

    def test_same_change_is_deduplicated(self):
        self.assertEqual(compose.merge_sources("x\ny\n", [("A", "x\nz\n"), ("B", "x\nz\n")]),
                         "x\nz\n")

    def test_conflicting_replacements_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Conflicting.*A.*B"):
            compose.merge_sources("x\ny\n", [("A", "x\na\n"), ("B", "x\nb\n")])

    def test_different_insertions_same_boundary_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            compose.merge_sources("x\n", [("A", "a\nx\n"), ("B", "b\nx\n")])

    def test_insertion_on_replacement_boundary_is_conservative_conflict(self):
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            compose.merge_sources("x\ny\n", [("A", "a\nx\ny\n"), ("B", "z\ny\n")])

    def test_adjacent_replacements_are_disjoint(self):
        self.assertEqual(compose.merge_sources("x\ny\n", [("A", "a\ny\n"), ("B", "x\nb\n")]),
                         "a\nb\n")

    def test_conflicting_new_files_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            compose.merge_sources("", [("A", "a\n"), ("B", "b\n")])


class PatchTests(unittest.TestCase):
    def test_round_trip_existing_and_new_sources(self):
        before, after = "x = 1\ny = 2\n", "x = 10\ny = 2\nz = 3\n"
        patch_text = source_patch(PATH, before, after) + source_patch(OTHER, None, "new = True\n")
        self.assertEqual(compose.apply_patch_sources(patch_text, {PATH: before}.get),
                         {PATH: after, OTHER: "new = True\n"})

    def test_no_newline_marker(self):
        text = (f"diff --git a/{PATH} b/{PATH}\n--- a/{PATH}\n+++ b/{PATH}\n"
                "@@ -1 +1 @@\n-old\n\\ No newline at end of file\n+new\n\\ No newline at end of file\n")
        self.assertEqual(compose.apply_patch_sources(text, lambda _: "old"), {PATH: "new"})

    def test_context_fuzz_and_bad_counts_are_rejected(self):
        text = source_patch(PATH, "x = 1\n", "x = 2\n")
        with self.assertRaisesRegex(ValueError, "source mismatch"):
            compose.apply_patch_sources(text, lambda _: "x = 9\n")
        with self.assertRaisesRegex(ValueError, "hunk counts"):
            compose.apply_patch_sources(text.replace("@@ -1 +1 @@", "@@ -1,2 +1 @@"),
                                        lambda _: "x = 1\n")

    def test_hash_mismatch_is_rejected_before_reconstruction(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "candidate"
            directory.mkdir()
            text = source_patch(PATH, "x = 1\n", "x = 2\n")
            (directory / "patch.diff").write_text(text)
            manifest = {"name": "candidate", "base": compose.build.BASE,
                        "patch_sha256": "wrong", "patch_bytes": len(text.encode())}
            (directory / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "hash/size"):
                compose.load_artifact(directory, lambda _: "x = 1\n")

    def test_unsafe_source_and_candidate_paths_rejected(self):
        for name in ("../outside", "x/y", "..", "C:\\temp"):
            with self.assertRaises(ValueError):
                compose.valid_name(name)
        for path in ("/abs.py", "python/sglang/../outside.py", "python\\sglang\\x.py"):
            with self.assertRaises(ValueError):
                compose.valid_source_path(path)


class CompositionTests(unittest.TestCase):
    def setUp(self):
        self.base = {PATH: "first = 1\nsecond = 2\nthird = 3\n", OTHER: "value = 1\n"}
        self.parent = artifact("parent", {PATH: self.base[PATH].replace("first = 1", "first = 7")})

    def test_legacy_disjoint_source_is_valid_and_records_family(self):
        legacy = artifact("legacy", {OTHER: "value = 8\n"}, family="selector")
        plan = compose.compose_artifacts(self.parent, [legacy], self.base.get)
        self.assertEqual(plan["updates"], {OTHER: "value = 8\n"})
        self.assertEqual(plan["validation_families"], ["selector"])
        self.assertEqual(plan["constituents"][0]["patch_sha256"], legacy.manifest["patch_sha256"])

    def test_legacy_parent_file_cannot_silently_undo_parent(self):
        legacy = artifact("legacy", {PATH: self.base[PATH].replace("third = 3", "third = 8")})
        with self.assertRaisesRegex(ValueError, "rebase explicitly"):
            compose.compose_artifacts(self.parent, [legacy], self.base.get)

    def test_shared_file_composes_parent_relative_not_full_file_overwrite(self):
        left = artifact("left", {PATH: self.parent.sources[PATH].replace("second = 2", "second = 8")},
                        parent=self.parent, family="marlin_workspace")
        right = artifact("right", {PATH: self.parent.sources[PATH].replace("third = 3", "third = 9")},
                         parent=self.parent, family="indexed_silu")
        plan = compose.compose_artifacts(self.parent, [left, right], self.base.get)
        self.assertEqual(plan["updates"][PATH], "first = 7\nsecond = 8\nthird = 9\n")
        self.assertEqual(plan["validation_families"], ["marlin_workspace", "indexed_silu"])

    def test_lost_inherited_parent_file_is_rejected(self):
        child = artifact("child", {OTHER: "value = 9\n"}, parent=self.parent)
        with self.assertRaisesRegex(ValueError, "Declared parent-relative"):
            compose.compose_artifacts(self.parent, [child], self.base.get)

    def test_wrong_parent_and_flags_and_duplicate_selection_are_rejected(self):
        child = artifact("child", {PATH: self.parent.sources[PATH].replace("third = 3", "third = 9")},
                         parent=self.parent)
        child.manifest["comparison_parent"]["patch_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "Wrong comparison"):
            compose.compose_artifacts(self.parent, [child], self.base.get)
        child.manifest["comparison_parent"]["patch_sha256"] = self.parent.manifest["patch_sha256"]
        child.flags = b"--override\n"
        with self.assertRaisesRegex(ValueError, "flags differ"):
            compose.compose_artifacts(self.parent, [child], self.base.get)
        with self.assertRaisesRegex(ValueError, "Duplicate constituents"):
            compose.compose_artifacts(self.parent, [child, child], self.base.get)

    def test_reference_union_preserves_identities(self):
        a = artifact("a", {OTHER: "value = 8\n"}, family="fa4_q")
        b = artifact("b", {OTHER: "value = 8\n"}, family="fa4_lse")
        a.manifest["benchmark_reference_files"] = [{"path": "ref_a", "stock_sha256": "1"}]
        b.manifest["benchmark_reference_files"] = [{"path": "ref_b", "stock_sha256": "2"}]
        plan = compose.compose_artifacts(self.parent, [a, b], self.base.get)
        self.assertEqual(plan["benchmark_reference_files"],
                         a.manifest["benchmark_reference_files"] + b.manifest["benchmark_reference_files"])
        b.manifest["benchmark_reference_files"] = [{"path": "ref_a", "stock_sha256": "wrong"}]
        with self.assertRaisesRegex(ValueError, "reference identity"):
            compose.compose_artifacts(self.parent, [a, b], self.base.get)

    def test_real_s008_source_inventory_has_no_export(self):
        with patch.object(compose, "export_foundation") as exporting:
            plan = compose.compose_candidates(["S008-selector-output"])
        exporting.assert_not_called()
        self.assertEqual(plan["validation_families"], ["selector"])
        self.assertEqual(len(plan["updates"]), 3)
        self.assertEqual(plan["constituents"][0]["patch_sha256"],
                         "21a6aeb9f7936dde7c3caca978e6d887ae5803e1bdfa66016729b87b0e82f53e")

    def test_real_s013_s016_shared_source_merge_without_export(self):
        # Exercise real shared-file hunks; this is no survivor selection/export.
        with patch.object(compose, "export_foundation") as exporting:
            plan = compose.compose_candidates(["S013-marlin-workspace", "S016-indexed-silu"])
        exporting.assert_not_called()
        source = plan["updates"]["python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py"]
        self.assertIn("def _marlin_workspace(", source)
        self.assertIn("workspace = self._marlin_workspace(hidden_states.device)", source)
        self.assertIn("marlin_indexed_silu_and_mul(", source)
        self.assertIn("return_inactive_prefix_count=True", source)
        self.assertNotIn("has_inactive_prefix_count=expert_map is None", source)
        self.assertEqual(plan["validation_families"], ["marlin_workspace", "indexed_silu"])
        reverse = compose.compose_candidates(["S016-indexed-silu", "S013-marlin-workspace"])
        self.assertEqual(plan["updates"], reverse["updates"])

    def test_export_uses_composite_family_and_keeps_subsystem_requirements(self):
        child = artifact("selector", {OTHER: "value = 8\n"}, family="selector")
        plan = compose.compose_artifacts(self.parent, [child], self.base.get)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            def fake_export(name, family, updates):
                self.assertEqual(family, "foundation_composite")
                self.assertEqual(updates, plan["updates"])
                directory = root / "candidates" / name
                directory.mkdir(parents=True)
                (directory / "manifest.json").write_text(json.dumps({"family": family}))
                (directory / "parents.json").write_text(json.dumps({"status": "UNTESTED"}))
            with patch.object(compose, "ROOT", root), patch.object(compose, "export_foundation", fake_export):
                manifest = compose.export_composition("test-composite", plan)
                self.assertEqual(manifest["validation_families"], ["selector"])
                self.assertEqual(manifest["composition"]["constituents"], plan["constituents"])
                with self.assertRaisesRegex(ValueError, "overwrite"):
                    compose.export_composition("test-composite", plan)

    def test_ambiguous_composite_without_validation_families_is_rejected(self):
        child = artifact("child", {OTHER: "value = 8\n"}, family="foundation_composite")
        with self.assertRaisesRegex(ValueError, "concrete subsystem"):
            compose.compose_artifacts(self.parent, [child], self.base.get)


if __name__ == "__main__":
    unittest.main()
