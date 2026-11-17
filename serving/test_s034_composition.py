"""Source-only identity and rejection tests for the additive FA3 candidate."""
import copy
from functools import lru_cache
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from serving import build_s034 as candidate
from serving import compose_foundations as compose


class CompositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.read_base = staticmethod(lru_cache(None)(compose.read_base_source))
        cls.artifacts = tuple(compose.load_artifact(candidate.ROOT / "candidates" / name, cls.read_base)
                              for name in (candidate.COMMON, candidate.PARENT, candidate.ADDITION))

    def plan(self, artifacts=None):
        return candidate.source_plan(*(artifacts or self.artifacts), self.read_base)

    def test_only_attention_changes_and_all_fourteen_grouped_files_are_exact(self):
        plan = self.plan()
        parent, addition = self.artifacts[1:]
        self.assertEqual(set(plan["updates"]), {candidate.BACKEND})
        self.assertEqual(len(plan["sources"]), 15)
        self.assertEqual(len(plan["preserved_parent_source_sha256"]), 14)
        for name, source in parent.sources.items():
            self.assertEqual(plan["sources"][name], source)
            self.assertEqual(plan["preserved_parent_source_sha256"][name], compose.sha256(source.encode()))
        self.assertEqual(plan["sources"][candidate.BACKEND], addition.sources[candidate.BACKEND])
        self.assertEqual(parent.flags, addition.flags)
        self.assertNotIn("python/sglang/kernels/ops/moe/muse_spark_post_expert_finalize_triton.py", plan["sources"])

    def test_actual_harness_inputs_and_donor_sources_are_identical(self):
        plan = self.plan()
        self.assertEqual(plan["validation_families"], [candidate.FAMILY])
        self.assertEqual(len(plan["reference_identity"]), 4)
        for record in plan["reference_identity"]:
            self.assertEqual(record["S007_sha256"], record["S029b_sha256"])
        self.assertEqual(compose.sha256(self.read_base(candidate.BACKEND).encode()), candidate.PARENT_BACKEND_SHA)
        self.assertNotIn("def _get_verify_scheduler_metadata", self.read_base(candidate.BACKEND))
        self.assertIn("def _get_verify_scheduler_metadata", plan["sources"][candidate.BACKEND])

    def test_pinned_input_hashes_cannot_silently_change(self):
        for index in range(3):
            with self.subTest(index=index):
                artifacts = copy.deepcopy(self.artifacts)
                artifacts[index].manifest["patch_sha256"] = "changed"
                with self.assertRaisesRegex(ValueError, "Pinned artifact identity"):
                    self.plan(artifacts)

    def test_changed_flags_are_rejected(self):
        for index in (1, 2):
            with self.subTest(index=index):
                artifacts = copy.deepcopy(self.artifacts)
                artifacts[index].flags += b"--different-launch\n"
                with self.assertRaisesRegex(ValueError, "Launch flags"):
                    self.plan(artifacts)

    def test_changed_parent_attention_input_is_rejected(self):
        artifacts = copy.deepcopy(self.artifacts)
        artifacts[1].sources[candidate.BACKEND] = self.read_base(candidate.BACKEND) + "\n# other change\n"
        with self.assertRaisesRegex(ValueError, "14-file S029b"):
            self.plan(artifacts)

    def test_undeclared_or_additional_donor_changes_are_rejected(self):
        artifacts = copy.deepcopy(self.artifacts)
        extra = "python/sglang/unrelated.py"
        artifacts[2].sources[extra] = "# extra change\n"
        with self.assertRaisesRegex(ValueError, "Declared parent-relative"):
            self.plan(artifacts)
        artifacts[2].manifest["changed_from_parent"].append(extra)
        with self.assertRaisesRegex(ValueError, "Only the declared S027"):
            self.plan(artifacts)

    def test_harness_and_configuration_provenance_is_unchanged(self):
        plan = candidate.composition_plan()
        addition = self.artifacts[2]
        self.assertEqual(plan["harness_sha256"], addition.manifest["harness_sha256"])
        self.assertEqual(compose.sha256(plan["config"]), candidate.CONFIG_SHA)
        for path, source in plan["sources"].items():
            if path.endswith(".py"):
                compile(source, path, "exec")

    def test_existing_artifact_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "candidates" / candidate.NAME).mkdir(parents=True)
            with patch.object(candidate, "ROOT", root), patch.object(candidate.build, "export") as export:
                with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
                    candidate.main()
                export.assert_not_called()


if __name__ == "__main__":
    unittest.main()
