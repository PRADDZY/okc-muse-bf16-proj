"""S032 real-artifact provenance and two-subsystem composition contracts."""
import ast
import unittest

from serving import build_s032 as candidate
from serving import compose_foundations as compose


class S032CompositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = candidate.composition_plan()

    def test_exact_s018_source_and_flags_preserved(self):
        parent = self.plan['parent']
        self.assertEqual(parent.manifest['patch_sha256'], candidate.PARENT_SHA)
        for path, original in parent.sources.items():
            self.assertEqual(self.plan['sources'][path], original)
        self.assertEqual(parent.flags, b'# No launch overrides.\r\n' if b'\r\n' in parent.flags
                         else b'# No launch overrides.\n')

    def test_only_two_explicit_validated_deltas(self):
        self.assertEqual(set(self.plan['updates']), candidate.EXPECTED_CHANGES)
        self.assertEqual(self.plan['validation_families'], candidate.FAMILIES)
        self.assertEqual({x['candidate']: x['patch_sha256'] for x in self.plan['constituents']},
                         candidate.CONSTITUENTS)
        self.assertEqual(set(self.plan['sources']) - set(self.plan['parent'].sources),
                         candidate.EXPECTED_CHANGES)

    def test_existing_benchmarks_reconstruct_identical_subsystem_inputs(self):
        refs = self.plan['reference_identity']
        self.assertGreaterEqual(len(refs), 6)
        self.assertTrue({candidate.BF16, candidate.FINALIZE, candidate.BACKEND}
                        <= {entry['path'] for entry in refs})
        for entry in refs:
            self.assertEqual(entry['S007_sha256'], entry['S018_sha256'])
        self.assertIn('bench_bf16_finalize.py', self.plan['harness_sha256'])
        self.assertIn('bench_fa3_scheduler_integration.py', self.plan['harness_sha256'])

    def test_target_config_is_pinned_and_shared(self):
        self.assertEqual(compose.sha256(self.plan['config']), candidate.CONFIG_SHA)

    def test_subsystem_source_identity_and_readable_python(self):
        for entry in self.plan['constituents']:
            for path, expected in entry['source_sha256'].items():
                self.assertEqual(compose.sha256(self.plan['sources'][path].encode()), expected)
        for path, source in self.plan['sources'].items():
            if path.endswith('.py'):
                ast.parse(source, filename=path)
            self.assertLessEqual(max(map(len, source.splitlines()), default=0), 400)

    def test_no_rejected_or_unrelated_delta_enters_composition(self):
        parent_moe = self.plan['parent'].sources[candidate.build.MUSE]
        self.assertEqual(self.plan['sources'][candidate.build.MUSE], parent_moe)
        self.assertNotIn('marlin_route_buckets', parent_moe)
        self.assertNotIn('materialize_window', '\n'.join(self.plan['updates'].values()))
        self.assertIn('EXACT_COMPOSITION_GPU_UNTESTED', (candidate.ROOT / 'build_s032.py').read_text())


if __name__ == '__main__':
    unittest.main()
