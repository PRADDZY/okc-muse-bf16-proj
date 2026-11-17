import copy
import unittest

from serving.review_loading_memory import GIB, recovery_gate, child_identity, storage_preserved, PARENT_SHA


class RecoveryGateTests(unittest.TestCase):
    def test_wrong_child_identity_rejected(self):
        arm = {'arm': 'parent', 'seed': 1301, 'torch_version': 'pinned',
               'allocator_backend': 'native', 'allocator_environment': {}}
        session = {'seed': 1301, 'candidate_patch_sha256': 'candidate', 'parent_patch_sha256': PARENT_SHA,
                   'arms': {'parent': arm, 'candidate': dict(arm, arm='candidate')}}
        child_identity(session, 'candidate')
        for key, value in [('arm', 'parent'), ('seed', 1302), ('torch_version', 'different')]:
            bad = copy.deepcopy(session)
            bad['arms']['candidate'][key] = value
            with self.assertRaises(ValueError):
                child_identity(bad, 'candidate')
        session['parent_patch_sha256'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'source identity'):
            child_identity(session, 'candidate')

    def test_dropped_or_shared_weight_storage_rejected(self):
        arms = {}
        for arm, size in [('parent', 54358272000), ('candidate', 54358302720)]:
            arms[arm] = {'torch_version': 'pinned', 'allocator_backend': 'native', 'allocator_environment': {},
                         'checkpoint_inventory': {'unique_storage_bytes': 54358287360, 'unique_storage_count': 540},
                         'final_inventory': {'unique_storage_bytes': size, 'unique_storage_count': 540},
                         'measurements': [{'allocated_bytes': size}]}
        old = {'arms': arms}
        storage_preserved(old, old)
        bad = copy.deepcopy(old)
        bad['arms']['candidate']['final_inventory']['unique_storage_count'] = 539
        with self.assertRaisesRegex(ValueError, 'missing or aliased'):
            storage_preserved(old, bad)

    def test_recovery_and_absolute_floor_both_required(self):
        baseline = {'parent': {'reserved_bytes': 50 * GIB}, 'candidate': {'reserved_bytes': 63 * GIB}}
        repaired = {'parent': {'reserved_bytes': 50 * GIB, 'allocated_bytes': 50 * GIB},
                    'candidate': {'reserved_bytes': 50 * GIB, 'allocated_bytes': 50 * GIB}}
        self.assertEqual(recovery_gate(baseline, repaired)['recovery_fraction'], 1)
        bad = copy.deepcopy(repaired)
        bad['candidate']['reserved_bytes'] += GIB
        # More than90% recovery still fails the independent0.5GiB gate.
        with self.assertRaisesRegex(ValueError, '0.5GiB'):
            recovery_gate(baseline, bad)
        bad['candidate']['reserved_bytes'] += GIB
        with self.assertRaisesRegex(ValueError, '90%'):
            recovery_gate(baseline, bad)


if __name__ == '__main__':
    unittest.main()
