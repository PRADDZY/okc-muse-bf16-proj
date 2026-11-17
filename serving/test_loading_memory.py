import hashlib
from pathlib import Path
import tempfile
import unittest

from serving.bench_loading_memory import reference_sources, snapshot_summary


class LoadingProtocolTests(unittest.TestCase):
    def test_split_blocks_are_distinct_from_releasable_segments(self):
        result = snapshot_summary([
            {'blocks': [{'state': 'active_allocated', 'size': 288}, {'state': 'inactive', 'size': 224}]},
            {'blocks': [{'state': 'inactive', 'size': 512}]},
            {'blocks': [{'state': 'active_awaiting_free', 'size': 1}, {'state': 'inactive', 'size': 224}]}])
        self.assertEqual(result['inactive_in_live_segments_bytes'], 448)
        self.assertEqual(result['wholly_inactive_bytes'], 512)
        self.assertEqual(result['stranded_block_histogram_bytes'], {'224': 2})

    def test_source_restoration_even_when_child_fails(self):
        sha = lambda value: hashlib.sha256(value).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            root, reference = Path(directory) / 'root', Path(directory) / 'reference'
            root.mkdir(); reference.mkdir()
            (root / 'a.py').write_bytes(b'candidate')
            (reference / 'a.py').write_bytes(b'parent')
            manifest = {'files': [{'path': 'a.py', 'candidate_sha256': sha(b'candidate'), 'stock_sha256': sha(b'stock')}]}
            parent = {'files': [{'path': 'a.py', 'candidate_sha256': sha(b'parent')}]}
            with self.assertRaisesRegex(RuntimeError, 'child'):
                with reference_sources(root, reference, manifest, parent):
                    self.assertEqual((root / 'a.py').read_bytes(), b'parent')
                    raise RuntimeError('child failed')
            self.assertEqual((root / 'a.py').read_bytes(), b'candidate')
            (reference / 'a.py').write_bytes(b'wrong parent')
            with self.assertRaisesRegex(ValueError, 'Parent source mismatch'):
                with reference_sources(root, reference, manifest, parent):
                    self.fail('Unattested source must never run')
            self.assertEqual((root / 'a.py').read_bytes(), b'candidate')


if __name__ == '__main__':
    unittest.main()
