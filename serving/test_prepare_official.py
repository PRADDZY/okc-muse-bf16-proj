"""Preparation records cannot replace receipts for submitted jobs."""
from pathlib import Path
import tempfile
import unittest

from serving.prepare_official import preparation_path


class PreparationTests(unittest.TestCase):
    def test_separate_attempts_preserve_original_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            receipt = root / "official-prepared.json"
            receipt.write_text('{"status":"APPROVED_CHECK_SUBMITTED","job_id":"original"}')
            original = receipt.read_bytes()
            first = preparation_path(root, "users1-first")
            first.parent.mkdir()
            first.write_text("{}")
            with self.assertRaises(ValueError):
                preparation_path(root, "users1-first")
            self.assertNotEqual(first, preparation_path(root, "users1-second"))
            self.assertEqual(receipt.read_bytes(), original)

    def test_attempt_cannot_escape_preparations(self):
        for attempt in ("../overwrite", "/absolute", "a/b", "", "a" * 97):
            with self.subTest(attempt=attempt), self.assertRaises(ValueError):
                preparation_path(Path("candidate"), attempt)


if __name__ == "__main__":
    unittest.main()
