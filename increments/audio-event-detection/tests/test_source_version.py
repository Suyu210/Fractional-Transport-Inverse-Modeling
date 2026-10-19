"""A clean checkout reproduces the published official metadata version."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("audit_data", ROOT / "scripts/audit_data.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class SourceVersionTests(unittest.TestCase):
    def test_clean_acquisition_uses_published_commit_and_cached_offline_reuse(self):
        requested = []

        def fetch(url):
            requested.append(url)
            if url.endswith("/config.py"):
                return b"labels_soft = ['speech']\nlabels_hard = ['speech']\n"
            return b"filename\nscene_00.wav\n"

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            errors = []
            with patch.object(audit, "get_bytes", side_effect=fetch):
                splits, classes = audit.official_metadata(root, False, False, errors)
            self.assertEqual(errors, [])
            self.assertEqual(len(requested), 16)
            self.assertTrue(all(f"/{audit.PINNED_COMMIT}/" in url for url in requested))
            self.assertEqual(splits["source_commit"], audit.PINNED_COMMIT)
            self.assertEqual(classes["evaluation_labels"], ["speech"])
            with patch.object(audit, "get_bytes", side_effect=AssertionError("Offline fetch")):
                cached_splits, cached_classes = audit.official_metadata(root, True, False, errors)
            self.assertEqual(errors, [])
            self.assertEqual(splits, cached_splits)
            self.assertEqual(classes, cached_classes)


if __name__ == "__main__":
    unittest.main()

