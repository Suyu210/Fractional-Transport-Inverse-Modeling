"""Compare historical records to original, pre-refactor source fingerprints.

The old records cannot verify the new package: public-path edits necessarily
change source hashes. The original fingerprints were checked during migration
and retained separately, without relabeling old results as new runs.
"""

import json
from pathlib import Path


def assert_historical_hashes(test_case, recorded):
    manifest = json.loads((Path(__file__).parent / "fixtures" /
                           "historical_source_hashes.json").read_text(encoding="utf-8"))
    expected = manifest["sha256"]
    for name, fingerprint in recorded.items():
        test_case.assertIn(name, expected, name)
        test_case.assertEqual(fingerprint, expected[name], name)
