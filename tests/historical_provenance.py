"""Compare archived results with the source versions used to generate them.

These fingerprints identify the original experimental code. They differ from
the packaged modules, whose imports and paths have changed. Matching a saved
fingerprint checks historical provenance; it does not repeat a calculation.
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
