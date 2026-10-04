"""Repository-relative inputs, immutable historical results, and fresh outputs.

This research package is used from an editable checkout so that the code,
protocols, data, and evidence tables remain together.
"""

from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = SOURCE_ROOT.parents[1]
DATA_ROOT = REPOSITORY_ROOT / "data"
CONFIG_ROOT = REPOSITORY_ROOT / "experiments" / "configs"
ARCHIVE_ROOT = REPOSITORY_ROOT / "reports" / "archive"
OUTPUT_ROOT = REPOSITORY_ROOT / "outputs"


def result_path(family: str, *parts: str) -> Path:
    """Read a fresh result if present, otherwise use the historical archive.

    Callers write directly to OUTPUT_ROOT. This function must not be used as
    an output destination, because its fallback is immutable evidence.
    """
    fresh = OUTPUT_ROOT.joinpath(family, *parts)
    return fresh if fresh.exists() else ARCHIVE_ROOT.joinpath(family, *parts)
