"""Verify the file contents of the independently versioned research increments."""

from pathlib import Path
import hashlib
import json
import sys


def main():
    root = Path(__file__).resolve().parent
    errors = []
    count = 0
    for name in ("audio-event-detection", "visual-world-memory"):
        component = root / name
        manifest = json.loads((component / "baseline.json").read_text(encoding="utf-8"))
        if (component / "VERSION").read_text(encoding="utf-8").strip() != manifest["version"]:
            errors.append(f"{name}: version differs from the manifest")
        for relative, expected in manifest["files"].items():
            path = (component / relative).resolve()
            if not path.is_relative_to(component.resolve()):
                errors.append(f"{name}: invalid path {relative}")
                continue
            if not path.is_file():
                errors.append(f"{name}: missing {relative}")
                continue
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                errors.append(f"{name}: changed {relative}")
            count += 1
        print(f"{name}: version {manifest['version']}, {len(manifest['files'])} recorded files")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Verified {count} files against the component baselines.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
