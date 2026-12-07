"""Check the recorded inputs for a reproducibility profile before launching it."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path, manifest: dict, profile: str) -> tuple[int, list[str]]:
    records = manifest["profiles"][profile]["files"]
    errors = []
    for record in records:
        relative = Path(record["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Manifest paths must be checkout-relative: {relative}")
        path = root / relative
        if not path.is_file():
            errors.append(f"MISSING {relative}")
        elif path.stat().st_size != record["bytes"]:
            errors.append(f"SIZE MISMATCH {relative}")
        elif file_sha256(path) != record["sha256"]:
            errors.append(f"SHA-256 MISMATCH {relative}")
    return len(records), errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    manifest_file = args.manifest or args.root / "reproduction" / "frozen-inputs.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if args.list:
        for name, profile in manifest["profiles"].items():
            print(f"{name} ({len(profile['files'])} files): {profile['description']}")
        return 0
    if args.profile not in manifest["profiles"]:
        parser.error("Choose a profile from --list.")
    count, errors = verify(args.root, manifest, args.profile)
    for error in errors:
        print(error)
    if errors:
        print(f"FAIL {args.profile}: {len(errors)} of {count} files invalid")
        return 1
    print(f"PASS {args.profile}: {count} verified files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
