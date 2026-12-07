"""Resolve archived artifact paths inside a relocated EAAF installation."""

from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path, PurePosixPath
from typing import Any

_ARCHIVE_PROJECT = PurePosixPath("/data/WJR/gesubnet_agent/1_audit_framework_v2")
_ARCHIVE_ASSETS = _ARCHIVE_PROJECT.parent
_ARCHIVE_GESUBNET = PurePosixPath("/data/WJR/GeSubNet")
_SOURCE_ALIASES = Path(__file__).resolve().parents[1] / "reproduction/legacy_source_paths.json"


def project_root() -> Path:
    """Infer the root from the installed scripts unless a launcher overrides it."""
    return Path(os.environ.get("EAAF_PROJECT_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve()


def select_project_root(root: Path) -> Path:
    """Give subprocesses and dynamically imported runners the same explicit root."""
    root = root.expanduser().resolve()
    os.environ["EAAF_PROJECT_ROOT"] = str(root)
    return root


def _configured_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, default)).expanduser().resolve()


def _mounts(root: Path) -> tuple[tuple[PurePosixPath, Path], ...]:
    original_layout = root.as_posix() == str(_ARCHIVE_PROJECT)
    assets = _configured_path("EAAF_ASSET_ROOT", root.parent if original_layout else root)
    gesubnet = _configured_path(
        "EAAF_GESUBNET_ROOT", Path(str(_ARCHIVE_GESUBNET)) if original_layout else assets / "GeSubNet"
    )
    return ((_ARCHIVE_PROJECT, root), (_ARCHIVE_ASSETS, assets), (_ARCHIVE_GESUBNET, gesubnet))


@lru_cache(maxsize=1)
def _source_aliases() -> dict[str, str]:
    return json.loads(_SOURCE_ALIASES.read_text(encoding="utf-8"))


def resolve_release_path(path: str | Path, root: Path | None = None) -> Path:
    """Translate known frozen prefixes. Leave caller-supplied absolute paths usable."""
    root = project_root() if root is None else Path(root).expanduser().resolve()
    source = PurePosixPath(os.fspath(path))
    for prefix, destination in _mounts(root):
        if source == prefix or prefix in source.parents:
            suffix = source.relative_to(prefix)
            if ".." in suffix.parts:
                raise ValueError(f"Archived paths cannot contain parent traversal: {path}")
            if prefix != _ARCHIVE_GESUBNET and (alias := _source_aliases().get(suffix.as_posix())):
                return root / alias
            return destination.joinpath(*suffix.parts)
    native = Path(path).expanduser()
    if native.is_absolute():
        return native
    return root / _source_aliases().get(native.as_posix(), native)


def relocate_manifest_paths(value: Any, root: Path | None = None) -> Any:
    """Translate archived absolute path values in memory without changing file hashes."""
    root = project_root() if root is None else Path(root).expanduser().resolve()
    mounts = _mounts(root)

    def relocate(item: Any) -> Any:
        if isinstance(item, dict):
            return {key: relocate(nested) for key, nested in item.items()}
        if isinstance(item, list):
            return [relocate(nested) for nested in item]
        if isinstance(item, str) and item.startswith("/data/WJR/"):
            return str(resolve_release_path(item, root)) if any(
                item == str(prefix) or item.startswith(str(prefix) + "/") for prefix, _ in mounts
            ) else item
        return item

    return relocate(value)
