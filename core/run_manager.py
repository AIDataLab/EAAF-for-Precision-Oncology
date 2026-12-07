"""Run-directory and manifest management."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from core.exceptions import RunStateError


SAFE_TOKEN_PATTERN = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_token(value: Any) -> str:
    text = str(value).strip()
    text = SAFE_TOKEN_PATTERN.sub("-", text)
    text = text.strip("-_.")
    return text or "unknown"


@dataclass(frozen=True)
class RunPaths:
    run_root: Path
    stage_dir: Path
    outputs_dir: Path
    diagnostics_dir: Path
    logs_dir: Path
    cache_dir: Path
    manifest_path: Path

    def to_dict(self) -> dict[str, str]:
        return {key: str(value) for key, value in asdict(self).items()}


class RunManager:
    """Create one immutable run namespace and maintain its manifest."""

    def __init__(
        self,
        framework_root: Path,
        dataset: str,
        stage: str,
        method: str | None = None,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.framework_root = Path(framework_root).resolve()
        self.dataset = safe_token(dataset)
        self.stage = safe_token(stage)
        self.method = safe_token(method) if method else None
        self.created_at = datetime.now().isoformat(timespec="seconds")
        self.run_id = run_id or self._build_run_id()
        self.paths = self._create_paths()
        self.manifest = self._initialize_manifest(metadata or {})
        self.write_manifest()

    def _build_run_id(self) -> str:
        timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        parts = [self.dataset, self.stage]
        if self.method:
            parts.append(self.method)
        entropy = "|".join(parts + [self.created_at])
        suffix = hashlib.sha1(entropy.encode("utf-8")).hexdigest()[:6]
        return "_".join(parts + [timestamp, suffix])

    def _create_paths(self) -> RunPaths:
        runs_dir = self.framework_root / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        run_root = runs_dir / self.run_id
        if run_root.exists() and any(run_root.iterdir()):
            raise RunStateError(f"Run directory already exists and is not empty: {run_root}")

        stage_dir = run_root / ("01_native_audit" if self.stage == "native_audit" else self.stage)
        if self.method:
            stage_dir = stage_dir / self.method

        outputs_dir = stage_dir / "outputs"
        diagnostics_dir = stage_dir / "diagnostics"
        logs_dir = stage_dir / "logs"
        cache_dir = self.framework_root / "cache" / self.run_id

        for directory in [run_root, stage_dir, outputs_dir, diagnostics_dir, logs_dir, cache_dir]:
            directory.mkdir(parents=True, exist_ok=True)

        return RunPaths(
            run_root=run_root,
            stage_dir=stage_dir,
            outputs_dir=outputs_dir,
            diagnostics_dir=diagnostics_dir,
            logs_dir=logs_dir,
            cache_dir=cache_dir,
            manifest_path=run_root / "run_manifest.json",
        )

    def _initialize_manifest(self, metadata: dict[str, Any]) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "framework_version": "2.0.0",
            "dataset": self.dataset,
            "stage": self.stage,
            "method": self.method,
            "created_at": self.created_at,
            "updated_at": self.created_at,
            "status": "INITIALIZED",
            "paths": self.paths.to_dict(),
            "metadata": metadata,
            "outputs": {},
            "validation": {},
        }

    def update(
        self,
        *,
        status: str | None = None,
        metadata: dict[str, Any] | None = None,
        outputs: dict[str, Any] | None = None,
        validation: dict[str, Any] | None = None,
    ) -> None:
        if status is not None:
            self.manifest["status"] = str(status)
        if metadata:
            self.manifest.setdefault("metadata", {}).update(metadata)
        if outputs:
            self.manifest.setdefault("outputs", {}).update(outputs)
        if validation:
            self.manifest.setdefault("validation", {}).update(validation)
        self.manifest["updated_at"] = datetime.now().isoformat(timespec="seconds")
        self.write_manifest()

    def write_manifest(self) -> None:
        temporary = self.paths.manifest_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self.manifest, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        temporary.replace(self.paths.manifest_path)
