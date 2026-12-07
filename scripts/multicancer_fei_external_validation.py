#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from eaaf_release_paths import project_root, resolve_release_path
from typing import Any, Optional

import numpy as np
import pandas as pd


PROTOCOL = "MULTICANCER_FEI_EXTERNAL_VALIDATION_V1_0"

DEFAULT_ROOT = project_root()
DEFAULT_STEP240 = (
    DEFAULT_ROOT / "runs/multicancer_fei/240_fei_graph_context_v1_2"
)
DEFAULT_OUTPUT = (
    DEFAULT_ROOT / "runs/multicancer_fei/250_fei_external_validation_v1_0"
)

STAGE17_REL = Path("scripts/frozen/biological_validation.py")
STAGE18_REL = Path("scripts/frozen/refine_biological_specificity.py")

FROZEN_STAGE17_SHA256 = (
    "209bfb82ea4a73b68ea5cf48ae35f2d1af5ffd6be3a08f1b68a8b73f33fe2274"
)
FROZEN_STAGE18_SHA256 = (
    "2491bd959c3d37d8afa29fa05d3c0fa8fca5877b259b6eb375710bea6758a7f7"
)

DEFAULT_STRING_LINKS = resolve_release_path('/data/WJR/gesubnet_agent/1_native_gen_network_explainer/04_biological_validation/external_databases/raw/9606.protein.physical.links.v12.0.txt.gz')
DEFAULT_STRING_INFO = resolve_release_path('/data/WJR/gesubnet_agent/1_native_gen_network_explainer/04_biological_validation/external_databases/raw/9606.protein.info.v12.0.txt.gz')
DEFAULT_REACTOME = resolve_release_path('/data/WJR/gesubnet_agent/1_native_gen_network_explainer/04_biological_validation/external_databases/reatcome/ReactomePathways.gmt')

FROZEN_RESOURCE_SHA256 = {
    "string_physical_links":
        "1ca87209a93cf7685e9c2997fbcfbfc69fedc6a803ccc1df917318a651df0823",
    "string_protein_info":
        "144de4b0d98c6a7dfde6ddc2591cf88657f27b989eadff4f501450c3ed1f0f1c",
    "reactome_gmt":
        "89983d5c1f0af11c52edfeee7323eb425580ac6281d387a528562ab1787ce56b",
}

STRING_MIN_SCORE = 400.0
REACTOME_MIN_PATHWAY_SIZE = 5
REACTOME_MAX_PATHWAY_SIZE = 200
MAX_SHARED_PATHWAYS = 25

EVALUATION_ONLY_COLUMNS = {
    "is_injected",
    "injection_id",
    "injection_type",
    "is_injected_for_evaluation",
    "evaluation_method",
    "replaced_edge_key",
    "replaced_skeleton_edge_key",
    "replaced_baseline_identity",
    "baseline_absent_from_all_methods",
    "fei_label",
    "injection_label",
    "slot_origin",
    "match_distance",
}

LEGACY_CONTEXT_REQUIRED = {
    "run_id",
    "dataset",
    "subtype",
    "skeleton_gene_a",
    "skeleton_gene_b",
    "skeleton_edge_key",
    "supporting_methods",
    "positive_native_methods",
    "positive_native_method_count",
    "positive_native_families",
    "positive_native_family_count",
    "native_status_by_method_json",
    "method_evidence_json",
    "context_status",
    "context_warning_codes",
    "direction_status",
    "local_topology_status",
    "common_neighbor_percentile",
}

BIOLOGICAL_REQUIRED = {
    "dataset",
    "subtype",
    "skeleton_gene_a",
    "skeleton_gene_b",
    "skeleton_edge_key",
    "context_status",
    "biological_status_raw",
    "biological_status",
    "qualified_any_external_support",
    "qualified_multi_source_external_support",
    "string_physical_qualified_match",
    "reactome_specific_shared_pathway_match",
    "biological_specificity_warning_codes",
}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def archive_dir(path: Path) -> Optional[Path]:
    if not path.exists():
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive = (
        path.parent
        / "_step250_previous_outputs"
        / f"{path.name}_{stamp}"
    )
    archive.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(archive))
    print(f"[ARCHIVE] {path} -> {archive}", flush=True)
    return archive


def pair_key(subtype: Any, a: Any, b: Any) -> str:
    left, right = sorted([str(a).strip(), str(b).strip()])
    return f"{int(subtype)}::{left}__PAIR__{right}"


def verify_hash(
    path: Path,
    expected: str,
    *,
    label: str,
    allow_drift: bool,
) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"{label} missing: {path}")
    actual = sha256_file(path)
    if actual != expected and not allow_drift:
        raise RuntimeError(
            f"{label} provenance drift: {path}; "
            f"expected={expected}, actual={actual}"
        )
    return actual


def verify_global_provenance(
    *,
    root: Path,
    string_links: Path,
    string_info: Path,
    reactome: Path,
    allow_drift: bool,
) -> dict[str, Any]:
    stage17 = (root / STAGE17_REL).resolve()
    stage18 = (root / STAGE18_REL).resolve()

    stage17_sha = verify_hash(
        stage17,
        FROZEN_STAGE17_SHA256,
        label="Stage17",
        allow_drift=allow_drift,
    )
    stage18_sha = verify_hash(
        stage18,
        FROZEN_STAGE18_SHA256,
        label="Stage18",
        allow_drift=allow_drift,
    )
    links_sha = verify_hash(
        string_links,
        FROZEN_RESOURCE_SHA256["string_physical_links"],
        label="STRING physical links",
        allow_drift=allow_drift,
    )
    info_sha = verify_hash(
        string_info,
        FROZEN_RESOURCE_SHA256["string_protein_info"],
        label="STRING protein info",
        allow_drift=allow_drift,
    )
    reactome_sha = verify_hash(
        reactome,
        FROZEN_RESOURCE_SHA256["reactome_gmt"],
        label="Reactome GMT",
        allow_drift=allow_drift,
    )

    return {
        "stage17": {
            "path": str(stage17),
            "sha256": stage17_sha,
            "expected_sha256": FROZEN_STAGE17_SHA256,
        },
        "stage18": {
            "path": str(stage18),
            "sha256": stage18_sha,
            "expected_sha256": FROZEN_STAGE18_SHA256,
        },
        "string_physical_links": {
            "path": str(string_links),
            "sha256": links_sha,
            "expected_sha256":
                FROZEN_RESOURCE_SHA256["string_physical_links"],
        },
        "string_protein_info": {
            "path": str(string_info),
            "sha256": info_sha,
            "expected_sha256":
                FROZEN_RESOURCE_SHA256["string_protein_info"],
        },
        "reactome_gmt": {
            "path": str(reactome),
            "sha256": reactome_sha,
            "expected_sha256":
                FROZEN_RESOURCE_SHA256["reactome_gmt"],
        },
        "provenance_drift_allowed": bool(allow_drift),
    }


def run_logged(
    cmd: list[str],
    *,
    cwd: Path,
    log_path: Path,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    print("[RUN] " + " ".join(map(str, cmd)), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )

    if proc.returncode != 0:
        try:
            lines = log_path.read_text(
                encoding="utf-8",
                errors="replace",
            ).splitlines()
            tail = "\n".join(lines[-80:])
        except Exception:
            tail = "<unable to read log>"
        raise RuntimeError(
            f"Command failed rc={proc.returncode}: {' '.join(cmd)}\n"
            f"--- log tail: {log_path} ---\n{tail}"
        )


def verify_step240_run(
    *,
    run_dir: Path,
    dataset: str,
    subtype: int,
    ratio: float,
    seed: int,
) -> tuple[Path, Path, dict[str, Any]]:
    formal = run_dir / "03_graph_context"
    cache = run_dir / "cache/03_graph_context"

    context = formal / "context_audited_edges.parquet"
    method_context = formal / "method_edge_context_v1_0.parquet"
    manifest_path = formal / "run_manifest.json"
    validation_path = cache / "context_validation.json"

    for p in (
        context,
        method_context,
        manifest_path,
        validation_path,
    ):
        if not p.is_file():
            raise FileNotFoundError(p)

    manifest = read_json(manifest_path)
    validation = read_json(validation_path)

    if manifest.get("status") != "GRAPH_CONTEXT_AUDIT_PASS":
        raise RuntimeError(
            "Step240 per-run manifest not GRAPH_CONTEXT_AUDIT_PASS: "
            f"{manifest.get('status')}"
        )
    if validation.get("status") != "PASSED":
        raise RuntimeError(
            "Step240 context validation not PASSED: "
            f"{validation.get('status')}"
        )

    if str(manifest.get("dataset")).upper() != dataset.upper():
        raise RuntimeError("Step240 dataset mismatch")
    if int(manifest.get("subtype")) != int(subtype):
        raise RuntimeError("Step240 subtype mismatch")
    if abs(float(manifest.get("ratio")) - float(ratio)) > 1e-12:
        raise RuntimeError("Step240 ratio mismatch")
    if int(manifest.get("seed")) != int(seed):
        raise RuntimeError("Step240 seed mismatch")

    context_sha = sha256_file(context)
    if manifest.get("context_audited_edges_sha256") != context_sha:
        raise RuntimeError("Step240 context SHA mismatch in manifest")
    if validation.get("context_audited_edges_sha256") != context_sha:
        raise RuntimeError("Step240 context SHA mismatch in validation")

    firewall = manifest.get("resource_firewall") or {}
    required_false = (
        "reference_evidence_map_used",
        "biogrid_used",
        "reactome_used",
        "benchmark_labels_used",
        "fei_labels_used",
        "synthetic_truth_used",
    )
    bad = {
        k: firewall.get(k)
        for k in required_false
        if firewall.get(k) is not False
    }
    if bad:
        raise RuntimeError(
            f"Step240 resource firewall invalid: {bad}"
        )

    table = pd.read_parquet(context)
    leaked = sorted(EVALUATION_ONLY_COLUMNS.intersection(table.columns))
    if leaked:
        raise RuntimeError(
            "FEI evaluation columns leaked into Step240 context: "
            + ", ".join(leaked)
        )

    missing = sorted(LEGACY_CONTEXT_REQUIRED.difference(table.columns))
    if missing:
        raise RuntimeError(
            "Step240 context is not Stage17-compatible; missing: "
            + ", ".join(missing)
        )

    keys = [
        pair_key(s, a, b)
        for s, a, b in zip(
            table["subtype"],
            table["skeleton_gene_a"],
            table["skeleton_gene_b"],
        )
    ]
    if len(keys) != len(set(keys)):
        raise RuntimeError("Step240 context has duplicate subtype+skeleton keys")

    return context, method_context, manifest


def make_context_bridge(
    *,
    context_path: Path,
    method_context_path: Path,
    run_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    cache = run_dir / "cache/04_biological_validation"
    cache.mkdir(parents=True, exist_ok=True)

    context = pd.read_parquet(context_path).copy()
    method_context = pd.read_parquet(method_context_path).copy()

    # The Step240 v1.2 table is already legacy-compatible.  The bridge is a
    # materialized copy only; no scientific/context field is recomputed.
    missing = sorted(LEGACY_CONTEXT_REQUIRED.difference(context.columns))
    if missing:
        raise RuntimeError(
            "Cannot build Stage17 compatibility bridge; missing fields: "
            + ", ".join(missing)
        )

    bridge_path = (
        cache / "step150_context_for_legacy_biology.parquet"
    )
    context.to_parquet(bridge_path, index=False)

    # Semantic identity QC for all source columns.
    roundtrip = pd.read_parquet(bridge_path)
    if list(roundtrip.columns) != list(context.columns):
        raise RuntimeError("Context bridge changed column order/schema")
    if len(roundtrip) != len(context):
        raise RuntimeError("Context bridge changed row count")

    # Parquet byte hashes need not match after rematerialization; use a
    # deterministic content fingerprint on skeleton identities + source SHA.
    source_sha = sha256_file(context_path)
    bridge_sha = sha256_file(bridge_path)

    payload = {
        "status": "PASSED",
        "created_at_utc": now_utc(),
        "mode": "SCHEMA_ONLY_MATERIALIZATION_NO_CONTEXT_RECOMPUTE",
        "source_context": str(context_path.resolve()),
        "source_context_sha256": source_sha,
        "source_rows": int(len(context)),
        "source_columns": list(context.columns),
        "method_edge_context": str(method_context_path.resolve()),
        "method_edge_context_sha256":
            sha256_file(method_context_path),
        "method_edge_context_rows": int(len(method_context)),
        "bridge_context": str(bridge_path.resolve()),
        "bridge_context_sha256": bridge_sha,
        "bridge_rows": int(len(roundtrip)),
        "native_status_recomputed": False,
        "graph_context_recomputed": False,
        "external_evidence_added_by_bridge": False,
        "fei_labels_read": False,
    }
    write_json(payload, cache / "step150_context_bridge.json")
    return bridge_path, payload


def biological_keys(table: pd.DataFrame) -> list[str]:
    if {
        "skeleton_gene_a",
        "skeleton_gene_b",
        "subtype",
    }.issubset(table.columns):
        return [
            pair_key(s, a, b)
            for s, a, b in zip(
                table["subtype"],
                table["skeleton_gene_a"],
                table["skeleton_gene_b"],
            )
        ]
    if {"gene_a", "gene_b", "subtype"}.issubset(table.columns):
        return [
            pair_key(s, a, b)
            for s, a, b in zip(
                table["subtype"],
                table["gene_a"],
                table["gene_b"],
            )
        ]
    raise RuntimeError(
        "Biological output lacks skeleton_gene_a/b or gene_a/b identity fields"
    )


def validate_biological_output(
    *,
    run_dir: Path,
    context_path: Path,
    bridge_path: Path,
) -> dict[str, Any]:
    formal = run_dir / "04_biological_validation"
    cache = run_dir / "cache/04_biological_validation"

    bio_path = formal / "biological_evidence.parquet"
    summary_path = formal / "summary.md"
    legacy_validation_path = cache / "biological_validation.json"

    for p in (bio_path, summary_path, legacy_validation_path):
        if not p.is_file():
            raise FileNotFoundError(p)

    validation = read_json(legacy_validation_path)
    if validation.get("status") != "PASSED":
        raise RuntimeError(
            "Legacy biological_validation.json is not PASSED: "
            f"{validation.get('status')}"
        )
    if validation.get("specificity_refinement_applied") is not True:
        raise RuntimeError(
            "Stage18 specificity refinement was not recorded as applied"
        )

    if float(validation.get("string_min_score", np.nan)) != STRING_MIN_SCORE:
        raise RuntimeError("Stage18 STRING threshold drift")
    if int(validation.get("reactome_min_pathway_size", -1)) != (
        REACTOME_MIN_PATHWAY_SIZE
    ):
        raise RuntimeError("Stage18 Reactome min pathway-size drift")
    if int(validation.get("reactome_max_pathway_size", -1)) != (
        REACTOME_MAX_PATHWAY_SIZE
    ):
        raise RuntimeError("Stage18 Reactome max pathway-size drift")

    recorded_source = validation.get("source_context")
    if recorded_source:
        try:
            rec = Path(str(recorded_source)).resolve()
            if rec != bridge_path.resolve():
                raise RuntimeError(
                    "Stage17 biological validation did not consume the "
                    f"Step250 context bridge: {rec}"
                )
        except OSError:
            pass

    recorded_source_sha = validation.get("source_context_sha256")
    if recorded_source_sha and recorded_source_sha != sha256_file(bridge_path):
        raise RuntimeError(
            "Stage17 source-context SHA does not match Step250 bridge"
        )

    context = pd.read_parquet(context_path)
    bio = pd.read_parquet(bio_path)

    leaked = sorted(EVALUATION_ONLY_COLUMNS.intersection(bio.columns))
    if leaked:
        raise RuntimeError(
            "FEI evaluation columns leaked into biological evidence: "
            + ", ".join(leaked)
        )

    missing = sorted(BIOLOGICAL_REQUIRED.difference(bio.columns))
    if missing:
        raise RuntimeError(
            "Biological output missing fields required downstream: "
            + ", ".join(missing)
        )

    context_keys = [
        pair_key(s, a, b)
        for s, a, b in zip(
            context["subtype"],
            context["skeleton_gene_a"],
            context["skeleton_gene_b"],
        )
    ]
    bio_keys = biological_keys(bio)

    if len(context_keys) != len(set(context_keys)):
        raise RuntimeError("Duplicate keys in source context")
    if len(bio_keys) != len(set(bio_keys)):
        raise RuntimeError("Duplicate keys in biological evidence")

    if set(context_keys) != set(bio_keys):
        missing_bio = sorted(set(context_keys) - set(bio_keys))
        extra_bio = sorted(set(bio_keys) - set(context_keys))
        raise RuntimeError(
            "Biological skeleton identity mismatch; "
            f"missing={missing_bio[:20]}, extra={extra_bio[:20]}"
        )
    if len(context) != len(bio):
        raise RuntimeError(
            f"Biological row count {len(bio)} != context {len(context)}"
        )

    bool_cols = [
        "qualified_any_external_support",
        "qualified_multi_source_external_support",
        "string_physical_qualified_match",
        "reactome_specific_shared_pathway_match",
    ]
    for col in bool_cols:
        if bio[col].isna().any():
            raise RuntimeError(
                f"Qualified biological field contains NA: {col}"
            )

    status_counts = {
        str(k): int(v)
        for k, v in bio["biological_status"]
        .fillna("MISSING")
        .value_counts()
        .items()
    }
    raw_status_counts = {
        str(k): int(v)
        for k, v in bio["biological_status_raw"]
        .fillna("MISSING")
        .value_counts()
        .items()
    }

    return {
        "biological_evidence": str(bio_path.resolve()),
        "biological_evidence_sha256": sha256_file(bio_path),
        "biological_rows": int(len(bio)),
        "context_rows": int(len(context)),
        "identity_match": True,
        "biological_status_distribution": status_counts,
        "raw_biological_status_distribution": raw_status_counts,
        "qualified_any_external_support_count": int(
            bio["qualified_any_external_support"].astype(bool).sum()
        ),
        "qualified_multi_source_external_support_count": int(
            bio["qualified_multi_source_external_support"]
            .astype(bool)
            .sum()
        ),
        "qualified_string_physical_match_count": int(
            bio["string_physical_qualified_match"].astype(bool).sum()
        ),
        "qualified_reactome_specific_match_count": int(
            bio["reactome_specific_shared_pathway_match"]
            .astype(bool)
            .sum()
        ),
        "legacy_validation": str(legacy_validation_path.resolve()),
        "legacy_validation_sha256":
            sha256_file(legacy_validation_path),
        "summary": str(summary_path.resolve()),
        "summary_sha256": sha256_file(summary_path),
    }


def source_fingerprint(
    *,
    context_sha: str,
    provenance: dict[str, Any],
) -> str:
    payload = {
        "protocol": PROTOCOL,
        "context_sha256": context_sha,
        "stage17_sha256": provenance["stage17"]["sha256"],
        "stage18_sha256": provenance["stage18"]["sha256"],
        "string_links_sha256":
            provenance["string_physical_links"]["sha256"],
        "string_info_sha256":
            provenance["string_protein_info"]["sha256"],
        "reactome_sha256":
            provenance["reactome_gmt"]["sha256"],
        "specificity_policy": {
            "string_min_score": STRING_MIN_SCORE,
            "reactome_min_pathway_size":
                REACTOME_MIN_PATHWAY_SIZE,
            "reactome_max_pathway_size":
                REACTOME_MAX_PATHWAY_SIZE,
            "max_shared_pathways": MAX_SHARED_PATHWAYS,
        },
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def complete(
    run_dir: Path,
    *,
    fingerprint: str,
) -> bool:
    formal = run_dir / "04_biological_validation"
    cache = run_dir / "cache/04_biological_validation"

    bio = formal / "biological_evidence.parquet"
    summary = formal / "summary.md"
    manifest_path = formal / "run_manifest.json"
    legacy_val = cache / "biological_validation.json"
    bridge = cache / "step150_context_for_legacy_biology.parquet"

    required = [
        bio,
        summary,
        manifest_path,
        legacy_val,
        bridge,
        cache / "step150_context_bridge.json",
    ]
    if not all(p.is_file() for p in required):
        return False

    try:
        manifest = read_json(manifest_path)
        val = read_json(legacy_val)
        return (
            manifest.get("protocol") == PROTOCOL
            and manifest.get("status")
                == "EXTERNAL_BIOLOGICAL_VALIDATION_PASS"
            and manifest.get("source_fingerprint") == fingerprint
            and manifest.get("biological_evidence_sha256")
                == sha256_file(bio)
            and val.get("status") == "PASSED"
            and val.get("specificity_refinement_applied") is True
        )
    except Exception:
        return False


def run_one(
    *,
    root: Path,
    run_dir: Path,
    dataset: str,
    subtype: int,
    ratio: float,
    seed: int,
    provenance: dict[str, Any],
    resume: bool,
    archive_incompatible: bool,
) -> dict[str, Any]:
    context_path, method_context_path, step240_manifest = verify_step240_run(
        run_dir=run_dir,
        dataset=dataset,
        subtype=subtype,
        ratio=ratio,
        seed=seed,
    )
    context_sha = sha256_file(context_path)
    fingerprint = source_fingerprint(
        context_sha=context_sha,
        provenance=provenance,
    )

    if resume and complete(run_dir, fingerprint=fingerprint):
        bio = pd.read_parquet(
            run_dir
            / "04_biological_validation/biological_evidence.parquet"
        )
        return {
            "dataset": dataset,
            "subtype": subtype,
            "ratio": ratio,
            "seed": seed,
            "run_dir": str(run_dir),
            "status": "SKIPPED_COMPLETE",
            "context_rows": int(
                len(pd.read_parquet(context_path))
            ),
            "biological_rows": int(len(bio)),
            "qualified_any": int(
                bio["qualified_any_external_support"]
                .astype(bool)
                .sum()
            ),
            "qualified_multi": int(
                bio["qualified_multi_source_external_support"]
                .astype(bool)
                .sum()
            ),
            "reason": "",
        }

    formal = run_dir / "04_biological_validation"
    cache = run_dir / "cache/04_biological_validation"

    if formal.exists() and any(formal.iterdir()):
        if not archive_incompatible:
            raise RuntimeError(
                f"Incompatible existing Step250 output: {formal}; "
                "use --archive-incompatible"
            )
        archive_dir(formal)
    if cache.exists() and any(cache.iterdir()):
        if not archive_incompatible:
            raise RuntimeError(
                f"Incompatible existing Step250 cache: {cache}; "
                "use --archive-incompatible"
            )
        archive_dir(cache)

    formal.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    bridge_path, bridge_meta = make_context_bridge(
        context_path=context_path,
        method_context_path=method_context_path,
        run_dir=run_dir,
    )

    stage17 = Path(provenance["stage17"]["path"])
    stage18 = Path(provenance["stage18"]["path"])
    string_links = Path(
        provenance["string_physical_links"]["path"]
    )
    string_info = Path(
        provenance["string_protein_info"]["path"]
    )
    reactome = Path(provenance["reactome_gmt"]["path"])

    cmd17 = [
        sys.executable,
        "-u",
        str(stage17),
        "--run_dir",
        str(run_dir),
        "--context_parquet",
        str(bridge_path),
        "--string_physical_links",
        str(string_links),
        "--string_protein_info",
        str(string_info),
        "--reactome_gmt",
        str(reactome),
        "--max_shared_pathways",
        str(MAX_SHARED_PATHWAYS),
    ]
    run_logged(
        cmd17,
        cwd=root,
        log_path=cache / "stage17.log",
    )

    biological_path = (
        formal / "biological_evidence.parquet"
    )
    if not biological_path.is_file():
        raise FileNotFoundError(
            f"Stage17 did not produce {biological_path}"
        )

    cmd18 = [
        sys.executable,
        "-u",
        str(stage18),
        "--run_dir",
        str(run_dir),
        "--reactome_gmt",
        str(reactome),
        "--biological_parquet",
        str(biological_path),
        "--string_min_score",
        str(STRING_MIN_SCORE),
        "--reactome_min_pathway_size",
        str(REACTOME_MIN_PATHWAY_SIZE),
        "--reactome_max_pathway_size",
        str(REACTOME_MAX_PATHWAY_SIZE),
        "--max_shared_pathways",
        str(MAX_SHARED_PATHWAYS),
    ]
    run_logged(
        cmd18,
        cwd=root,
        log_path=cache / "stage18.log",
    )

    qc = validate_biological_output(
        run_dir=run_dir,
        context_path=context_path,
        bridge_path=bridge_path,
    )

    manifest = {
        "protocol": PROTOCOL,
        "created_at_utc": now_utc(),
        "status": "EXTERNAL_BIOLOGICAL_VALIDATION_PASS",
        "dataset": dataset,
        "subtype": int(subtype),
        "ratio": float(ratio),
        "seed": int(seed),
        "source_fingerprint": fingerprint,
        "source_graph_context": str(context_path.resolve()),
        "source_graph_context_sha256": context_sha,
        "step240_protocol": step240_manifest.get("protocol"),
        "context_bridge": bridge_meta,
        "runners": {
            "stage17": provenance["stage17"],
            "stage18": provenance["stage18"],
            "biological_status_rules_reimplemented": False,
            "specificity_rules_reimplemented": False,
        },
        "external_resources": {
            "string_physical_links":
                provenance["string_physical_links"],
            "string_protein_info":
                provenance["string_protein_info"],
            "reactome_gmt":
                provenance["reactome_gmt"],
        },
        "specificity_policy": {
            "string_min_score": STRING_MIN_SCORE,
            "reactome_min_pathway_size":
                REACTOME_MIN_PATHWAY_SIZE,
            "reactome_max_pathway_size":
                REACTOME_MAX_PATHWAY_SIZE,
            "max_shared_pathways": MAX_SHARED_PATHWAYS,
        },
        "counts": {
            "context_rows": qc["context_rows"],
            "biological_rows": qc["biological_rows"],
            "qualified_any_external_support":
                qc["qualified_any_external_support_count"],
            "qualified_multi_source_external_support":
                qc["qualified_multi_source_external_support_count"],
            "qualified_string_physical_match":
                qc["qualified_string_physical_match_count"],
            "qualified_reactome_specific_match":
                qc["qualified_reactome_specific_match_count"],
        },
        "biological_status_distribution":
            qc["biological_status_distribution"],
        "raw_biological_status_distribution":
            qc["raw_biological_status_distribution"],
        "biological_evidence":
            qc["biological_evidence"],
        "biological_evidence_sha256":
            qc["biological_evidence_sha256"],
        "legacy_validation":
            qc["legacy_validation"],
        "legacy_validation_sha256":
            qc["legacy_validation_sha256"],
        "summary": qc["summary"],
        "summary_sha256": qc["summary_sha256"],
        "identity_qc": {
            "context_and_biological_skeletons_exact_match":
                qc["identity_match"],
            "no_silent_row_loss_or_addition": True,
        },
        "evidence_firewall": {
            "reference_evidence_map_read": False,
            "benchmark_labels_read": False,
            "n1_n1cf_read": False,
            "fei_labels_read": False,
            "synthetic_truth_read": False,
            "external_resources_enter_here": True,
        },
        "independence_caveat": {
            "grnformer":
                "CONDITIONAL_EXTERNAL_PRETRAINING",
            "giraffe":
                "CONDITIONAL_EXTERNAL_PRIOR",
            "raw_and_qualified_database_matches_preserved": True,
            "strict_evidence_independence_handled_downstream": True,
        },
        "interpretation_boundary": (
            "STRING/Reactome coincidence is external supporting evidence, "
            "not biological truth and not causal proof."
        ),
    }
    write_json(manifest, formal / "run_manifest.json")

    return {
        "dataset": dataset,
        "subtype": subtype,
        "ratio": ratio,
        "seed": seed,
        "run_dir": str(run_dir),
        "status": "PASSED",
        "context_rows": qc["context_rows"],
        "biological_rows": qc["biological_rows"],
        "qualified_any":
            qc["qualified_any_external_support_count"],
        "qualified_multi":
            qc["qualified_multi_source_external_support_count"],
        "reason": "",
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Step250 multi-cancer FEI External Validation v1.0"
    )
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument(
        "--step240-dir",
        type=Path,
        default=DEFAULT_STEP240,
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )
    ap.add_argument(
        "--datasets",
        nargs="+",
        choices=["GBM", "LGG", "OV"],
        default=["GBM", "LGG", "OV"],
    )
    ap.add_argument(
        "--string-physical-links",
        type=Path,
        default=DEFAULT_STRING_LINKS,
    )
    ap.add_argument(
        "--string-protein-info",
        type=Path,
        default=DEFAULT_STRING_INFO,
    )
    ap.add_argument(
        "--reactome-gmt",
        type=Path,
        default=DEFAULT_REACTOME,
    )
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--archive-incompatible", action="store_true")
    ap.add_argument("--fail-fast", action="store_true")
    ap.add_argument(
        "--allow-provenance-drift",
        action="store_true",
        help="Exploratory only; formal FEI should keep this disabled.",
    )
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    step240 = args.step240_dir.expanduser().resolve()
    outdir = args.output_dir.expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    global_manifest_path = step240 / "run_manifest.json"
    status_path = step240 / "fei_graph_context_execution_status.csv"

    for p in (global_manifest_path, status_path):
        if not p.is_file():
            raise FileNotFoundError(p)

    step240_global = read_json(global_manifest_path)
    if step240_global.get("status") != "PASS":
        raise RuntimeError(
            "Step240 global status is not PASS: "
            f"{step240_global.get('status')}"
        )

    provenance = verify_global_provenance(
        root=root,
        string_links=args.string_physical_links.expanduser().resolve(),
        string_info=args.string_protein_info.expanduser().resolve(),
        reactome=args.reactome_gmt.expanduser().resolve(),
        allow_drift=args.allow_provenance_drift,
    )

    print("=" * 100)
    print("[STEP250 PREFLIGHT] frozen provenance verified")
    print(
        f"[Stage17] {provenance['stage17']['sha256']}"
    )
    print(
        f"[Stage18] {provenance['stage18']['sha256']}"
    )
    print(
        "[STRING links] "
        f"{provenance['string_physical_links']['sha256']}"
    )
    print(
        "[STRING info] "
        f"{provenance['string_protein_info']['sha256']}"
    )
    print(
        f"[Reactome] {provenance['reactome_gmt']['sha256']}"
    )
    print("[FEI LABELS VISIBLE] False")
    print("=" * 100)

    source = pd.read_csv(status_path)
    required = {
        "dataset",
        "subtype",
        "ratio",
        "seed",
        "run_dir",
        "status",
    }
    missing = sorted(required.difference(source.columns))
    if missing:
        raise RuntimeError(
            f"Step240 execution status missing columns: {missing}"
        )

    source = source[
        source["dataset"].astype(str).isin(args.datasets)
    ].copy()
    if source.empty:
        raise RuntimeError("No Step240 runs after dataset filter")

    pass_like = {"PASSED", "SKIPPED_COMPLETE"}
    bad = source[
        ~source["status"].astype(str).isin(pass_like)
    ]
    if not bad.empty:
        raise RuntimeError(
            "Selected Step240 runs are incomplete: "
            + json.dumps(
                bad[
                    ["dataset", "subtype", "ratio", "seed", "status"]
                ].head(20).to_dict("records"),
                ensure_ascii=False,
            )
        )

    dup = source.duplicated(
        ["dataset", "subtype", "ratio", "seed"],
        keep=False,
    )
    if dup.any():
        raise RuntimeError(
            "Duplicate Step240 run keys in execution status"
        )

    source = source.sort_values(
        ["dataset", "subtype", "ratio", "seed"],
        kind="mergesort",
    ).reset_index(drop=True)

    print("=" * 100)
    print(
        f"[STEP250] runs={len(source)} datasets={args.datasets}"
    )
    print(
        f"[POLICY] STRING>={STRING_MIN_SCORE:g}; "
        f"Reactome={REACTOME_MIN_PATHWAY_SIZE}.."
        f"{REACTOME_MAX_PATHWAY_SIZE}; "
        f"max_shared={MAX_SHARED_PATHWAYS}"
    )
    print("=" * 100)

    rows: list[dict[str, Any]] = []
    failures = 0

    for i, r in source.iterrows():
        dataset = str(r["dataset"])
        subtype = int(r["subtype"])
        ratio = float(r["ratio"])
        seed = int(r["seed"])
        run_dir = Path(str(r["run_dir"])).expanduser().resolve()
        label = f"{dataset}/s{subtype}/r{ratio}/seed{seed}"

        try:
            result = run_one(
                root=root,
                run_dir=run_dir,
                dataset=dataset,
                subtype=subtype,
                ratio=ratio,
                seed=seed,
                provenance=provenance,
                resume=args.resume,
                archive_incompatible=args.archive_incompatible,
            )
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}"
            print(
                f"[ERROR] {label} -> {error_text}",
                file=sys.stderr,
                flush=True,
            )
            result = {
                "dataset": dataset,
                "subtype": subtype,
                "ratio": ratio,
                "seed": seed,
                "run_dir": str(run_dir),
                "status": "FAILED",
                "context_rows": 0,
                "biological_rows": 0,
                "qualified_any": 0,
                "qualified_multi": 0,
                "reason": error_text,
            }

        rows.append(result)
        print(
            f"[{i+1}/{len(source)}] {label} -> {result['status']} "
            f"context={result['context_rows']} "
            f"biology={result['biological_rows']} "
            f"qualified={result['qualified_any']} "
            f"multi={result['qualified_multi']}",
            flush=True,
        )

        if result["status"] == "FAILED":
            failures += 1
            if args.fail_fast:
                break

    status_df = pd.DataFrame(rows)
    global_status_csv = (
        outdir / "fei_external_validation_execution_status.csv"
    )
    status_df.to_csv(global_status_csv, index=False)

    complete_count = int(
        status_df["status"].isin(pass_like).sum()
    ) if not status_df.empty else 0

    overall = (
        "PASS"
        if failures == 0 and complete_count == len(source)
        else "FAILED"
    )

    global_manifest = {
        "protocol": PROTOCOL,
        "created_at_utc": now_utc(),
        "status": overall,
        "root": str(root),
        "step240_dir": str(step240),
        "step240_manifest_sha256":
            sha256_file(global_manifest_path),
        "step240_execution_status": str(status_path),
        "step240_execution_status_sha256":
            sha256_file(status_path),
        "datasets": args.datasets,
        "expected_runs": int(len(source)),
        "completed_runs": complete_count,
        "failed_runs": failures,
        "frozen_provenance": provenance,
        "specificity_policy": {
            "string_min_score": STRING_MIN_SCORE,
            "reactome_min_pathway_size":
                REACTOME_MIN_PATHWAY_SIZE,
            "reactome_max_pathway_size":
                REACTOME_MAX_PATHWAY_SIZE,
            "max_shared_pathways": MAX_SHARED_PATHWAYS,
        },
        "evidence_firewall": {
            "reference_evidence_map_read": False,
            "benchmark_labels_read": False,
            "n1_n1cf_read": False,
            "fei_labels_read": False,
            "synthetic_truth_read": False,
            "external_resources_enter_here": True,
        },
        "next_step": (
            "Step260 FEI Final Multi-layer Evidence Integration only "
            "after all 180 Step250 runs pass."
        ),
    }
    write_json(global_manifest, outdir / "run_manifest.json")

    status_counts = (
        status_df["status"].value_counts().to_dict()
        if not status_df.empty else {}
    )
    summary_lines = [
        "# Step250 Multi-Cancer FEI External Biological Validation",
        "",
        f"- Status: `{overall}`",
        f"- Expected FEI runs: `{len(source)}`",
        f"- Complete: `{complete_count}`",
        f"- Failed: `{failures}`",
        f"- STRING qualified threshold: `{STRING_MIN_SCORE:g}`",
        (
            "- Reactome pathway-size range: "
            f"`{REACTOME_MIN_PATHWAY_SIZE}-"
            f"{REACTOME_MAX_PATHWAY_SIZE}`"
        ),
        f"- Maximum shared pathways retained: `{MAX_SHARED_PATHWAYS}`",
        "- FEI labels used: `False`",
        "- Reference/Benchmark/N1 used: `False`",
        "- Synthetic Truth used: `False`",
        "- External resources enter at this stage: `True`",
        "",
        "## Status counts",
        "",
        "```json",
        json.dumps(status_counts, indent=2, ensure_ascii=False),
        "```",
        "",
        "## Interpretation boundary",
        "",
        (
            "STRING/Reactome matches are supporting external evidence. "
            "They do not define truth, and lack of a database match does "
            "not define an edge as false."
        ),
        "",
        "## Next gate",
        "",
        (
            "Proceed to Step260 Final Multi-layer Evidence Integration "
            "only after all 180 Step250 runs pass."
        ),
        "",
    ]
    (outdir / "summary.md").write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    print("=" * 100)
    print(
        f"[STEP250] status={overall} "
        f"complete={complete_count}/{len(source)} "
        f"failures={failures}"
    )
    print(f"[OUTPUT] {global_status_csv}")
    print(f"[OUTPUT] {outdir / 'summary.md'}")
    print(f"[OUTPUT] {outdir / 'run_manifest.json'}")
    print("=" * 100)

    if overall != "PASS":
        raise RuntimeError(
            "Step250 incomplete; inspect "
            f"{global_status_csv}"
        )


if __name__ == "__main__":
    main()
