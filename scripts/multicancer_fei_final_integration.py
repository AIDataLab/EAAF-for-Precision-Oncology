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
from datetime import datetime, timezone
from pathlib import Path

from eaaf_release_paths import project_root
from typing import Any, Optional

import numpy as np
import pandas as pd


PROTOCOL = "MULTICANCER_FEI_FINAL_INTEGRATION_V1_0"

DEFAULT_ROOT = project_root()
DEFAULT_STEP250 = (
    DEFAULT_ROOT / "runs/multicancer_fei/250_fei_external_validation_v1_0"
)
DEFAULT_OUTPUT = (
    DEFAULT_ROOT / "runs/multicancer_fei/260_fei_final_integration_v1_0"
)

STAGE19_REL = Path("scripts/frozen/final_evidence_integration.py")
FROZEN_STAGE19_SHA256 = (
    "ea2b375ee0f455a8ee95554ce5d9916c58360cfed096858a4e47a98a74d45abf"
)

TOP_EDGES_PER_SUBTYPE = 15

ALLOWED_TIERS = {
    "A_MULTILAYER_CONVERGENT",
    "B_MULTILAYER_CONVERGENT_WITH_CONFLICT",
    "B_COMPUTATIONAL_CONVERGENT_NO_QUALIFIED_EXTERNAL",
    "C_LIMITED_COMPUTATIONAL_WITH_QUALIFIED_EXTERNAL",
    "D_LIMITED_COMPUTATIONAL_SUPPORT",
    "E_EXTERNAL_ONLY_REVIEW",
    "F_INSUFFICIENT_EVIDENCE",
}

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

STRICT_ADAPTER_REQUIRED = {
    "context_status",
    "positive_native_family_count",
    "positive_native_families",
    "strict_context_status",
    "strict_independent_positive_native_family_count",
    "strict_independent_positive_native_families",
}

BIOLOGICAL_REQUIRED = {
    "dataset",
    "subtype",
    "skeleton_gene_a",
    "skeleton_gene_b",
    "skeleton_edge_key",
    "biological_status",
    "qualified_any_external_support",
    "qualified_multi_source_external_support",
    "string_physical_qualified_match",
    "reactome_specific_shared_pathway_match",
}

FINAL_REQUIRED = {
    "dataset",
    "subtype",
    "skeleton_gene_a",
    "skeleton_gene_b",
    "skeleton_edge_key",
    "integration_tier",
    "mechanism_use_recommendation",
    "final_biological_truth_claim",
    "causal_claim_supported",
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
        / "_step260_previous_outputs"
        / f"{path.name}_{stamp}"
    )
    archive.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(archive))
    print(f"[ARCHIVE] {path} -> {archive}", flush=True)
    return archive


def pair_key(subtype: Any, a: Any, b: Any) -> str:
    left, right = sorted([str(a).strip(), str(b).strip()])
    return f"{int(subtype)}::{left}__PAIR__{right}"


def bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(
            series, errors="coerce"
        ).fillna(0).ne(0)
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .isin({"1", "true", "t", "yes", "y"})
    )


def verify_stage19(
    root: Path,
    *,
    allow_drift: bool,
) -> dict[str, Any]:
    path = (root / STAGE19_REL).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)

    actual = sha256_file(path)
    if actual != FROZEN_STAGE19_SHA256 and not allow_drift:
        raise RuntimeError(
            "Frozen Stage19 provenance drift: "
            f"{path}; expected={FROZEN_STAGE19_SHA256}, actual={actual}. "
            "Do not use --allow-provenance-drift for formal FEI."
        )

    return {
        "path": str(path),
        "sha256": actual,
        "expected_sha256": FROZEN_STAGE19_SHA256,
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
            tail = "\n".join(lines[-100:])
        except Exception:
            tail = "<unable to read log>"
        raise RuntimeError(
            f"Stage19 failed rc={proc.returncode}: {' '.join(cmd)}\n"
            f"--- log tail: {log_path} ---\n{tail}"
        )


def verify_step250_run(
    *,
    run_dir: Path,
    dataset: str,
    subtype: int,
    ratio: float,
    seed: int,
) -> tuple[Path, dict[str, Any]]:
    formal = run_dir / "04_biological_validation"
    cache = run_dir / "cache/04_biological_validation"

    bio_path = formal / "biological_evidence.parquet"
    manifest_path = formal / "run_manifest.json"
    legacy_validation = cache / "biological_validation.json"

    for p in (bio_path, manifest_path, legacy_validation):
        if not p.is_file():
            raise FileNotFoundError(p)

    manifest = read_json(manifest_path)
    validation = read_json(legacy_validation)

    if manifest.get("status") != "EXTERNAL_BIOLOGICAL_VALIDATION_PASS":
        raise RuntimeError(
            "Step250 per-run manifest not "
            f"EXTERNAL_BIOLOGICAL_VALIDATION_PASS: {manifest.get('status')}"
        )
    if validation.get("status") != "PASSED":
        raise RuntimeError(
            "Step250 legacy biological validation not PASSED: "
            f"{validation.get('status')}"
        )
    if validation.get("specificity_refinement_applied") is not True:
        raise RuntimeError(
            "Step250 specificity refinement is not recorded as applied"
        )

    if str(manifest.get("dataset")).upper() != dataset.upper():
        raise RuntimeError("Step250 dataset mismatch")
    if int(manifest.get("subtype")) != int(subtype):
        raise RuntimeError("Step250 subtype mismatch")
    if abs(float(manifest.get("ratio")) - float(ratio)) > 1e-12:
        raise RuntimeError("Step250 ratio mismatch")
    if int(manifest.get("seed")) != int(seed):
        raise RuntimeError("Step250 seed mismatch")

    bio_sha = sha256_file(bio_path)
    if manifest.get("biological_evidence_sha256") != bio_sha:
        raise RuntimeError(
            "Step250 biological_evidence SHA mismatch"
        )

    firewall = manifest.get("evidence_firewall") or {}
    expected_false = (
        "reference_evidence_map_read",
        "benchmark_labels_read",
        "n1_n1cf_read",
        "fei_labels_read",
        "synthetic_truth_read",
    )
    bad = {
        k: firewall.get(k)
        for k in expected_false
        if firewall.get(k) is not False
    }
    if bad:
        raise RuntimeError(
            f"Step250 evidence firewall invalid: {bad}"
        )

    bio = pd.read_parquet(bio_path)

    leaked = sorted(EVALUATION_ONLY_COLUMNS.intersection(bio.columns))
    if leaked:
        raise RuntimeError(
            "FEI evaluation columns leaked into Step250 biological table: "
            + ", ".join(leaked)
        )

    missing = sorted(
        (BIOLOGICAL_REQUIRED | STRICT_ADAPTER_REQUIRED)
        .difference(bio.columns)
    )
    if missing:
        raise RuntimeError(
            "Step250 biological table lacks fields required by Step260: "
            + ", ".join(missing)
        )

    keys = [
        pair_key(s, a, b)
        for s, a, b in zip(
            bio["subtype"],
            bio["skeleton_gene_a"],
            bio["skeleton_gene_b"],
        )
    ]
    if len(keys) != len(set(keys)):
        raise RuntimeError(
            "Step250 biological table has duplicate subtype+skeleton keys"
        )

    return bio_path, manifest


def make_stage19_input(
    *,
    bio_path: Path,
    run_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    cache = run_dir / "cache/05_final_integration"
    cache.mkdir(parents=True, exist_ok=True)

    bio = pd.read_parquet(bio_path).copy()

    missing = sorted(STRICT_ADAPTER_REQUIRED.difference(bio.columns))
    if missing:
        raise RuntimeError(
            "Cannot apply strict-family Stage19 adapter; missing: "
            + ", ".join(missing)
        )

    # Preserve all-family values before replacing the historical Stage19
    # field names with strict-independent equivalents.
    bio["all_family_context_status_original"] = bio["context_status"]
    bio["all_family_positive_native_family_count_original"] = (
        bio["positive_native_family_count"]
    )
    bio["all_family_positive_native_families_original"] = (
        bio["positive_native_families"]
    )

    bio["context_status"] = bio["strict_context_status"]
    bio["positive_native_family_count"] = pd.to_numeric(
        bio["strict_independent_positive_native_family_count"],
        errors="raise",
    ).astype(int)
    bio["positive_native_families"] = (
        bio["strict_independent_positive_native_families"]
    )

    # Strong QC: the adapter is exact, not heuristic.
    if not (
        bio["context_status"].astype(str).to_numpy()
        == bio["strict_context_status"].astype(str).to_numpy()
    ).all():
        raise RuntimeError("Strict context adapter failed")

    if not (
        bio["positive_native_family_count"].to_numpy()
        == pd.to_numeric(
            bio["strict_independent_positive_native_family_count"],
            errors="raise",
        ).astype(int).to_numpy()
    ).all():
        raise RuntimeError("Strict family-count adapter failed")

    output = cache / "step260_stage19_input.parquet"
    bio.to_parquet(output, index=False)

    roundtrip = pd.read_parquet(output)
    if len(roundtrip) != len(bio):
        raise RuntimeError("Stage19 compatibility input changed row count")

    leaked = sorted(
        EVALUATION_ONLY_COLUMNS.intersection(roundtrip.columns)
    )
    if leaked:
        raise RuntimeError(
            "FEI evaluation columns present in Stage19 compatibility input: "
            + ", ".join(leaked)
        )

    manifest = {
        "status": "PASSED",
        "created_at_utc": now_utc(),
        "mode": "STRICT_INDEPENDENT_FAMILY_COMPATIBILITY_ADAPTER",
        "source_biological_evidence": str(bio_path.resolve()),
        "source_biological_evidence_sha256": sha256_file(bio_path),
        "source_rows": int(len(bio)),
        "output": str(output.resolve()),
        "output_sha256": sha256_file(output),
        "output_rows": int(len(roundtrip)),
        "mapping": {
            "context_status": "strict_context_status",
            "positive_native_family_count":
                "strict_independent_positive_native_family_count",
            "positive_native_families":
                "strict_independent_positive_native_families",
        },
        "preserved_original_fields": {
            "all_family_context_status_original":
                "original context_status",
            "all_family_positive_native_family_count_original":
                "original positive_native_family_count",
            "all_family_positive_native_families_original":
                "original positive_native_families",
        },
        "conditional_external_methods": ["grnformer", "giraffe"],
        "conditional_methods_contribute_strict_vote": False,
        "native_status_recomputed": False,
        "graph_context_recomputed": False,
        "external_biology_recomputed": False,
        "a_f_rule_reimplemented": False,
        "fei_labels_read": False,
    }
    write_json(
        manifest,
        cache / "step260_stage19_input_manifest.json",
    )
    return output, manifest


def validate_final_output(
    *,
    run_dir: Path,
    biological_path: Path,
    stage19_input: Path,
) -> dict[str, Any]:
    formal = run_dir / "05_final_integration"
    cache = run_dir / "cache/05_final_integration"

    final_path = formal / "final_audited_edges.parquet"
    report_path = formal / "final_report.md"
    validation_path = cache / "integration_validation.json"

    for p in (final_path, report_path, validation_path):
        if not p.is_file():
            raise FileNotFoundError(p)

    validation = read_json(validation_path)
    if validation.get("status") != "PASSED":
        raise RuntimeError(
            "Frozen Stage19 integration_validation is not PASSED: "
            f"{validation.get('status')}"
        )

    bio = pd.read_parquet(biological_path)
    stage19_df = pd.read_parquet(stage19_input)
    final = pd.read_parquet(final_path)

    missing = sorted(FINAL_REQUIRED.difference(final.columns))
    if missing:
        raise RuntimeError(
            "Stage19 final output missing required fields: "
            + ", ".join(missing)
        )

    leaked = sorted(EVALUATION_ONLY_COLUMNS.intersection(final.columns))
    if leaked:
        raise RuntimeError(
            "FEI evaluation columns leaked into final integration: "
            + ", ".join(leaked)
        )

    if len(final) != len(bio):
        raise RuntimeError(
            f"Final row count {len(final)} != biological rows {len(bio)}"
        )
    if len(stage19_df) != len(bio):
        raise RuntimeError(
            "Stage19 compatibility input row count differs from biological table"
        )

    bio_keys = {
        pair_key(s, a, b)
        for s, a, b in zip(
            bio["subtype"],
            bio["skeleton_gene_a"],
            bio["skeleton_gene_b"],
        )
    }
    final_key_list = [
        pair_key(s, a, b)
        for s, a, b in zip(
            final["subtype"],
            final["skeleton_gene_a"],
            final["skeleton_gene_b"],
        )
    ]
    if len(final_key_list) != len(set(final_key_list)):
        raise RuntimeError(
            "Final output contains duplicate subtype+skeleton keys"
        )
    if set(final_key_list) != bio_keys:
        missing_final = sorted(bio_keys - set(final_key_list))
        extra_final = sorted(set(final_key_list) - bio_keys)
        raise RuntimeError(
            "Final skeleton identity mismatch; "
            f"missing={missing_final[:20]}, extra={extra_final[:20]}"
        )

    tiers = set(
        final["integration_tier"].dropna().astype(str).unique()
    )
    invalid_tiers = sorted(tiers - ALLOWED_TIERS)
    if invalid_tiers:
        raise RuntimeError(
            f"Unexpected A-F tiers: {invalid_tiers}"
        )
    if final["integration_tier"].isna().any():
        raise RuntimeError("Final output has missing integration_tier")

    biological_truth = bool_series(
        final["final_biological_truth_claim"]
    )
    if biological_truth.any():
        raise RuntimeError(
            "Stage19 final_biological_truth_claim must be False for all rows"
        )

    causal_claim = bool_series(final["causal_claim_supported"])
    if causal_claim.any():
        raise RuntimeError(
            "Stage19 causal_claim_supported must be False for all rows"
        )

    # The strict compatibility values must survive into the final table.
    if "all_family_context_status_original" not in final.columns:
        raise RuntimeError(
            "Stage19 output dropped all_family_context_status_original"
        )
    if (
        "all_family_positive_native_family_count_original"
        not in final.columns
    ):
        raise RuntimeError(
            "Stage19 output dropped original all-family family-count provenance"
        )

    tier_counts = {
        str(k): int(v)
        for k, v in final["integration_tier"]
        .value_counts()
        .items()
    }
    recommendation_counts = {
        str(k): int(v)
        for k, v in final["mechanism_use_recommendation"]
        .fillna("MISSING")
        .value_counts()
        .items()
    }

    return {
        "final_audited_edges": str(final_path.resolve()),
        "final_audited_edges_sha256": sha256_file(final_path),
        "final_report": str(report_path.resolve()),
        "final_report_sha256": sha256_file(report_path),
        "integration_validation": str(validation_path.resolve()),
        "integration_validation_sha256": sha256_file(validation_path),
        "integrated_rows": int(len(final)),
        "tier_distribution": tier_counts,
        "mechanism_use_recommendation_distribution":
            recommendation_counts,
        "identity_match": True,
        "all_tiers_valid": True,
        "final_biological_truth_claim_all_false": True,
        "causal_claim_supported_all_false": True,
    }


def source_fingerprint(
    *,
    biological_sha: str,
    stage19_sha: str,
) -> str:
    payload = {
        "protocol": PROTOCOL,
        "biological_evidence_sha256": biological_sha,
        "stage19_sha256": stage19_sha,
        "strict_adapter": {
            "context_status": "strict_context_status",
            "positive_native_family_count":
                "strict_independent_positive_native_family_count",
            "positive_native_families":
                "strict_independent_positive_native_families",
        },
        "top_edges_per_subtype": TOP_EDGES_PER_SUBTYPE,
        "allowed_tiers": sorted(ALLOWED_TIERS),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def complete(
    run_dir: Path,
    *,
    fingerprint: str,
) -> bool:
    formal = run_dir / "05_final_integration"
    cache = run_dir / "cache/05_final_integration"

    final_path = formal / "final_audited_edges.parquet"
    report = formal / "final_report.md"
    wrapper_manifest = formal / "run_manifest.json"
    validation = cache / "integration_validation.json"
    adapter = cache / "step260_stage19_input_manifest.json"

    required = [
        final_path,
        report,
        wrapper_manifest,
        validation,
        adapter,
        cache / "step260_stage19_input.parquet",
    ]
    if not all(p.is_file() for p in required):
        return False

    try:
        man = read_json(wrapper_manifest)
        val = read_json(validation)
        return (
            man.get("protocol") == PROTOCOL
            and man.get("status")
                == "FINAL_MULTI_LAYER_INTEGRATION_PASS"
            and man.get("source_fingerprint") == fingerprint
            and man.get("final_audited_edges_sha256")
                == sha256_file(final_path)
            and val.get("status") == "PASSED"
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
    stage19_meta: dict[str, Any],
    resume: bool,
    archive_incompatible: bool,
) -> dict[str, Any]:
    bio_path, step250_manifest = verify_step250_run(
        run_dir=run_dir,
        dataset=dataset,
        subtype=subtype,
        ratio=ratio,
        seed=seed,
    )
    bio_sha = sha256_file(bio_path)
    fingerprint = source_fingerprint(
        biological_sha=bio_sha,
        stage19_sha=stage19_meta["sha256"],
    )

    if resume and complete(run_dir, fingerprint=fingerprint):
        final = pd.read_parquet(
            run_dir / "05_final_integration/final_audited_edges.parquet"
        )
        tier_counts = final["integration_tier"].value_counts()
        return {
            "dataset": dataset,
            "subtype": subtype,
            "ratio": ratio,
            "seed": seed,
            "run_dir": str(run_dir),
            "status": "SKIPPED_COMPLETE",
            "biological_rows": int(
                len(pd.read_parquet(bio_path))
            ),
            "final_rows": int(len(final)),
            "tier_A": int(
                tier_counts.get("A_MULTILAYER_CONVERGENT", 0)
            ),
            "tier_B_conflict": int(
                tier_counts.get(
                    "B_MULTILAYER_CONVERGENT_WITH_CONFLICT", 0
                )
            ),
            "tier_B_comp": int(
                tier_counts.get(
                    "B_COMPUTATIONAL_CONVERGENT_NO_QUALIFIED_EXTERNAL",
                    0,
                )
            ),
            "reason": "",
        }

    formal = run_dir / "05_final_integration"
    cache = run_dir / "cache/05_final_integration"

    if formal.exists() and any(formal.iterdir()):
        if not archive_incompatible:
            raise RuntimeError(
                f"Incompatible existing Step260 output: {formal}; "
                "use --archive-incompatible"
            )
        archive_dir(formal)

    if cache.exists() and any(cache.iterdir()):
        if not archive_incompatible:
            raise RuntimeError(
                f"Incompatible existing Step260 cache: {cache}; "
                "use --archive-incompatible"
            )
        archive_dir(cache)

    formal.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    stage19_input, adapter_manifest = make_stage19_input(
        bio_path=bio_path,
        run_dir=run_dir,
    )

    cmd = [
        sys.executable,
        "-u",
        stage19_meta["path"],
        "--run_dir",
        str(run_dir),
        "--biological_parquet",
        str(stage19_input),
        "--top_edges_per_subtype",
        str(TOP_EDGES_PER_SUBTYPE),
    ]
    run_logged(
        cmd,
        cwd=root,
        log_path=cache / "stage19.log",
    )

    qc = validate_final_output(
        run_dir=run_dir,
        biological_path=bio_path,
        stage19_input=stage19_input,
    )

    wrapper_manifest = {
        "protocol": PROTOCOL,
        "created_at_utc": now_utc(),
        "status": "FINAL_MULTI_LAYER_INTEGRATION_PASS",
        "dataset": dataset,
        "subtype": int(subtype),
        "ratio": float(ratio),
        "seed": int(seed),
        "source_fingerprint": fingerprint,
        "source_biological_evidence": str(bio_path.resolve()),
        "source_biological_evidence_sha256": bio_sha,
        "step250_protocol": step250_manifest.get("protocol"),
        "stage19": {
            **stage19_meta,
            "a_f_rules_reimplemented": False,
            "top_edges_per_subtype": TOP_EDGES_PER_SUBTYPE,
        },
        "strict_family_adapter": adapter_manifest,
        "counts": {
            "biological_rows": int(
                len(pd.read_parquet(bio_path))
            ),
            "integrated_rows": qc["integrated_rows"],
        },
        "tier_distribution": qc["tier_distribution"],
        "mechanism_use_recommendation_distribution":
            qc["mechanism_use_recommendation_distribution"],
        "final_audited_edges":
            qc["final_audited_edges"],
        "final_audited_edges_sha256":
            qc["final_audited_edges_sha256"],
        "final_report": qc["final_report"],
        "final_report_sha256": qc["final_report_sha256"],
        "integration_validation":
            qc["integration_validation"],
        "integration_validation_sha256":
            qc["integration_validation_sha256"],
        "qc": {
            "biological_and_final_skeletons_exact_match":
                qc["identity_match"],
            "all_tiers_in_frozen_vocabulary":
                qc["all_tiers_valid"],
            "final_biological_truth_claim_all_false":
                qc["final_biological_truth_claim_all_false"],
            "causal_claim_supported_all_false":
                qc["causal_claim_supported_all_false"],
            "weighted_score_introduced": False,
            "calibrated_score_introduced": False,
        },
        "evidence_firewall": {
            "reference_evidence_map_read": False,
            "benchmark_labels_read": False,
            "n1_n1cf_read": False,
            "fei_labels_read": False,
            "synthetic_truth_read": False,
        },
        "clean_baseline_tier_table_created_here": False,
        "interpretation_boundary": (
            "A-F tiers are evidence states, not biological truth labels. "
            "This contaminated FEI run is evaluated only later, after all "
            "upstream evidence layers are frozen."
        ),
    }
    write_json(wrapper_manifest, formal / "run_manifest.json")

    tiers = qc["tier_distribution"]
    return {
        "dataset": dataset,
        "subtype": subtype,
        "ratio": ratio,
        "seed": seed,
        "run_dir": str(run_dir),
        "status": "PASSED",
        "biological_rows": int(
            len(pd.read_parquet(bio_path))
        ),
        "final_rows": qc["integrated_rows"],
        "tier_A": int(
            tiers.get("A_MULTILAYER_CONVERGENT", 0)
        ),
        "tier_B_conflict": int(
            tiers.get("B_MULTILAYER_CONVERGENT_WITH_CONFLICT", 0)
        ),
        "tier_B_comp": int(
            tiers.get(
                "B_COMPUTATIONAL_CONVERGENT_NO_QUALIFIED_EXTERNAL",
                0,
            )
        ),
        "reason": "",
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Step260 multi-cancer FEI Final Integration v1.0"
    )
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument(
        "--step250-dir",
        type=Path,
        default=DEFAULT_STEP250,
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
    step250 = args.step250_dir.expanduser().resolve()
    outdir = args.output_dir.expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    global_manifest_path = step250 / "run_manifest.json"
    status_path = (
        step250 / "fei_external_validation_execution_status.csv"
    )
    for p in (global_manifest_path, status_path):
        if not p.is_file():
            raise FileNotFoundError(p)

    step250_global = read_json(global_manifest_path)
    if step250_global.get("status") != "PASS":
        raise RuntimeError(
            "Step250 global status is not PASS: "
            f"{step250_global.get('status')}"
        )

    global_firewall = step250_global.get("evidence_firewall") or {}
    expected_false = (
        "reference_evidence_map_read",
        "benchmark_labels_read",
        "n1_n1cf_read",
        "fei_labels_read",
        "synthetic_truth_read",
    )
    bad = {
        k: global_firewall.get(k)
        for k in expected_false
        if global_firewall.get(k) is not False
    }
    if bad:
        raise RuntimeError(
            f"Step250 global evidence firewall invalid: {bad}"
        )

    stage19_meta = verify_stage19(
        root,
        allow_drift=args.allow_provenance_drift,
    )

    print("=" * 100)
    print("[STEP260 PREFLIGHT] frozen Stage19 verified")
    print(f"[Stage19] {stage19_meta['path']}")
    print(f"[SHA256] {stage19_meta['sha256']}")
    print("[A-F RULES REIMPLEMENTED] False")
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
            f"Step250 execution status missing columns: {missing}"
        )

    source = source[
        source["dataset"].astype(str).isin(args.datasets)
    ].copy()
    if source.empty:
        raise RuntimeError("No Step250 runs after dataset filter")

    pass_like = {"PASSED", "SKIPPED_COMPLETE"}
    incomplete = source[
        ~source["status"].astype(str).isin(pass_like)
    ]
    if not incomplete.empty:
        raise RuntimeError(
            "Selected Step250 runs are incomplete: "
            + json.dumps(
                incomplete[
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
            "Duplicate Step250 run keys in execution status"
        )

    source = source.sort_values(
        ["dataset", "subtype", "ratio", "seed"],
        kind="mergesort",
    ).reset_index(drop=True)

    print("=" * 100)
    print(
        f"[STEP260] runs={len(source)} datasets={args.datasets}"
    )
    print(
        "[STRICT ADAPTER] context_status <- strict_context_status; "
        "family count/list <- strict independent-family fields"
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
                stage19_meta=stage19_meta,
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
                "biological_rows": 0,
                "final_rows": 0,
                "tier_A": 0,
                "tier_B_conflict": 0,
                "tier_B_comp": 0,
                "reason": error_text,
            }

        rows.append(result)
        print(
            f"[{i+1}/{len(source)}] {label} -> {result['status']} "
            f"biology={result['biological_rows']} "
            f"final={result['final_rows']} "
            f"A={result['tier_A']} "
            f"Bconf={result['tier_B_conflict']} "
            f"Bcomp={result['tier_B_comp']}",
            flush=True,
        )

        if result["status"] == "FAILED":
            failures += 1
            if args.fail_fast:
                break

    status_df = pd.DataFrame(rows)
    global_status_csv = (
        outdir / "fei_final_integration_execution_status.csv"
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
        "step250_dir": str(step250),
        "step250_manifest_sha256":
            sha256_file(global_manifest_path),
        "step250_execution_status": str(status_path),
        "step250_execution_status_sha256":
            sha256_file(status_path),
        "datasets": args.datasets,
        "expected_runs": int(len(source)),
        "completed_runs": complete_count,
        "failed_runs": failures,
        "stage19": stage19_meta,
        "strict_family_adapter": {
            "context_status": "strict_context_status",
            "positive_native_family_count":
                "strict_independent_positive_native_family_count",
            "positive_native_families":
                "strict_independent_positive_native_families",
            "all_family_values_preserved": True,
            "grnformer_contributes_strict_vote": False,
            "giraffe_contributes_strict_vote": False,
        },
        "a_f_tier_vocabulary": sorted(ALLOWED_TIERS),
        "evidence_firewall": {
            "reference_evidence_map_read": False,
            "benchmark_labels_read": False,
            "n1_n1cf_read": False,
            "fei_labels_read": False,
            "synthetic_truth_read": False,
        },
        "clean_baseline_tier_table_created_here": False,
        "next_step": (
            "Step270 FEI policy evaluation. Injection labels may be opened "
            "only after all 180 Step260 final integrations pass."
        ),
    }
    write_json(global_manifest, outdir / "run_manifest.json")

    status_counts = (
        status_df["status"].value_counts().to_dict()
        if not status_df.empty else {}
    )

    summary_lines = [
        "# Step260 Multi-Cancer FEI Final Multi-layer Integration",
        "",
        f"- Status: `{overall}`",
        f"- Expected FEI runs: `{len(source)}`",
        f"- Complete: `{complete_count}`",
        f"- Failed: `{failures}`",
        f"- Frozen Stage19 SHA256: `{stage19_meta['sha256']}`",
        "- A-F decision rules reimplemented: `False`",
        "- Weighted score introduced: `False`",
        "- Calibrated score introduced: `False`",
        "- FEI labels used: `False`",
        "- Reference/Benchmark/N1 used: `False`",
        "- Synthetic Truth used: `False`",
        "",
        "## Strict-family adapter",
        "",
        "```text",
        "context_status <- strict_context_status",
        (
            "positive_native_family_count <- "
            "strict_independent_positive_native_family_count"
        ),
        (
            "positive_native_families <- "
            "strict_independent_positive_native_families"
        ),
        "```",
        "",
        "Original all-family fields are retained separately.",
        "",
        "## Status counts",
        "",
        "```json",
        json.dumps(status_counts, indent=2, ensure_ascii=False),
        "```",
        "",
        "## Next gate",
        "",
        (
            "Only after all 180 runs pass may Step270 open the FEI injection "
            "labels and evaluate injected-edge suppression, clean-edge "
            "retention, tier transitions, dose response, and seed robustness."
        ),
        "",
    ]
    (outdir / "summary.md").write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    print("=" * 100)
    print(
        f"[STEP260] status={overall} "
        f"complete={complete_count}/{len(source)} "
        f"failures={failures}"
    )
    print(f"[OUTPUT] {global_status_csv}")
    print(f"[OUTPUT] {outdir / 'summary.md'}")
    print(f"[OUTPUT] {outdir / 'run_manifest.json'}")
    print("=" * 100)

    if overall != "PASS":
        raise RuntimeError(
            "Step260 incomplete; inspect "
            f"{global_status_csv}"
        )


if __name__ == "__main__":
    main()
