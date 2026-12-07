#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
DATASETS = ("GBM", "LGG", "OV")
FROZEN_STAGE19_SHA256 = "ea2b375ee0f455a8ee95554ce5d9916c58360cfed096858a4e47a98a74d45abf"
EXPECTED_TIERS = {
    "A_MULTILAYER_CONVERGENT",
    "B_MULTILAYER_CONVERGENT_WITH_CONFLICT",
    "B_COMPUTATIONAL_CONVERGENT_NO_QUALIFIED_EXTERNAL",
    "C_LIMITED_COMPUTATIONAL_WITH_QUALIFIED_EXTERNAL",
    "D_LIMITED_COMPUTATIONAL_SUPPORT",
    "E_EXTERNAL_ONLY_REVIEW",
    "F_INSUFFICIENT_EVIDENCE",
}
REQUIRED_FINAL_COLUMNS = {
    "dataset", "subtype", "skeleton_gene_a", "skeleton_gene_b",
    "skeleton_edge_key", "integration_tier", "integration_tier_rank",
    "integration_status", "mechanism_use_recommendation",
    "relation_interpretation_scope", "direction_interpretation_scope",
    "cross_family_computational_support",
    "qualified_external_support", "qualified_multi_source_support",
    "final_biological_truth_claim", "causal_claim_supported",
}
STRICT_FIELDS = {
    "strict_context_status",
    "strict_independent_positive_native_family_count",
    "strict_independent_positive_native_families",
}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def pair_key(a: Any, b: Any) -> str:
    x, y = sorted([str(a).strip().upper(), str(b).strip().upper()])
    if not x or not y or x == y:
        raise ValueError(f"Invalid skeleton pair: {a!r}, {b!r}")
    return x + "__PAIR__" + y


def encode_nested(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, set):
        value = sorted(value, key=lambda x: str(x))
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=isinstance(value, dict), default=str)
    return value


def parquet_safe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if out[c].dtype != object:
            continue
        if out[c].map(lambda v: isinstance(v, (list, tuple, set, dict, np.ndarray))).any():
            out[c] = out[c].map(encode_nested)
    return out


def archive_dir(path: Path) -> None:
    if not path.exists():
        return
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target = path.with_name(path.name + f".archive_{stamp}")
    i = 1
    while target.exists():
        target = path.with_name(path.name + f".archive_{stamp}_{i}")
        i += 1
    path.rename(target)


def ensure_strict_fields(bio: pd.DataFrame, context: pd.DataFrame, dataset: str) -> pd.DataFrame:
    out = bio.copy()
    missing = STRICT_FIELDS.difference(out.columns)
    if not missing:
        return out

    missing_ctx = STRICT_FIELDS.difference(context.columns)
    if missing_ctx:
        raise RuntimeError(
            f"{dataset}: strict Graph Context fields missing from both Step160 biology and Step150 context: "
            + ", ".join(sorted(missing_ctx))
        )
    ctx = context[[
        "subtype", "skeleton_gene_a", "skeleton_gene_b", "skeleton_edge_key",
        *sorted(STRICT_FIELDS),
    ]].copy()
    if ctx.duplicated(["subtype", "skeleton_edge_key"]).any():
        raise RuntimeError(f"{dataset}: duplicate subtype+skeleton keys in Step150 context")
    out = out.merge(
        ctx[["subtype", "skeleton_edge_key", *sorted(STRICT_FIELDS)]],
        on=["subtype", "skeleton_edge_key"], how="left", validate="one_to_one",
        suffixes=("", "_from_step150"),
    )
    for c in STRICT_FIELDS:
        fallback = c + "_from_step150"
        if c not in out.columns and fallback in out.columns:
            out[c] = out[fallback]
        elif c in out.columns and fallback in out.columns:
            out[c] = out[c].where(out[c].notna(), out[fallback])
        if fallback in out.columns:
            out = out.drop(columns=[fallback])
    if out[list(STRICT_FIELDS)].isna().any().any():
        raise RuntimeError(f"{dataset}: failed to restore strict Step150 fields into Step160 biology")
    return out


def build_stage19_input(run_dir: Path, dataset: str) -> tuple[Path, dict[str, Any]]:
    bio_path = run_dir / "04_biological_validation" / "biological_evidence.parquet"
    context_path = run_dir / "03_graph_context" / "context_audited_edges.parquet"
    for p in [bio_path, context_path]:
        if not p.is_file():
            raise FileNotFoundError(p)
    bio = pd.read_parquet(bio_path).copy()
    context = pd.read_parquet(context_path).copy()
    if len(bio) != len(context):
        raise RuntimeError(f"{dataset}: Step160 rows={len(bio)} != Step150 rows={len(context)}")
    bio = ensure_strict_fields(bio, context, dataset)

    required = {
        "context_status", "positive_native_family_count", "positive_native_families",
        "positive_native_method_count", "qualified_any_external_support",
        "qualified_multi_source_external_support", "biological_status",
        "direction_status", "local_topology_status",
        "skeleton_gene_a", "skeleton_gene_b", "skeleton_edge_key", "subtype", "dataset",
    } | STRICT_FIELDS
    missing = sorted(required.difference(bio.columns))
    if missing:
        raise RuntimeError(f"{dataset}: Step170 compatibility input missing fields: {missing}")

    bio["all_family_context_status_original"] = bio["context_status"]
    bio["all_family_positive_native_family_count_original"] = bio["positive_native_family_count"]
    bio["all_family_positive_native_families_original"] = bio["positive_native_families"]
    bio["context_status"] = bio["strict_context_status"]
    bio["positive_native_family_count"] = pd.to_numeric(
        bio["strict_independent_positive_native_family_count"], errors="raise"
    ).astype(int)
    bio["positive_native_families"] = bio["strict_independent_positive_native_families"]
    bio["final_integration_cross_family_policy"] = "STRICT_INDEPENDENT_FAMILY_FROM_STEP150"
    bio["conditional_methods_excluded_from_strict_cross_family_vote"] = True
    bio["reference_evidence_map_used"] = False

    cache = run_dir / "cache" / "05_final_integration"
    cache.mkdir(parents=True, exist_ok=True)
    compat = cache / "step170_stage19_input.parquet"
    parquet_safe(bio).to_parquet(compat, index=False)
    meta = {
        "dataset": dataset,
        "created_at_utc": now_utc(),
        "source_biological_evidence": str(bio_path),
        "source_biological_evidence_sha256": sha256(bio_path),
        "source_graph_context": str(context_path),
        "source_graph_context_sha256": sha256(context_path),
        "stage19_input": str(compat),
        "stage19_input_sha256": sha256(compat),
        "rows": int(len(bio)),
        "decision_tree_reimplemented": False,
        "strict_cross_family_adapter": {
            "context_status_source": "strict_context_status",
            "positive_native_family_count_source": "strict_independent_positive_native_family_count",
            "positive_native_families_source": "strict_independent_positive_native_families",
            "all_family_fields_preserved": True,
            "conditional_methods_not_strict_votes": ["grnformer", "giraffe"],
        },
        "reference_evidence_map_used": False,
        "benchmark_labels_used": False,
        "fei_labels_used": False,
        "synthetic_truth_used": False,
    }
    write_json(meta, cache / "step170_stage19_input_manifest.json")
    return compat, meta


def run_checked(cmd: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as fh:
        fh.write("[COMMAND] " + " ".join(map(str, cmd)) + "\n")
        fh.flush()
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Frozen Stage19 failed rc={proc.returncode}; see {log}")


def freeze_clean_baseline(final: pd.DataFrame, out_dir: Path) -> Path:
    cols = [
        "dataset", "subtype", "skeleton_gene_a", "skeleton_gene_b", "skeleton_edge_key",
        "integration_tier", "integration_tier_rank", "integration_status",
        "mechanism_use_recommendation", "relation_interpretation_scope",
        "direction_interpretation_scope", "cross_family_computational_support",
        "qualified_external_support", "qualified_multi_source_support",
        "positive_native_method_count", "positive_native_family_count",
        "strict_independent_positive_native_family_count",
        "strict_context_status", "all_family_context_status_original",
        "biological_status", "qualified_any_external_support",
        "qualified_multi_source_external_support", "local_topology_status",
        "direction_status", "critical_conflict_codes", "evidence_gap_codes",
    ]
    cols = [c for c in cols if c in final.columns]
    baseline = final[cols].copy()
    if baseline.duplicated(["subtype", "skeleton_edge_key"]).any():
        raise RuntimeError("Final table has duplicate subtype+skeleton keys; cannot freeze clean FEI baseline")
    p = out_dir / "clean_baseline_edge_tiers.parquet"
    parquet_safe(baseline).to_parquet(p, index=False)
    return p


def validate_final(run_dir: Path, dataset: str, input_meta: dict[str, Any], stage19: Path) -> dict[str, Any]:
    out = run_dir / "05_final_integration"
    final_path = out / "final_audited_edges.parquet"
    report = out / "final_report.md"
    validation_path = run_dir / "cache" / "05_final_integration" / "integration_validation.json"
    for p in [final_path, report, validation_path]:
        if not p.is_file():
            raise FileNotFoundError(f"Step170 expected output missing: {p}")
    v = read_json(validation_path)
    if v.get("status") != "PASSED":
        raise RuntimeError(f"Frozen Stage19 integration status={v.get('status')}")
    final = pd.read_parquet(final_path).copy()
    missing = sorted(REQUIRED_FINAL_COLUMNS.difference(final.columns))
    if missing:
        raise RuntimeError(f"{dataset}: final table missing required fields: {missing}")
    if len(final) != int(input_meta["rows"]):
        raise RuntimeError(f"{dataset}: final rows={len(final)} != Step170 input rows={input_meta['rows']}")
    if int(v.get("integrated_edges", -1)) != len(final):
        raise RuntimeError(f"{dataset}: Stage19 integrated_edges={v.get('integrated_edges')} != final rows={len(final)}")
    observed_tiers = set(final["integration_tier"].astype(str).unique())
    unknown = sorted(observed_tiers.difference(EXPECTED_TIERS))
    if unknown:
        raise RuntimeError(f"{dataset}: unexpected final tiers: {unknown}")
    if final["final_biological_truth_claim"].fillna(False).astype(bool).any():
        raise RuntimeError(f"{dataset}: final_biological_truth_claim must remain False")
    if final["causal_claim_supported"].fillna(False).astype(bool).any():
        raise RuntimeError(f"{dataset}: causal_claim_supported must remain False")

    keys = [
        (int(s), pair_key(a, b))
        for s, a, b in zip(final["subtype"], final["skeleton_gene_a"], final["skeleton_gene_b"])
    ]
    if len(keys) != len(set(keys)):
        raise RuntimeError(f"{dataset}: duplicate subtype+skeleton keys in final output")

    baseline = freeze_clean_baseline(final, out)
    tier_counts = {str(k): int(vv) for k, vv in final["integration_tier"].value_counts().items()}
    rec_counts = {
        str(k): int(vv) for k, vv in final["mechanism_use_recommendation"].value_counts().items()
    }
    manifest = {
        "protocol_id": "MULTICANCER_FINAL_EVIDENCE_INTEGRATION_V1_0",
        "status": "FINAL_EVIDENCE_INTEGRATION_PASS",
        "dataset": dataset,
        "created_at_utc": now_utc(),
        "source_biological_evidence": input_meta["source_biological_evidence"],
        "source_biological_evidence_sha256": input_meta["source_biological_evidence_sha256"],
        "source_graph_context": input_meta["source_graph_context"],
        "source_graph_context_sha256": input_meta["source_graph_context_sha256"],
        "stage19_input": input_meta["stage19_input"],
        "stage19_input_sha256": input_meta["stage19_input_sha256"],
        "frozen_stage19": str(stage19),
        "frozen_stage19_sha256": sha256(stage19),
        "decision_tree_reimplemented": False,
        "cross_family_policy": "STRICT_INDEPENDENT_FAMILY_FROM_STEP150",
        "conditional_methods_excluded_from_strict_cross_family_vote": ["grnformer", "giraffe"],
        "rows": int(len(final)),
        "tier_distribution": tier_counts,
        "mechanism_use_recommendation_distribution": rec_counts,
        "clean_baseline_edge_tiers": str(baseline),
        "clean_baseline_edge_tiers_sha256": sha256(baseline),
        "reference_evidence_map_used": False,
        "benchmark_labels_used": False,
        "fei_labels_used": False,
        "synthetic_truth_used": False,
        "biological_truth_claimed": False,
        "causal_direction_claimed": False,
        "formal_outputs": {
            "final_report": str(report),
            "final_audited_edges": str(final_path),
            "clean_baseline_edge_tiers": str(baseline),
        },
    }
    write_json(manifest, out / "run_manifest.json")
    return manifest


def run_dataset(args: argparse.Namespace, dataset: str) -> None:
    root = args.root.resolve()
    run_dir = root / "runs" / f"{dataset}_results_expanded_v1"
    bio_dir = run_dir / "04_biological_validation"
    bio_manifest = bio_dir / "run_manifest.json"
    bio_path = bio_dir / "biological_evidence.parquet"
    for p in [bio_manifest, bio_path]:
        if not p.is_file():
            raise FileNotFoundError(f"Step170 requires Step160 output: {p}")
    bm = read_json(bio_manifest)
    if bm.get("status") != "EXTERNAL_BIOLOGICAL_VALIDATION_PASS":
        raise RuntimeError(f"{dataset}: Step160 status={bm.get('status')}")

    stage19 = args.stage19.resolve()
    if not stage19.is_file():
        raise FileNotFoundError(stage19)
    stage19_sha = sha256(stage19)
    if stage19_sha != FROZEN_STAGE19_SHA256 and not args.allow_provenance_drift:
        raise RuntimeError(
            f"Frozen Stage19 SHA256 mismatch: observed={stage19_sha} expected={FROZEN_STAGE19_SHA256}. "
            "Do not bypass unless the runner change is intentional and documented."
        )

    out = run_dir / "05_final_integration"
    manifest_path = out / "run_manifest.json"
    if args.resume and manifest_path.is_file():
        old = read_json(manifest_path)
        final_path = out / "final_audited_edges.parquet"
        baseline = out / "clean_baseline_edge_tiers.parquet"
        if (
            old.get("status") == "FINAL_EVIDENCE_INTEGRATION_PASS"
            and old.get("source_biological_evidence_sha256") == sha256(bio_path)
            and old.get("frozen_stage19_sha256") == stage19_sha
            and final_path.is_file() and baseline.is_file()
        ):
            print(f"[SKIP] {dataset}: Step170 already PASS", flush=True)
            return

    if out.exists() and any(out.iterdir()):
        if args.force or args.resume:
            archive_dir(out)
        else:
            raise FileExistsError(f"Non-empty Step170 output: {out}; use --resume or --force")
    cache = run_dir / "cache" / "05_final_integration"
    if cache.exists() and any(cache.iterdir()):
        if args.force or args.resume:
            archive_dir(cache)
        else:
            raise FileExistsError(f"Non-empty Step170 cache: {cache}; use --resume or --force")

    compat, meta = build_stage19_input(run_dir, dataset)
    log = run_dir / "logs" / "step170_frozen_stage19.log"
    cmd = [
        sys.executable, str(stage19),
        "--run_dir", str(run_dir),
        "--biological_parquet", str(compat),
        "--top_edges_per_subtype", str(args.top_edges_per_subtype),
    ]
    run_checked(cmd, log)
    manifest = validate_final(run_dir, dataset, meta, stage19)
    print(
        f"[PASS] {dataset} Step170 final integration rows={manifest['rows']} "
        f"baseline_sha256={manifest['clean_baseline_edge_tiers_sha256']}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Step170 multi-cancer final evidence integration")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--dataset", choices=DATASETS, default=None)
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=None)
    ap.add_argument(
        "--stage19", type=Path,
        default=DEFAULT_ROOT / "scripts" / "frozen/final_evidence_integration.py",
    )
    ap.add_argument("--top-edges-per-subtype", type=int, default=15)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--allow-provenance-drift", action="store_true")
    args = ap.parse_args()
    datasets = args.datasets or ([args.dataset] if args.dataset else list(DATASETS))
    for dataset in datasets:
        print("=" * 90, flush=True)
        print(f"[STEP170] {dataset}", flush=True)
        print("=" * 90, flush=True)
        run_dataset(args, dataset)


if __name__ == "__main__":
    main()
