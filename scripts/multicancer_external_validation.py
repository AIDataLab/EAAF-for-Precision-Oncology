#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
DEFAULT_STRING_LINKS = Path(
    "/data/WJR/gesubnet_agent/1_native_gen_network_explainer/"
    "04_biological_validation/external_databases/raw/"
    "9606.protein.physical.links.v12.0.txt.gz"
)
DEFAULT_STRING_INFO = Path(
    "/data/WJR/gesubnet_agent/1_native_gen_network_explainer/"
    "04_biological_validation/external_databases/raw/"
    "9606.protein.info.v12.0.txt.gz"
)
DEFAULT_REACTOME_GMT = Path(
    "/data/WJR/gesubnet_agent/1_native_gen_network_explainer/"
    "04_biological_validation/external_databases/reatcome/ReactomePathways.gmt"
)

FROZEN_RESOURCE_SHA256 = {
    "string_physical_links": "1ca87209a93cf7685e9c2997fbcfbfc69fedc6a803ccc1df917318a651df0823",
    "string_protein_info": "144de4b0d98c6a7dfde6ddc2591cf88657f27b989eadff4f501450c3ed1f0f1c",
    "reactome_gmt": "89983d5c1f0af11c52edfeee7323eb425580ac6281d387a528562ab1787ce56b",
}
FROZEN_RUNNER_SHA256 = {
    "stage17": "209bfb82ea4a73b68ea5cf48ae35f2d1af5ffd6be3a08f1b68a8b73f33fe2274",
    "stage18": "2491bd959c3d37d8afa29fa05d3c0fa8fca5877b259b6eb375710bea6758a7f7",
}

LEGACY_CONTEXT_REQUIRED = {
    "run_id", "dataset", "subtype",
    "skeleton_gene_a", "skeleton_gene_b", "skeleton_edge_key",
    "supporting_methods", "positive_native_methods",
    "positive_native_method_count", "positive_native_families",
    "positive_native_family_count", "native_status_by_method_json",
    "method_evidence_json", "context_status", "context_warning_codes",
    "direction_status", "local_topology_status",
    "common_neighbor_percentile",
}
BIOLOGICAL_REQUIRED = {
    "dataset", "subtype", "skeleton_gene_a", "skeleton_gene_b",
    "skeleton_edge_key", "biological_status_raw", "biological_status",
    "qualified_any_external_support",
    "qualified_multi_source_external_support",
    "string_physical_qualified_match",
    "reactome_specific_shared_pathway_match",
}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def split_tokens(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
        except Exception:
            parsed = None
        vals = parsed if isinstance(parsed, list) else s.split(";")
    elif isinstance(value, (list, tuple, set, np.ndarray)):
        vals = list(value)
    else:
        try:
            if pd.isna(value):
                return []
        except Exception:
            pass
        vals = [value]
    out: list[str] = []
    for item in vals:
        token = str(item).strip()
        if token and token not in out:
            out.append(token)
    return out


def skeleton_key(a: Any, b: Any) -> str:
    x, y = sorted([str(a).strip().upper(), str(b).strip().upper()])
    return x + "__PAIR__" + y


def dataset_run_dir(root: Path, dataset: str) -> Path:
    return root / "runs" / f"{dataset}_results_expanded_v1"


def archive_dir(path: Path) -> None:
    if not path.exists():
        return
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = path.with_name(path.name + f".archive_{tag}")
    i = 1
    while target.exists():
        target = path.with_name(path.name + f".archive_{tag}_{i}")
        i += 1
    shutil.move(str(path), str(target))


def provenance_check(path: Path, expected: str, label: str, allow_drift: bool) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    observed = sha256(path)
    if observed != expected and not allow_drift:
        raise RuntimeError(
            f"Frozen provenance mismatch for {label}:\n"
            f"  path={path}\n  expected={expected}\n  observed={observed}\n"
            "Do not silently continue. Inspect the resource/runner or explicitly "
            "use --allow-provenance-drift for a non-frozen exploratory run."
        )
    return observed


def method_evidence_payload(method_edge: pd.DataFrame) -> dict[tuple[int, str], str]:
    """Build provenance-only legacy method_evidence_json from Step150 method rows."""
    result: dict[tuple[int, str], str] = {}
    for (subtype, skey), group in method_edge.groupby(
        ["subtype", "skeleton_edge_key"], sort=False
    ):
        payload: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for _, row in group.iterrows():
            rec: dict[str, Any] = {
                "native_status": None if pd.isna(row.get("native_status")) else str(row.get("native_status")),
                "directed": bool(row.get("directed", False)),
                "source_gene": str(row.get("source_gene", "")),
                "target_gene": str(row.get("target_gene", "")),
                "native_primary_metric_name": str(row.get("native_primary_metric_name", "")),
                "native_primary_metric_value": None,
                "capacity_limited": bool(row.get("capacity_limited", False)),
            }
            val = row.get("native_primary_metric_value")
            try:
                if not pd.isna(val):
                    rec["native_primary_metric_value"] = float(val)
            except Exception:
                pass
            if "warning_codes" in group.columns:
                rec["warning_codes"] = split_tokens(row.get("warning_codes"))
            payload[str(row["method"])].append(rec)
        result[(int(subtype), str(skey))] = json.dumps(
            dict(payload), ensure_ascii=False, sort_keys=True
        )
    return result


def build_legacy_context(run_dir: Path, dataset: str) -> tuple[Path, dict[str, Any]]:
    gc_dir = run_dir / "03_graph_context"
    context_path = gc_dir / "context_audited_edges.parquet"
    method_edge_path = gc_dir / "method_edge_context.parquet"
    manifest_path = gc_dir / "run_manifest.json"
    for p in [context_path, method_edge_path, manifest_path]:
        if not p.is_file():
            raise FileNotFoundError(f"Step160 requires completed Step150 output: {p}")
    gm = read_json(manifest_path)
    if gm.get("status") != "GRAPH_CONTEXT_AUDIT_PASS":
        raise RuntimeError(f"Step160 blocked: Step150 status={gm.get('status')}")
    context = pd.read_parquet(context_path).copy()
    method_edge = pd.read_parquet(method_edge_path).copy()
    if context.empty:
        raise RuntimeError(f"{dataset}: Step150 context table is empty")
    required_now = {
        "dataset", "subtype", "skeleton_gene_a", "skeleton_gene_b",
        "skeleton_edge_key", "supporting_methods", "positive_native_methods",
        "positive_native_method_count", "positive_native_families",
        "positive_native_family_count", "native_status_by_method_json",
        "context_status", "context_warning_codes", "direction_status",
        "local_topology_status", "common_neighbor_percentile",
    }
    missing = sorted(required_now.difference(context.columns))
    if missing:
        raise RuntimeError(f"{dataset}: Step150 context schema missing: {missing}")
    dup = context.duplicated(["subtype", "skeleton_edge_key"], keep=False)
    if dup.any():
        raise RuntimeError(f"{dataset}: duplicate subtype skeleton rows in Step150: {int(dup.sum())}")

    # Compatibility-only metadata. No evidence status or topology is recomputed.
    if "run_id" not in context.columns:
        context.insert(0, "run_id", run_dir.name)
    if "method_evidence_json" not in context.columns:
        evidence = method_evidence_payload(method_edge)
        context["method_evidence_json"] = [
            evidence.get((int(s), str(k)), "{}")
            for s, k in zip(context["subtype"], context["skeleton_edge_key"])
        ]
    if "propagated_native_warning_codes" not in context.columns:
        warnings: dict[tuple[int, str], list[str]] = {}
        if "warning_codes" in method_edge.columns:
            for (s, k), g in method_edge.groupby(["subtype", "skeleton_edge_key"], sort=False):
                vals: list[str] = []
                for v in g["warning_codes"]:
                    for token in split_tokens(v):
                        if token not in vals:
                            vals.append(token)
                warnings[(int(s), str(k))] = sorted(vals)
        context["propagated_native_warning_codes"] = [
            warnings.get((int(s), str(k)), [])
            for s, k in zip(context["subtype"], context["skeleton_edge_key"])
        ]

    # Preserve the Step150 strict/conditional fields and explicitly mark the
    # possible non-independence of external evidence for prior/pretrained methods.
    context["external_validation_stage"] = "POST_GRAPH_CONTEXT"
    context["reference_evidence_map_used"] = False
    context["giraffe_prior_conditioned_context_present"] = context["supporting_methods"].map(
        lambda v: "giraffe" in {x.lower() for x in split_tokens(v)}
    )
    context["grnformer_pretraining_conditioned_context_present"] = context["supporting_methods"].map(
        lambda v: "grnformer" in {x.lower() for x in split_tokens(v)}
    )

    missing_legacy = sorted(LEGACY_CONTEXT_REQUIRED.difference(context.columns))
    if missing_legacy:
        raise RuntimeError(f"{dataset}: legacy biological runner compatibility fields missing: {missing_legacy}")

    cache_dir = run_dir / "cache" / "04_biological_validation"
    cache_dir.mkdir(parents=True, exist_ok=True)
    compat_path = cache_dir / "step150_context_for_legacy_biology.parquet"
    context.to_parquet(compat_path, index=False)
    meta = {
        "source_context": str(context_path),
        "source_context_sha256": sha256(context_path),
        "method_edge_context": str(method_edge_path),
        "method_edge_context_sha256": sha256(method_edge_path),
        "compatibility_context": str(compat_path),
        "compatibility_context_sha256": sha256(compat_path),
        "context_rows": int(len(context)),
        "schema_bridge_only": True,
        "scientific_context_recomputed": False,
    }
    write_json(meta, cache_dir / "step160_context_bridge.json")
    return compat_path, meta


def run_checked(cmd: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as fh:
        fh.write("[COMMAND] " + " ".join(map(str, cmd)) + "\n")
        fh.flush()
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed rc={proc.returncode}; see {log}")


def validate_final(run_dir: Path, dataset: str, bridge: dict[str, Any]) -> dict[str, Any]:
    out = run_dir / "04_biological_validation"
    bio_path = out / "biological_evidence.parquet"
    summary_path = out / "summary.md"
    validation_path = run_dir / "cache" / "04_biological_validation" / "biological_validation.json"
    for p in [bio_path, summary_path, validation_path]:
        if not p.is_file():
            raise FileNotFoundError(f"Step160 expected output missing: {p}")
    validation = read_json(validation_path)
    if validation.get("status") != "PASSED":
        raise RuntimeError(f"Legacy biological validation status={validation.get('status')}")
    if validation.get("specificity_refinement_applied") is not True:
        raise RuntimeError("Stage18 biological specificity refinement was not applied")
    if validation.get("source_context_sha256") not in {
        bridge["compatibility_context_sha256"], bridge["source_context_sha256"]
    }:
        raise RuntimeError(
            "Biological validation source_context_sha256 does not match Step150/compatibility context"
        )
    bio = pd.read_parquet(bio_path).copy()
    missing = sorted(BIOLOGICAL_REQUIRED.difference(bio.columns))
    if missing:
        raise RuntimeError(f"{dataset}: biological output missing required fields: {missing}")
    if len(bio) != int(bridge["context_rows"]):
        raise RuntimeError(
            f"{dataset}: biological rows={len(bio)} != context rows={bridge['context_rows']}"
        )
    bio_keys = {
        (int(s), skeleton_key(a, b))
        for s, a, b in zip(bio["subtype"], bio["skeleton_gene_a"], bio["skeleton_gene_b"])
    }
    context = pd.read_parquet(Path(bridge["compatibility_context"]))
    ctx_keys = {
        (int(s), skeleton_key(a, b))
        for s, a, b in zip(context["subtype"], context["skeleton_gene_a"], context["skeleton_gene_b"])
    }
    if bio_keys != ctx_keys:
        raise RuntimeError(
            f"{dataset}: biological/context skeleton key mismatch: "
            f"missing={len(ctx_keys - bio_keys)} extra={len(bio_keys - ctx_keys)}"
        )
    qualified_any = int(pd.Series(bio["qualified_any_external_support"]).fillna(False).astype(bool).sum())
    qualified_multi = int(pd.Series(bio["qualified_multi_source_external_support"]).fillna(False).astype(bool).sum())
    return {
        "biological_evidence": str(bio_path),
        "biological_evidence_sha256": sha256(bio_path),
        "summary": str(summary_path),
        "summary_sha256": sha256(summary_path),
        "legacy_validation": str(validation_path),
        "legacy_validation_sha256": sha256(validation_path),
        "rows": int(len(bio)),
        "qualified_any_external_support_count": qualified_any,
        "qualified_multi_source_external_support_count": qualified_multi,
        "biological_status_distribution": {
            str(k): int(v) for k, v in bio["biological_status"].fillna("MISSING").value_counts().items()
        },
    }


def run_dataset(args: argparse.Namespace, dataset: str) -> None:
    dataset = dataset.upper()
    root = args.root.resolve()
    run_dir = dataset_run_dir(root, dataset)
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)

    stage17 = (args.stage17_runner or (root / "scripts/frozen/biological_validation.py")).resolve()
    stage18 = (args.stage18_runner or (root / "scripts/frozen/refine_biological_specificity.py")).resolve()
    resources = {
        "string_physical_links": args.string_physical_links.resolve(),
        "string_protein_info": args.string_protein_info.resolve(),
        "reactome_gmt": args.reactome_gmt.resolve(),
    }
    observed_hashes = {
        key: provenance_check(path, FROZEN_RESOURCE_SHA256[key], key, args.allow_provenance_drift)
        for key, path in resources.items()
    }
    runner_hashes = {
        "stage17": provenance_check(stage17, FROZEN_RUNNER_SHA256["stage17"], "Stage17 runner", args.allow_provenance_drift),
        "stage18": provenance_check(stage18, FROZEN_RUNNER_SHA256["stage18"], "Stage18 runner", args.allow_provenance_drift),
    }

    out = run_dir / "04_biological_validation"
    cache = run_dir / "cache" / "04_biological_validation"
    manifest_path = out / "run_manifest.json"

    context_path = run_dir / "03_graph_context" / "context_audited_edges.parquet"
    if not context_path.is_file():
        raise FileNotFoundError(f"Step160 requires Step150: {context_path}")
    current_context_sha = sha256(context_path)

    if args.resume and manifest_path.is_file():
        old = read_json(manifest_path)
        if (
            old.get("status") == "EXTERNAL_BIOLOGICAL_VALIDATION_PASS"
            and old.get("source_graph_context_sha256") == current_context_sha
            and old.get("external_resources_sha256") == observed_hashes
            and (out / "biological_evidence.parquet").is_file()
        ):
            print(f"[SKIP] {dataset} Step160 already complete -> {out}", flush=True)
            return

    if args.force:
        archive_dir(out)
        archive_dir(cache)
    elif out.exists() and any(out.iterdir()):
        # Partial/mismatched result should never be silently overwritten.
        if not args.resume:
            raise RuntimeError(f"Non-empty Step160 output exists: {out}; use --resume or --force")
        archive_dir(out)
        archive_dir(cache)

    compat_context, bridge = build_legacy_context(run_dir, dataset)
    logs = run_dir / "logs" / "step160_external_validation"

    cmd17 = [
        sys.executable, str(stage17),
        "--run_dir", str(run_dir),
        "--context_parquet", str(compat_context),
        "--string_physical_links", str(resources["string_physical_links"]),
        "--string_protein_info", str(resources["string_protein_info"]),
        "--reactome_gmt", str(resources["reactome_gmt"]),
        "--string_chunksize", str(args.string_chunksize),
        "--max_shared_pathways", str(args.max_shared_pathways),
    ]
    print(f"[RUN] {dataset} Stage17 raw external evidence", flush=True)
    run_checked(cmd17, logs / "stage17.log")

    cmd18 = [
        sys.executable, str(stage18),
        "--run_dir", str(run_dir),
        "--reactome_gmt", str(resources["reactome_gmt"]),
        "--biological_parquet", str(run_dir / "04_biological_validation/biological_evidence.parquet"),
        "--string_min_score", str(args.string_min_score),
        "--reactome_min_pathway_size", str(args.reactome_min_pathway_size),
        "--reactome_max_pathway_size", str(args.reactome_max_pathway_size),
        "--max_shared_pathways", str(args.max_shared_pathways),
    ]
    print(f"[RUN] {dataset} Stage18 specificity qualification", flush=True)
    run_checked(cmd18, logs / "stage18.log")

    final = validate_final(run_dir, dataset, bridge)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "protocol_id": "MULTICANCER_EXTERNAL_BIOLOGICAL_VALIDATION_V1_0",
        "created_at_utc": now_utc(),
        "status": "EXTERNAL_BIOLOGICAL_VALIDATION_PASS",
        "dataset": dataset,
        "source_graph_context": str(context_path),
        "source_graph_context_sha256": current_context_sha,
        "context_bridge": bridge,
        "legacy_runners": {
            "stage17": {"path": str(stage17), "sha256": runner_hashes["stage17"]},
            "stage18": {"path": str(stage18), "sha256": runner_hashes["stage18"]},
        },
        "external_resources": {k: str(v) for k, v in resources.items()},
        "external_resources_sha256": observed_hashes,
        "specificity_policy": {
            "string_min_score": float(args.string_min_score),
            "reactome_min_pathway_size": int(args.reactome_min_pathway_size),
            "reactome_max_pathway_size": int(args.reactome_max_pathway_size),
            "max_shared_pathways": int(args.max_shared_pathways),
        },
        "evidence_firewall": {
            "reference_evidence_map_used": False,
            "benchmark_labels_used": False,
            "fei_labels_used": False,
            "synthetic_truth_used": False,
            "native_status_recomputed": False,
            "graph_context_recomputed": False,
            "external_databases_enter_after_graph_context": True,
        },
        "independence_caveats": {
            "giraffe": "STRING/CIS-BP-conditioned method; STRING support is not automatically independent for GIRAFFE-origin evidence.",
            "grnformer": "Externally pretrained method; external biological matches remain conditional when interpreted as independent corroboration of GRNFormer.",
            "biological_status_rewritten_for_caveat": False,
            "note": "Raw/qualified database evidence is preserved; independence is handled in downstream evidence integration, not by deleting matches here.",
        },
        "outputs": final,
    }
    write_json(manifest, manifest_path)
    print(
        f"[PASS] {dataset} Step160 external validation -> {out} "
        f"rows={final['rows']} qualified_any={final['qualified_any_external_support_count']}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Step160 multi-cancer external biological validation")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--dataset", choices=["GBM", "LGG", "OV", "gbm", "lgg", "ov"], default=None)
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--stage17-runner", type=Path, default=None)
    ap.add_argument("--stage18-runner", type=Path, default=None)
    ap.add_argument("--string-physical-links", type=Path, default=DEFAULT_STRING_LINKS)
    ap.add_argument("--string-protein-info", type=Path, default=DEFAULT_STRING_INFO)
    ap.add_argument("--reactome-gmt", type=Path, default=DEFAULT_REACTOME_GMT)
    ap.add_argument("--string-chunksize", type=int, default=2_000_000)
    ap.add_argument("--max-shared-pathways", type=int, default=25)
    ap.add_argument("--string-min-score", type=float, default=400.0)
    ap.add_argument("--reactome-min-pathway-size", type=int, default=5)
    ap.add_argument("--reactome-max-pathway-size", type=int, default=200)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--allow-provenance-drift", action="store_true",
        help="Exploratory only: permit hashes different from the frozen BRCA resources/runners."
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    datasets = args.datasets or ([args.dataset] if args.dataset else None)
    if not datasets:
        raise ValueError("Provide --dataset or --datasets")
    datasets = [str(x).upper() for x in datasets]
    bad = sorted(set(datasets) - {"GBM", "LGG", "OV"})
    if bad:
        raise ValueError(f"Unsupported datasets: {bad}")
    if args.reactome_min_pathway_size > args.reactome_max_pathway_size:
        raise ValueError("reactome min pathway size exceeds max")
    for dataset in datasets:
        run_dataset(args, dataset)


if __name__ == "__main__":
    main()
