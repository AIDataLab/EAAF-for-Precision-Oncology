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
from typing import Any, Dict, List, Optional

import pandas as pd


from eaaf_release_paths import project_root, resolve_release_path

ROOT = project_root()
EXPANDED = ROOT / "runs" / "BRCA_results_expanded_v1"
BASE6 = ROOT / "runs" / "BRCA_results"

EXPANDED10_REGISTRY = (
    EXPANDED
    / "28_expanded10_native_registry_v1_0"
    / "unified_native_edges_expanded10_v1_0.parquet"
)
STEP107_V13_MANIFEST = (
    EXPANDED
    / "30_final_expanded_graph_context_v1_3"
    / "run_manifest.json"
)
BASE6_SOURCE_INVENTORY = (
    BASE6
    / "cache"
    / "04_biological_validation"
    / "source_inventory.json"
)

RUNNER17 = ROOT / "scripts" / "frozen/biological_validation.py"
RUNNER18 = ROOT / "scripts" / "frozen/refine_biological_specificity.py"
RUNNER19 = ROOT / "scripts" / "frozen/final_evidence_integration.py"

EXPECTED_RUNNER_SHA256 = {
    "17": "209bfb82ea4a73b68ea5cf48ae35f2d1af5ffd6be3a08f1b68a8b73f33fe2274",
    "18": "2491bd959c3d37d8afa29fa05d3c0fa8fca5877b259b6eb375710bea6758a7f7",
    "19": "ea2b375ee0f455a8ee95554ce5d9916c58360cfed096858a4e47a98a74d45abf",
}

FALLBACK_STRING_LINKS = Path(
    "/data/WJR/gesubnet_agent/1_native_gen_network_explainer/"
    "04_biological_validation/external_databases/raw/"
    "9606.protein.physical.links.v12.0.txt.gz"
)
FALLBACK_STRING_INFO = Path(
    "/data/WJR/gesubnet_agent/1_native_gen_network_explainer/"
    "04_biological_validation/external_databases/raw/"
    "9606.protein.info.v12.0.txt.gz"
)
FALLBACK_REACTOME_GMT = Path(
    "/data/WJR/gesubnet_agent/1_native_gen_network_explainer/"
    "04_biological_validation/external_databases/reatcome/"
    "ReactomePathways.gmt"
)

EXPECTED_RESOURCE_SHA256 = {
    "string_physical_links":
        "1ca87209a93cf7685e9c2997fbcfbfc69fedc6a803ccc1df917318a651df0823",
    "string_protein_info":
        "144de4b0d98c6a7dfde6ddc2591cf88657f27b989eadff4f501450c3ed1f0f1c",
    "reactome_gmt":
        "89983d5c1f0af11c52edfeee7323eb425580ac6281d387a528562ab1787ce56b",
}

DEFAULT_OUT = EXPANDED / "34_expanded10_full_audit_baseline_v1_0"

EXPECTED_TIERS = {
    "A_MULTILAYER_CONVERGENT",
    "B_MULTILAYER_CONVERGENT_WITH_CONFLICT",
    "B_COMPUTATIONAL_CONVERGENT_NO_QUALIFIED_EXTERNAL",
    "C_LIMITED_COMPUTATIONAL_WITH_QUALIFIED_EXTERNAL",
    "D_LIMITED_COMPUTATIONAL_SUPPORT",
    "E_EXTERNAL_ONLY_REVIEW",
    "F_INSUFFICIENT_EVIDENCE",
}

EXPECTED_RECOMMENDATIONS = {
    "PRIMARY_MECHANISM_CANDIDATE",
    "SECONDARY_MECHANISM_CANDIDATE",
    "COMPUTATIONAL_DISCOVERY_CANDIDATE",
    "KNOWN_BIOLOGY_CONTROL_OR_REVIEW",
    "REVIEW_ONLY",
    "DO_NOT_USE_FOR_PRIMARY_MECHANISM",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--expanded10-registry", type=Path, default=EXPANDED10_REGISTRY)
    p.add_argument("--step107-v13-manifest", type=Path, default=STEP107_V13_MANIFEST)
    p.add_argument("--base6-source-inventory", type=Path, default=BASE6_SOURCE_INVENTORY)

    p.add_argument("--runner17", type=Path, default=RUNNER17)
    p.add_argument("--runner18", type=Path, default=RUNNER18)
    p.add_argument("--runner19", type=Path, default=RUNNER19)

    p.add_argument("--string-physical-links", type=Path, default=None)
    p.add_argument("--string-protein-info", type=Path, default=None)
    p.add_argument("--reactome-gmt", type=Path, default=None)

    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)

    # Explicitly freeze the legacy stage-18 policy.
    p.add_argument("--string-min-score", type=float, default=400.0)
    p.add_argument("--reactome-min-pathway-size", type=int, default=5)
    p.add_argument("--reactome-max-pathway-size", type=int, default=200)
    p.add_argument("--max-shared-pathways", type=int, default=25)
    p.add_argument("--string-chunksize", type=int, default=2_000_000)
    p.add_argument("--top-edges-per-subtype", type=int, default=15)

    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-runner-hash-mismatch", action="store_true")
    p.add_argument("--allow-resource-hash-mismatch", action="store_true")
    return p.parse_args()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def require_file(path: Path, label: str) -> Path:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def verify_hash(
    path: Path,
    expected: str,
    *,
    label: str,
    allow_mismatch: bool,
) -> str:
    actual = sha256_file(path)
    if actual != expected and not allow_mismatch:
        raise RuntimeError(
            f"{label} SHA256 mismatch.\n"
            f"expected={expected}\n"
            f"actual  ={actual}\n"
            f"path={path}"
        )
    return actual


def resolve_step107_context(manifest_path: Path) -> Dict[str, Any]:
    """
    Step107 v1.3 is the formal Expanded10 Graph Context we want here.
    Resolve its legacy-compatible context from its own manifest when possible.
    """
    manifest_path = require_file(
        manifest_path,
        "Step107 v1.3 Graph Context manifest",
    )
    m = read_json(manifest_path)

    protocol = str(m.get("protocol_id", ""))
    if protocol and protocol != "FINAL_EXPANDED_GRAPH_CONTEXT_V1_3":
        raise RuntimeError(
            f"Unexpected Step107 protocol_id={protocol!r}; "
            "expected FINAL_EXPANDED_GRAPH_CONTEXT_V1_3."
        )

    candidates: List[Path] = []

    outputs = m.get("outputs", {})
    if isinstance(outputs, dict):
        for key in (
            "legacy_compatible_context",
            "context_audited_edges",
            "final_skeleton_context",
        ):
            v = outputs.get(key)
            if isinstance(v, dict) and v.get("path"):
                candidates.append(resolve_release_path(v["path"]))
            elif isinstance(v, str):
                candidates.append(resolve_release_path(v))

    # Formal v1.3 path fallback.
    candidates.extend([
        manifest_path.parent / "03_graph_context" / "context_audited_edges.parquet",
        manifest_path.parent / "03_graph_context" / "final_expanded_context_audited_edges_v1_0.parquet",
    ])

    context = None
    for p in candidates:
        if p.is_file() and p.name == "context_audited_edges.parquet":
            context = p.resolve()
            break

    if context is None:
        # Prefer legacy-compatible contract for 17_run_biological_validation.py.
        for p in candidates:
            if p.is_file():
                context = p.resolve()
                break

    if context is None:
        raise FileNotFoundError(
            "Could not resolve Step107 v1.3 context parquet from manifest."
        )

    df = pd.read_parquet(context)
    subtypes = sorted(
        set(
            pd.to_numeric(df["subtype"], errors="coerce")
            .dropna()
            .astype(int)
            .tolist()
        )
    ) if "subtype" in df.columns else []

    required = {
        "skeleton_gene_a",
        "skeleton_gene_b",
        "subtype",
        "context_status",
        "direction_status",
        "local_topology_status",
        "positive_native_methods",
        "positive_native_families",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise RuntimeError(
            f"Expanded10 context missing legacy 04-stage fields: {missing}"
        )

    if subtypes != [0, 1, 2, 3, 4]:
        raise RuntimeError(
            f"Expanded10 context subtypes={subtypes}; expected 0..4."
        )

    return {
        "manifest": manifest_path,
        "manifest_sha256": sha256_file(manifest_path),
        "context": context,
        "context_sha256": sha256_file(context),
        "rows": int(len(df)),
        "subtypes": subtypes,
        "protocol_id": protocol or None,
    }


def resolve_external_resources(args: argparse.Namespace) -> Dict[str, Path]:
    """
    Reuse the exact Base6 original-audit resources whenever the historical
    source_inventory.json is available.
    """
    inv: Dict[str, Any] = {}
    if args.base6_source_inventory.is_file():
        inv = read_json(args.base6_source_inventory)

    def choose(
        explicit: Optional[Path],
        inv_key: str,
        fallback: Path,
        label: str,
    ) -> Path:
        candidates: List[Path] = []
        if explicit is not None:
            candidates.append(Path(explicit))
        v = inv.get(inv_key)
        if isinstance(v, dict) and v.get("path"):
            candidates.append(resolve_release_path(v["path"], args.root))
        candidates.append(fallback)

        for p in candidates:
            p = p.expanduser()
            if p.is_file():
                print(f"[RESOURCE] {label}: {p}", flush=True)
                return p.resolve()
        raise FileNotFoundError(
            f"Could not resolve {label}; tried {[str(x) for x in candidates]}"
        )

    return {
        "string_physical_links": choose(
            args.string_physical_links,
            "string_physical_links",
            FALLBACK_STRING_LINKS,
            "STRING physical links",
        ),
        "string_protein_info": choose(
            args.string_protein_info,
            "string_protein_info",
            FALLBACK_STRING_INFO,
            "STRING protein info",
        ),
        "reactome_gmt": choose(
            args.reactome_gmt,
            "reactome_gmt",
            FALLBACK_REACTOME_GMT,
            "Reactome GMT",
        ),
    }


def materialize_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if sha256_file(dst) != sha256_file(src):
            raise RuntimeError(
                f"Existing materialized input differs from frozen source:\n"
                f"src={src}\ndst={dst}"
            )
        return
    shutil.copy2(src, dst)
    if sha256_file(dst) != sha256_file(src):
        raise RuntimeError(f"Copy verification failed: {src} -> {dst}")


def run_stage(
    *,
    name: str,
    cmd: List[str],
    log_path: Path,
    dry_run: bool,
) -> None:
    print(f"\n{'='*100}")
    print(f"[{name}]")
    print(" ".join(cmd))
    print(f"{'='*100}", flush=True)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    if dry_run:
        return

    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND:\n" + " ".join(cmd) + "\n\n")
        log.flush()
        cp = subprocess.run(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )

    if cp.returncode != 0:
        tail = ""
        try:
            lines = log_path.read_text(
                encoding="utf-8",
                errors="replace",
            ).splitlines()
            tail = "\n".join(lines[-80:])
        except Exception:
            pass
        raise RuntimeError(
            f"{name} failed with returncode={cp.returncode}\n"
            f"log={log_path}\n"
            f"---- log tail ----\n{tail}"
        )


def biological_refinement_done(run_dir: Path) -> bool:
    p = run_dir / "cache" / "04_biological_validation" / "biological_validation.json"
    if not p.is_file():
        return False
    try:
        obj = read_json(p)
        return obj.get("specificity_refinement_applied") is True
    except Exception:
        return False


def build_clean_baseline(
    final_path: Path,
    out_path: Path,
) -> Dict[str, Any]:
    df = pd.read_parquet(final_path).copy()

    required = {
        "subtype",
        "skeleton_gene_a",
        "skeleton_gene_b",
        "integration_tier",
        "integration_status",
        "mechanism_use_recommendation",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise RuntimeError(
            f"Final integration missing baseline-freeze fields: {missing}"
        )

    tier_values = set(df["integration_tier"].dropna().astype(str))
    unknown_tiers = sorted(tier_values - EXPECTED_TIERS)
    if unknown_tiers:
        raise RuntimeError(f"Unexpected integration tiers: {unknown_tiers}")

    rec_values = set(
        df["mechanism_use_recommendation"]
        .dropna()
        .astype(str)
    )
    unknown_rec = sorted(rec_values - EXPECTED_RECOMMENDATIONS)
    if unknown_rec:
        raise RuntimeError(
            f"Unexpected mechanism-use recommendations: {unknown_rec}"
        )

    df["skeleton_gene_a"] = (
        df["skeleton_gene_a"].astype(str).str.strip().str.upper()
    )
    df["skeleton_gene_b"] = (
        df["skeleton_gene_b"].astype(str).str.strip().str.upper()
    )
    df["baseline_edge_key"] = (
        pd.to_numeric(df["subtype"], errors="raise").astype(int).astype(str)
        + "::"
        + df[["skeleton_gene_a", "skeleton_gene_b"]]
          .min(axis=1)
        + "--"
        + df[["skeleton_gene_a", "skeleton_gene_b"]]
          .max(axis=1)
    )

    if df["baseline_edge_key"].duplicated().any():
        dup = (
            df.loc[
                df["baseline_edge_key"].duplicated(keep=False),
                "baseline_edge_key",
            ]
            .value_counts()
            .head(20)
            .to_dict()
        )
        raise RuntimeError(
            f"Final integration contains duplicate subtype-skeleton keys: {dup}"
        )

    preferred = [
        "dataset",
        "subtype",
        "skeleton_gene_a",
        "skeleton_gene_b",
        "baseline_edge_key",
        "context_status",
        "direction_status",
        "local_topology_status",
        "biological_status",
        "qualified_any_external_support",
        "qualified_multi_source_external_support",
        "integration_tier",
        "integration_status",
        "mechanism_use_recommendation",
        "critical_conflict_code",
    ]
    cols = [c for c in preferred if c in df.columns]
    frozen = df[cols].copy()
    frozen.to_parquet(out_path, index=False)

    return {
        "rows": int(len(frozen)),
        "sha256": sha256_file(out_path),
        "tier_counts": {
            str(k): int(v)
            for k, v in
            frozen["integration_tier"]
            .value_counts(dropna=False)
            .to_dict()
            .items()
        },
        "recommendation_counts": {
            str(k): int(v)
            for k, v in
            frozen["mechanism_use_recommendation"]
            .value_counts(dropna=False)
            .to_dict()
            .items()
        },
    }


def main() -> None:
    args = parse_args()

    args.root = args.root.resolve()
    args.expanded10_registry = require_file(
        args.expanded10_registry,
        "Expanded10 Native Registry",
    )
    args.step107_v13_manifest = require_file(
        args.step107_v13_manifest,
        "Step107 v1.3 manifest",
    )

    for label, p, key in [
        ("runner17", args.runner17, "17"),
        ("runner18", args.runner18, "18"),
        ("runner19", args.runner19, "19"),
    ]:
        p = require_file(p, label)
        setattr(args, label, p)
        actual = verify_hash(
            p,
            EXPECTED_RUNNER_SHA256[key],
            label=label,
            allow_mismatch=args.allow_runner_hash_mismatch,
        )
        print(f"[RUNNER] {label} sha256={actual}", flush=True)

    step107 = resolve_step107_context(args.step107_v13_manifest)
    print(
        f"[CONTEXT] {step107['context']} "
        f"rows={step107['rows']} sha256={step107['context_sha256']}",
        flush=True,
    )

    resources = resolve_external_resources(args)
    resource_hashes: Dict[str, str] = {}
    for key, path in resources.items():
        actual = verify_hash(
            path,
            EXPECTED_RESOURCE_SHA256[key],
            label=key,
            allow_mismatch=args.allow_resource_hash_mismatch,
        )
        resource_hashes[key] = actual
        print(f"[RESOURCE SHA] {key}={actual}", flush=True)

    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    # Preserve the original framework directory contract locally.
    local_registry = out / "02_native_registry" / "unified_native_edges.parquet"
    local_context = out / "03_graph_context" / "context_audited_edges.parquet"
    materialize_copy(args.expanded10_registry, local_registry)
    materialize_copy(step107["context"], local_context)

    bio_path = out / "04_biological_validation" / "biological_evidence.parquet"
    final_path = out / "05_final_integration" / "final_audited_edges.parquet"

    logs = out / "_logs"

    # Stage 17 — original external biological validation.
    if args.resume and bio_path.is_file():
        print(f"[RESUME] Stage17 biological evidence exists: {bio_path}")
    else:
        cmd17 = [
            sys.executable,
            str(args.runner17),
            "--run_dir", str(out),
            "--context_parquet", str(local_context),
            "--string_physical_links", str(resources["string_physical_links"]),
            "--string_protein_info", str(resources["string_protein_info"]),
            "--reactome_gmt", str(resources["reactome_gmt"]),
            "--string_chunksize", str(args.string_chunksize),
            "--max_shared_pathways", str(args.max_shared_pathways),
        ]
        run_stage(
            name="STAGE17_EXTERNAL_BIOLOGICAL_VALIDATION",
            cmd=cmd17,
            log_path=logs / "17_run_biological_validation.log",
            dry_run=args.dry_run,
        )

    # Stage 18 — legacy specificity refinement that creates the qualified
    # external-support fields consumed by the A–F integration.
    if args.resume and biological_refinement_done(out):
        print("[RESUME] Stage18 biological specificity refinement already applied.")
    else:
        cmd18 = [
            sys.executable,
            str(args.runner18),
            "--run_dir", str(out),
            "--reactome_gmt", str(resources["reactome_gmt"]),
            "--biological_parquet", str(bio_path),
            "--string_min_score", str(args.string_min_score),
            "--reactome_min_pathway_size",
            str(args.reactome_min_pathway_size),
            "--reactome_max_pathway_size",
            str(args.reactome_max_pathway_size),
            "--max_shared_pathways", str(args.max_shared_pathways),
        ]
        run_stage(
            name="STAGE18_BIOLOGICAL_SPECIFICITY_REFINEMENT",
            cmd=cmd18,
            log_path=logs / "18_refine_biological_specificity.log",
            dry_run=args.dry_run,
        )

    # Stage 19 — original A–F final integration.
    if args.resume and final_path.is_file():
        print(f"[RESUME] Stage19 final integration exists: {final_path}")
    else:
        cmd19 = [
            sys.executable,
            str(args.runner19),
            "--run_dir", str(out),
            "--biological_parquet", str(bio_path),
            "--top_edges_per_subtype", str(args.top_edges_per_subtype),
        ]
        run_stage(
            name="STAGE19_FINAL_A_TO_F_INTEGRATION",
            cmd=cmd19,
            log_path=logs / "19_run_final_evidence_integration.log",
            dry_run=args.dry_run,
        )

    if args.dry_run:
        print("\n[DRY RUN PASS] No 04/05 output was generated.")
        return

    for p, label in [
        (bio_path, "04 biological evidence"),
        (final_path, "05 final A-F integration"),
    ]:
        if not p.is_file():
            raise RuntimeError(f"Missing {label}: {p}")

    bio = pd.read_parquet(bio_path)
    final = pd.read_parquet(final_path)
    context = pd.read_parquet(local_context)

    required_bio = {
        "biological_status",
        "qualified_any_external_support",
        "qualified_multi_source_external_support",
    }
    missing_bio = sorted(required_bio - set(bio.columns))
    if missing_bio:
        raise RuntimeError(
            f"Stage18 refined biological evidence missing fields: {missing_bio}"
        )

    if len(bio) != len(context):
        raise RuntimeError(
            f"04 row count != 03 row count: bio={len(bio)} context={len(context)}"
        )
    if len(final) != len(context):
        raise RuntimeError(
            f"05 row count != 03 row count: final={len(final)} context={len(context)}"
        )

    baseline_path = out / "05_final_integration" / "clean_baseline_edge_tiers.parquet"
    baseline = build_clean_baseline(final_path, baseline_path)

    tier_counts = baseline["tier_counts"]
    recommendation_counts = baseline["recommendation_counts"]

    summary = f"""# Expanded10 Full Audit Clean Baseline v1.0

## Framework boundary

This run completes the **original audit framework**:

`Native Audit -> Native Registry -> Graph Context -> External Biological Validation -> Final Multi-layer Integration (A-F)`

It does **not** use the Evidence-Aware Benchmark Reference Map, N1, N1-CF, Known Recovery, or benchmark evidence profile.

## Frozen inputs

- Expanded10 Native Registry: `{args.expanded10_registry}`
- Expanded10 Graph Context source: `{step107['context']}`
- Graph Context protocol: `{step107['protocol_id']}`
- Graph Context rows: `{step107['rows']}`

## Original framework runners reused

- Stage17: `{args.runner17}`
- Stage18: `{args.runner18}`
- Stage19: `{args.runner19}`

No biological-status, specificity, mechanism-use, or A-F rule was reimplemented in this wrapper.

## External resources

- STRING physical links: `{resources['string_physical_links']}`
- STRING protein info: `{resources['string_protein_info']}`
- Reactome GMT: `{resources['reactome_gmt']}`

Stage18 policy:
- STRING minimum score: `{args.string_min_score}`
- Reactome pathway size: `{args.reactome_min_pathway_size}..{args.reactome_max_pathway_size}`
- Max shared pathways: `{args.max_shared_pathways}`

## Completed rows

- 03 Graph Context: **{len(context)}**
- 04 Biological Evidence: **{len(bio)}**
- 05 Final Integration: **{len(final)}**

## A-F tier distribution

{pd.DataFrame(
    sorted(tier_counts.items()),
    columns=["integration_tier", "edge_count"],
).to_markdown(index=False)}

## Mechanism-use recommendation distribution

{pd.DataFrame(
    sorted(recommendation_counts.items()),
    columns=["mechanism_use_recommendation", "edge_count"],
).to_markdown(index=False)}

## FEI baseline freeze

`05_final_integration/clean_baseline_edge_tiers.parquet`

- Rows: **{baseline['rows']}**
- SHA256: `{baseline['sha256']}`

This is the clean baseline to be used later for:
- Baseline supported-evidence preservation
- Semantic-group stability
- Exact-tier stability

## Verdict

**EXPANDED10_FULL_AUDIT_BASELINE_PASS = YES**
"""
    (out / "summary.md").write_text(summary, encoding="utf-8")

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_id": "EXPANDED10_FULL_AUDIT_BASELINE_V1_0",
        "verdict": "PASS",
        "framework_boundary": {
            "original_audit_framework": True,
            "evidence_aware_benchmark_used": False,
            "reference_evidence_map_used": False,
            "n1_used": False,
            "n1_cf_used": False,
            "fei_labels_used": False,
            "synthetic_truth_used": False,
        },
        "inputs": {
            "expanded10_registry": {
                "path": str(args.expanded10_registry),
                "sha256": sha256_file(args.expanded10_registry),
            },
            "step107_v13_manifest": {
                "path": str(step107["manifest"]),
                "sha256": step107["manifest_sha256"],
                "protocol_id": step107["protocol_id"],
            },
            "graph_context": {
                "source_path": str(step107["context"]),
                "source_sha256": step107["context_sha256"],
                "materialized_path": str(local_context),
                "materialized_sha256": sha256_file(local_context),
                "rows": step107["rows"],
            },
        },
        "runners": {
            "17": {
                "path": str(args.runner17),
                "sha256": sha256_file(args.runner17),
            },
            "18": {
                "path": str(args.runner18),
                "sha256": sha256_file(args.runner18),
            },
            "19": {
                "path": str(args.runner19),
                "sha256": sha256_file(args.runner19),
            },
        },
        "external_resources": {
            k: {
                "path": str(resources[k]),
                "sha256": resource_hashes[k],
            }
            for k in resources
        },
        "specificity_policy": {
            "string_min_score": args.string_min_score,
            "reactome_min_pathway_size": args.reactome_min_pathway_size,
            "reactome_max_pathway_size": args.reactome_max_pathway_size,
            "max_shared_pathways": args.max_shared_pathways,
        },
        "counts": {
            "context_rows": int(len(context)),
            "biological_rows": int(len(bio)),
            "final_rows": int(len(final)),
            "tier_counts": tier_counts,
            "recommendation_counts": recommendation_counts,
        },
        "outputs": {
            "biological_evidence": {
                "path": str(bio_path),
                "sha256": sha256_file(bio_path),
            },
            "final_audited_edges": {
                "path": str(final_path),
                "sha256": sha256_file(final_path),
            },
            "clean_baseline_edge_tiers": {
                "path": str(baseline_path),
                "sha256": baseline["sha256"],
            },
            "summary": str(out / "summary.md"),
        },
    }
    write_json(out / "run_manifest.json", manifest)

    print()
    print("[PASS] Expanded10 original audit framework completed through A-F.")
    print("[SUMMARY]", out / "summary.md")
    print("[BASELINE]", baseline_path)


if __name__ == "__main__":
    main()
