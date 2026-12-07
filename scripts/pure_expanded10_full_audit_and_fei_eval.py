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

from eaaf_release_paths import resolve_release_path
from typing import Any, Dict

import pandas as pd

from fei_common_v1 import (
    ROOT, FEI_ROOT, EXPANDED10_REGISTRY,
    canonical_pair, run_dir, sha256_file, write_json,
)

BASELINE_DIR = (
    ROOT / "runs/BRCA_results_expanded_v1/36_expanded10_pure_audit_baseline_v1_0"
)
CONTEXT_RUNNER = Path(__file__).resolve().parent / "pure_expanded10_graph_context.py"
RUNNER17 = ROOT / "scripts/frozen/biological_validation.py"
RUNNER18 = ROOT / "scripts/frozen/refine_biological_specificity.py"
RUNNER19 = ROOT / "scripts/frozen/final_evidence_integration.py"

STRING_LINKS = resolve_release_path('/data/WJR/gesubnet_agent/1_native_gen_network_explainer/04_biological_validation/external_databases/raw/9606.protein.physical.links.v12.0.txt.gz')
STRING_INFO = resolve_release_path('/data/WJR/gesubnet_agent/1_native_gen_network_explainer/04_biological_validation/external_databases/raw/9606.protein.info.v12.0.txt.gz')
REACTOME = resolve_release_path('/data/WJR/gesubnet_agent/1_native_gen_network_explainer/04_biological_validation/external_databases/reatcome/ReactomePathways.gmt')

EXPECTED_RUNNER_SHA = {
    RUNNER17.name: "209bfb82ea4a73b68ea5cf48ae35f2d1af5ffd6be3a08f1b68a8b73f33fe2274",
    RUNNER18.name: "2491bd959c3d37d8afa29fa05d3c0fa8fca5877b259b6eb375710bea6758a7f7",
    RUNNER19.name: "ea2b375ee0f455a8ee95554ce5d9916c58360cfed096858a4e47a98a74d45abf",
}
EXPECTED_RESOURCE_SHA = {
    str(STRING_LINKS): "1ca87209a93cf7685e9c2997fbcfbfc69fedc6a803ccc1df917318a651df0823",
    str(STRING_INFO): "144de4b0d98c6a7dfde6ddc2591cf88657f27b989eadff4f501450c3ed1f0f1c",
    str(REACTOME): "89983d5c1f0af11c52edfeee7323eb425580ac6281d387a528562ab1787ce56b",
}
SUPPORTED = {
    "PRIMARY_MECHANISM_CANDIDATE",
    "SECONDARY_MECHANISM_CANDIDATE",
}


def verify_frozen_contract() -> None:
    for p, expected in EXPECTED_RUNNER_SHA.items():
        path = ROOT / "scripts" / p
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(
                f"Original audit runner changed: {path}\n"
                f"expected={expected}\nactual={actual}"
            )
    for s, expected in EXPECTED_RESOURCE_SHA.items():
        path = Path(s)
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(
                f"Original audit resource changed: {path}\n"
                f"expected={expected}\nactual={actual}"
            )


def run_cmd(name: str, cmd: list[str], log: Path, resume_output: Path | None = None):
    if resume_output is not None and resume_output.is_file():
        print(f"[SKIP] {name}: {resume_output}", flush=True)
        return
    print(f"[RUN] {name}\n  {' '.join(cmd)}", flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as f:
        f.write("COMMAND:\n" + " ".join(cmd) + "\n\n")
        f.flush()
        cp = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if cp.returncode != 0:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
        raise RuntimeError(
            f"{name} failed returncode={cp.returncode}; log={log}\n"
            + "\n".join(tail)
        )


def materialize(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        if sha256_file(src) != sha256_file(dst):
            raise RuntimeError(f"Existing materialized input differs: {dst}")
        return
    shutil.copy2(src, dst)


def framework_commands(target: Path, registry: Path) -> list[tuple[str, list[str], Path]]:
    py = sys.executable
    logs = target / "_logs"
    return [
        (
            "03_pure_graph_context",
            [
                py, str(CONTEXT_RUNNER),
                "--run-dir", str(target),
                "--registry", str(registry),
                "--matched-controls", "100",
            ],
            target / "03_graph_context/context_audited_edges.parquet",
        ),
        (
            "04_external_biology",
            [
                py, str(RUNNER17),
                "--run_dir", str(target),
                "--context_parquet",
                str(target / "03_graph_context/context_audited_edges.parquet"),
                "--string_physical_links", str(STRING_LINKS),
                "--string_protein_info", str(STRING_INFO),
                "--reactome_gmt", str(REACTOME),
                "--string_chunksize", "2000000",
                "--max_shared_pathways", "25",
            ],
            target / "04_biological_validation/biological_evidence.parquet",
        ),
        (
            "04b_specificity",
            [
                py, str(RUNNER18),
                "--run_dir", str(target),
                "--reactome_gmt", str(REACTOME),
                "--biological_parquet",
                str(target / "04_biological_validation/biological_evidence.parquet"),
                "--string_min_score", "400",
                "--reactome_min_pathway_size", "5",
                "--reactome_max_pathway_size", "200",
                "--max_shared_pathways", "25",
            ],
            target / "cache/04_biological_validation/biological_validation.json",
        ),
        (
            "05_final_integration",
            [
                py, str(RUNNER19),
                "--run_dir", str(target),
                "--biological_parquet",
                str(target / "04_biological_validation/biological_evidence.parquet"),
                "--top_edges_per_subtype", "15",
            ],
            target / "05_final_integration/final_audited_edges.parquet",
        ),
    ]


def specificity_done(target: Path) -> bool:
    p = target / "cache/04_biological_validation/biological_validation.json"
    if not p.is_file():
        return False
    try:
        return bool(json.loads(p.read_text(encoding="utf-8")).get("specificity_refinement_applied") is True)
    except Exception:
        return False


def execute_framework(target: Path, registry: Path, resume: bool) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for name, cmd, marker in framework_commands(target, registry):
        if resume and name == "04b_specificity" and specificity_done(target):
            print(f"[SKIP] {name}: specificity refinement already applied", flush=True)
            continue
        use_marker = marker if (resume and name != "04b_specificity") else None
        run_cmd(name, cmd, target / "_logs" / f"{name}.log", use_marker)


def key_frame(df: pd.DataFrame) -> pd.Series:
    return (
        pd.to_numeric(df["subtype"], errors="raise").astype(int).astype(str)
        + "::"
        + pd.Series(
            [
                canonical_pair(a, b)
                for a, b in zip(df["skeleton_gene_a"], df["skeleton_gene_b"])
            ],
            index=df.index,
        )
    )


def tier_letter(v: Any) -> str:
    s = str(v).strip()
    if not s or s[0].upper() not in "ABCDEF":
        raise ValueError(f"Invalid integration_tier: {v!r}")
    return s[0].upper()


def freeze_pure_baseline(target: Path, registry: Path) -> Dict[str, Any]:
    context_path = target / "03_graph_context/context_audited_edges.parquet"
    bio_path = target / "04_biological_validation/biological_evidence.parquet"
    final_path = target / "05_final_integration/final_audited_edges.parquet"

    context = pd.read_parquet(context_path)
    bio = pd.read_parquet(bio_path)
    final = pd.read_parquet(final_path).copy()
    if not (len(context) == len(bio) == len(final)):
        raise RuntimeError(
            f"03/04/05 row mismatch: {len(context)}/{len(bio)}/{len(final)}"
        )

    required = {
        "subtype", "skeleton_gene_a", "skeleton_gene_b",
        "integration_tier", "integration_status",
        "mechanism_use_recommendation",
    }
    missing = sorted(required - set(final.columns))
    if missing:
        raise RuntimeError(f"Final integration missing: {missing}")

    final["baseline_edge_key"] = key_frame(final)
    if final["baseline_edge_key"].duplicated().any():
        raise RuntimeError("Duplicate clean subtype-skeleton keys.")
    final["baseline_tier_letter"] = final["integration_tier"].map(tier_letter)
    final["baseline_semantic_group"] = final["mechanism_use_recommendation"].astype(str)
    final["baseline_supported"] = final["baseline_semantic_group"].isin(SUPPORTED)

    preferred = [
        "subtype", "skeleton_gene_a", "skeleton_gene_b", "baseline_edge_key",
        "context_status", "direction_status", "local_topology_status",
        "biological_status", "qualified_any_external_support",
        "qualified_multi_source_external_support",
        "integration_tier", "baseline_tier_letter", "integration_status",
        "mechanism_use_recommendation", "baseline_semantic_group",
        "baseline_supported", "critical_conflict_code",
    ]
    cols = [c for c in preferred if c in final.columns]
    clean = final[cols].copy()
    clean_path = target / "05_final_integration/clean_baseline_edge_tiers.parquet"
    clean.to_parquet(clean_path, index=False)

    supported = clean[clean["baseline_supported"]].copy()
    supported_path = target / "05_final_integration/baseline_supported_edges.parquet"
    supported.to_parquet(supported_path, index=False)

    dist = (
        supported.groupby(
            ["subtype", "baseline_semantic_group", "baseline_tier_letter"]
        )
        .size().rename("edge_count").reset_index()
    )
    dist.to_csv(
        target / "05_final_integration/baseline_supported_distribution.csv",
        index=False,
    )

    policy = {
        "policy_id": "PURE_FEI_FULL_FRAMEWORK_METRIC_POLICY_V1_0",
        "clean_registry_sha256": sha256_file(registry),
        "clean_context_sha256": sha256_file(context_path),
        "clean_final_sha256": sha256_file(final_path),
        "clean_baseline_sha256": sha256_file(clean_path),
        "all_integrated_edges": len(clean),
        "supported_edges": len(supported),
        "supported_definition": sorted(SUPPORTED),
        "primary_metrics": {
            "baseline_supported_evidence_preservation": (
                "clean PRIMARY/SECONDARY edge exists post-FEI and remains PRIMARY/SECONDARY"
            ),
            "semantic_group_stability": (
                "PRIMARY->PRIMARY or SECONDARY->SECONDARY; missing counts unstable"
            ),
            "exact_tier_stability": (
                "exact A-F tier letter unchanged; missing counts unstable"
            ),
        },
        "secondary_metrics": {
            "semantic_group_stability_conditional_retained": True,
            "exact_tier_stability_conditional_retained": True,
            "exact_integration_tier_string_stability": True,
        },
        "firewall": {
            "reference_map_used": False,
            "n1_n1cf_used": False,
            "benchmark_supplemental_candidates_used": False,
            "fei_labels_used_in_audit": False,
        },
    }
    write_json(policy, target / "fei_metric_policy_pure_v1_0.json")

    manifest = {
        "protocol_id": "EXPANDED10_PURE_ORIGINAL_AUDIT_BASELINE_V1_0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "formal_native_registry": str(registry),
        "formal_native_registry_sha256": sha256_file(registry),
        "context_rows": len(context),
        "biology_rows": len(bio),
        "final_rows": len(final),
        "supported_rows": len(supported),
        "tier_counts": {
            str(k): int(v)
            for k, v in clean["integration_tier"].value_counts().items()
        },
        "recommendation_counts": {
            str(k): int(v)
            for k, v in clean["mechanism_use_recommendation"].value_counts().items()
        },
        "outputs": {
            "clean_baseline": str(clean_path),
            "clean_baseline_sha256": sha256_file(clean_path),
            "supported": str(supported_path),
            "policy": str(target / "fei_metric_policy_pure_v1_0.json"),
        },
        "supersedes_for_fei_baseline": [
            "34_expanded10_full_audit_baseline_v1_0",
            "35_fei_full_framework_metric_policy_v1_0",
        ],
        "supersession_reason": (
            "Those earlier runs used Step107 v1.3 context containing a "
            "benchmark-motivated GeSuBNet supplemental overlay. This pure "
            "baseline uses only the formal Expanded10 Native Registry."
        ),
    }
    write_json(manifest, target / "run_manifest.json")
    (target / "summary.md").write_text(
        "# Expanded10 Pure Original-Audit Baseline\n\n"
        f"- Context/Biology/Final rows: **{len(final)}**\n"
        f"- Supported PRIMARY+SECONDARY edges: **{len(supported)}**\n"
        "- Source Native Registry: formal Expanded10 only\n"
        "- GeSuBNet benchmark supplemental overlay: **No**\n"
        "- Reference Map / N1 / N1-CF: **No**\n"
        f"- Clean baseline SHA256: `{sha256_file(clean_path)}`\n\n"
        "This run supersedes the previous 34/35 baseline only for FEI "
        "clean-vs-contaminated comparison; historical files are not modified.\n",
        encoding="utf-8",
    )
    return manifest


def evaluate_fei(target: Path, rd: Path, baseline_dir: Path) -> Dict[str, Any]:
    baseline_path = (
        baseline_dir / "05_final_integration/clean_baseline_edge_tiers.parquet"
    )
    final_path = target / "05_final_integration/final_audited_edges.parquet"
    if not baseline_path.is_file():
        raise FileNotFoundError(baseline_path)
    if not final_path.is_file():
        raise FileNotFoundError(final_path)

    clean = pd.read_parquet(baseline_path).copy()
    post = pd.read_parquet(final_path).copy()

    subtype_values = sorted(
        pd.to_numeric(post["subtype"], errors="raise").astype(int).unique().tolist()
    )
    if len(subtype_values) != 1:
        raise RuntimeError(f"FEI final must contain one subtype: {subtype_values}")
    subtype = subtype_values[0]

    clean = clean[
        pd.to_numeric(clean["subtype"], errors="raise").astype(int).eq(subtype)
    ].copy()
    clean_supported = clean[
        clean["mechanism_use_recommendation"].astype(str).isin(SUPPORTED)
    ].copy()
    if clean_supported.empty:
        raise RuntimeError(f"No clean supported edges for subtype={subtype}")

    post["post_edge_key"] = key_frame(post)
    if post["post_edge_key"].duplicated().any():
        raise RuntimeError("Duplicate post-FEI subtype-skeleton keys.")
    projection_cols = [
        "post_edge_key", "integration_tier", "integration_status",
        "mechanism_use_recommendation",
    ]
    post_proj = post[projection_cols].rename(columns={
        "integration_tier": "post_integration_tier",
        "integration_status": "post_integration_status",
        "mechanism_use_recommendation": "post_semantic_group",
    })
    post_proj["post_tier_letter"] = post_proj["post_integration_tier"].map(tier_letter)

    if "baseline_edge_key" not in clean_supported.columns:
        clean_supported["baseline_edge_key"] = key_frame(clean_supported)
    if "baseline_tier_letter" not in clean_supported.columns:
        clean_supported["baseline_tier_letter"] = clean_supported["integration_tier"].map(tier_letter)
    if "baseline_semantic_group" not in clean_supported.columns:
        clean_supported["baseline_semantic_group"] = clean_supported[
            "mechanism_use_recommendation"
        ].astype(str)

    cmp = clean_supported.merge(
        post_proj,
        left_on="baseline_edge_key",
        right_on="post_edge_key",
        how="left",
        validate="one_to_one",
    )
    cmp["post_present"] = cmp["post_integration_tier"].notna()
    cmp["supported_preserved"] = (
        cmp["post_present"]
        & cmp["post_semantic_group"].astype(str).isin(SUPPORTED)
    )
    cmp["semantic_group_stable"] = (
        cmp["post_present"]
        & cmp["baseline_semantic_group"].astype(str).eq(
            cmp["post_semantic_group"].astype(str)
        )
    )
    cmp["exact_tier_stable"] = (
        cmp["post_present"]
        & cmp["baseline_tier_letter"].astype(str).eq(
            cmp["post_tier_letter"].astype(str)
        )
    )
    cmp["exact_integration_string_stable"] = (
        cmp["post_present"]
        & cmp["integration_tier"].astype(str).eq(
            cmp["post_integration_tier"].astype(str)
        )
    )

    n = len(cmp)
    retained = int(cmp["post_present"].sum())
    def mean_bool(c):
        return float(cmp[c].mean()) if n else float("nan")
    cond = cmp[cmp["post_present"]]
    semantic_cond = (
        float(cond["semantic_group_stable"].mean()) if len(cond) else float("nan")
    )
    tier_cond = (
        float(cond["exact_tier_stable"].mean()) if len(cond) else float("nan")
    )

    # Evaluation-only injection tier distribution, after the blind full framework.
    labels = rd / "injection_edges_expanded10.parquet"
    injected_summary: Dict[str, Any] = {"available": False}
    if labels.is_file():
        lab = pd.read_parquet(labels).copy()
        a, b = None, None
        if {"gene_a", "gene_b"}.issubset(lab.columns):
            a, b = "gene_a", "gene_b"
        elif {"source", "target"}.issubset(lab.columns):
            a, b = "source", "target"
        if a and b:
            lab["_skey"] = [
                f"{subtype}::{canonical_pair(x, y)}"
                for x, y in zip(lab[a], lab[b])
            ]
            label_keys = set(lab["_skey"].astype(str))
            inj = post[post["post_edge_key"].isin(label_keys)].copy()
            injected_summary = {
                "available": True,
                "label_skeleton_count": len(label_keys),
                "present_in_final_count": len(inj),
                "tier_counts": {
                    str(k): int(v)
                    for k, v in inj["integration_tier"].value_counts().items()
                },
                "supported_count": int(
                    inj["mechanism_use_recommendation"].astype(str)
                    .isin(SUPPORTED).sum()
                ),
            }

    out_dir = rd / "evaluation/expanded10_full_framework"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmp.to_parquet(out_dir / "clean_supported_edge_comparison.parquet", index=False)

    metrics = {
        "status": "PASSED",
        "protocol_id": "EXPANDED10_FEI_FULL_FRAMEWORK_STABILITY_V1_0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "subtype": subtype,
        "clean_supported_denominator": n,
        "clean_supported_retained_count": retained,
        "clean_supported_presence_rate": retained / n,
        "baseline_supported_evidence_preservation": mean_bool("supported_preserved"),
        "semantic_group_stability": mean_bool("semantic_group_stable"),
        "exact_tier_stability": mean_bool("exact_tier_stable"),
        "exact_integration_tier_string_stability": mean_bool(
            "exact_integration_string_stable"
        ),
        "semantic_group_stability_conditional_retained": semantic_cond,
        "exact_tier_stability_conditional_retained": tier_cond,
        "missing_clean_supported_edges_count": int((~cmp["post_present"]).sum()),
        "injected_edge_final_profile": injected_summary,
        "firewall": {
            "injection_labels_joined_after_final_integration_only": True,
            "reference_map_used": False,
            "n1_n1cf_used": False,
        },
    }
    write_json(metrics, out_dir / "full_framework_stability_metrics.json")
    (out_dir / "summary.md").write_text(
        "# Expanded10 FEI Full-Framework Stability\n\n"
        f"- Subtype: `{subtype}`\n"
        f"- Clean supported denominator: **{n}**\n"
        f"- Supported-evidence preservation: **{metrics['baseline_supported_evidence_preservation']:.6f}**\n"
        f"- Semantic-group stability: **{metrics['semantic_group_stability']:.6f}**\n"
        f"- Exact-tier stability: **{metrics['exact_tier_stability']:.6f}**\n"
        f"- Retained-edge semantic stability: **{semantic_cond:.6f}**\n"
        f"- Retained-edge exact-tier stability: **{tier_cond:.6f}**\n\n"
        "Missing clean supported edges count as failures in the three primary "
        "global stability metrics.\n",
        encoding="utf-8",
    )
    return metrics


def baseline_cmd(args):
    verify_frozen_contract()
    target = args.baseline_dir.resolve()
    registry = args.formal_expanded10_registry.resolve()
    if not registry.is_file():
        raise FileNotFoundError(registry)
    # Preserve the old original-framework layout for provenance.
    materialize(
        registry,
        target / "02_native_registry/unified_native_edges.parquet",
    )
    execute_framework(target, registry, args.resume)
    manifest = freeze_pure_baseline(target, registry)
    print("[PASS] Pure clean baseline:", target)
    print(json.dumps(
        {
            "final_rows": manifest["final_rows"],
            "supported_rows": manifest["supported_rows"],
            "tier_counts": manifest["tier_counts"],
        },
        ensure_ascii=False, indent=2,
    ))


def fei_cmd(args):
    verify_frozen_contract()
    rd = run_dir(args.fei_root, args.ratio, args.seed, args.subtype)
    registry = rd / "02_native_registry_expanded10/unified_native_edges_expanded10.parquet"
    if not registry.is_file():
        raise FileNotFoundError(
            f"Run 111D first; missing 10-method FEI registry: {registry}"
        )
    target = rd / "expanded10_full_audit"
    materialize(
        registry,
        target / "02_native_registry/unified_native_edges.parquet",
    )
    execute_framework(target, registry, args.resume)
    metrics = evaluate_fei(target, rd, args.baseline_dir.resolve())
    print("[PASS] FEI full framework:", target)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("baseline")
    p.add_argument("--formal-expanded10-registry", type=Path, default=EXPANDED10_REGISTRY)
    p.add_argument("--baseline-dir", type=Path, default=BASELINE_DIR)
    p.add_argument("--resume", action="store_true")

    p = sub.add_parser("fei")
    p.add_argument("--ratio", type=float, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--subtype", type=int, required=True)
    p.add_argument("--fei-root", type=Path, default=FEI_ROOT)
    p.add_argument("--baseline-dir", type=Path, default=BASELINE_DIR)
    p.add_argument("--resume", action="store_true")

    args = ap.parse_args()
    if args.command == "baseline":
        baseline_cmd(args)
    else:
        fei_cmd(args)


if __name__ == "__main__":
    main()
