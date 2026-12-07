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

import numpy as np
import pandas as pd

ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
DATASET = "SGT_DREAM4_FULL_seed20260811"
RUN_DIR = ROOT / "runs/BRCA_results/validation/synthetic_ground_truth/runs" / DATASET

REGISTRY_DIR = RUN_DIR / "02_native_registry_expanded10_roster_v1_0"
REGISTRY = REGISTRY_DIR / "unified_native_edges_expanded9_v1_0.parquet"
REGISTRY_MANIFEST = REGISTRY_DIR / "run_manifest.json"
GENES_NPY = RUN_DIR / "00_data/assets/global/gene_names.npy"
HISTORICAL_RUNNER = ROOT / "scripts/frozen/graph_context_audit.py"

PROTOCOL_DIR = RUN_DIR / "_expanded10_protocol_sources/112F_graph_context_v1_2"
COMPAT_REGISTRY = PROTOCOL_DIR / "unified_native_edges_graph_context_compat_v1_2.parquet"
GENE_UNIVERSE_JSON = PROTOCOL_DIR / "method_gene_universe_expanded9_v1_2.json"
LAUNCHER = PROTOCOL_DIR / "15S_graph_context_method_family_launcher_v1_2.py"
ISOLATED_RUN = PROTOCOL_DIR / "_isolated_step15_run"

FORMAL_DIR = RUN_DIR / "03_graph_context_expanded10_roster_v1_2"
CACHE_DIR = RUN_DIR / "cache/03_graph_context_expanded10_roster_v1_2"

METHODS = [
    "pearson", "spearman", "wgcna", "genie3", "grnboost2",
    "gesubnet", "dagma", "grnformer", "regdiffusion",
]

FAMILY = {
    "pearson": "association",
    "spearman": "association",
    "wgcna": "module_topology",
    "genie3": "predictive_grn",
    "grnboost2": "predictive_grn",
    "gesubnet": "model_structural",
    "dagma": "causal_dag",
    "grnformer": "pretrained_gnn_grn",
    "regdiffusion": "diffusion_grn",
}

SUBTYPES = [0, 1, 2, 3, 4]
ALLOWED_NATIVE = {
    "HIGH_NATIVE_RELIABILITY",
    "INTERMEDIATE_NATIVE_RELIABILITY",
    "LOW_NATIVE_RELIABILITY",
    "INSUFFICIENT_EVIDENCE",
}


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def load_genes(path: Path):
    arr = np.load(path, allow_pickle=True)
    genes = [str(x).strip() for x in arr.tolist()]
    if len(genes) != 100 or len(set(genes)) != 100:
        raise RuntimeError(
            f"Expected 100 unique DREAM4 genes, got {len(genes)} rows / "
            f"{len(set(genes))} unique."
        )
    return genes


def parse_payload(value):
    try:
        obj = json.loads(str(value))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def payload_float(obj, key):
    try:
        x = float(obj.get(key, np.nan))
        return x if np.isfinite(x) else np.nan
    except Exception:
        return np.nan


def verify_registry_manifest(path: Path):
    m = json.loads(path.read_text(encoding="utf-8"))
    if m.get("status") != "PASS":
        raise RuntimeError(f"112E registry status is not PASS: {m.get('status')}")
    if m.get("truth_files_read") not in (False, 0):
        raise RuntimeError("112E registry reports truth access.")
    if m.get("synthetic_external_evidence_read") not in (False, 0):
        raise RuntimeError("112E registry reports synthetic external access.")
    if int(m.get("eligible_method_count", -1)) != 9:
        raise RuntimeError(
            f"Expected 9 eligible SGT methods, got {m.get('eligible_method_count')}"
        )
    return m


def prepare_compat_registry(source: Path, target: Path):
    df = pd.read_parquet(source).copy()
    required = {
        "run_id", "dataset", "subtype", "method", "gene_a", "gene_b",
        "directed", "native_status", "native_raw_score",
        "native_warning_codes_json", "source_artifact",
        "method_evidence_json", "skeleton_edge_key",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise RuntimeError("112E registry missing: " + ", ".join(missing))
    if set(df["method"].astype(str)) != set(METHODS):
        raise RuntimeError("112E method roster does not match expected 9 methods.")

    bad_status = sorted(set(df["native_status"].astype(str)) - ALLOWED_NATIVE)
    if bad_status:
        raise RuntimeError(f"Unsupported native statuses: {bad_status}")

    directed = df["directed"].fillna(False).astype(bool)
    gene_a = df["gene_a"].astype(str).copy()
    gene_b = df["gene_b"].astype(str).copy()

    if {"directional_source", "directional_target"}.issubset(df.columns):
        use = (
            directed
            & df["directional_source"].notna()
            & df["directional_target"].notna()
        )
        gene_a.loc[use] = df.loc[use, "directional_source"].astype(str)
        gene_b.loc[use] = df.loc[use, "directional_target"].astype(str)

    rebuilt = [
        "__PAIR__".join(sorted([a, b]))
        for a, b in zip(gene_a, gene_b)
    ]
    mismatch = int(
        (pd.Series(rebuilt, index=df.index)
         != df["skeleton_edge_key"].astype(str)).sum()
    )
    if mismatch:
        raise RuntimeError(
            f"Directional reconstruction changed {mismatch} skeleton identities."
        )

    payloads = [parse_payload(x) for x in df["method_evidence_json"]]
    compat = pd.DataFrame({
        "registry_run_id": "SGT_EXPANDED10_ROSTER_NATIVE_REGISTRY_V1_0",
        "dataset": df["dataset"].astype(str),
        "subtype": pd.to_numeric(df["subtype"], errors="raise").astype(int),
        "method": df["method"].astype(str),
        "gene_a": gene_a,
        "gene_b": gene_b,
        "directed": directed,
        "native_status": df["native_status"].astype(str),
        "base_edge_score": pd.to_numeric(
            df["native_raw_score"], errors="coerce"
        ),
        "selection_rate": [
            payload_float(p, "selection_rate") for p in payloads
        ],
        "rank_stability": [
            payload_float(p, "rank_stability") for p in payloads
        ],
        "warning_codes": df["native_warning_codes_json"],
        "source_run_id": df["run_id"].astype(str),
        "source_file": df["source_artifact"].astype(str),
    })
    target.parent.mkdir(parents=True, exist_ok=True)
    compat.to_parquet(target, index=False)
    return compat


def write_gene_universe(genes, target: Path):
    payload = {
        method: {str(s): genes for s in SUBTYPES}
        for method in METHODS
    }
    write_json(payload, target)


def make_launcher(original: Path, launcher: Path):
    """
    Robust runtime extension for the evolved historical Step-15 runner.

    Important server-side behavior discovered after v1.1:
      * Step15 defines DEFAULT_METHOD_FAMILY;
      * METHOD_FAMILY is initialized from that default;
      * main() later REASSIGNS global METHOD_FAMILY by calling
        load_method_family_map(...).

    Therefore updating METHOD_FAMILY alone before main() is insufficient:
    main() overwrites that update.  v1.2 extends both DEFAULT_METHOD_FAMILY
    and the load_method_family_map return value, without editing Step15 source.
    """
    code = f"""#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import importlib.util
import sys
from pathlib import Path

ORIGINAL = Path({str(original)!r})

EXPECTED_BASE6 = {{
    "pearson": "association",
    "spearman": "association",
    "wgcna": "module_topology",
    "genie3": "predictive_grn",
    "grnboost2": "predictive_grn",
    "gesubnet": "model_structural",
}}

REQUIRED_EXPANSION = {{
    "dagma": "causal_dag",
    "grnformer": "pretrained_gnn_grn",
    "regdiffusion": "diffusion_grn",
}}


def _extend_checked(mapping, label):
    if mapping is None:
        raise RuntimeError(f"{{label}} is None")
    out = dict(mapping)

    # Historical Base6 meanings must remain exactly unchanged.
    for method, expected in EXPECTED_BASE6.items():
        observed = out.get(method)
        if observed != expected:
            raise RuntimeError(
                f"{{label}} changed historical family for {{method}}: "
                f"{{observed!r}} != {{expected!r}}"
            )

    # New methods may already exist (DAGMA does on the current server).
    # Existing entries are accepted only when semantically identical.
    for method, expected in REQUIRED_EXPANSION.items():
        observed = out.get(method)
        if observed is not None and observed != expected:
            raise RuntimeError(
                f"{{label}} has conflicting family for {{method}}: "
                f"{{observed!r}} != {{expected!r}}"
            )
        out[method] = expected

    return out


def main():
    spec = importlib.util.spec_from_file_location(
        "historical_step15_graph_context", str(ORIGINAL)
    )
    if spec is None or spec.loader is None:
        raise ImportError(ORIGINAL)

    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    if not hasattr(mod, "DEFAULT_METHOD_FAMILY"):
        raise RuntimeError(
            "Historical Step15 lacks DEFAULT_METHOD_FAMILY; "
            "refuse to guess method registration semantics."
        )
    if not hasattr(mod, "load_method_family_map"):
        raise RuntimeError(
            "Historical Step15 lacks load_method_family_map; "
            "refuse to guess method registration semantics."
        )

    # Extend the default from which current Step15 rebuilds METHOD_FAMILY.
    mod.DEFAULT_METHOD_FAMILY = _extend_checked(
        mod.DEFAULT_METHOD_FAMILY,
        "DEFAULT_METHOD_FAMILY",
    )

    # Keep the currently loaded global map consistent before main().
    mod.METHOD_FAMILY = _extend_checked(
        getattr(mod, "METHOD_FAMILY", mod.DEFAULT_METHOD_FAMILY),
        "METHOD_FAMILY",
    )

    # Critical v1.2 fix: Step15 main() later executes
    #   global METHOD_FAMILY
    #   METHOD_FAMILY = load_method_family_map(...)
    # so intercept the loader's RETURN VALUE as well.
    original_loader = mod.load_method_family_map

    def extended_loader(*args, **kwargs):
        loaded = original_loader(*args, **kwargs)
        return _extend_checked(
            loaded,
            "load_method_family_map return value",
        )

    mod.load_method_family_map = extended_loader

    # All graph-context algorithms inside main() remain original Step15 code.
    mod.main()


if __name__ == "__main__":
    main()
"""
    launcher.parent.mkdir(parents=True, exist_ok=True)
    launcher.write_text(code, encoding="utf-8")
    compile(code, str(launcher), "exec")
    return {
        "original": str(original),
        "original_sha256": sha256_file(original),
        "launcher": str(launcher),
        "launcher_sha256": sha256_file(launcher),
        "source_text_rewritten": False,
        "algorithm_changed": False,
        "runtime_extension": [
            "extend DEFAULT_METHOD_FAMILY with DAGMA/GRNFormer/RegDiffusion",
            "extend current METHOD_FAMILY consistently",
            "wrap load_method_family_map return value so main() cannot erase registration",
        ],
        "historical_base6_family_semantics_changed": False,
        "graph_context_thresholds_changed": False,
        "context_status_logic_changed": False,
    }


def preflight(args):
    verify_registry_manifest(args.registry_manifest.resolve())
    genes = load_genes(args.genes_npy.resolve())

    if not args.historical_runner.resolve().exists():
        raise FileNotFoundError(args.historical_runner.resolve())

    args.protocol_dir.resolve().mkdir(parents=True, exist_ok=True)

    compat = prepare_compat_registry(
        args.registry.resolve(),
        args.compat_registry.resolve(),
    )
    write_gene_universe(
        genes,
        args.gene_universe_json.resolve(),
    )
    launcher_info = make_launcher(
        args.historical_runner.resolve(),
        args.launcher.resolve(),
    )

    cells = (
        compat.groupby(["method", "subtype"])
        .size().reset_index(name="rows")
    )
    if len(cells) != 45 or not cells["rows"].gt(0).all():
        raise RuntimeError(
            f"Expected 45 nonempty method×condition cells, got {len(cells)}."
        )

    subprocess.run(
        [sys.executable, "-m", "py_compile", str(args.launcher.resolve())],
        check=True,
    )

    manifest = {
        "protocol": "EXPANDED10_ROSTER_SGT_GRAPH_CONTEXT_V1_2",
        "status": "PASS",
        "created_at_utc": utcnow(),
        "truth_files_read": False,
        "synthetic_external_evidence_read": False,
        "frozen_policy_v2_applied": False,
        "source_registry": str(args.registry.resolve()),
        "source_registry_sha256": sha256_file(args.registry.resolve()),
        "compat_registry": str(args.compat_registry.resolve()),
        "compat_registry_sha256": sha256_file(args.compat_registry.resolve()),
        "gene_universe_json": str(args.gene_universe_json.resolve()),
        "gene_universe_json_sha256": sha256_file(
            args.gene_universe_json.resolve()
        ),
        "launcher": launcher_info,
        "eligible_methods": METHODS,
        "method_condition_cells": 45,
        "matched_controls": int(args.matched_controls),
        "isolated_run_dir": str(args.isolated_run.resolve()),
        "giraffe_sgt_status": "N/A",
    }
    write_json(
        manifest,
        args.protocol_dir.resolve() / "preflight_manifest.json",
    )

    print("[PASS] 112F v1.2 preflight")
    print("[ROWS]", len(compat))
    print("[CELLS] 45/45")
    print("[HISTORICAL SOURCE REWRITTEN] False")
    print("[METHOD MAP STRATEGY] DEFAULT + loader-return runtime extension")
    print("[TRUTH READ] False")
    print("[EXTERNAL EVIDENCE READ] False")


def run_context(args):
    pf = args.protocol_dir.resolve() / "preflight_manifest.json"
    if not pf.exists():
        raise RuntimeError("Run preflight first.")
    if json.loads(pf.read_text(encoding="utf-8")).get("status") != "PASS":
        raise RuntimeError("Preflight is not PASS.")

    formal_dir = args.formal_dir.resolve()
    cache_dir = args.cache_dir.resolve()

    if formal_dir.exists() and any(formal_dir.iterdir()):
        if not args.force:
            raise RuntimeError(
                f"Formal output exists: {formal_dir}; "
                "use --force only to rebuild."
            )
        shutil.rmtree(formal_dir)

    if cache_dir.exists() and args.force:
        shutil.rmtree(cache_dir)

    isolated = args.isolated_run.resolve()
    if isolated.exists():
        shutil.rmtree(isolated)
    isolated.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(args.launcher.resolve()),
        "--run_dir", str(isolated),
        "--registry_parquet", str(args.compat_registry.resolve()),
        "--gene_universe_json", str(args.gene_universe_json.resolve()),
        "--matched_controls", str(args.matched_controls),
    ]

    log_dir = args.protocol_dir.resolve() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "graph_context_v1_2.log"

    print("[RUN]", " ".join(cmd), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        cp = subprocess.run(
            cmd,
            cwd=str(args.root.resolve()),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )

    if cp.returncode != 0:
        raise RuntimeError(
            f"Historical Step15 failed returncode={cp.returncode}; "
            f"see {log_path}"
        )

    iso_formal = isolated / "03_graph_context"
    iso_cache = isolated / "cache/03_graph_context"

    required = [
        iso_formal / "summary.md",
        iso_formal / "context_audited_edges.parquet",
        iso_cache / "context_validation.json",
    ]
    for p in required:
        if not p.exists():
            raise RuntimeError(f"Expected isolated output missing: {p}")

    shutil.copytree(iso_formal, formal_dir)
    shutil.copytree(iso_cache, cache_dir)

    write_json(
        {
            "status": "PASS",
            "published_at_utc": utcnow(),
            "isolated_run": str(isolated),
            "formal_dir": str(formal_dir),
            "cache_dir": str(cache_dir),
            "historical_source_rewritten": False,
            "truth_files_read": False,
            "synthetic_external_evidence_read": False,
        },
        args.protocol_dir.resolve() / "publication_manifest.json",
    )

    print("[PASS] Graph Context run")
    print("[OUTPUT]", formal_dir / "context_audited_edges.parquet")


def validate(args):
    context_path = (
        args.formal_dir.resolve() / "context_audited_edges.parquet"
    )
    compat_path = args.compat_registry.resolve()

    if not context_path.exists():
        raise FileNotFoundError(context_path)
    if not compat_path.exists():
        raise FileNotFoundError(compat_path)

    context = pd.read_parquet(context_path)
    registry = pd.read_parquet(compat_path)
    errors = []

    required_cols = {
        "subtype", "skeleton_gene_a", "skeleton_gene_b",
        "skeleton_edge_key", "supporting_methods",
        "supporting_method_count", "positive_native_methods",
        "positive_native_method_count", "positive_native_families",
        "positive_native_family_count", "native_status_by_method_json",
        "method_evidence_json", "direction_status",
        "local_topology_status", "common_neighbor_percentile",
        "context_status", "context_warning_codes",
    }
    missing = sorted(required_cols - set(context.columns))
    if missing:
        errors.append("Missing context columns: " + ", ".join(missing))

    reg = registry.copy()
    reg["_a"] = [
        min(str(a), str(b))
        for a, b in zip(reg["gene_a"], reg["gene_b"])
    ]
    reg["_b"] = [
        max(str(a), str(b))
        for a, b in zip(reg["gene_a"], reg["gene_b"])
    ]
    expected = {
        int(k): int(v)
        for k, v in (
            reg.drop_duplicates(["subtype", "_a", "_b"])
            .groupby("subtype").size().to_dict().items()
        )
    }
    observed = {
        int(k): int(v)
        for k, v in context.groupby("subtype").size().to_dict().items()
    }

    if expected != observed:
        errors.append(
            f"Candidate-union/context mismatch: expected={expected}, "
            f"observed={observed}"
        )

    if sorted(context["subtype"].astype(int).unique().tolist()) != SUBTYPES:
        errors.append("Conditions 0..4 are not all present.")

    if context.duplicated(["subtype", "skeleton_edge_key"]).any():
        errors.append("Duplicate condition+skeleton rows found.")

    valid_context = {
        "CROSS_FAMILY_SUPPORTED_CONTEXT",
        "SAME_FAMILY_REPLICATED_CONTEXT",
        "SINGLE_METHOD_EMBEDDED_CONTEXT",
        "SINGLE_METHOD_LIMITED_CONTEXT",
        "NO_POSITIVE_NATIVE_CONTEXT",
    }
    bad_context = sorted(
        set(context["context_status"].astype(str)) - valid_context
    )
    if bad_context:
        errors.append(f"Unknown context statuses: {bad_context}")

    if "external_biology_included" in context.columns:
        if context["external_biology_included"].fillna(False).astype(bool).any():
            errors.append("External biology unexpectedly included.")

    if "final_reliability_conclusion" in context.columns:
        if context["final_reliability_conclusion"].fillna(False).astype(bool).any():
            errors.append("Final reliability conclusion unexpectedly produced.")

    status = "PASS" if not errors else "FAIL"

    qc = (
        context.groupby(["subtype", "context_status"])
        .size().reset_index(name="edge_count")
    )
    qc.to_csv(
        args.formal_dir.resolve() / "context_status_by_condition.csv",
        index=False,
    )

    validation = {
        "protocol": "EXPANDED10_ROSTER_SGT_GRAPH_CONTEXT_V1_2",
        "status": status,
        "validated_at_utc": utcnow(),
        "truth_files_read": False,
        "synthetic_external_evidence_read": False,
        "frozen_policy_v2_applied": False,
        "historical_source_rewritten": False,
        "source_registry": str(args.registry.resolve()),
        "source_registry_sha256": sha256_file(args.registry.resolve()),
        "context_rows": int(len(context)),
        "candidate_union_counts_by_condition": expected,
        "observed_context_counts_by_condition": observed,
        "errors": errors,
        "next_stage_if_pass": (
            "112G controlled synthetic external-evidence bridge"
        ),
    }
    write_json(
        validation,
        args.cache_dir.resolve() / "expanded10_context_validation.json",
    )

    summary_path = args.formal_dir.resolve() / "summary.md"
    existing = summary_path.read_text(encoding="utf-8")
    count_table = pd.DataFrame([
        {
            "condition": s,
            "candidate_union_skeletons": expected.get(s, 0),
            "context_skeletons": observed.get(s, 0),
        }
        for s in SUBTYPES
    ])

    lines = [
        "",
        "## Expanded10-roster validation v1.2",
        "",
        f"- Status: **{status}**",
        "- Historical Step-15 source rewritten: **No**",
        "- Private truth read: **No**",
        "- Synthetic external evidence read: **No**",
        "- Frozen Policy-v2 applied: **No**",
        f"- Context skeleton rows: **{len(context)}**",
        "",
        count_table.to_markdown(index=False),
        "",
    ]
    if errors:
        lines += ["### Errors", "", *[f"- {e}" for e in errors], ""]
    else:
        lines += [
            "Validation passed. Next: **112G synthetic external-evidence bridge**.",
            "",
        ]
    summary_path.write_text(
        existing + "\n".join(lines),
        encoding="utf-8",
    )

    print(f"[{status}] 112F v1.2 validate")
    print("[CONTEXT ROWS]", len(context))
    print("[COUNTS]", observed)

    if errors:
        raise RuntimeError(
            "112F validation failed:\n- " + "\n- ".join(errors)
        )


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["preflight", "run", "validate", "all"])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--registry", type=Path, default=REGISTRY)
    ap.add_argument(
        "--registry-manifest", type=Path, default=REGISTRY_MANIFEST
    )
    ap.add_argument("--genes-npy", type=Path, default=GENES_NPY)
    ap.add_argument(
        "--historical-runner", type=Path, default=HISTORICAL_RUNNER
    )
    ap.add_argument("--protocol-dir", type=Path, default=PROTOCOL_DIR)
    ap.add_argument("--compat-registry", type=Path, default=COMPAT_REGISTRY)
    ap.add_argument("--gene-universe-json", type=Path, default=GENE_UNIVERSE_JSON)
    ap.add_argument("--launcher", type=Path, default=LAUNCHER)
    ap.add_argument("--isolated-run", type=Path, default=ISOLATED_RUN)
    ap.add_argument("--formal-dir", type=Path, default=FORMAL_DIR)
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--matched-controls", type=int, default=100)
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.command == "preflight":
        preflight(args)
    elif args.command == "run":
        run_context(args)
    elif args.command == "validate":
        validate(args)
    elif args.command == "all":
        preflight(args)
        run_context(args)
        validate(args)


if __name__ == "__main__":
    main()
