#!/usr/bin/env python3
# -*- coding: utf-8 -*-



from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from eaaf_release_paths import project_root
from typing import Any, Iterable

import pandas as pd


PROTOCOL = "MULTICANCER_FEI_PREFLIGHT_V1_1"

DEFAULT_ROOT = project_root()
DEFAULT_STEP126F = (
    DEFAULT_ROOT
    / "runs"
    / "multicancer_portability"
    / "126F_expression_supported_universe_v1_0"
)

DATASETS = ("GBM", "LGG", "OV")

METHODS = (
    "pearson",
    "spearman",
    "wgcna",
    "genie3",
    "grnboost2",
    "gesubnet",
    "dagma",
    "grnformer",
    "regdiffusion",
    "giraffe",
)

BASE6_METHODS = (
    "pearson",
    "spearman",
    "wgcna",
    "genie3",
    "grnboost2",
    "gesubnet",
)

EXPANDED4_METHODS = (
    "dagma",
    "grnformer",
    "regdiffusion",
    "giraffe",
)

METHOD_FAMILY = {
    "pearson": "correlation",
    "spearman": "correlation",
    "wgcna": "coexpression_module",
    "genie3": "tree_grn",
    "grnboost2": "tree_grn",
    "gesubnet": "gnn_explainability",
    "dagma": "causal_discovery",
    "grnformer": "deep_pretrained",
    "regdiffusion": "diffusion_generative",
    "giraffe": "conditional_external_prior",
}

# Historical BRCA FEI identity semantics.
METHOD_EDGE_IDENTITY = {
    "pearson": "UNDIRECTED_SKELETON",
    "spearman": "UNDIRECTED_SKELETON",
    "wgcna": "UNDIRECTED_SKELETON",
    "genie3": "DIRECTED_REGULATOR_TARGET",
    "grnboost2": "DIRECTED_REGULATOR_TARGET",
    "gesubnet": "UNDIRECTED_SKELETON",
    "dagma": "DIRECTED_REGULATOR_TARGET",
    "grnformer": "UNDIRECTED_SKELETON",
    "regdiffusion": "UNDIRECTED_SKELETON",
    "giraffe": "UNDIRECTED_SKELETON",
}

FROZEN_RATIOS_PCT = (5.0, 10.0, 20.0)
FROZEN_SEEDS = (
    20260729,
    20260730,
    20260731,
    20260801,
    20260802,
)

EXPECTED_GENE_COUNTS = {
    "GBM": 71,
    "LGG": 66,
    "OV": 50,
}

EXPECTED_STEP126F_STATUS = "FIXED_EXPRESSION_SUPPORTED_UNIVERSES_READY"

# The only currently known expected method-level structural N/A.
EXPECTED_UNAVAILABLE = {
    ("OV", "wgcna"): "UNAVAILABLE_STABILITY_GATE",
}

FORBIDDEN_BENCHMARK_COLUMNS = {
    "primary_n1",
    "is_primary_n1",
    "n1_cf",
    "n1_cf_supported",
    "reference_supported",
    "known_supported",
    "benchmark_status",
}

HISTORICAL_FEI_SCRIPTS = {
    "base6_planner": "scripts/build_false_edge_injection_plan.py",
    "base6_native_runner": "scripts/false_edge_injection_native_pilot.py",
    "base6_all_subtypes": "scripts/false_edge_all_subtypes.py",
    "expanded4_driver": "scripts/expanded4_false_edge_injection.py",
}

TREE_IMPORTS = (
    "numpy",
    "pandas",
    "sklearn",
    "dask",
    "distributed",
    "arboreto",
)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_csv_list(value: str, cast):
    return [cast(x.strip()) for x in value.split(",") if x.strip()]


def normalized_method(value: Any) -> str:
    return str(value).strip().lower()


def canonical_skeleton(a: Any, b: Any) -> str:
    x, y = sorted([str(a).strip().upper(), str(b).strip().upper()])
    return f"{x}--{y}"


def discover_single(
    directory: Path,
    exact_names: Iterable[str],
    glob_patterns: Iterable[str] = (),
    *,
    required: bool = True,
    label: str = "artifact",
) -> Path | None:
    hits: list[Path] = []

    for name in exact_names:
        p = directory / name
        if p.is_file():
            hits.append(p.resolve())

    if not hits and directory.exists():
        for pattern in glob_patterns:
            hits.extend(p.resolve() for p in directory.glob(pattern) if p.is_file())

    # Deduplicate while preserving deterministic order.
    unique = sorted(dict.fromkeys(hits), key=lambda p: str(p))

    if len(unique) == 1:
        return unique[0]

    if len(unique) > 1:
        raise RuntimeError(
            f"Ambiguous {label} under {directory}: "
            + ", ".join(str(x) for x in unique)
        )

    if required:
        raise FileNotFoundError(f"Missing {label} under {directory}")

    return None


def find_historical_script(root: Path, relative: str) -> Path | None:
    direct = root / relative
    if direct.is_file():
        return direct.resolve()

    name = Path(relative).name
    hits = sorted(root.glob(f"scripts/{name.replace('.py', '')}*.py"))
    if hits:
        return hits[-1].resolve()

    # 109L often has a version suffix.
    if name.startswith("109L_"):
        hits = sorted(root.glob("scripts/109L_run_expanded4_false_edge_injection_v*.py"))
        if hits:
            return hits[-1].resolve()

    return None


def load_step126f_contract(
    step126f_root: Path,
    dataset: str,
) -> dict[str, Any]:
    manifest_path = step126f_root / "run_manifest.json"
    registry_path = step126f_root / "analysis_universe_registry.csv"

    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    if not registry_path.is_file():
        raise FileNotFoundError(registry_path)

    manifest = read_json(manifest_path)
    status = manifest.get("status")
    if status != EXPECTED_STEP126F_STATUS:
        raise RuntimeError(
            f"Step126F status mismatch: {status!r}, "
            f"expected {EXPECTED_STEP126F_STATUS!r}"
        )

    registry = pd.read_csv(registry_path)
    if "dataset" not in registry.columns:
        raise KeyError(f"{registry_path}: missing dataset column")

    hit = registry[
        registry["dataset"].astype(str).str.upper().eq(dataset.upper())
    ].copy()

    if len(hit) != 1:
        raise RuntimeError(
            f"{registry_path}: expected exactly one {dataset} row, found {len(hit)}"
        )

    row = hit.iloc[0]
    for col in ("expression_path", "labels_path", "gene_universe_path"):
        if col not in row.index:
            raise KeyError(f"{registry_path}: missing {col}")

    expression = Path(str(row["expression_path"])).resolve()
    labels = Path(str(row["labels_path"])).resolve()
    gene_universe = Path(str(row["gene_universe_path"])).resolve()

    for p in (expression, labels, gene_universe):
        if not p.is_file():
            raise FileNotFoundError(p)

    expr = pd.read_csv(expression)
    lab = pd.read_csv(labels)

    if "sample_id" not in expr.columns:
        raise RuntimeError(f"{dataset}: formal expression lacks sample_id")

    if not {"sample_id", "subtype"}.issubset(lab.columns):
        raise RuntimeError(f"{dataset}: labels lack sample_id/subtype")

    expr_ids = expr["sample_id"].astype(str).tolist()
    label_ids = lab["sample_id"].astype(str).tolist()
    if expr_ids != label_ids:
        raise RuntimeError(f"{dataset}: expression/labels sample order mismatch")

    gene_list = [
        x.strip().upper()
        for x in gene_universe.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    actual_genes = [
        str(c).strip().upper()
        for c in expr.columns
        if str(c) != "sample_id"
    ]

    if actual_genes != gene_list:
        raise RuntimeError(
            f"{dataset}: expression gene order/content != frozen gene universe"
        )

    expected_gene_count = EXPECTED_GENE_COUNTS[dataset]
    if len(gene_list) != expected_gene_count:
        raise RuntimeError(
            f"{dataset}: gene_count={len(gene_list)}, "
            f"expected frozen expression-supported count={expected_gene_count}"
        )

    subtypes = sorted(
        pd.to_numeric(lab["subtype"], errors="raise")
        .astype(int)
        .unique()
        .tolist()
    )

    return {
        "dataset": dataset,
        "expression_path": expression,
        "labels_path": labels,
        "gene_universe_path": gene_universe,
        "gene_list": gene_list,
        "gene_count": len(gene_list),
        "sample_count": len(expr),
        "subtypes": subtypes,
        "step126f_manifest": manifest_path.resolve(),
        "analysis_universe_registry": registry_path.resolve(),
    }


def _registry_paths_from_json(
    obj: Any,
    *,
    base_dir: Path,
) -> list[Path]:
    """Recursively extract registry-like parquet paths from JSON payloads."""
    hits: list[Path] = []

    def visit(value: Any, key_hint: str = "") -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, str(key))
            return
        if isinstance(value, list):
            for child in value:
                visit(child, key_hint)
            return
        if not isinstance(value, str):
            return

        raw = value.strip()
        if not raw.lower().endswith(".parquet"):
            return

        hint = key_hint.lower()
        name = Path(raw).name.lower()
        looks_registry = (
            "registry" in hint
            or "unified_native_edges" in hint
            or "registry" in name
            or "unified_native_edges" in name
        )
        if not looks_registry:
            return

        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = (base_dir / p).resolve()
        else:
            p = p.resolve()
        if p.is_file():
            hits.append(p)

    visit(obj)
    return hits


def _registry_paths_from_summary(summary_path: Path) -> list[Path]:
    """Extract registry parquet paths from a Graph-Context summary."""
    if not summary_path.is_file():
        return []
    content = summary_path.read_text(
        encoding="utf-8",
        errors="replace",
    )
    hits: list[Path] = []
    for line in content.splitlines():
        lower = line.lower()
        if "registry" not in lower:
            continue
        for token in line.replace("`", " ").split():
            token = token.strip(" ,;()[]{}")
            if not token.lower().endswith(".parquet"):
                continue
            p = Path(token).expanduser()
            if p.is_absolute() and p.is_file():
                hits.append(p.resolve())
    return hits


def find_clean_registry(clean_root: Path) -> tuple[Path, str]:
    """
    Resolve the exact Step140 registry using frozen downstream provenance first.

    Step140 is already complete and Step150 consumed its output. Therefore
    Step150 provenance is authoritative. This avoids assuming that every
    dataset publishes Step140 physically as clean_root/02_native_registry.

    Resolution order:
      1. historical direct path;
      2. Step150 Graph-Context JSON provenance;
      3. Step150 Graph-Context summary provenance;
      4. clean-root recursive discovery excluding FEI/benchmark/N1/synthetic.

    This function is read-only.
    """
    direct_candidates = [
        clean_root / "02_native_registry" / "unified_native_edges.parquet",
        clean_root
        / "02_native_registry"
        / "unified_native_edges_expanded10_v1_0.parquet",
    ]
    for p in direct_candidates:
        if p.is_file():
            return p.resolve(), "DIRECT_CLEAN_ROOT_02_NATIVE_REGISTRY"

    graph_formal = clean_root / "03_graph_context"
    graph_cache = clean_root / "cache" / "03_graph_context"

    # First use the historically authoritative Graph-Context validation file.
    context_validation = graph_cache / "context_validation.json"
    if context_validation.is_file():
        try:
            payload = read_json(context_validation)
            raw = payload.get("source_registry")
            expected_hash = payload.get("source_registry_sha256")
            if isinstance(raw, str):
                p = Path(raw).expanduser().resolve()
                if p.is_file():
                    actual_hash = sha256_file(p)
                    if expected_hash and actual_hash != expected_hash:
                        raise RuntimeError(
                            "Step150 context_validation.json points to a registry "
                            "whose current SHA256 differs from the frozen "
                            f"source_registry_sha256: {p}"
                        )
                    return (
                        p,
                        "STEP150_CONTEXT_VALIDATION_SOURCE_REGISTRY",
                    )
        except RuntimeError:
            raise
        except Exception:
            pass

    json_candidates: list[Path] = [
        graph_cache / "run_manifest.json",
        graph_formal / "run_manifest.json",
        graph_formal / "manifest.json",
    ]

    for directory in (graph_cache, graph_formal):
        if directory.is_dir():
            json_candidates.extend(
                sorted(p for p in directory.glob("*.json") if p.is_file())
            )

    seen_json: set[Path] = set()
    provenance_hits: list[Path] = []
    provenance_sources: dict[str, list[str]] = {}

    for manifest_path in json_candidates:
        manifest_path = manifest_path.resolve()
        if manifest_path in seen_json or not manifest_path.is_file():
            continue
        seen_json.add(manifest_path)
        try:
            payload = read_json(manifest_path)
        except Exception:
            continue
        hits = _registry_paths_from_json(
            payload,
            base_dir=manifest_path.parent,
        )
        for hit in hits:
            provenance_hits.append(hit)
            provenance_sources.setdefault(str(hit), []).append(
                str(manifest_path)
            )

    unique_provenance = sorted(
        dict.fromkeys(provenance_hits),
        key=lambda p: str(p),
    )
    if len(unique_provenance) == 1:
        p = unique_provenance[0]
        return (
            p,
            "STEP150_JSON_PROVENANCE:"
            + "|".join(provenance_sources.get(str(p), [])),
        )

    summary_hits: list[Path] = []
    for summary in (
        graph_formal / "summary.md",
        graph_cache / "summary.md",
    ):
        summary_hits.extend(_registry_paths_from_summary(summary))

    unique_summary = sorted(
        dict.fromkeys(summary_hits),
        key=lambda p: str(p),
    )
    if len(unique_summary) == 1:
        return unique_summary[0], "STEP150_SUMMARY_PROVENANCE"

    # Last-resort discovery remains restricted to this dataset's clean root.
    recursive_hits: list[Path] = []
    if clean_root.is_dir():
        for p in clean_root.rglob("*.parquet"):
            s = str(p).lower()
            name = p.name.lower()
            if (
                "validation/false_edge_injection" in s
                or "/benchmark" in s
                or "evidence_aware_benchmark" in s
                or "/n1" in s
                or "n1_cf" in s
                or "synthetic" in s
            ):
                continue
            if (
                "unified_native_edges" in name
                or ("registry" in name and "native" in name)
            ):
                recursive_hits.append(p.resolve())

    unique_recursive = sorted(
        dict.fromkeys(recursive_hits),
        key=lambda p: str(p),
    )
    if len(unique_recursive) == 1:
        return unique_recursive[0], "CLEAN_ROOT_RECURSIVE_DISCOVERY"

    if unique_provenance:
        details = "; ".join(
            f"{p} <- {provenance_sources.get(str(p), [])}"
            for p in unique_provenance
        )
        raise RuntimeError(
            "Ambiguous Step150 registry provenance. "
            "Multiple existing registry paths were referenced: "
            + details
        )

    if unique_recursive:
        raise RuntimeError(
            "Could not uniquely resolve clean Step140 registry. "
            "Recursive candidates: "
            + "; ".join(map(str, unique_recursive))
        )

    raise FileNotFoundError(
        "Cannot resolve clean Step140 unified Native Registry from "
        f"Step150 provenance or clean-root discovery under {clean_root}"
    )


def read_registry_and_validate(
    dataset: str,
    registry_path: Path,
    gene_set: set[str],
    subtypes: list[int],
) -> tuple[pd.DataFrame, list[str]]:
    errors: list[str] = []
    table = pd.read_parquet(registry_path)

    required = {"method", "subtype"}
    missing = required.difference(table.columns)
    if missing:
        raise RuntimeError(
            f"{dataset}: registry missing columns {sorted(missing)}"
        )

    methods = set(table["method"].dropna().map(normalized_method))
    unexpected_methods = sorted(methods.difference(METHODS))
    if unexpected_methods:
        errors.append(
            f"registry contains unexpected methods: {unexpected_methods}"
        )

    registry_subtypes = sorted(
        pd.to_numeric(table["subtype"], errors="raise")
        .astype(int)
        .unique()
        .tolist()
    )
    if registry_subtypes != subtypes:
        errors.append(
            f"registry subtypes={registry_subtypes}, labels subtypes={subtypes}"
        )

    # Evidence firewall check.  The clean Native Registry must not be a
    # benchmark-labeled table.
    leaked = sorted(FORBIDDEN_BENCHMARK_COLUMNS.intersection(table.columns))
    if leaked:
        errors.append(
            "benchmark/Reference fields unexpectedly present in clean registry: "
            + ", ".join(leaked)
        )

    endpoint_pairs = [
        ("gene_a", "gene_b"),
        ("regulator", "target"),
        ("source", "target"),
    ]
    endpoint_cols = next(
        ((a, b) for a, b in endpoint_pairs if {a, b}.issubset(table.columns)),
        None,
    )

    if endpoint_cols is not None:
        a, b = endpoint_cols
        endpoints = set(
            table[a].dropna().astype(str).str.upper().tolist()
            + table[b].dropna().astype(str).str.upper().tolist()
        )
        outside = sorted(endpoints.difference(gene_set))
        if outside:
            errors.append(
                f"registry endpoints outside frozen universe: {outside[:20]}"
            )

    return table, errors


def native_three_file_state(
    clean_root: Path,
    method: str,
) -> dict[str, Any]:
    d = clean_root / "01_native_audit" / method
    paths = {
        "summary": d / "summary.md",
        "audited_edges": d / "audited_edges.parquet",
        "manifest": d / "run_manifest.json",
    }
    return {
        "native_dir": str(d),
        "summary_exists": paths["summary"].is_file(),
        "audited_edges_exists": paths["audited_edges"].is_file(),
        "manifest_exists": paths["manifest"].is_file(),
        "formal_three_file_complete": all(p.is_file() for p in paths.values()),
        "audited_edges_sha256": sha256_file(paths["audited_edges"]),
        "manifest_sha256": sha256_file(paths["manifest"]),
    }


def infer_unavailability_text(native_dir: Path) -> str:
    chunks: list[str] = []
    for name in ("summary.md", "run_manifest.json"):
        p = native_dir / name
        if p.is_file():
            try:
                chunks.append(p.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                pass
    return "\n".join(chunks).upper()


def method_subtype_availability(
    dataset: str,
    clean_root: Path,
    registry: pd.DataFrame,
    method: str,
    subtype: int,
) -> dict[str, Any]:
    method_rows = registry[
        registry["method"].map(normalized_method).eq(method)
        & pd.to_numeric(registry["subtype"], errors="coerce")
        .fillna(-999999)
        .astype(int)
        .eq(subtype)
    ].copy()

    native_state = native_three_file_state(clean_root, method)
    expected_unavailable_reason = EXPECTED_UNAVAILABLE.get((dataset, method))

    if len(method_rows) > 0:
        status = "AVAILABLE"
        reason = ""
    elif expected_unavailable_reason:
        text = infer_unavailability_text(Path(native_state["native_dir"]))
        # Absence from registry is enough to preserve N/A.  Text matching is
        # recorded as provenance, not required to fabricate an unavailable run.
        status = expected_unavailable_reason
        reason = (
            "Expected frozen structural unavailability; "
            "do not lower WGCNA stability gate and do not impute performance=0."
        )
        native_state["unavailability_marker_seen"] = (
            expected_unavailable_reason in text
            or "STABILITY_GATE" in text
            or "UNAVAILABLE" in text
        )
    else:
        status = "MISSING_UNEXPECTED"
        reason = "No clean registry rows for this dataset/method/subtype."

    return {
        "dataset": dataset,
        "subtype": subtype,
        "method": method,
        "family": METHOD_FAMILY[method],
        "edge_identity": METHOD_EDGE_IDENTITY[method],
        "clean_registry_rows": int(len(method_rows)),
        "baseline_status": status,
        "reason": reason,
        **native_state,
    }


def validate_clean_downstream(clean_root: Path) -> dict[str, Any]:
    graph = clean_root / "03_graph_context" / "context_audited_edges.parquet"
    graph_manifest = clean_root / "03_graph_context" / "run_manifest.json"

    external = (
        clean_root
        / "04_biological_validation"
        / "biological_evidence.parquet"
    )
    external_manifest = (
        clean_root
        / "04_biological_validation"
        / "run_manifest.json"
    )

    final = (
        clean_root
        / "05_final_integration"
        / "final_audited_edges.parquet"
    )
    final_manifest = clean_root / "05_final_integration" / "run_manifest.json"
    clean_tiers = (
        clean_root
        / "05_final_integration"
        / "clean_baseline_edge_tiers.parquet"
    )

    paths = {
        "graph_context": graph,
        "graph_context_manifest": graph_manifest,
        "external_validation": external,
        "external_validation_manifest": external_manifest,
        "final_integration": final,
        "final_integration_manifest": final_manifest,
        "clean_baseline_edge_tiers": clean_tiers,
    }

    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing clean downstream artifacts: " + "; ".join(missing)
        )

    return {
        key: str(path.resolve())
        for key, path in paths.items()
    } | {
        key + "_sha256": sha256_file(path)
        for key, path in paths.items()
    }


def verify_tree_grn_python(python_path: Path) -> dict[str, Any]:
    if not python_path.is_file():
        raise FileNotFoundError(python_path)
    if not os.access(python_path, os.X_OK):
        raise PermissionError(f"Tree-GRN interpreter not executable: {python_path}")

    import_code = (
        "import json,sys\n"
        "mods=" + repr(list(TREE_IMPORTS)) + "\n"
        "ok={}\n"
        "for m in mods:\n"
        "  try:\n"
        "    mod=__import__(m); ok[m]=getattr(mod,'__version__','IMPORT_OK')\n"
        "  except Exception as e:\n"
        "    ok[m]='ERROR:'+repr(e)\n"
        "print(json.dumps({'python':sys.executable,'version':sys.version,'modules':ok}))\n"
    )
    proc = subprocess.run(
        [str(python_path), "-c", import_code],
        check=False,
        capture_output=True,
        text=True,
    )

    payload: dict[str, Any] = {
        "interpreter": str(python_path.resolve()),
        "returncode": int(proc.returncode),
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
        "passed": False,
    }

    if proc.returncode != 0:
        return payload

    try:
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        payload["details"] = parsed
        errors = [
            m for m, v in parsed["modules"].items()
            if str(v).startswith("ERROR:")
        ]
        payload["module_errors"] = errors
        payload["passed"] = not errors
    except Exception as exc:
        payload["parse_error"] = repr(exc)

    return payload


def historical_provenance(root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, rel in HISTORICAL_FEI_SCRIPTS.items():
        p = find_historical_script(root, rel)
        out[key] = {
            "path": str(p) if p else None,
            "exists": bool(p and p.is_file()),
            "sha256": sha256_file(p) if p else None,
        }
    return out


def build_execution_matrix(
    availability: pd.DataFrame,
    ratios: list[float],
    seeds: list[int],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for r in availability.itertuples(index=False):
        for ratio in ratios:
            for seed in seeds:
                if r.baseline_status == "AVAILABLE":
                    action = "RUN_FEI"
                elif r.baseline_status == "UNAVAILABLE_STABILITY_GATE":
                    action = "PROPAGATE_NA_NO_RUN"
                else:
                    action = "BLOCKED"

                rows.append({
                    "dataset": r.dataset,
                    "subtype": int(r.subtype),
                    "method": r.method,
                    "family": r.family,
                    "edge_identity": r.edge_identity,
                    "ratio_pct": float(ratio),
                    "seed": int(seed),
                    "baseline_status": r.baseline_status,
                    "planned_action": action,
                })

    return pd.DataFrame(rows).sort_values(
        ["dataset", "subtype", "method", "ratio_pct", "seed"],
        kind="mergesort",
    ).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Step200 generic GBM/LGG/OV FEI preflight v1.1"
    )
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--step126f-root", type=Path, default=DEFAULT_STEP126F)
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=list(DATASETS),
        choices=list(DATASETS),
    )
    ap.add_argument(
        "--ratios",
        default="5,10,20",
        help="Percent replacement ratios. Formal default is 5,10,20.",
    )
    ap.add_argument(
        "--seeds",
        default="20260729,20260730,20260731,20260801,20260802",
    )
    ap.add_argument(
        "--tree-grn-python",
        type=Path,
        default=Path("/home/user/.conda/envs/tree_grn/bin/python3.10"),
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    ap.add_argument(
        "--allow-experimental-grid",
        action="store_true",
        help=(
            "Allow ratios/seeds different from the frozen BRCA FEI grid. "
            "Do not use for the formal experiment."
        ),
    )
    args = ap.parse_args()

    root = args.root.resolve()
    step126f_root = args.step126f_root.resolve()
    datasets = [x.upper() for x in args.datasets]
    ratios = parse_csv_list(args.ratios, float)
    seeds = parse_csv_list(args.seeds, int)

    if not args.allow_experimental_grid:
        if tuple(ratios) != FROZEN_RATIOS_PCT:
            raise ValueError(
                f"Formal FEI ratios must remain {FROZEN_RATIOS_PCT}; "
                f"got {tuple(ratios)}"
            )
        if tuple(seeds) != FROZEN_SEEDS:
            raise ValueError(
                f"Formal FEI seeds must remain {FROZEN_SEEDS}; "
                f"got {tuple(seeds)}"
            )

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else (
            root
            / "runs"
            / "multicancer_fei"
            / "200_fei_preflight_v1_1"
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    errors: list[str] = []
    warnings: list[str] = []
    dataset_contract_rows: list[dict[str, Any]] = []
    availability_rows: list[dict[str, Any]] = []
    resolved_contracts: dict[str, Any] = {}

    tree_env = verify_tree_grn_python(args.tree_grn_python.resolve())
    if not tree_env.get("passed"):
        errors.append(
            "Tree-GRN interpreter/import check failed: "
            + json.dumps(tree_env, ensure_ascii=False, default=str)
        )

    for dataset in datasets:
        try:
            contract = load_step126f_contract(step126f_root, dataset)
            clean_root = (
                root / "runs" / f"{dataset}_results_expanded_v1"
            ).resolve()
            if not clean_root.is_dir():
                raise FileNotFoundError(clean_root)

            registry_path, registry_resolution = find_clean_registry(clean_root)
            registry, registry_errors = read_registry_and_validate(
                dataset=dataset,
                registry_path=registry_path,
                gene_set=set(contract["gene_list"]),
                subtypes=contract["subtypes"],
            )
            errors.extend(f"{dataset}: {x}" for x in registry_errors)

            downstream = validate_clean_downstream(clean_root)

            for subtype in contract["subtypes"]:
                for method in METHODS:
                    availability_rows.append(
                        method_subtype_availability(
                            dataset=dataset,
                            clean_root=clean_root,
                            registry=registry,
                            method=method,
                            subtype=subtype,
                        )
                    )

            dataset_contract_rows.append({
                "dataset": dataset,
                "sample_count": contract["sample_count"],
                "gene_count": contract["gene_count"],
                "subtype_count": len(contract["subtypes"]),
                "subtypes": "|".join(map(str, contract["subtypes"])),
                "expression_path": str(contract["expression_path"]),
                "labels_path": str(contract["labels_path"]),
                "gene_universe_path": str(contract["gene_universe_path"]),
                "clean_root": str(clean_root),
                "clean_registry": str(registry_path),
                "clean_registry_resolution": registry_resolution,
                "clean_registry_sha256": sha256_file(registry_path),
                "fei_root": str(
                    clean_root / "validation" / "false_edge_injection"
                ),
            })

            resolved_contracts[dataset] = {
                "dataset": dataset,
                "expression_path": str(contract["expression_path"]),
                "labels_path": str(contract["labels_path"]),
                "gene_universe_path": str(contract["gene_universe_path"]),
                "gene_count": contract["gene_count"],
                "sample_count": contract["sample_count"],
                "subtypes": contract["subtypes"],
                "clean_root": str(clean_root),
                "clean_registry": str(registry_path),
                "clean_registry_resolution": registry_resolution,
                "clean_registry_sha256": sha256_file(registry_path),
                "fei_root": str(
                    clean_root / "validation" / "false_edge_injection"
                ),
                "downstream": downstream,
            }

        except Exception as exc:
            errors.append(f"{dataset}: {type(exc).__name__}: {exc}")

    dataset_contract_df = pd.DataFrame(dataset_contract_rows)
    availability_df = pd.DataFrame(availability_rows)

    if not availability_df.empty:
        bad = availability_df[
            availability_df["baseline_status"].eq("MISSING_UNEXPECTED")
        ]
        if not bad.empty:
            errors.append(
                "Unexpected missing clean method/subtype units: "
                + "; ".join(
                    f"{r.dataset}/s{r.subtype}/{r.method}"
                    for r in bad.itertuples(index=False)
                )
            )

        # Warn, but do not fail, if the expected OV-WGCNA textual marker is
        # absent.  Registry absence is the formal behavior to propagate.
        expected_na = availability_df[
            availability_df["baseline_status"].eq(
                "UNAVAILABLE_STABILITY_GATE"
            )
        ]
        for r in expected_na.itertuples(index=False):
            if hasattr(r, "unavailability_marker_seen") and not bool(
                r.unavailability_marker_seen
            ):
                warnings.append(
                    f"{r.dataset}/s{r.subtype}/{r.method}: "
                    "expected N/A propagated from clean registry; "
                    "explicit textual STABILITY_GATE marker not found in "
                    "formal three-file directory."
                )

    execution_df = (
        build_execution_matrix(availability_df, ratios, seeds)
        if not availability_df.empty
        else pd.DataFrame()
    )

    nominal_units = int(
        sum(
            len(resolved_contracts[d]["subtypes"])
            for d in resolved_contracts
        )
        * len(METHODS)
        * len(ratios)
        * len(seeds)
    )
    runnable_units = (
        int(execution_df["planned_action"].eq("RUN_FEI").sum())
        if not execution_df.empty
        else 0
    )
    na_units = (
        int(execution_df["planned_action"].eq("PROPAGATE_NA_NO_RUN").sum())
        if not execution_df.empty
        else 0
    )
    blocked_units = (
        int(execution_df["planned_action"].eq("BLOCKED").sum())
        if not execution_df.empty
        else 0
    )

    provenance = historical_provenance(root)

    status = "PASS" if not errors else "FAIL"

    dataset_contract_path = output_dir / "fei_dataset_contract.csv"
    availability_path = output_dir / "fei_method_availability.csv"
    execution_path = output_dir / "fei_execution_matrix.csv"
    contract_json_path = output_dir / "fei_resolved_contract.json"
    manifest_path = output_dir / "run_manifest.json"
    summary_path = output_dir / "summary.md"

    dataset_contract_df.to_csv(dataset_contract_path, index=False)
    availability_df.to_csv(availability_path, index=False)
    execution_df.to_csv(execution_path, index=False)

    resolved_json = {
        "protocol": PROTOCOL,
        "created_at_utc": now_utc(),
        "status": status,
        "scientific_semantics": {
            "injection_mode": (
                "FORCED_POST_CANDIDATE_REPLACEMENT_FROM_"
                "METHOD_ADMISSIBLE_NONCANDIDATE_UNIVERSE"
            ),
            "candidate_count_fixed": True,
            "labels_hidden_during_native_audit": True,
            "reference_evidence_map_read_for_injection": False,
            "benchmark_n1_n1cf_read_for_injection": False,
            "synthetic_truth_read": False,
            "interpretation_boundary": (
                "Controlled contamination / artificial perturbation; "
                "not a claim of biological falsity."
            ),
            "expected_unavailable_policy": (
                "Propagate method structural N/A; never coerce N/A to 0 "
                "and never relax the frozen method gate."
            ),
        },
        "formal_grid": {
            "datasets": datasets,
            "methods": list(METHODS),
            "ratios_pct": ratios,
            "seeds": seeds,
        },
        "tree_grn_environment": tree_env,
        "datasets": resolved_contracts,
        "historical_brac_fei_provenance": provenance,
        "execution_counts": {
            "nominal_method_level_units": nominal_units,
            "runnable_method_level_units": runnable_units,
            "propagate_na_units": na_units,
            "blocked_units": blocked_units,
        },
        "errors": errors,
        "warnings": warnings,
    }
    write_json(resolved_json, contract_json_path)

    output_hashes = {
        dataset_contract_path.name: sha256_file(dataset_contract_path),
        availability_path.name: sha256_file(availability_path),
        execution_path.name: sha256_file(execution_path),
        contract_json_path.name: sha256_file(contract_json_path),
    }

    manifest = {
        "protocol": PROTOCOL,
        "created_at_utc": now_utc(),
        "status": status,
        "root": str(root),
        "step126f_root": str(step126f_root),
        "formal_ratios_pct": ratios,
        "formal_seeds": seeds,
        "methods": list(METHODS),
        "datasets": datasets,
        "tree_grn_python": str(args.tree_grn_python.resolve()),
        "read_only_preflight": True,
        "clean_baselines_modified": False,
        "brca_framework_modified": False,
        "reference_evidence_map_read": False,
        "n1_n1cf_read": False,
        "synthetic_truth_read": False,
        "execution_counts": resolved_json["execution_counts"],
        "output_hashes": output_hashes,
        "errors": errors,
        "warnings": warnings,
    }
    write_json(manifest, manifest_path)

    lines = [
        "# Step200 Multi-Cancer FEI Preflight v1.1",
        "",
        f"- Status: `{status}`",
        f"- Datasets: `{', '.join(datasets)}`",
        f"- Methods: `{len(METHODS)}`",
        f"- Ratios: `{ratios}`",
        f"- Seeds: `{seeds}`",
        f"- Nominal method-level FEI units: `{nominal_units}`",
        f"- Runnable units: `{runnable_units}`",
        f"- Propagated N/A units: `{na_units}`",
        f"- Blocked units: `{blocked_units}`",
        f"- Tree-GRN interpreter PASS: `{bool(tree_env.get('passed'))}`",
        "- BRCA framework modified: `False`",
        "- Clean multi-cancer baselines modified: `False`",
        "- Reference Evidence Map read: `False`",
        "- N1/N1-CF read: `False`",
        "",
        "## Frozen FEI semantics",
        "",
        (
            "Injected edges remain controlled post-candidate perturbations. "
            "They are not claimed to be biologically false."
        ),
        "",
        (
            "The formal grid keeps BRCA Expanded10 FEI ratios 5/10/20% "
            "and the five historical seeds."
        ),
        "",
        (
            "Expected method unavailability is propagated as N/A. "
            "OV-WGCNA is not assigned performance=0 and its stability gate "
            "is not relaxed."
        ),
        "",
        "## Dataset contracts",
        "",
        (
            dataset_contract_df.to_markdown(index=False)
            if not dataset_contract_df.empty
            else "No dataset contract resolved."
        ),
        "",
        "## Baseline availability",
        "",
    ]

    if not availability_df.empty:
        compact = (
            availability_df.groupby(
                ["dataset", "method", "baseline_status"],
                dropna=False,
            )
            .size()
            .reset_index(name="subtype_units")
        )
        lines.append(compact.to_markdown(index=False))
    else:
        lines.append("No availability rows.")

    lines.extend([
        "",
        "## Errors",
        "",
        *([f"- {x}" for x in errors] if errors else ["- None"]),
        "",
        "## Warnings",
        "",
        *([f"- {x}" for x in warnings] if warnings else ["- None"]),
        "",
        "## Step210 boundary",
        "",
        (
            "Step210 may start only when this preflight is PASS. "
            "Step210 must build method-admissible noncandidate pools from "
            "the current dataset-specific formal artifacts and must not "
            "use Reference/Benchmark labels."
        ),
        "",
    ])

    summary_path.write_text("\n".join(lines), encoding="utf-8")

    print("=" * 88)
    print(f"[{status}] {PROTOCOL}")
    print(f"[OUTPUT] {summary_path}")
    print(f"[OUTPUT] {manifest_path}")
    print(f"[OUTPUT] {contract_json_path}")
    print(f"[OUTPUT] {dataset_contract_path}")
    print(f"[OUTPUT] {availability_path}")
    print(f"[OUTPUT] {execution_path}")
    print(
        "[UNITS] nominal={} runnable={} propagated_NA={} blocked={}".format(
            nominal_units, runnable_units, na_units, blocked_units
        )
    )
    print("=" * 88)

    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
