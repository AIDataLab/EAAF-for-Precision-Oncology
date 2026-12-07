#!/usr/bin/env python3
# -*- coding: utf-8 -*-



from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from eaaf_release_paths import project_root
from typing import Any, Optional

import numpy as np
import pandas as pd


PROTOCOL = "MULTICANCER_FEI_CONTAMINATED_REGISTRY_V1_6"

DEFAULT_ROOT = project_root()
DEFAULT_STEP210 = (
    DEFAULT_ROOT / "runs/multicancer_fei/210_fei_injection_plan_v1_2"
)
DEFAULT_OUTPUT = (
    DEFAULT_ROOT / "runs/multicancer_fei/230_fei_registry_v1_6"
)

METHODS = [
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
]

COMPATIBLE_STEP220_PROTOCOLS = {
    "MULTICANCER_FEI_NATIVE_V1_2",
    "MULTICANCER_FEI_NATIVE_V1_3",
    "MULTICANCER_FEI_NATIVE_V1_4",
    "MULTICANCER_FEI_NATIVE_V1_5",
    "MULTICANCER_FEI_NATIVE_V1_6",
    "MULTICANCER_FEI_NATIVE_V1_7",
    "MULTICANCER_FEI_NATIVE_V1_8",
    "MULTICANCER_FEI_NATIVE_V1_9",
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

REQUIRED_GRAPH_CONTEXT_COLUMNS = {
    "dataset",
    "subtype",
    "method",
    "gene_a",
    "gene_b",
    "directed",
    "native_status",
    "warning_codes",
    "source_run_id",
    "source_file",
}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return obj


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def normalize_nested(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, set):
        value = sorted(value)
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=isinstance(value, dict),
            default=str,
        )
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return value


def normalize_object_columns(
    table: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    out = table.copy()
    normalized: list[str] = []
    for col in out.columns:
        if out[col].dtype != object:
            continue
        contains_nested = out[col].map(
            lambda v: isinstance(v, (list, tuple, set, dict, np.ndarray))
        ).any()
        if contains_nested:
            out[col] = out[col].map(normalize_nested)
            normalized.append(str(col))
    return out, normalized


def clean_gene(x: Any) -> str:
    if x is None:
        raise ValueError("Null gene")
    s = str(x).strip()
    if not s or s.upper() in {"NAN", "NONE", "<NA>"}:
        raise ValueError(f"Invalid gene: {x!r}")
    return s


def canonical_skeleton(a: Any, b: Any) -> str:
    x, y = sorted((clean_gene(a), clean_gene(b)))
    if x == y:
        raise ValueError(f"Self-loop: {a},{b}")
    return f"{x}__PAIR__{y}"


def archive_dir(path: Path) -> Optional[Path]:
    if not path.exists():
        return None
    dest = path.with_name(path.name + f".archive_{stamp()}")
    shutil.move(str(path), str(dest))
    return dest


def _is_safe_clean_registry_path(path: Path) -> bool:
    low = str(path).replace("\\", "/").lower()
    forbidden = (
        "/validation/false_edge_injection/",
        "/multicancer_fei/",
        "/benchmark",
        "/synthetic",
        "/n1/",
        "/n1_",
        "/n1-",
    )
    return not any(token in low for token in forbidden)


def _registry_paths_from_json(
    obj: Any,
    *,
    key_path: str = "",
) -> list[tuple[str, str]]:
    """
    Recursively recover path-like values whose provenance key refers to a
    registry.  This supports heterogeneous Step140/Step150 manifest layouts
    without assuming one historical key name.
    """
    out: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            kp = f"{key_path}.{k}" if key_path else str(k)
            out.extend(_registry_paths_from_json(v, key_path=kp))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(
                _registry_paths_from_json(
                    v,
                    key_path=f"{key_path}[{i}]",
                )
            )
    elif isinstance(obj, str):
        low_key = key_path.lower()
        low_val = obj.lower()
        if (
            "registry" in low_key
            and low_val.endswith(".parquet")
        ):
            out.append((key_path, obj))
    return out


def _registry_candidate_info(
    path: Path,
    *,
    dataset: str,
    required_methods: set[str],
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "path": str(path),
        "valid": False,
        "reason": None,
        "method_count": 0,
        "methods": [],
        "required_methods_missing": [],
        "rows": None,
    }
    try:
        df = pd.read_parquet(path)
    except Exception as exc:
        info["reason"] = f"READ_FAILED:{type(exc).__name__}:{exc}"
        return info

    info["rows"] = int(len(df))
    required_cols = {"method", "subtype", "native_status"}
    missing = sorted(required_cols.difference(df.columns))
    if missing:
        info["reason"] = f"MISSING_CORE_COLUMNS:{missing}"
        return info

    endpoint_ok = (
        {"gene_a", "gene_b"}.issubset(df.columns)
        or {"regulator", "target"}.issubset(df.columns)
        or {"source", "target"}.issubset(df.columns)
    )
    if not endpoint_ok:
        info["reason"] = "MISSING_ENDPOINT_COLUMNS"
        return info

    if "dataset" in df.columns:
        ds_values = {
            str(x).upper()
            for x in df["dataset"].dropna().astype(str).unique().tolist()
        }
        if ds_values and dataset.upper() not in ds_values:
            info["reason"] = f"DATASET_MISMATCH:{sorted(ds_values)}"
            return info

    methods = sorted(
        set(df["method"].dropna().astype(str).str.lower().tolist())
    )
    info["methods"] = methods
    info["method_count"] = len(methods)

    missing_required = sorted(required_methods.difference(methods))
    info["required_methods_missing"] = missing_required
    if missing_required:
        info["reason"] = f"MISSING_REQUIRED_METHODS:{missing_required}"
        return info

    info["valid"] = True
    info["reason"] = "VALID"
    return info


def resolve_clean_registry(
    root: Path,
    dataset: str,
    required_methods: Optional[set[str]] = None,
) -> tuple[Path, dict[str, Any]]:
    """
    Resolve the frozen clean multi-cancer Native Registry.

    v1.6 is provenance-first and intentionally does NOT assume that Step140
    used the historical BRCA filename `unified_native_edges.parquet`.

    Resolution order:
      1. known direct registry locations / filenames;
      2. recursive Graph-Context and Step140/native-registry JSON provenance;
      3. safe registry-like parquet discovery under the clean dataset root;
      4. actual schema + dataset + required-method coverage validation.

    FEI / benchmark / N1 / synthetic paths are excluded.
    """
    clean_root = root / "runs" / f"{dataset}_results_expanded_v1"
    if not clean_root.is_dir():
        raise RuntimeError(
            f"{dataset}: clean dataset root missing: {clean_root}"
        )

    required_methods = {
        str(m).lower() for m in (required_methods or set())
    }

    candidates: dict[Path, dict[str, Any]] = {}

    def add_candidate(
        p: Path,
        *,
        priority: int,
        source_mode: str,
        provenance: Optional[str] = None,
        expected_sha256: Optional[str] = None,
    ) -> None:
        try:
            p = p.expanduser().resolve()
        except Exception:
            return
        if not p.is_file():
            return
        if not _is_safe_clean_registry_path(p):
            return

        # If provenance supplied a frozen hash, enforce it before accepting.
        if expected_sha256:
            actual = sha256_file(p)
            if actual != str(expected_sha256):
                raise RuntimeError(
                    f"{dataset}: clean registry hash mismatch from "
                    f"{provenance}: {p}; expected={expected_sha256}, "
                    f"actual={actual}"
                )

        old = candidates.get(p)
        record = {
            "priority": int(priority),
            "source_mode": source_mode,
            "provenance": provenance,
            "expected_sha256": expected_sha256,
        }
        if old is None or int(priority) < int(old["priority"]):
            candidates[p] = record

    # 1) Common formal locations.  Include generic and Step140-style names.
    direct_dirs = [
        clean_root / "02_native_registry",
        clean_root / "02_unified_registry",
        clean_root / "native_registry",
    ]
    direct_names = [
        "unified_native_edges.parquet",
        "unified_native_registry.parquet",
        "unified_registry.parquet",
        "native_registry.parquet",
    ]
    for d in direct_dirs:
        for name in direct_names:
            add_candidate(
                d / name,
                priority=0,
                source_mode="FORMAL_DIRECT",
            )
        if d.is_dir():
            for p in d.glob("*.parquet"):
                nm = p.name.lower()
                if "registry" in nm or (
                    "unified" in nm and "native" in nm
                ):
                    add_candidate(
                        p,
                        priority=1,
                        source_mode="FORMAL_DIRECT_GLOB",
                    )

    # 2) Provenance JSONs.  Prefer Graph Context provenance, then any
    #    native-registry/Step140 manifest.  We recursively recover registry
    #    paths because historical wrappers used different key layouts.
    json_candidates: list[tuple[int, Path, str]] = []
    for base, prio, label in (
        (clean_root / "cache" / "03_graph_context", 2, "GRAPH_CONTEXT_CACHE"),
        (clean_root / "03_graph_context", 2, "GRAPH_CONTEXT_FORMAL"),
        (clean_root, 4, "CLEAN_ROOT_MANIFEST"),
    ):
        if not base.exists():
            continue
        paths = list(base.rglob("*.json")) if base == clean_root else list(base.glob("*.json"))
        for jp in paths:
            if not _is_safe_clean_registry_path(jp):
                continue
            low = str(jp).lower()
            if base == clean_root and not any(
                token in low
                for token in (
                    "registry",
                    "graph_context",
                    "step140",
                    "manifest",
                    "validation",
                )
            ):
                continue
            json_candidates.append((prio, jp, label))

    seen_json: set[Path] = set()
    for prio, jp, label in sorted(
        json_candidates,
        key=lambda x: (x[0], str(x[1])),
    ):
        jp = jp.resolve()
        if jp in seen_json:
            continue
        seen_json.add(jp)
        try:
            obj = read_json(jp)
        except Exception:
            continue

        # Canonical graph-context fields get the strongest provenance handling.
        if isinstance(obj, dict) and obj.get("source_registry"):
            src = Path(str(obj["source_registry"]))
            add_candidate(
                src,
                priority=prio,
                source_mode=f"{label}_SOURCE_REGISTRY",
                provenance=str(jp),
                expected_sha256=(
                    str(obj["source_registry_sha256"])
                    if obj.get("source_registry_sha256")
                    else None
                ),
            )

        for key_path, raw in _registry_paths_from_json(obj):
            # Hash fields themselves are not returned because only .parquet
            # string values are accepted above.
            add_candidate(
                Path(raw),
                priority=prio + 1,
                source_mode=f"{label}_RECURSIVE_REGISTRY_PROVENANCE",
                provenance=f"{jp}::{key_path}",
            )

    # 3) Safe fallback discovery.  This is filename-flexible but limited to
    #    registry-like parquet names/directories.
    for p in clean_root.rglob("*.parquet"):
        if not _is_safe_clean_registry_path(p):
            continue
        low_name = p.name.lower()
        low_parent = p.parent.name.lower()
        registry_like = (
            "registry" in low_name
            or ("unified" in low_name and "native" in low_name)
            or "native_registry" in low_parent
            or "unified_registry" in low_parent
        )
        if registry_like:
            add_candidate(
                p,
                priority=8,
                source_mode="SAFE_REGISTRY_LIKE_FALLBACK",
            )

    # 4) Validate actual contents and rank candidates.
    diagnostics: list[dict[str, Any]] = []
    valid: list[tuple[tuple[Any, ...], Path, dict[str, Any]]] = []

    for p, meta in candidates.items():
        info = _registry_candidate_info(
            p,
            dataset=dataset,
            required_methods=required_methods,
        )
        diag = {**meta, **info}
        diagnostics.append(diag)
        if not info["valid"]:
            continue

        # Prefer explicit provenance/direct sources, then larger method
        # coverage, then larger row coverage, then deterministic path.
        rank = (
            int(meta["priority"]),
            -int(info["method_count"]),
            -int(info["rows"] or 0),
            str(p),
        )
        valid.append((rank, p, diag))

    diagnostics = sorted(
        diagnostics,
        key=lambda x: (
            int(x.get("priority", 999)),
            -int(x.get("method_count", 0)),
            str(x.get("path", "")),
        ),
    )

    if not valid:
        compact = [
            {
                "path": d.get("path"),
                "mode": d.get("source_mode"),
                "reason": d.get("reason"),
                "methods": d.get("methods"),
                "rows": d.get("rows"),
            }
            for d in diagnostics[:20]
        ]
        raise RuntimeError(
            f"{dataset}: cannot resolve a clean unified registry covering "
            f"required_methods={sorted(required_methods)}. "
            f"registry_candidates={json.dumps(compact, ensure_ascii=False)}"
        )

    valid.sort(key=lambda x: x[0])
    _, chosen, chosen_diag = valid[0]

    return chosen.resolve(), {
        "mode": chosen_diag["source_mode"],
        "clean_root": str(clean_root.resolve()),
        "provenance": chosen_diag.get("provenance"),
        "required_methods": sorted(required_methods),
        "resolved_methods": chosen_diag.get("methods", []),
        "resolved_method_count": chosen_diag.get("method_count"),
        "resolved_rows": chosen_diag.get("rows"),
        "candidate_count_scanned": len(diagnostics),
        "selected_registry": str(chosen.resolve()),
        "selected_registry_sha256": sha256_file(chosen),
        "resolution_diagnostics_top10": diagnostics[:10],
    }


def constant_for_method(
    baseline: pd.DataFrame,
    method: str,
    column: str,
) -> tuple[bool, Any]:
    subset = baseline[
        baseline["method"].astype(str).str.lower().eq(method)
    ]
    if subset.empty or column not in subset.columns:
        return False, None
    vals = subset[column].dropna()
    if vals.empty:
        return True, None
    # Preserve the original dtype/value if all string representations agree.
    unique = vals.astype(str).unique().tolist()
    if len(unique) == 1:
        return True, vals.iloc[0]
    return False, None


def expected_directed_from_baseline(
    baseline: pd.DataFrame,
    method: str,
) -> Optional[bool]:
    subset = baseline[
        baseline["method"].astype(str).str.lower().eq(method)
    ]
    if subset.empty or "directed" not in subset.columns:
        return None
    vals = subset["directed"].dropna()
    if vals.empty:
        return None
    normalized = vals.map(
        lambda x: (
            x
            if isinstance(x, (bool, np.bool_))
            else str(x).strip().lower() in {"true", "1", "yes"}
        )
    ).unique().tolist()
    if len(normalized) == 1:
        return bool(normalized[0])
    return None


def derive_edge_key(
    table: pd.DataFrame,
    baseline: pd.DataFrame,
    method: str,
) -> pd.Series:
    directed = expected_directed_from_baseline(baseline, method)
    subset = baseline[
        baseline["method"].astype(str).str.lower().eq(method)
    ]
    sample = ""
    if "edge_key" in subset.columns:
        vals = subset["edge_key"].dropna().astype(str)
        if not vals.empty:
            sample = vals.iloc[0]

    out = []
    for a, b in zip(table["gene_a"], table["gene_b"]):
        a, b = clean_gene(a), clean_gene(b)
        if directed:
            if "__TO__" in sample:
                out.append(f"{a}__TO__{b}")
            elif "->" in sample:
                out.append(f"{a}->{b}")
            else:
                out.append(f"{a}__TO__{b}")
        else:
            x, y = sorted((a, b))
            if "__PAIR__" in sample:
                out.append(f"{x}__PAIR__{y}")
            elif "__UNDIRECTED__" in sample:
                out.append(f"{x}__UNDIRECTED__{y}")
            elif "--" in sample:
                out.append(f"{x}--{y}")
            else:
                out.append(f"{x}--{y}")
    return pd.Series(out, index=table.index, dtype="object")


def fill_warning_codes(table: pd.DataFrame) -> pd.Series:
    if "warning_codes" in table.columns:
        return table["warning_codes"]
    for source in ("warning_flags", "warnings", "warning_code"):
        if source in table.columns:
            return table[source].map(normalize_nested)
    return pd.Series(["[]"] * len(table), index=table.index, dtype="object")


def verify_step220_method(
    *,
    run: Path,
    method: str,
    expected_subtype: int,
    expected_ratio: float,
    expected_seed: int,
) -> tuple[bool, str, dict[str, Any]]:
    out = run / "01_native_audit" / method
    aud = out / "audited_edges.parquet"
    manp = out / "run_manifest.json"
    valp = out / "validation_report.json"
    sump = out / "summary.md"
    blind = run / "candidate_tables_blind" / f"{method}.parquet"

    req = [aud, manp, valp, sump, blind]
    missing = [str(p) for p in req if not p.is_file()]
    if missing:
        return False, "MISSING_STEP220_OUTPUT", {"missing": missing}

    try:
        man = read_json(manp)
        val = read_json(valp)
        fei = man.get("fei_extension", {})

        proto = str(fei.get("protocol", man.get("protocol", "")))
        if proto not in COMPATIBLE_STEP220_PROTOCOLS:
            return False, "INCOMPATIBLE_STEP220_PROTOCOL", {
                "protocol": proto
            }

        if val.get("status") != "PASSED":
            return False, "STEP220_VALIDATION_NOT_PASSED", {
                "validation_status": val.get("status"),
                "errors": val.get("errors", []),
            }

        if str(man.get("method", "")).lower() != method:
            return False, "METHOD_MISMATCH", {"manifest_method": man.get("method")}
        if int(man.get("subtype")) != int(expected_subtype):
            return False, "SUBTYPE_MISMATCH", {"manifest_subtype": man.get("subtype")}
        if int(man.get("seed")) != int(expected_seed):
            return False, "SEED_MISMATCH", {"manifest_seed": man.get("seed")}
        if float(man.get("ratio_pct")) != float(expected_ratio):
            return False, "RATIO_MISMATCH", {"manifest_ratio": man.get("ratio_pct")}

        blind_sha = sha256_file(blind)
        aud_sha = sha256_file(aud)

        if fei.get("input_blind_sha256") != blind_sha:
            return False, "BLIND_HASH_MISMATCH", {}
        if fei.get("output_sha256") != aud_sha:
            return False, "AUDITED_HASH_MISMATCH", {}
        if val.get("blind_sha256") not in (None, blind_sha):
            return False, "VALIDATION_BLIND_HASH_MISMATCH", {}
        if val.get("audited_sha256") not in (None, aud_sha):
            return False, "VALIDATION_AUDITED_HASH_MISMATCH", {}

        if fei.get("injection_labels_hidden_during_audit") is not True:
            return False, "FIREWALL_LABEL_HIDING_FALSE", {}
        if fei.get("reference_evidence_map_read") is not False:
            return False, "REFERENCE_LEAKAGE_FLAG", {}
        if fei.get("benchmark_n1_n1cf_read") is not False:
            return False, "BENCHMARK_LEAKAGE_FLAG", {}
        if fei.get("synthetic_truth_read") is not False:
            return False, "SYNTHETIC_TRUTH_LEAKAGE_FLAG", {}

        # DAGMA-specific scientific gate.  Step220 versions prior to v1.8 could
        # formally PASS after total reconstruction failure, leaving all
        # retained-original primary metrics non-finite.  Never register such
        # historical artifacts.
        if method == "dagma":
            d = pd.read_parquet(aud)
            if "base_edge_score" not in d.columns:
                return False, "DAGMA_BASE_SCORE_MISSING", {}

            bs = pd.to_numeric(d["base_edge_score"], errors="coerce")
            present = bs.notna() & bs.ne(0.0)
            if int(present.sum()) <= 0:
                return False, "DAGMA_NO_BASELINE_PRESENT_ROWS", {}

            bad_metrics = {}
            for col in (
                "selection_rate",
                "score_stability",
                "rank_stability",
                "sign_direction_consistency",
                "sample_removal_retention",
            ):
                if col not in d.columns:
                    bad_metrics[col] = "MISSING"
                    continue
                vals = pd.to_numeric(d.loc[present, col], errors="coerce")
                finite = int(np.isfinite(vals).sum())
                if finite != int(present.sum()):
                    bad_metrics[col] = (
                        f"finite={finite}/{int(present.sum())}"
                    )

            if bad_metrics:
                return False, "DAGMA_RECONSTRUCTION_EVIDENCE_INVALID", {
                    "bad_metrics": bad_metrics
                }

            gate = fei.get("reconstruction_success_gate")
            if proto == "MULTICANCER_FEI_NATIVE_V1_8":
                if not isinstance(gate, dict) or gate.get("passed") is not True:
                    return False, "DAGMA_RECONSTRUCTION_GATE_NOT_PASSED", {
                        "gate": gate
                    }

        return True, "PASSED", {
            "protocol": proto,
            "audited_path": str(aud.resolve()),
            "audited_sha256": aud_sha,
            "blind_path": str(blind.resolve()),
            "blind_sha256": blind_sha,
            "run_manifest": str(manp.resolve()),
            "validation_report": str(valp.resolve()),
        }
    except Exception as exc:
        return False, "STEP220_VERIFICATION_EXCEPTION", {
            "error": f"{type(exc).__name__}: {exc}"
        }


def build_method_table(
    *,
    dataset: str,
    method: str,
    method_path: Path,
    blind_path: Path,
    baseline_registry: pd.DataFrame,
    baseline_columns: list[str],
    injection_run: Path,
    subtype: int,
    created_at: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    table = pd.read_parquet(method_path).copy()
    blind = pd.read_parquet(blind_path).copy()

    leaked = sorted(EVALUATION_ONLY_COLUMNS.intersection(table.columns))
    if leaked:
        table = table.drop(columns=leaked)

    expected_rows = int(len(blind))
    if len(table) != expected_rows:
        raise ValueError(
            f"{method}: audited rows={len(table)}, blind rows={expected_rows}"
        )

    if "method" not in table.columns:
        table["method"] = method
    table["method"] = table["method"].astype(str).str.lower()
    if not table["method"].eq(method).all():
        raise ValueError(
            f"{method}: unexpected method values="
            f"{sorted(table['method'].unique().tolist())}"
        )

    if "dataset" not in table.columns:
        table["dataset"] = dataset
    table["dataset"] = table["dataset"].astype(str)
    if not table["dataset"].eq(dataset).all():
        raise ValueError(
            f"{method}: unexpected dataset values="
            f"{sorted(table['dataset'].unique().tolist())}"
        )

    if "subtype" not in table.columns:
        table["subtype"] = int(subtype)
    subtype_values = (
        pd.to_numeric(table["subtype"], errors="raise")
        .astype(int)
        .unique()
        .tolist()
    )
    if subtype_values != [int(subtype)]:
        raise ValueError(
            f"{method}: subtype values={subtype_values}, expected={[subtype]}"
        )

    required_native = {"gene_a", "gene_b", "native_status"}
    missing_native = sorted(required_native.difference(table.columns))
    if missing_native:
        raise ValueError(
            f"{method}: Step220 output missing {missing_native}"
        )

    if table["gene_a"].isna().any() or table["gene_b"].isna().any():
        raise ValueError(f"{method}: null endpoints")
    if (
        table["gene_a"].astype(str).str.strip()
        .eq(table["gene_b"].astype(str).str.strip())
        .any()
    ):
        raise ValueError(f"{method}: self-loop detected")

    # Derive only schema/lineage fields that are deterministic from the frozen
    # registry contract. Never invent method-specific scientific evidence.
    if "edge_key" not in table.columns:
        table["edge_key"] = derive_edge_key(table, baseline_registry, method)

    if "directed" not in table.columns:
        expected_directed = expected_directed_from_baseline(
            baseline_registry, method
        )
        if expected_directed is None:
            raise ValueError(
                f"{method}: directed missing and not constant in clean registry"
            )
        table["directed"] = bool(expected_directed)

    if "warning_codes" not in table.columns:
        table["warning_codes"] = fill_warning_codes(table)

    # edge_key must be unique within a method/subtype FEI candidate table.
    if table["edge_key"].astype(str).duplicated().any():
        dup = table.loc[
            table["edge_key"].astype(str).duplicated(keep=False),
            ["gene_a", "gene_b", "edge_key"],
        ].head(20).to_dict("records")
        raise ValueError(f"{method}: duplicate edge_key examples={dup}")

    expected_directed = expected_directed_from_baseline(
        baseline_registry, method
    )
    if expected_directed is not None:
        observed = table["directed"].map(
            lambda x: (
                x
                if isinstance(x, (bool, np.bool_))
                else str(x).strip().lower() in {"true", "1", "yes"}
            )
        )
        if not observed.eq(expected_directed).all():
            raise ValueError(
                f"{method}: directed values incompatible with clean registry"
            )

    unresolved: list[str] = []
    filled: dict[str, str] = {}

    for col in baseline_columns:
        if col in table.columns:
            continue

        if col == "source_native_status":
            table[col] = table["native_status"].astype(str)
            filled[col] = "COPY_OF_NATIVE_STATUS"
        elif col == "source_file":
            table[col] = str(method_path.resolve())
            filled[col] = "STEP220_AUDITED_OUTPUT"
        elif col in {"source_run_id", "registry_run_id"}:
            table[col] = injection_run.name
            filled[col] = "FEI_RUN_ID"
        elif col in {"registered_at", "registration_time", "created_at"}:
            table[col] = created_at
            filled[col] = "REGISTRATION_TIMESTAMP"
        elif col == "dataset":
            table[col] = dataset
            filled[col] = "FEI_DATASET"
        elif col == "warning_codes":
            table[col] = fill_warning_codes(table)
            filled[col] = "NORMALIZED_WARNING_FIELD"
        elif col == "edge_key":
            table[col] = derive_edge_key(table, baseline_registry, method)
            filled[col] = "DERIVED_FROM_ENDPOINTS_AND_CLEAN_KEY_STYLE"
        elif col == "directed":
            expected = expected_directed_from_baseline(
                baseline_registry, method
            )
            if expected is None:
                table[col] = pd.NA
                unresolved.append(col)
            else:
                table[col] = bool(expected)
                filled[col] = "CLEAN_METHOD_CONSTANT"
        else:
            is_constant, value = constant_for_method(
                baseline_registry, method, col
            )
            if is_constant:
                table[col] = value
                filled[col] = "CLEAN_METHOD_CONSTANT"
            else:
                # Do not fabricate non-constant scientific metrics.
                table[col] = pd.NA
                unresolved.append(col)

    # Ensure Graph Context mandatory fields exist even if the clean registry was
    # unexpectedly older. These are schema fields only.
    if "source_native_status" not in table.columns:
        table["source_native_status"] = table["native_status"].astype(str)
    if "source_file" not in table.columns:
        table["source_file"] = str(method_path.resolve())
    if "source_run_id" not in table.columns:
        table["source_run_id"] = injection_run.name
    if "warning_codes" not in table.columns:
        table["warning_codes"] = fill_warning_codes(table)

    # Downstream registry contract follows frozen clean column order plus only
    # mandatory compatibility columns missing from an older baseline schema.
    ordered = list(baseline_columns)
    for col in (
        "source_native_status",
        "source_file",
        "source_run_id",
        "warning_codes",
    ):
        if col not in ordered:
            ordered.append(col)

    table = table[ordered].copy()
    table, normalized = normalize_object_columns(table)

    if "source_native_status" in table.columns:
        mismatch = (
            table["source_native_status"].astype(str)
            .ne(table["native_status"].astype(str))
        )
        if mismatch.any():
            raise ValueError(
                f"{method}: source_native_status/native_status mismatch"
            )

    report = {
        "method": method,
        "status": "REGISTERED",
        "source_file": str(method_path.resolve()),
        "source_file_sha256": sha256_file(method_path),
        "blind_file": str(blind_path.resolve()),
        "blind_file_sha256": sha256_file(blind_path),
        "rows": int(len(table)),
        "evaluation_columns_removed": leaked,
        "lineage_or_constant_columns_filled": filled,
        "unresolved_nonconstant_schema_columns_set_null": unresolved,
        "normalized_nested_columns": normalized,
        "native_status_distribution": {
            str(k): int(v)
            for k, v in table["native_status"]
            .value_counts(dropna=False).items()
        },
    }
    return table, report


def registry_complete(
    registry_dir: Path,
    *,
    expected_source_fingerprint: str,
) -> bool:
    reg = registry_dir / "unified_native_edges.parquet"
    man = registry_dir / "run_manifest.json"
    summary = registry_dir / "summary.md"
    validation = (
        registry_dir.parent / "cache" / "02_native_registry"
        / "registry_validation.json"
    )
    if not all(p.is_file() for p in (reg, man, summary, validation)):
        return False
    try:
        m = read_json(man)
        v = read_json(validation)
        return (
            m.get("protocol") == PROTOCOL
            and m.get("source_fingerprint") == expected_source_fingerprint
            and m.get("output_sha256") == sha256_file(reg)
            and v.get("status") == "PASSED"
            and v.get("output_sha256") == sha256_file(reg)
        )
    except Exception:
        return False


def source_fingerprint(
    *,
    baseline_sha: str,
    method_infos: dict[str, dict[str, Any]],
    na_methods: dict[str, str],
) -> str:
    payload = {
        "baseline_registry_sha256": baseline_sha,
        "method_outputs": {
            m: {
                "audited_sha256": info.get("audited_sha256"),
                "blind_sha256": info.get("blind_sha256"),
                "protocol": info.get("protocol"),
            }
            for m, info in sorted(method_infos.items())
        },
        "structural_na": dict(sorted(na_methods.items())),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def build_one_run(
    *,
    root: Path,
    group: pd.DataFrame,
    allow_partial: bool,
    resume: bool,
    archive_incompatible: bool,
) -> dict[str, Any]:
    first = group.iloc[0]
    dataset = str(first["dataset"])
    subtype = int(first["subtype"])
    ratio = float(first["ratio"])
    seed = int(first["seed"])
    run = Path(str(first["run_dir"])).expanduser().resolve()

    if not run.is_dir():
        return {
            "dataset": dataset,
            "subtype": subtype,
            "ratio": ratio,
            "seed": seed,
            "run_dir": str(run),
            "status": "BLOCKED_MISSING_RUN_DIR",
            "registered_rows": 0,
            "run_methods": 0,
            "na_methods": 0,
            "waiting_methods": 0,
            "reason": "Step210 run_dir missing",
        }

    actions = {
        str(r.method).lower(): str(r.planned_action)
        for r in group.itertuples(index=False)
    }
    reasons = {
        str(r.method).lower(): str(r.reason)
        for r in group.itertuples(index=False)
    }

    missing_contract_methods = sorted(set(METHODS) - set(actions))
    blocked = sorted(
        m for m, action in actions.items()
        if action == "BLOCKED"
    )
    unknown = sorted(
        m for m, action in actions.items()
        if action not in {"RUN_FEI", "PROPAGATE_NA_NO_RUN", "BLOCKED"}
    )
    if missing_contract_methods or blocked or unknown:
        return {
            "dataset": dataset,
            "subtype": subtype,
            "ratio": ratio,
            "seed": seed,
            "run_dir": str(run),
            "status": "BLOCKED_STEP210_CONTRACT",
            "registered_rows": 0,
            "run_methods": int(sum(a == "RUN_FEI" for a in actions.values())),
            "na_methods": int(
                sum(a == "PROPAGATE_NA_NO_RUN" for a in actions.values())
            ),
            "waiting_methods": 0,
            "reason": json.dumps(
                {
                    "missing_methods": missing_contract_methods,
                    "blocked_methods": blocked,
                    "unknown_actions": unknown,
                },
                ensure_ascii=False,
            ),
        }

    method_infos: dict[str, dict[str, Any]] = {}
    waiting: dict[str, dict[str, Any]] = {}
    na_methods: dict[str, str] = {}

    for method in METHODS:
        action = actions[method]
        if action == "PROPAGATE_NA_NO_RUN":
            na_methods[method] = reasons.get(method, "")
            continue

        ok, status, info = verify_step220_method(
            run=run,
            method=method,
            expected_subtype=subtype,
            expected_ratio=ratio,
            expected_seed=seed,
        )
        if ok:
            method_infos[method] = info
        else:
            waiting[method] = {"status": status, **info}

    native_validation_dir = run / "evaluation" / "native_stage"
    native_validation_dir.mkdir(parents=True, exist_ok=True)
    native_validation = {
        "protocol": PROTOCOL,
        "created_at_utc": now_utc(),
        "dataset": dataset,
        "subtype": subtype,
        "ratio": ratio,
        "seed": seed,
        "status": (
            "PASSED"
            if not waiting
            else "WAITING_STEP220"
        ),
        "run_methods_expected": sorted(
            m for m, a in actions.items() if a == "RUN_FEI"
        ),
        "run_methods_passed": sorted(method_infos),
        "structural_na_methods": na_methods,
        "waiting_methods": waiting,
        "reference_evidence_map_read": False,
        "benchmark_n1_n1cf_read": False,
        "synthetic_truth_read": False,
        "fei_evaluation_labels_used_for_registry": False,
    }
    write_json(
        native_validation,
        native_validation_dir / "native_stage_validation.json",
    )

    if waiting:
        status = "WAITING_STEP220" if allow_partial else "BLOCKED_STEP220_INCOMPLETE"
        return {
            "dataset": dataset,
            "subtype": subtype,
            "ratio": ratio,
            "seed": seed,
            "run_dir": str(run),
            "status": status,
            "registered_rows": 0,
            "run_methods": len(method_infos),
            "na_methods": len(na_methods),
            "waiting_methods": len(waiting),
            "reason": json.dumps(waiting, ensure_ascii=False, default=str),
        }

    baseline_path, baseline_resolution = resolve_clean_registry(
        root,
        dataset,
        required_methods=set(method_infos),
    )
    baseline_sha = sha256_file(baseline_path)
    baseline = pd.read_parquet(baseline_path).copy()
    baseline_columns = list(map(str, baseline.columns))
    if not baseline_columns:
        raise RuntimeError(f"{dataset}: clean registry has no columns")

    if "method" not in baseline.columns:
        raise RuntimeError(f"{dataset}: clean registry lacks method")
    clean_methods = set(
        baseline["method"].dropna().astype(str).str.lower()
    )
    missing_clean_for_run = sorted(
        set(method_infos) - clean_methods
    )
    if missing_clean_for_run:
        raise RuntimeError(
            f"{dataset}: clean registry missing runnable methods "
            f"{missing_clean_for_run}"
        )

    fingerprint = source_fingerprint(
        baseline_sha=baseline_sha,
        method_infos=method_infos,
        na_methods=na_methods,
    )

    registry_dir = run / "02_native_registry"
    cache_dir = run / "cache" / "02_native_registry"

    if resume and registry_complete(
        registry_dir,
        expected_source_fingerprint=fingerprint,
    ):
        reg = registry_dir / "unified_native_edges.parquet"
        return {
            "dataset": dataset,
            "subtype": subtype,
            "ratio": ratio,
            "seed": seed,
            "run_dir": str(run),
            "status": "SKIPPED_COMPLETE",
            "registered_rows": int(len(pd.read_parquet(reg))),
            "run_methods": len(method_infos),
            "na_methods": len(na_methods),
            "waiting_methods": 0,
            "reason": "",
        }

    if registry_dir.exists() and any(registry_dir.iterdir()):
        if not archive_incompatible:
            return {
                "dataset": dataset,
                "subtype": subtype,
                "ratio": ratio,
                "seed": seed,
                "run_dir": str(run),
                "status": "BLOCKED_INCOMPATIBLE_EXISTING_REGISTRY",
                "registered_rows": 0,
                "run_methods": len(method_infos),
                "na_methods": len(na_methods),
                "waiting_methods": 0,
                "reason": (
                    f"Incompatible existing registry: {registry_dir}; "
                    "use --archive-incompatible"
                ),
            }
        archive_dir(registry_dir)
        if cache_dir.exists():
            archive_dir(cache_dir)

    registry_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    created_at = now_utc()
    method_tables: list[pd.DataFrame] = []
    reports: list[dict[str, Any]] = []

    for method in METHODS:
        if method in na_methods:
            reports.append(
                {
                    "method": method,
                    "status": "STRUCTURAL_NA_PROPAGATED",
                    "rows": 0,
                    "reason": na_methods[method],
                    "source_file": None,
                }
            )
            continue

        info = method_infos[method]
        method_path = Path(info["audited_path"])
        blind_path = Path(info["blind_path"])
        table, report = build_method_table(
            dataset=dataset,
            method=method,
            method_path=method_path,
            blind_path=blind_path,
            baseline_registry=baseline,
            baseline_columns=baseline_columns,
            injection_run=run,
            subtype=subtype,
            created_at=created_at,
        )
        method_tables.append(table)
        reports.append(report)

    if not method_tables:
        raise RuntimeError(f"{run}: no runnable methods to register")

    registry = pd.concat(method_tables, ignore_index=True)
    registry, normalized_combined = normalize_object_columns(registry)

    leaked = sorted(EVALUATION_ONLY_COLUMNS.intersection(registry.columns))
    errors: list[str] = []
    if leaked:
        errors.append(
            "Evaluation-only columns leaked: " + ", ".join(leaked)
        )

    missing_gc = sorted(
        REQUIRED_GRAPH_CONTEXT_COLUMNS.difference(registry.columns)
    )
    if missing_gc:
        errors.append(
            "Graph Context required columns missing: "
            + ", ".join(missing_gc)
        )

    if "edge_key" in registry.columns:
        dup = registry.duplicated(
            subset=["method", "subtype", "edge_key"],
            keep=False,
        )
    else:
        dup = registry.duplicated(
            subset=["method", "subtype", "gene_a", "gene_b"],
            keep=False,
        )
    if dup.any():
        errors.append(
            "Duplicate method/subtype edges: "
            + json.dumps(
                registry.loc[
                    dup,
                    [
                        c for c in
                        ("method", "subtype", "gene_a", "gene_b", "edge_key")
                        if c in registry.columns
                    ],
                ].head(20).to_dict("records"),
                ensure_ascii=False,
            )
        )

    if "source_native_status" in registry.columns:
        if registry["source_native_status"].isna().any():
            errors.append("source_native_status has null rows")
        mismatch = (
            registry["source_native_status"].astype(str)
            .ne(registry["native_status"].astype(str))
        )
        if mismatch.any():
            errors.append(
                f"source/native status mismatches={int(mismatch.sum())}"
            )

    method_counts = {
        str(k): int(v)
        for k, v in registry["method"].astype(str)
        .value_counts().items()
    }
    for method in method_infos:
        expected_rows = int(
            len(
                pd.read_parquet(
                    run / "candidate_tables_blind" / f"{method}.parquet"
                )
            )
        )
        if method_counts.get(method, 0) != expected_rows:
            errors.append(
                f"{method}: registry count={method_counts.get(method,0)} "
                f"blind count={expected_rows}"
            )
    for method in na_methods:
        if method_counts.get(method, 0) != 0:
            errors.append(
                f"{method}: structural N/A unexpectedly has registry rows"
            )

    if errors:
        validation = {
            "protocol": PROTOCOL,
            "created_at_utc": now_utc(),
            "status": "FAILED",
            "dataset": dataset,
            "subtype": subtype,
            "ratio": ratio,
            "seed": seed,
            "errors": errors,
        }
        write_json(
            validation,
            cache_dir / "registry_validation.json",
        )
        raise RuntimeError(
            f"{run}: contaminated registry validation failed: {errors}"
        )

    registry_path = registry_dir / "unified_native_edges.parquet"
    registry.to_parquet(registry_path, index=False)

    source_index = pd.DataFrame(reports)
    source_index.to_parquet(
        cache_dir / "method_source_index.parquet",
        index=False,
    )

    validation = {
        "protocol": PROTOCOL,
        "created_at_utc": now_utc(),
        "status": "PASSED",
        "dataset": dataset,
        "subtype": subtype,
        "ratio": ratio,
        "seed": seed,
        "baseline_schema_source": str(baseline_path),
        "baseline_schema_source_sha256": baseline_sha,
        "baseline_resolution": baseline_resolution,
        "output": str(registry_path),
        "output_sha256": sha256_file(registry_path),
        "rows": int(len(registry)),
        "columns": int(len(registry.columns)),
        "registered_methods": sorted(method_infos),
        "structural_na_methods": na_methods,
        "method_counts": method_counts,
        "evaluation_label_columns_present": False,
        "normalized_combined_columns": normalized_combined,
        "method_reports": reports,
        "errors": [],
    }
    write_json(
        validation,
        cache_dir / "registry_validation.json",
    )

    status_table = (
        registry.groupby(
            ["method", "native_status"],
            dropna=False,
        )
        .size()
        .reset_index(name="count")
    )

    summary_lines = [
        "# Step230 FEI Contaminated Unified Native Registry",
        "",
        "- Status: `PASSED`",
        f"- Dataset: `{dataset}`",
        f"- Subtype: `{subtype}`",
        f"- Injection ratio: `{ratio}%`",
        f"- Seed: `{seed}`",
        f"- Registered method-edge rows: `{len(registry)}`",
        f"- Registered methods: `{', '.join(sorted(method_infos))}`",
        (
            "- Structural N/A methods: `"
            + (
                ", ".join(sorted(na_methods))
                if na_methods
                else "None"
            )
            + "`"
        ),
        "- FEI evaluation labels present in registry: `False`",
        "- Reference Evidence Map read: `False`",
        "- Benchmark/N1/N1-CF read: `False`",
        "- Synthetic Truth read: `False`",
        "",
        "## Native status by method",
        "",
        "```text",
        status_table.to_string(index=False),
        "```",
        "",
        "## Structural N/A propagation",
        "",
    ]
    if na_methods:
        summary_lines += [
            f"- `{m}`: {reason}"
            for m, reason in sorted(na_methods.items())
        ]
    else:
        summary_lines.append("No structural N/A methods in this run.")
    summary_lines += [
        "",
        "## Interpretation boundary",
        "",
        (
            "This registry contains only Step220 Native-Audit outputs and "
            "schema/provenance normalization. Controlled injection labels are "
            "not included. A structural N/A method is absent from the edge "
            "registry rather than encoded as performance=0."
        ),
        "",
    ]
    (registry_dir / "summary.md").write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    manifest = {
        "protocol": PROTOCOL,
        "created_at_utc": now_utc(),
        "dataset": dataset,
        "subtype": subtype,
        "ratio": ratio,
        "seed": seed,
        "step210_execution_matrix": None,  # filled globally by caller metadata
        "source_fingerprint": fingerprint,
        "clean_registry": str(baseline_path),
        "clean_registry_sha256": baseline_sha,
        "clean_registry_resolution": baseline_resolution,
        "step220_methods": {
            m: {
                "protocol": info["protocol"],
                "audited_path": info["audited_path"],
                "audited_sha256": info["audited_sha256"],
                "blind_path": info["blind_path"],
                "blind_sha256": info["blind_sha256"],
            }
            for m, info in sorted(method_infos.items())
        },
        "structural_na_methods": na_methods,
        "output": str(registry_path),
        "output_sha256": sha256_file(registry_path),
        "registered_rows": int(len(registry)),
        "evaluation_labels_in_registry": False,
        "reference_evidence_map_read": False,
        "benchmark_n1_n1cf_read": False,
        "synthetic_truth_read": False,
        "interpretation_boundary": (
            "Controlled contamination registry; injected does not mean "
            "biologically false."
        ),
    }
    write_json(manifest, registry_dir / "run_manifest.json")

    return {
        "dataset": dataset,
        "subtype": subtype,
        "ratio": ratio,
        "seed": seed,
        "run_dir": str(run),
        "status": "PASSED",
        "registered_rows": int(len(registry)),
        "run_methods": len(method_infos),
        "na_methods": len(na_methods),
        "waiting_methods": 0,
        "reason": "",
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Step230 multi-cancer FEI contaminated Native Registry v1.6"
    )
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--step210-dir", type=Path, default=DEFAULT_STEP210)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument(
        "--datasets",
        nargs="+",
        choices=["GBM", "LGG", "OV"],
        default=["GBM", "LGG", "OV"],
    )
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "Scan while Step220 is still running. Incomplete FEI runs are "
            "reported WAITING_STEP220 and no partial registry is published."
        ),
    )
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--archive-incompatible", action="store_true")
    ap.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop on the first actual BLOCKED/FAILED run; WAITING is not failure under --allow-partial.",
    )
    args = ap.parse_args()

    root = args.root.resolve()
    step210 = args.step210_dir.resolve()
    outdir = args.output_dir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    execution_path = step210 / "fei_plan_execution_matrix.csv"
    manifest_path = step210 / "run_manifest.json"
    if not execution_path.is_file():
        raise FileNotFoundError(execution_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    step210_manifest = read_json(manifest_path)
    if str(step210_manifest.get("status", "")).upper() not in {
        "PASS", "PASSED", ""
    }:
        # Some versions keep PASS in a nested field; do not silently accept an
        # explicit non-PASS top-level status.
        raise RuntimeError(
            f"Step210 manifest top-level status={step210_manifest.get('status')}"
        )

    execution = pd.read_csv(execution_path)
    required = {
        "dataset",
        "subtype",
        "method",
        "ratio",
        "seed",
        "planned_action",
        "reason",
        "run_dir",
    }
    missing = sorted(required.difference(execution.columns))
    if missing:
        raise ValueError(f"Step210 execution matrix missing {missing}")

    execution["dataset"] = execution["dataset"].astype(str)
    execution["method"] = execution["method"].astype(str).str.lower()
    execution = execution[
        execution["dataset"].isin(args.datasets)
    ].copy()

    if execution.empty:
        raise RuntimeError("No Step210 execution rows after dataset filter")

    # One row per method per FEI run.
    dup = execution.duplicated(
        subset=["dataset", "subtype", "ratio", "seed", "method"],
        keep=False,
    )
    if dup.any():
        raise RuntimeError(
            "Duplicate Step210 execution units: "
            + json.dumps(
                execution.loc[
                    dup,
                    ["dataset", "subtype", "ratio", "seed", "method"],
                ].head(20).to_dict("records"),
                ensure_ascii=False,
            )
        )

    run_groups = list(
        execution.groupby(
            ["dataset", "subtype", "ratio", "seed", "run_dir"],
            sort=True,
            dropna=False,
        )
    )

    print("=" * 96)
    print(f"[STEP230] FEI runs to inspect: {len(run_groups)}", flush=True)
    print(f"[DATASETS] {args.datasets}", flush=True)
    print(f"[ALLOW_PARTIAL] {args.allow_partial}", flush=True)
    print("=" * 96)

    rows: list[dict[str, Any]] = []
    hard_failures = 0

    for i, (_, group) in enumerate(run_groups, start=1):
        first = group.iloc[0]
        label = (
            f"{first['dataset']}/s{int(first['subtype'])}/"
            f"r{float(first['ratio'])}/seed{int(first['seed'])}"
        )
        try:
            result = build_one_run(
                root=root,
                group=group,
                allow_partial=args.allow_partial,
                resume=args.resume,
                archive_incompatible=args.archive_incompatible,
            )
        except Exception as exc:
            result = {
                "dataset": str(first["dataset"]),
                "subtype": int(first["subtype"]),
                "ratio": float(first["ratio"]),
                "seed": int(first["seed"]),
                "run_dir": str(first["run_dir"]),
                "status": "FAILED",
                "registered_rows": 0,
                "run_methods": 0,
                "na_methods": 0,
                "waiting_methods": 0,
                "reason": f"{type(exc).__name__}: {exc}",
            }

        rows.append(result)
        print(
            f"[{i}/{len(run_groups)}] {label} -> "
            f"{result['status']} rows={result['registered_rows']} "
            f"waiting={result['waiting_methods']} na={result['na_methods']}",
            flush=True,
        )

        if result["status"] in {
            "FAILED",
            "BLOCKED_STEP210_CONTRACT",
            "BLOCKED_STEP220_INCOMPLETE",
            "BLOCKED_MISSING_RUN_DIR",
            "BLOCKED_INCOMPATIBLE_EXISTING_REGISTRY",
        }:
            hard_failures += 1
            if args.fail_fast:
                break

    status_df = pd.DataFrame(rows)
    status_path = outdir / "fei_registry_execution_status.csv"
    status_df.to_csv(status_path, index=False)

    counts = (
        status_df["status"].value_counts(dropna=False).to_dict()
        if not status_df.empty
        else {}
    )

    waiting_count = int(
        status_df["status"].eq("WAITING_STEP220").sum()
    ) if not status_df.empty else 0
    pass_like = {
        "PASSED",
        "SKIPPED_COMPLETE",
    }
    completed_count = int(
        status_df["status"].isin(pass_like).sum()
    ) if not status_df.empty else 0

    if hard_failures:
        overall = "FAILED"
    elif waiting_count:
        overall = "PARTIAL_WAITING_STEP220"
    else:
        overall = "PASS"

    global_manifest = {
        "protocol": PROTOCOL,
        "created_at_utc": now_utc(),
        "status": overall,
        "root": str(root),
        "step210_dir": str(step210),
        "step210_execution_matrix": str(execution_path),
        "step210_execution_matrix_sha256": sha256_file(execution_path),
        "datasets": args.datasets,
        "allow_partial": bool(args.allow_partial),
        "resume": bool(args.resume),
        "run_count": int(len(run_groups)),
        "completed_registry_runs": completed_count,
        "waiting_step220_runs": waiting_count,
        "hard_failure_runs": hard_failures,
        "status_counts": {str(k): int(v) for k, v in counts.items()},
        "evaluation_labels_in_registry": False,
        "reference_evidence_map_read": False,
        "benchmark_n1_n1cf_read": False,
        "synthetic_truth_read": False,
        "structural_na_policy": (
            "PROPAGATE_NA_NO_RUN methods produce no registry edge rows; "
            "availability is retained in provenance."
        ),
        "partial_policy": (
            "No partial per-run registry is published. WAITING_STEP220 is "
            "scan-only until all RUN_FEI methods for that FEI run have passed."
        ),
    }
    write_json(global_manifest, outdir / "run_manifest.json")

    lines = [
        "# Step230 Multi-Cancer FEI Contaminated Registry",
        "",
        f"- Status: `{overall}`",
        f"- FEI runs inspected: `{len(run_groups)}`",
        f"- Complete registries: `{completed_count}`",
        f"- Waiting for Step220: `{waiting_count}`",
        f"- Hard failures: `{hard_failures}`",
        "- Partial per-run registry publication: `False`",
        "- FEI evaluation labels included: `False`",
        "- Structural N/A converted to zero: `False`",
        "",
        "## Status counts",
        "",
        "```json",
        json.dumps(counts, indent=2, ensure_ascii=False),
        "```",
        "",
        "## Next gate",
        "",
        (
            "Formal Step240 Graph Context may start for a FEI run only after "
            "that run's Step230 registry validation is PASSED."
        ),
        "",
    ]
    (outdir / "summary.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("=" * 96)
    print(f"[STEP230] status={overall}")
    print(f"[OUTPUT] {status_path}")
    print(f"[OUTPUT] {outdir / 'summary.md'}")
    print(f"[OUTPUT] {outdir / 'run_manifest.json'}")
    print(
        f"[COUNTS] complete={completed_count} "
        f"waiting={waiting_count} hard_failures={hard_failures}"
    )
    print("=" * 96)

    if hard_failures:
        raise RuntimeError(
            f"Step230 failed with {hard_failures} hard failure run(s); "
            f"inspect {status_path}"
        )
    if waiting_count and not args.allow_partial:
        raise RuntimeError(
            f"Step230 incomplete: {waiting_count} run(s) still waiting for "
            f"Step220; inspect {status_path}"
        )


if __name__ == "__main__":
    main()
