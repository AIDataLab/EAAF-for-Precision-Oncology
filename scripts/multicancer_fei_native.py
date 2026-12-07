#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from eaaf_release_paths import project_root, resolve_release_path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

PROTOCOL = "MULTICANCER_FEI_NATIVE_V1_9"

# Resume compatibility is based on frozen scientific inputs and validated
# outputs, not on an exact Step220 engineering patch version.  V1_2 is the
# first version that produced formal multi-cancer FEI Native units used here.
COMPATIBLE_RESUME_PROTOCOLS = {
    "MULTICANCER_FEI_NATIVE_V1_2",
    "MULTICANCER_FEI_NATIVE_V1_3",
    "MULTICANCER_FEI_NATIVE_V1_4",
    "MULTICANCER_FEI_NATIVE_V1_5",
    "MULTICANCER_FEI_NATIVE_V1_6",
    "MULTICANCER_FEI_NATIVE_V1_7",
    "MULTICANCER_FEI_NATIVE_V1_8",
    "MULTICANCER_FEI_NATIVE_V1_9",
}
DEFAULT_ROOT = project_root()
DEFAULT_STEP200 = DEFAULT_ROOT / "runs/multicancer_fei/200_fei_preflight_v1_1"
DEFAULT_STEP210 = DEFAULT_ROOT / "runs/multicancer_fei/210_fei_injection_plan_v1_2"
DEFAULT_OUT = DEFAULT_ROOT / "runs/multicancer_fei/220_fei_native_v1_9"
DEFAULT_TREE_PY = Path("/home/user/.conda/envs/tree_grn/bin/python3.10")
DEFAULT_GRNFORMER_REPO = resolve_release_path('/data/WJR/gesubnet_agent/external/GRNformer')
DEFAULT_REGDIFFUSION_REPO = resolve_release_path('/data/WJR/gesubnet_agent/external/RegDiffusion')
DEFAULT_GIRAFFE_REPO = resolve_release_path('/data/WJR/gesubnet_agent/external/giraffe')

METHODS = [
    "pearson", "spearman", "wgcna", "genie3", "grnboost2",
    "gesubnet", "dagma", "grnformer", "regdiffusion", "giraffe",
]
METHOD_INDEX = {m: i for i, m in enumerate(METHODS)}
TREE_METHODS = {"genie3", "grnboost2"}
DIRECTED = {m: m in {"genie3", "grnboost2", "dagma"} for m in METHODS}
FORBIDDEN_LABEL_COLS = {
    "is_injected", "injection_id", "injection_type", "replaced_baseline_identity",
    "baseline_absent_from_all_methods", "fei_label", "injection_label",
}
CORR_OFFSET = {"pearson": 0, "spearman": 500003}
TREE_OFFSET = {"genie3": 500003, "grnboost2": 0}
WGCNA_OFFSET = 700001
DAGMA_OFFSET = 110003


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def fmt_ratio(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else str(x).replace(".", "p")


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
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clean_gene(x: Any) -> str:
    s = str(x).strip().upper()
    return "" if s in {"", "NAN", "NONE", "<NA>"} else s


def canonical_pair(a: Any, b: Any) -> str:
    x, y = sorted((clean_gene(a), clean_gene(b)))
    if not x or not y or x == y:
        raise ValueError(f"Invalid pair: {a},{b}")
    return f"{x}__PAIR__{y}"


def directed_pair(a: Any, b: Any) -> str:
    x, y = clean_gene(a), clean_gene(b)
    if not x or not y or x == y:
        raise ValueError(f"Invalid directed pair: {a},{b}")
    return f"{x}__TO__{y}"


def endpoint_columns(df: pd.DataFrame, directed: bool) -> tuple[pd.Series, pd.Series]:
    """
    Recover endpoint columns only when every row is actually populated.

    Step210 preserves some historical schema columns in blind candidate tables.
    For Tree-GRN those legacy regulator/target columns can exist while containing
    nulls, whereas normalized forced endpoints live in gene_a/gene_b.  The v1.2
    resolver checked column existence only, so it selected an empty legacy pair
    and later produced directed_pair(None, None).

    This mirrors Step210's endpoint normalization semantics: prefer the method-
    native schema when fully valid, otherwise fall through to the next complete
    endpoint representation.
    """
    pairs = (
        [
            ("regulator", "target"),
            ("source", "target"),
            ("gene_a", "gene_b"),
            ("base_source", "base_target"),
        ]
        if directed
        else [
            ("gene_a", "gene_b"),
            ("gene_low", "gene_high"),
            ("source", "target"),
            ("regulator", "target"),
        ]
    )

    for a, b in pairs:
        if a not in df.columns or b not in df.columns:
            continue
        sa = df[a].astype("string")
        sb = df[b].astype("string")
        valid = (
            sa.notna()
            & sb.notna()
            & sa.str.strip().ne("")
            & sb.str.strip().ne("")
            & ~sa.str.strip().str.upper().isin({"NAN", "NONE", "<NA>"})
            & ~sb.str.strip().str.upper().isin({"NAN", "NONE", "<NA>"})
        )
        if int(valid.sum()) == len(df):
            return sa.astype(str), sb.astype(str)

    if directed and "edge_key" in df.columns:
        v = df["edge_key"].astype("string")
        valid = (
            v.notna()
            & v.str.contains("__TO__", regex=False, na=False)
        )
        if int(valid.sum()) == len(df):
            z = v.astype(str).str.split("__TO__", n=1, expand=True)
            za = z[0].astype("string")
            zb = z[1].astype("string")
            good = (
                za.notna()
                & zb.notna()
                & za.str.strip().ne("")
                & zb.str.strip().ne("")
            )
            if int(good.sum()) == len(df):
                return za.astype(str), zb.astype(str)

    key = (
        "skeleton_key"
        if "skeleton_key" in df.columns
        else "skeleton_edge_key"
        if "skeleton_edge_key" in df.columns
        else None
    )
    if not directed and key:
        aa, bb = [], []
        for s in df[key].astype(str):
            if "__PAIR__" in s:
                a, b = s.split("__PAIR__", 1)
            elif "--" in s:
                a, b = s.split("--", 1)
            elif "__UNDIRECTED__" in s:
                a, b = s.split("__UNDIRECTED__", 1)
            else:
                raise ValueError(f"Cannot parse skeleton: {s}")
            aa.append(a)
            bb.append(b)
        return pd.Series(aa, index=df.index), pd.Series(bb, index=df.index)

    raise KeyError(
        "Cannot recover complete endpoints. "
        f"directed={directed}; columns={list(df.columns)}"
    )


def identities(df: pd.DataFrame, method: str) -> pd.Series:
    a, b = endpoint_columns(df, DIRECTED[method])
    fn = directed_pair if DIRECTED[method] else canonical_pair
    return pd.Series([fn(x, y) for x, y in zip(a, b)], index=df.index)




def float_or_nan(v: Any) -> float:
    try:
        return float(v) if pd.notna(v) else float("nan")
    except Exception:
        return float("nan")

def normalize_nested(v: Any) -> Any:
    if isinstance(v, np.generic): return v.item()
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, dict): return {str(k): normalize_nested(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)): return [normalize_nested(x) for x in v]
    return v


def add_metrics(value: Any, extra: dict[str, Any]) -> dict[str, Any]:
    if isinstance(value, dict): payload = dict(value)
    elif isinstance(value, str):
        try:
            q = json.loads(value); payload = q if isinstance(q, dict) else {"legacy_value": q}
        except Exception: payload = {"legacy_value": value}
    elif value is None: payload = {}
    else:
        try: payload = {} if pd.isna(value) else {"legacy_value": normalize_nested(value)}
        except Exception: payload = {"legacy_value": normalize_nested(value)}
    payload.update(normalize_nested(extra))
    return payload


def sanitize(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if out[c].dtype != object: continue
        vals = out[c].dropna()
        if vals.empty: continue
        if vals.map(lambda x: isinstance(x, (dict, list, tuple, set, np.ndarray))).any():
            out[c] = out[c].map(lambda x: json.dumps(normalize_nested(x), ensure_ascii=False, sort_keys=True, default=str) if isinstance(x, (dict, list, tuple, set, np.ndarray)) else x)
    return out


def recursive_paths(obj: Any, hint: str = "") -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    if isinstance(obj, dict):
        for k, v in obj.items(): out += recursive_paths(v, f"{hint}.{k}" if hint else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj): out += recursive_paths(v, f"{hint}[{i}]")
    elif isinstance(obj, str) and obj.startswith("/"):
        try:
            p = Path(obj).expanduser().resolve()
            if p.exists(): out.append((hint, p))
        except Exception: pass
    return out


def find_manifest_path(manifest: dict[str, Any], key_hints: Iterable[str] = (), filenames: Iterable[str] = (), suffixes: Iterable[str] = (), required: bool = True) -> Optional[Path]:
    kh = tuple(x.lower() for x in key_hints); fn = tuple(filenames); sf = tuple(x.lower() for x in suffixes)
    scored = []
    for hint, p in recursive_paths(manifest):
        if not p.is_file(): continue
        score = 0; hl = hint.lower()
        if kh and any(x in hl for x in kh): score += 10
        if fn and p.name in fn: score += 20
        if sf and p.suffix.lower() in sf: score += 1
        if (kh or fn or sf) and score == 0: continue
        scored.append((score, p))
    if not scored:
        if required: raise FileNotFoundError(f"No manifest path matched {kh} {fn}")
        return None
    scored.sort(key=lambda x: (-x[0], len(str(x[1])), str(x[1])))
    best = scored[0][0]; top = list(dict.fromkeys(p for s, p in scored if s == best))
    if len(top) == 1: return top[0]
    hashes = {}
    for p in top:
        try: hashes.setdefault(sha256_file(p), []).append(p)
        except Exception: pass
    if len(hashes) == 1 and hashes: return top[0]
    if required: raise RuntimeError("Ambiguous manifest paths: " + "; ".join(map(str, top[:10])))
    return None


def find_manifest_dict(manifest: dict[str, Any], key: str) -> Optional[dict[str, Any]]:
    found = []
    def walk(x: Any):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == key and isinstance(v, dict): found.append(v)
                walk(v)
        elif isinstance(x, list):
            for v in x: walk(v)
    walk(manifest)
    if not found: return None
    enc = {json.dumps(v, sort_keys=True, default=str) for v in found}
    return dict(found[0]) if len(enc) == 1 or len(found) == 1 else None


def argparse_default(script: Path, flag: str) -> Any:
    tree = ast.parse(script.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr != "add_argument": continue
        flags = []
        for a in node.args:
            try: v = ast.literal_eval(a)
            except Exception: continue
            if isinstance(v, str): flags.append(v)
        if flag not in flags: continue
        for kw in node.keywords:
            if kw.arg == "default":
                try: return ast.literal_eval(kw.value)
                except Exception: return None
    return None


def read_pair(directory: Path, stem: str) -> tuple[pd.DataFrame, Path]:
    p, c = directory / f"{stem}.parquet", directory / f"{stem}.csv"
    if p.is_file(): return pd.read_parquet(p), p
    if c.is_file(): return pd.read_csv(c, low_memory=False), c
    raise FileNotFoundError(f"Missing {p} / {c}")


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_dir() and not dst.is_symlink(): shutil.rmtree(dst)
        else: dst.unlink()
    try: dst.symlink_to(src.resolve(), target_is_directory=src.is_dir())
    except Exception:
        shutil.copytree(src, dst) if src.is_dir() else shutil.copy2(src, dst)


def load_expression_labels(expr_path: Path, labels_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    e = pd.read_csv(expr_path)
    if "sample_id" not in e.columns: e = e.rename(columns={str(e.columns[0]): "sample_id"})
    l = pd.read_csv(labels_path)
    if not {"sample_id", "subtype"}.issubset(l.columns): raise ValueError("labels need sample_id/subtype")
    ei, li = e["sample_id"].astype(str), l["sample_id"].astype(str)
    if ei.duplicated().any() or li.duplicated().any(): raise ValueError("Duplicate sample IDs")
    if ei.tolist() != li.tolist(): raise ValueError("Expression/label sample order differs; silent realignment forbidden")
    x = e.drop(columns=["sample_id"]).apply(pd.to_numeric, errors="coerce")
    if x.isna().any().any() or not np.isfinite(x.to_numpy(float)).all(): raise ValueError("Non-numeric/non-finite expression")
    x.index = ei; l = l.copy(); l["subtype"] = pd.to_numeric(l["subtype"], errors="raise").astype(int)
    return x, l


def subtype_expression(ds: dict[str, Any], subtype: int) -> pd.DataFrame:
    x, l = load_expression_labels(Path(ds["expression_path"]), Path(ds["labels_path"]))
    out = x.loc[l["subtype"].eq(subtype).to_numpy()].reset_index(drop=True)
    if out.empty: raise RuntimeError(f"Subtype {subtype} has zero samples")
    return out


def load_contracts(step200: Path, step210: Path):
    c = read_json(step200 / "fei_resolved_contract.json")
    m = read_json(step210 / "run_manifest.json")
    e = pd.read_csv(step210 / "fei_plan_execution_matrix.csv")
    p = pd.read_csv(step210 / "fei_plan_artifact_provenance.csv")
    if c.get("status") != "PASS": raise RuntimeError("Step200 not PASS")
    if m.get("status") != "PASS": raise RuntimeError("Step210 not PASS")
    if (e["planned_action"].astype(str) == "BLOCKED").any(): raise RuntimeError("Step210 still has BLOCKED units")
    return c, m, e, p


def ds_contract(contract: dict[str, Any], dataset: str) -> dict[str, Any]:
    out = contract["datasets"].get(dataset.upper())
    if not out: raise KeyError(dataset)
    return out


def clean_method_dir(ds: dict[str, Any], method: str) -> Path:
    return Path(ds["clean_root"]).resolve() / "01_native_audit" / method


def clean_manifest(ds: dict[str, Any], method: str) -> dict[str, Any]:
    p = clean_method_dir(ds, method) / "run_manifest.json"
    if not p.is_file(): raise FileNotFoundError(p)
    return read_json(p)


def clean_audited(ds: dict[str, Any], method: str) -> Path:
    p = clean_method_dir(ds, method) / "audited_edges.parquet"
    if not p.is_file(): raise FileNotFoundError(p)
    return p


def provenance_row(prov: pd.DataFrame, dataset: str, subtype: int, method: str) -> pd.Series:
    q = prov[(prov["dataset"].astype(str).str.upper() == dataset.upper()) & (pd.to_numeric(prov["subtype"], errors="coerce") == subtype) & (prov["method"].astype(str).str.lower() == method)]
    if len(q) != 1: raise RuntimeError(f"Expected one provenance row {dataset}/s{subtype}/{method}, got {len(q)}")
    return q.iloc[0]


def artifact_root(prov: pd.DataFrame, dataset: str, subtype: int, method: str) -> Path:
    r = provenance_row(prov, dataset, subtype, method); raw = r.get("artifact_path")
    if pd.isna(raw) or not str(raw).strip(): raise FileNotFoundError(f"No artifact_path for {dataset}/s{subtype}/{method}")
    p = Path(str(raw)).resolve()
    if not p.is_file(): raise FileNotFoundError(p)
    return p.parent.parent if p.parent.name == f"subtype_{subtype}" else p.parent


def load_blind(run: Path, method: str, subtype: int) -> pd.DataFrame:
    p = run / "candidate_tables_blind" / f"{method}.parquet"
    if not p.is_file(): raise FileNotFoundError(p)
    d = pd.read_parquet(p).copy(); leaked = FORBIDDEN_LABEL_COLS.intersection(d.columns)
    if leaked: raise RuntimeError(f"Blind table label leak: {sorted(leaked)}")
    if "subtype" in d.columns: d = d[pd.to_numeric(d["subtype"], errors="raise").astype(int).eq(subtype)].copy()
    if d.empty: raise RuntimeError(f"Empty blind table {method}")
    return d.reset_index(drop=True)


def method_out(run: Path, method: str) -> Path:
    p = run / "01_native_audit" / method; p.mkdir(parents=True, exist_ok=True); return p


def run_cache(run: Path, method: str) -> Path:
    p = run / "cache" / "01_native_audit" / method; p.mkdir(parents=True, exist_ok=True); return p


def shared_cache(ds: dict[str, Any], method: str, seed: int, subtype: int) -> Path:
    p = Path(ds["fei_root"]).resolve() / "_shared_native_cache" / method / f"seed{seed}" / f"subtype_{subtype}"
    p.mkdir(parents=True, exist_ok=True); return p


def augment_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "method_specific_metrics" in out.columns:
        out["method_specific_metrics"] = [add_metrics(v, {"false_edge_injection_candidate_mode": "FORCED_POST_CANDIDATE_REPLACEMENT", "injection_label_hidden_during_audit": True, "reference_evidence_map_read": False}) for v in out["method_specific_metrics"]]
    return out


def finalize_output(audited: pd.DataFrame, *, run: Path, ds: dict[str, Any], dataset: str, method: str, subtype: int, ratio: float, seed: int, extra: Optional[dict[str, Any]] = None, notes: Optional[list[str]] = None) -> dict[str, Any]:
    """Write audited output first; only afterward read labeled plan for validation."""
    out = method_out(run, method); aud = sanitize(augment_metrics(audited)); ap = out / "audited_edges.parquet"
    aud.to_parquet(ap, index=False)
    # Summary and manifest are also created before post-hoc label access.
    counts = aud["native_status"].astype(str).value_counts().to_dict() if "native_status" in aud.columns else {}
    summary = [f"# Step220 FEI Native Audit — {method}", "", f"- Dataset: `{dataset}`", f"- Subtype: `{subtype}`", f"- Ratio: `{ratio}%`", f"- Seed: `{seed}`", f"- Rows: `{len(aud)}`", "- Injection labels visible to Native Audit: `False`", "- Reference Evidence Map read: `False`", "- Benchmark/N1/N1-CF read: `False`", "- Synthetic Truth read: `False`", "", "## Native status", "", "```json", json.dumps(counts, indent=2), "```", ""]
    if notes: summary += ["## Notes", ""] + [f"- {x}" for x in notes] + [""]
    (out / "summary.md").write_text("\n".join(summary), encoding="utf-8")
    blindp = run / "candidate_tables_blind" / f"{method}.parquet"
    manp = clean_method_dir(ds, method) / "run_manifest.json"
    manifest = {"protocol": PROTOCOL, "created_at_utc": now_utc(), "dataset": dataset, "method": method, "subtype": subtype, "ratio_pct": ratio, "seed": seed, "fei_extension": {"protocol": PROTOCOL, "input_blind_candidates": str(blindp), "input_blind_sha256": sha256_file(blindp), "clean_method_manifest": str(manp), "clean_method_manifest_sha256": sha256_file(manp), "output_sha256": sha256_file(ap), "injection_labels_hidden_during_audit": True, "labels_read_only_after_native_audit": True, "reference_evidence_map_read": False, "benchmark_n1_n1cf_read": False, "synthetic_truth_read": False, "interpretation_boundary": "Controlled method-admissible noncandidate perturbation; not biologically proven false.", **(extra or {})}}
    write_json(manifest, out / "run_manifest.json")
    # Post-hoc only: label file is opened after the Native result is frozen on disk.
    lp = run / "candidate_tables_labeled" / f"{method}.parquet"
    errors = []
    if not lp.is_file(): errors.append(f"Missing labeled plan: {lp}")
    else:
        lab = pd.read_parquet(lp); aid = identities(aud, method); bid = identities(pd.read_parquet(blindp), method); lid = identities(lab, method)
        if len(aud) != len(bid): errors.append(f"audited_rows={len(aud)} blind_rows={len(bid)}")
        if set(aid) != set(bid): errors.append("Audited/blind identity mismatch")
        if aid.duplicated().any(): errors.append("Duplicate audited identity")
        if FORBIDDEN_LABEL_COLS.intersection(aud.columns): errors.append("FEI label leaked into audited output")
        if "is_injected" not in lab.columns: errors.append("Labeled plan lacks is_injected")
        else:
            injected = set(lid[lab["is_injected"].astype(bool)])
            captured = len(injected & set(aid))
            if captured != len(injected): errors.append(f"Injected capture {captured}/{len(injected)}")
    report = {"status": "PASSED" if not errors else "FAILED", "protocol": PROTOCOL, "dataset": dataset, "method": method, "subtype": subtype, "ratio": ratio, "seed": seed, "audited_rows": len(aud), "status_counts": counts, "audited_sha256": sha256_file(ap), "blind_sha256": sha256_file(blindp), "labeled_sha256_posthoc_only": sha256_file(lp) if lp.is_file() else None, "labels_read_only_after_native_audit": True, "errors": errors}
    write_json(report, out / "validation_report.json")
    if errors: raise RuntimeError(f"Post-hoc validation failed: {errors}")
    return report


def completed(run: Path, method: str, ds: Optional[dict[str, Any]] = None) -> bool:
    """
    Verify whether an existing unit is scientifically reusable.

    Resume compatibility intentionally does NOT require the exact current
    Step220 engineering patch version.  Instead it requires:
      - a previously PASSED post-hoc validation;
      - a known-compatible Step220 protocol generation;
      - exactly the same blind candidate table bytes;
      - exactly the same audited_edges bytes recorded by both manifest/report;
      - exactly the same clean method manifest bytes, when dataset contract is
        available;
      - no evidence-firewall semantic regression.

    This allows V1_2/V1_3 results to survive engineering-only fixes in V1_4,
    while still forcing recomputation if any scientific input changed.
    """
    out = run / "01_native_audit" / method
    aud = out / "audited_edges.parquet"
    summary = out / "summary.md"
    manp = out / "run_manifest.json"
    valp = out / "validation_report.json"
    req = [aud, summary, manp, valp]
    if not all(p.is_file() for p in req):
        return False

    try:
        v = read_json(valp)
        m = read_json(manp)
        fei = m.get("fei_extension", {})
        blind = run / "candidate_tables_blind" / f"{method}.parquet"

        protocol = str(fei.get("protocol", m.get("protocol", "")))
        if protocol not in COMPATIBLE_RESUME_PROTOCOLS:
            return False
        if v.get("status") != "PASSED":
            return False
        if not blind.is_file():
            return False

        blind_sha = sha256_file(blind)
        aud_sha = sha256_file(aud)

        # Frozen candidate input and frozen Native output must match the hashes
        # recorded when the old unit was finalized.
        if fei.get("input_blind_sha256") != blind_sha:
            return False
        if fei.get("output_sha256") != aud_sha:
            return False

        # Validation report must independently agree with those same bytes.
        if v.get("blind_sha256") not in (None, blind_sha):
            return False
        if v.get("audited_sha256") not in (None, aud_sha):
            return False

        # Preserve the evidence firewall used by Step220.
        if fei.get("injection_labels_hidden_during_audit") is not True:
            return False
        if fei.get("reference_evidence_map_read") is not False:
            return False
        if fei.get("benchmark_n1_n1cf_read") is not False:
            return False
        if fei.get("synthetic_truth_read") is not False:
            return False

        # If the clean dataset contract is available, also ensure that the
        # frozen clean Native baseline manifest has not changed since this unit.
        if ds is not None:
            current_clean = clean_method_dir(ds, method) / "run_manifest.json"
            if not current_clean.is_file():
                return False
            recorded_clean_sha = fei.get("clean_method_manifest_sha256")
            if recorded_clean_sha and recorded_clean_sha != sha256_file(current_clean):
                return False

        # DAGMA-specific scientific completion gate.  Older Step220 patches
        # could write PASSED output even when every reconstruction failed.
        if method == "dagma":
            d = pd.read_parquet(aud)
            if "base_edge_score" not in d.columns:
                return False
            base_score = pd.to_numeric(d["base_edge_score"], errors="coerce")
            baseline_present = base_score.notna() & base_score.ne(0.0)
            if int(baseline_present.sum()) <= 0:
                return False

            for col in (
                "selection_rate",
                "score_stability",
                "rank_stability",
                "sign_direction_consistency",
                "sample_removal_retention",
            ):
                if col not in d.columns:
                    return False
                values = pd.to_numeric(
                    d.loc[baseline_present, col], errors="coerce"
                )
                if int(np.isfinite(values).sum()) != int(baseline_present.sum()):
                    return False

            if "reconstruction_success_gate" in fei:
                gate = fei["reconstruction_success_gate"]
                if not isinstance(gate, dict) or gate.get("passed") is not True:
                    return False

        return True
    except Exception:
        return False


def archive_incompatible(run: Path, method: str) -> None:
    out = run / "01_native_audit" / method
    if out.exists() and any(out.iterdir()):
        dst = run / "_step220_previous_outputs" / f"{method}_{stamp()}"; dst.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(out), str(dst)); print(f"[ARCHIVE] {out} -> {dst}", flush=True)


class Heartbeat:
    def __init__(self, label: str, interval: float = 60.0): self.label, self.interval, self.stop_evt, self.thread = label, interval, threading.Event(), None
    def start(self):
        started = time.time()
        def loop():
            while not self.stop_evt.wait(self.interval): print(f"[HEARTBEAT] {self.label} elapsed={(time.time()-started)/60:.1f}min pid={os.getpid()}", flush=True)
        self.thread = threading.Thread(target=loop, daemon=True); self.thread.start(); return self
    def stop(self):
        self.stop_evt.set()
        if self.thread: self.thread.join(timeout=2)

# Base6 methods

def run_correlation(args, ds, run, dataset, method, subtype, ratio, seed):
    root = args.root.resolve()
    if str(root) not in sys.path: sys.path.insert(0, str(root))
    from adapters.base import AuditContext
    from adapters.correlation import CorrelationAuditConfig, CorrelationNativeAuditAdapter

    manifest = clean_manifest(ds, method); meta = manifest.get("metadata", {}) if isinstance(manifest.get("metadata", {}), dict) else {}
    cfg_payload = meta.get("config") if isinstance(meta.get("config"), dict) else find_manifest_dict(manifest, "config") or {}
    try: cfg = CorrelationAuditConfig(**cfg_payload)
    except TypeError: cfg = CorrelationAuditConfig()
    cfg.validate(); X = subtype_expression(ds, subtype)
    ctx = AuditContext(run_id=run.name, dataset=dataset, subtype=subtype, output_dir=method_out(run, method), cache_dir=run_cache(run, method), random_seed=int(seed)+subtype*10007+CORR_OFFSET[method], bootstrap_repeats=cfg.bootstrap_repeats, delete_repeats=cfg.delete_repeats, delete_fraction=cfg.delete_fraction, extra_config={**cfg.to_dict(), "false_edge_injection": True, "labels_hidden": True, "reference_blind": True})
    adapter = CorrelationNativeAuditAdapter(method, cfg); adapter.validate_inputs(X, labels=None, context=ctx); artifact = adapter.build_network(X, ctx)
    full = artifact.network_object["all_edges"].copy(); full["_identity"] = identities(full, method)
    if full["_identity"].duplicated().any(): raise RuntimeError(f"{method} complete network duplicate identities")
    lookup = {str(r["_identity"]): r for _, r in full.iterrows()}
    blind = load_blind(run, method, subtype); bids = identities(blind, method); rows, slots = [], {}
    for pos, ident in enumerate(bids.astype(str)):
        if ident not in lookup: raise KeyError(f"{method} blind pair absent from complete network: {ident}")
        r = lookup[ident].to_dict(); r.pop("_identity", None); rows.append(r); slots[ident] = int(pd.to_numeric(blind.iloc[pos]["candidate_rank"], errors="raise"))
    candidates = pd.DataFrame(rows); audited = adapter.audit_candidates(X, artifact, candidates, ctx); aids = identities(audited, method)
    if "method_specific_metrics" in audited.columns:
        audited["method_specific_metrics"] = [add_metrics(m, {"forced_candidate_slot": slots[str(i)], "baseline_complete_network_rank": int(rank)}) for m, i, rank in zip(audited["method_specific_metrics"], aids, pd.to_numeric(audited["candidate_rank"], errors="raise"))]
    return finalize_output(audited, run=run, ds=ds, dataset=dataset, method=method, subtype=subtype, ratio=ratio, seed=seed, extra={"native_adapter": "CorrelationNativeAuditAdapter", "clean_config": cfg.to_dict()}, notes=["Each blind edge is rematched to the complete subtype correlation network; actual score/rank are recomputed and no replaced-edge score is copied."])


def _wgcna_paths(manifest: dict[str, Any], prov_row: pd.Series) -> tuple[Path, Path, Path]:
    inv = None
    raw = prov_row.get("inventory_path")
    if pd.notna(raw) and str(raw).strip():
        p = Path(str(raw)).resolve()
        if p.is_file(): inv = p
    if inv is None: inv = find_manifest_path(manifest, key_hints=("network_inventory",), filenames=("wgcna_network_inventory.parquet",))
    sel = find_manifest_path(manifest, key_hints=("candidate_selection",), filenames=("wgcna_candidate_selection.json",), required=False)
    power = find_manifest_path(manifest, key_hints=("frozen_power", "selected_power"), filenames=("wgcna_stability_selected_power.json",), required=False)
    roots = {p.parent for _, p in recursive_paths(manifest)} | {inv.parent}
    if sel is None:
        hits = list(dict.fromkeys(p.resolve() for r in roots if r.exists() for p in r.rglob("wgcna_candidate_selection.json") if p.is_file()))
        if len(hits) == 1: sel = hits[0]
    if power is None:
        hits = []
        for r in roots:
            if not r.exists(): continue
            for pat in ("wgcna_stability_selected_power.json", "wgcna_stability_selected_power_frozen*.json"):
                hits += [p.resolve() for p in r.rglob(pat) if p.is_file()]
        hits = list(dict.fromkeys(hits))
        if len(hits) == 1: power = hits[0]
    if sel is None or power is None: raise RuntimeError(f"Cannot resolve WGCNA frozen manifests: selection={sel}, power={power}")
    return inv, sel, power


def _gene_metric(gm: Any, gene: str, field: str) -> float:
    try: d = gm if isinstance(gm, pd.DataFrame) else pd.DataFrame(gm)
    except Exception: return float("nan")
    if d.empty or field not in d.columns: return float("nan")
    gc = next((c for c in ("gene", "gene_name", "symbol", "Gene", "GeneSymbol") if c in d.columns), None)
    if gc is None: return float("nan")
    q = d[d[gc].astype(str).str.upper().eq(clean_gene(gene))]
    if q.empty: return float("nan")
    v = pd.to_numeric(q.iloc[0][field], errors="coerce"); return float(v) if pd.notna(v) else float("nan")


def run_wgcna(args, ds, prov, run, dataset, subtype, ratio, seed):
    root = args.root.resolve()
    if str(root) not in sys.path: sys.path.insert(0, str(root))
    from adapters.base import AuditContext
    from adapters.wgcna import WGCNANativeAuditAdapter, WGCNANativeAuditConfig
    from core.wgcna_candidates import WGCNACandidateConfig
    from core.wgcna_python import WGCNABuildConfig

    manifest = clean_manifest(ds, "wgcna"); prow = provenance_row(prov, dataset, subtype, "wgcna"); invp, selp, powerp = _wgcna_paths(manifest, prow)
    runner = load_module(root / "scripts/wgcna_native_audit.py", f"step220_wgcna_{dataset}_{subtype}")
    inv = pd.read_parquet(invp); q = inv[pd.to_numeric(inv["subtype"], errors="raise").astype(int).eq(subtype)]
    if len(q) != 1: raise RuntimeError(f"WGCNA inventory row count {len(q)} for subtype {subtype}")
    assetp = Path(str(q.iloc[0]["network_asset_path"])).resolve(); source = runner.load_source_asset(assetp)
    blind = load_blind(run, "wgcna", subtype); a, b = endpoint_columns(blind, False)
    genes = [str(x) for x in source["gene_names"]]; idx = {clean_gene(g): i for i, g in enumerate(genes)}; labels = np.asarray(source["module_labels"], int); tom=np.asarray(source["tom"],float); adj=np.asarray(source["adjacency"],float); corr=np.asarray(source["correlation"],float); gm=source.get("gene_metrics", pd.DataFrame()); selected_power=int(source["selected_power"])
    rows=[]
    for pos,(ga0,gb0) in enumerate(zip(a,b)):
        ga,gb=sorted((clean_gene(ga0),clean_gene(gb0)))
        if ga not in idx or gb not in idx: raise KeyError(f"WGCNA blind genes absent from asset: {ga},{gb}")
        ia,ib=idx[ga],idx[gb]; ma,mb=int(labels[ia]),int(labels[ib]); same=ma==mb and ma>0; module=ma if same else 0
        if same:
            ii=np.where(labels==module)[0]; vals=tom[np.ix_(ii,ii)][np.triu_indices(len(ii),k=1)]; pct=float(np.mean(vals<=tom[ia,ib])) if len(vals) else 0.0; msize=len(ii); reason="FORCED_WITHIN_MODULE_CANDIDATE_OR_NONCANDIDATE"
        else: pct=0.0; msize=0; reason="FORCED_CROSS_MODULE_OR_GREY_NONCANDIDATE"
        slot=int(pd.to_numeric(blind.iloc[pos]["candidate_rank"], errors="raise"))
        rows.append({"dataset":dataset,"subtype":subtype,"gene_a":ga,"gene_b":gb,"edge_key":f"{ga}--{gb}","candidate_rank":slot,"module_id":module,"module_size":msize,"tom":float(tom[ia,ib]),"adjacency":float(adj[ia,ib]),"correlation":float(corr[ia,ib]),"module_tom_percentile":pct,"gene_a_kME":_gene_metric(gm,ga,"kME"),"gene_b_kME":_gene_metric(gm,gb,"kME"),"gene_a_kWithin":_gene_metric(gm,ga,"kWithin"),"gene_b_kWithin":_gene_metric(gm,gb,"kWithin"),"selection_reason":reason,"selected_power":selected_power})
    candidates=pd.DataFrame(rows).sort_values(["candidate_rank","edge_key"],kind="mergesort").reset_index(drop=True)
    selection=read_json(selp); power=read_json(powerp); frozen=int(power.get("selected_power",power.get("global_power",selected_power)))
    bp=dict(power.get("build_config",{})); meta=manifest.get("metadata",{}) if isinstance(manifest.get("metadata",{}),dict) else {}
    if not bp and isinstance(meta.get("build_config"),dict): bp=dict(meta["build_config"])
    if not bp: raise RuntimeError("Cannot recover WGCNA build_config")
    bp["powers"]=tuple(int(x) for x in bp.get("powers",[frozen])); bp["power_mode"]="fixed"; bp["fixed_power"]=frozen; bcfg=WGCNABuildConfig(**bp); bcfg.validate()
    cp=dict(selection.get("config",{})); ccfg=WGCNACandidateConfig(**cp); ccfg.validate()
    ap=meta.get("audit_config") if isinstance(meta.get("audit_config"),dict) else find_manifest_dict(manifest,"audit_config")
    try: acfg=WGCNANativeAuditConfig(**ap) if ap else None
    except TypeError: acfg=None
    if acfg is None: acfg=WGCNANativeAuditConfig(bootstrap_repeats=100, delete_repeats=30, delete_fraction=0.2, min_success_rate=0.9, min_aligned_gene_fraction=0.95, small_subtype_threshold=30)
    acfg.validate(); X=subtype_expression(ds,subtype)
    # Case-insensitive alignment but retain asset-native column spelling/order.
    cmap={clean_gene(c):c for c in X.columns}; missing=[g for g in genes if clean_gene(g) not in cmap]
    if missing: raise RuntimeError(f"WGCNA asset genes absent from formal expression: {missing[:20]}")
    X=X.loc[:,[cmap[clean_gene(g)] for g in genes]].copy(); X.columns=genes
    ctx=AuditContext(run_id=run.name,dataset=dataset,subtype=subtype,output_dir=method_out(run,"wgcna"),cache_dir=run_cache(run,"wgcna"),random_seed=int(seed)+subtype*10007+WGCNA_OFFSET,bootstrap_repeats=acfg.bootstrap_repeats,delete_repeats=acfg.delete_repeats,delete_fraction=acfg.delete_fraction,extra_config={"frozen_power":frozen,"false_edge_injection":True,"labels_hidden":True,"reference_blind":True})
    adapter=WGCNANativeAuditAdapter(source_asset=source,candidate_table=candidates,build_config=bcfg,candidate_config=ccfg,audit_config=acfg); adapter.validate_inputs(X,labels=None,context=ctx); artifact=adapter.build_network(X,ctx); extracted=adapter.extract_candidates(artifact,ctx); audited=adapter.audit_candidates(X,artifact,extracted,ctx)
    return finalize_output(audited,run=run,ds=ds,dataset=dataset,method="wgcna",subtype=subtype,ratio=ratio,seed=seed,extra={"source_asset":str(assetp),"source_asset_sha256":sha256_file(assetp),"network_inventory":str(invp),"candidate_selection_manifest":str(selp),"frozen_power_manifest":str(powerp),"frozen_power":frozen},notes=["Every blind WGCNA edge receives its actual source-network TOM/adjacency/correlation/module state; bootstrap/deletion rebuild the complete fixed-power network."])


def prepare_tree_baseline(root: Path, dataset: str, method: str, subtype: int, run: Path) -> tuple[Path, dict[str, Any]]:
    src=root/"network_assets"/dataset/method/f"subtype_{subtype}"/"final"
    network,npth=read_pair(src,"full_directed_network"); original,opath=read_pair(src,"candidate_edges_per_target")
    required={"regulator","target","importance_raw","importance_target_normalized","rank_within_target"}; missing=required-set(network.columns)
    if missing: raise RuntimeError(f"Tree full network missing {sorted(missing)}")
    network=network.copy(); network["_identity"]=[directed_pair(a,b) for a,b in zip(network["regulator"],network["target"])]
    if network["_identity"].duplicated().any(): raise RuntimeError("Tree full-network duplicates")
    lookup={str(r["_identity"]):r for _,r in network.iterrows()}; blind=load_blind(run,method,subtype); a,b=endpoint_columns(blind,True)
    dstroot=run/"native_inputs"/"tree_grn"; dst=dstroot/method/f"subtype_{subtype}"/"final"; dst.mkdir(parents=True,exist_ok=True)
    for p in src.iterdir():
        if not p.name.startswith("candidate_edges_per_target."): link_or_copy(p,dst/p.name)
    rows=[]
    for pos,(reg,target) in enumerate(zip(a,b)):
        ident=directed_pair(reg,target)
        if ident not in lookup: raise KeyError(f"{method} blind edge absent from full network: {ident}")
        r=lookup[ident].to_dict(); r.pop("_identity",None); natural=int(pd.to_numeric(r["rank_within_target"],errors="raise"))
        if "slot_rank_within_target" not in blind.columns or pd.isna(blind.iloc[pos]["slot_rank_within_target"]): raise RuntimeError(f"{method} blind table lacks slot_rank_within_target")
        slot=int(pd.to_numeric(blind.iloc[pos]["slot_rank_within_target"],errors="raise")); r["native_full_rank_within_target"]=natural; r["rank_within_target"]=slot; r["forced_candidate_slot"]=int(pd.to_numeric(blind.iloc[pos]["candidate_rank"],errors="raise")); r["edge_key"]=ident; rows.append(r)
    cand=pd.DataFrame(rows).sort_values(["target","rank_within_target","regulator"],kind="mergesort").reset_index(drop=True)
    before=original.groupby("target").size().sort_index(); after=cand.groupby("target").size().sort_index()
    if not before.equals(after): raise RuntimeError(f"{method} target-local candidate counts changed")
    cand.to_parquet(dst/"candidate_edges_per_target.parquet",index=False); cand.to_csv(dst/"candidate_edges_per_target.csv",index=False)
    return dstroot,{"source_full_network":str(npth),"source_full_network_sha256":sha256_file(npth),"source_candidate_table":str(opath),"candidate_per_target":int(before.iloc[0]),"target_count":len(before)}


def run_tree(args, ds, run, dataset, method, subtype, ratio, seed):
    root=args.root.resolve()
    if str(root) not in sys.path: sys.path.insert(0,str(root))
    from adapters.base import AuditContext
    from adapters.tree_grn_unified import TreeGRNAuditConfig, TreeGRNNativeAuditAdapter
    broot,bmeta=prepare_tree_baseline(root,dataset,method,subtype,run); manifest=clean_manifest(ds,method); par=manifest.get("parameters",{}) if isinstance(manifest.get("parameters",{}),dict) else find_manifest_dict(manifest,"parameters") or {}; cpt=int(par.get("candidate_per_target",bmeta["candidate_per_target"]))
    cfg=TreeGRNAuditConfig(baseline_root=str(broot),candidate_per_target=cpt,bootstrap_repeats=int(par.get("bootstrap_repeats",10)),algorithm_seed_repeats=int(par.get("algorithm_seed_repeats",5)),sample_removal_repeats=int(par.get("sample_removal_repeats",10)),sample_removal_fraction=float(par.get("sample_removal_fraction",0.2)),exact_top_k=cpt,relaxed_top_k=int(par.get("relaxed_top_k",max(5,cpt))),broad_top_k=int(par.get("broad_top_k",10)),rediscovery_top_k=int(par.get("rediscovery_top_k",5)),necessity_permutation_repeats=int(par.get("necessity_permutation_repeats",5)),control_rank_start=int(par.get("matched_control_rank_range",[4,25])[0]),control_rank_end=int(par.get("matched_control_rank_range",[4,25])[1]),small_subtype_threshold=int(par.get("small_subtype_threshold",30)),n_workers=args.n_workers,threads_per_worker=args.threads_per_worker,memory_limit=args.memory_limit,n_jobs=args.n_jobs,force_recompute_cache=True); cfg.validate(); X=subtype_expression(ds,subtype)
    ctx=AuditContext(run_id=run.name,dataset=dataset,subtype=subtype,output_dir=method_out(run,method),cache_dir=run_cache(run,method),random_seed=int(seed)+subtype*10007+TREE_OFFSET[method],bootstrap_repeats=cfg.bootstrap_repeats,delete_repeats=cfg.sample_removal_repeats,delete_fraction=cfg.sample_removal_fraction,extra_config={**cfg.to_dict(),"framework_root":str(root),"expression_csv":str(ds["expression_path"]),"labels_csv":str(ds["labels_path"]),"false_edge_injection":True,"labels_hidden":True,"reference_blind":True})
    adapter=TreeGRNNativeAuditAdapter(method,cfg); adapter.validate_inputs(X,labels=None,context=ctx); art=adapter.build_network(X,ctx); cand=adapter.extract_candidates(art,ctx); audited=adapter.audit_candidates(X,art,cand,ctx)
    return finalize_output(audited,run=run,ds=ds,dataset=dataset,method=method,subtype=subtype,ratio=ratio,seed=seed,extra={"tree_grn_python":sys.executable,"injection_specific_baseline_root":str(broot),**bmeta},notes=["Frozen dataset-specific full Tree-GRN network is reused; only candidate_edges_per_target is replaced and target-local slots are preserved."])


def resolve_gesubnet_config(manifest: dict[str, Any]) -> dict[str, Any]:
    meta=manifest.get("metadata",{}) if isinstance(manifest.get("metadata",{}),dict) else {}
    if isinstance(meta.get("native_config"),dict): return dict(meta["native_config"])
    x=find_manifest_dict(manifest,"native_config")
    if x and "asset_dir" in x and "legacy_engine_path" in x: return x
    raise RuntimeError("Cannot recover GeSuBNet native_config")


def run_gesubnet(args, ds, run, dataset, subtype, ratio, seed):
    root=args.root.resolve()
    if str(root) not in sys.path: sys.path.insert(0,str(root))
    from adapters.base import AuditContext
    from adapters.gesubnet_native import GeSuBNetNativeAdapter, GeSuBNetNativeConfig
    manifest=clean_manifest(ds,"gesubnet"); cfg0=resolve_gesubnet_config(manifest); enginep=Path(cfg0["legacy_engine_path"]).resolve(); engine=load_module(enginep,f"step220_gesubnet_{dataset}_{subtype}")
    if hasattr(engine,"set_all_seeds"): engine.set_all_seeds(int(seed))
    blind=load_blind(run,"gesubnet",subtype); a,b=endpoint_columns(blind,False); asset=Path(cfg0["asset_dir"]).resolve(); gp=asset/"global"/"gene_names.npy"
    if not gp.is_file(): raise FileNotFoundError(gp)
    genes=[str(x) for x in np.load(gp,allow_pickle=True).tolist()]; gidx={clean_gene(g):i for i,g in enumerate(genes)}; k=len(blind); candroot=run/"native_inputs"/"gesubnet_candidates"; candp=candroot/"gesubnet"/f"subtype_{subtype}_candidate_edges_top{k}.csv"; candp.parent.mkdir(parents=True,exist_ok=True); rows=[]
    for pos,(ga,gb) in enumerate(zip(a,b)):
        ga,gb=clean_gene(ga),clean_gene(gb)
        if ga not in gidx or gb not in gidx: raise KeyError(f"GeSuBNet blind gene absent from asset: {ga},{gb}")
        slot=int(pd.to_numeric(blind.iloc[pos]["candidate_rank"],errors="raise")); rows.append({"rank":slot,"target_rank":slot,"candidate_rank":slot,"source_idx":gidx[ga],"target_idx":gidx[gb],"source_gene":ga,"target_gene":gb,"candidate_score":np.nan})
    pd.DataFrame(rows).sort_values(["rank","source_gene","target_gene"],kind="mergesort").to_csv(candp,index=False)
    cfg0=dict(cfg0); cfg0["candidate_edges_dir"]=str(candroot); cfg0["device"]=str(args.device)
    if "top_k_candidates" in cfg0: cfg0["top_k_candidates"]=k
    if "target_top_n" in cfg0: cfg0["target_top_n"]=k
    cfg=GeSuBNetNativeConfig(**cfg0); cfg.validate(); ctx=AuditContext(run_id=run.name,dataset=dataset,subtype=subtype,output_dir=method_out(run,"gesubnet"),cache_dir=run_cache(run,"gesubnet"),random_seed=int(seed),bootstrap_repeats=0,delete_repeats=0,delete_fraction=0.0,extra_config={"clean_formal_native_passed":True,"false_edge_injection":True,"labels_hidden":True,"reference_blind":True})
    adapter=GeSuBNetNativeAdapter(engine=engine,config=cfg); adapter.validate_inputs(pd.DataFrame(),labels=None,context=ctx); art=adapter.build_network(pd.DataFrame(),context=ctx); cand=adapter.extract_candidates(art,context=ctx); audited=adapter.audit_candidates(pd.DataFrame(),art,cand,context=ctx)
    return finalize_output(audited,run=run,ds=ds,dataset=dataset,method="gesubnet",subtype=subtype,ratio=ratio,seed=seed,extra={"asset_dir":str(asset),"legacy_engine_path":str(enginep),"candidate_handoff":str(candp),"candidate_count":k},notes=["Saved subtype GeSuBNet GCN/rs_graph assets are unchanged; only blind candidate CSV is replaced and structural perturbation controls are recomputed."])

# Expanded4 methods

def is_acyclic(W: np.ndarray) -> bool:
    W=np.asarray(W); n=W.shape[0]; children={i:set(np.where(W[i]!=0)[0].tolist()) for i in range(n)}; visiting=set(); visited=set()
    def dfs(u):
        if u in visiting: return False
        if u in visited: return True
        visiting.add(u)
        for v in children[u]:
            if not dfs(v): return False
        visiting.remove(u); visited.add(u); return True
    return all(dfs(i) for i in range(n))


def dagma_config(root: Path):
    # Keep only the framework ROOT on sys.path.  Adding root/adapters makes
    # adapters/dagma.py importable as top-level "dagma", shadowing the genuine
    # third-party dagma package required by `from dagma.linear import DagmaLinear`.
    root = root.resolve()
    adapter_dir = str((root / "adapters").resolve())
    while adapter_dir in sys.path:
        sys.path.remove(adapter_dir)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    # Recover from any earlier in-process pollution by the known project file.
    shadow = sys.modules.get("dagma")
    shadow_file = getattr(shadow, "__file__", None) if shadow is not None else None
    if shadow_file:
        try:
            if Path(shadow_file).resolve() == (root / "adapters" / "dagma.py").resolve():
                del sys.modules["dagma"]
        except Exception:
            pass

    from adapters.dagma import DAGMANativeAuditConfig
    script=root/"scripts/dagma_native_audit.py"; flags={"lambda1":"--lambda1","w_threshold":"--w_threshold","T":"--T","mu_init":"--mu_init","mu_factor":"--mu_factor","warm_iter":"--warm_iter","max_iter":"--max_iter","lr":"--lr","checkpoint":"--checkpoint","variance_tol":"--variance_tol","min_success_rate":"--min_success_rate","small_subtype_threshold":"--small_subtype_threshold"}; kw={}
    for k,f in flags.items():
        v=argparse_default(script,f)
        if v is not None: kw[k]=v
    cfg=DAGMANativeAuditConfig(**kw); cfg.validate(); defaults={"bootstrap":argparse_default(script,"--num_bootstrap"),"delete":argparse_default(script,"--num_delete_repeats"),"delete_fraction":argparse_default(script,"--delete_fraction"),"small_subtype_threshold":argparse_default(script,"--small_subtype_threshold")}
    defaults["bootstrap"]=10 if defaults["bootstrap"] is None else defaults["bootstrap"]; defaults["delete"]=10 if defaults["delete"] is None else defaults["delete"]; defaults["delete_fraction"]=0.2 if defaults["delete_fraction"] is None else defaults["delete_fraction"]; defaults["small_subtype_threshold"]=30 if defaults["small_subtype_threshold"] is None else defaults["small_subtype_threshold"]
    return cfg,defaults


def dagma_clean_base(ds: dict[str,Any], subtype: int) -> pd.DataFrame:
    d=pd.read_parquet(clean_audited(ds,"dagma")); d=d[pd.to_numeric(d["subtype"],errors="raise").astype(int).eq(subtype)].copy() if "subtype" in d.columns else d.copy()
    if d.empty: raise RuntimeError(f"DAGMA clean baseline empty subtype={subtype}")
    a,b=endpoint_columns(d,True)
    if "base_edge_score" not in d.columns: raise KeyError("DAGMA clean audited output lacks base_edge_score")
    out=pd.DataFrame({"regulator":a.map(clean_gene),"target":b.map(clean_gene),"base_edge_score":pd.to_numeric(d["base_edge_score"],errors="raise")})
    out["candidate_rank"]=pd.to_numeric(d["candidate_rank"],errors="coerce") if "candidate_rank" in d.columns else np.arange(1,len(out)+1); out["_identity"]=[directed_pair(a,b) for a,b in zip(out["regulator"],out["target"])]
    if out["_identity"].duplicated().any(): raise RuntimeError("DAGMA clean baseline duplicate identities")
    return out


def dagma_absent_policy(audited: pd.DataFrame) -> pd.DataFrame:
    out=audited.copy(); absent=pd.to_numeric(out["base_edge_score"],errors="raise").eq(0); out["baseline_metric_applicable"]=~absent
    for c in ("score_stability","rank_stability","sign_direction_consistency","native_score"):
        if c in out.columns: out.loc[absent,c]=np.nan
    if "native_status" in out.columns: out.loc[absent,"native_status"]="INSUFFICIENT_EVIDENCE"
    if "method_specific_metrics" in out.columns:
        for i in out.index[absent]: out.at[i,"method_specific_metrics"]=add_metrics(out.at[i,"method_specific_metrics"],{"weight_sign_consistency":None,"edge_ablation_l2_increase":None,"edge_ablation_relative_increase":None,"baseline_absent_metric_policy":"NO_BASELINE_SIGN_RANK_WEIGHT_OR_ABLATION_REFERENCE"})
    return out


def dagma_cached_fit(original_fit, expression: pd.DataFrame, cfg, cache: Path):
    import fcntl
    values=np.ascontiguousarray(expression.to_numpy(dtype=np.float64)); header={"config":cfg.to_dict(),"columns":list(expression.columns.astype(str)),"shape":list(values.shape),"protocol":PROTOCOL}; h=hashlib.sha256(json.dumps(header,sort_keys=True).encode()); h.update(values.tobytes()); key=h.hexdigest(); d=cache/"keyed_matrices"; d.mkdir(parents=True,exist_ok=True); p=d/f"{key}.npz"; lockp=d/f"{key}.lock"
    with lockp.open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if p.is_file():
            with np.load(p,allow_pickle=False) as z: W=z["W"].copy(); meta=json.loads(str(z["metadata"].item()))
            if W.shape!=(values.shape[1],values.shape[1]) or not np.isfinite(W).all() or not is_acyclic(W): raise RuntimeError(f"Invalid DAGMA cache {p}")
            print(f"[DAGMA CACHE HIT] {key[:12]}",flush=True); return W,meta
        W,meta=original_fit(expression,cfg); W=np.asarray(W,float)
        if W.shape!=(values.shape[1],values.shape[1]) or not np.isfinite(W).all() or not is_acyclic(W): raise RuntimeError("Invalid DAGMA reconstruction")
        tmp=p.with_name(p.name+f".{os.getpid()}.tmp")
        with tmp.open("wb") as f: np.savez_compressed(f,W=W,metadata=np.array(json.dumps(meta,ensure_ascii=False,default=str))); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,p); return W,meta


def run_dagma(args, ds, run, dataset, subtype, ratio, seed):
    root=args.root.resolve()
    if str(root) not in sys.path: sys.path.insert(0,str(root))
    from adapters.base import AuditContext, NetworkArtifact
    import adapters.dagma as dagma_module
    from adapters.dagma import DAGMANativeAuditAdapter
    X=subtype_expression(ds,subtype); genes=[str(x) for x in X.columns]; gidx={clean_gene(g):i for i,g in enumerate(genes)}; base=dagma_clean_base(ds,subtype); W=np.zeros((len(genes),len(genes)),float)
    for _,r in base.iterrows():
        a,b=clean_gene(r["regulator"]),clean_gene(r["target"])
        if a not in gidx or b not in gidx: raise KeyError(f"DAGMA baseline gene absent: {a},{b}")
        W[gidx[a],gidx[b]]=float(r["base_edge_score"])
    if not is_acyclic(W): raise RuntimeError("Reconstructed frozen DAGMA baseline not acyclic")
    blind=load_blind(run,"dagma",subtype); a,b=endpoint_columns(blind,True); candidates=pd.DataFrame({"regulator":a.map(clean_gene),"target":b.map(clean_gene),"candidate_rank":pd.to_numeric(blind["candidate_rank"],errors="raise").astype(int)})
    natural=dict(zip(base["_identity"].astype(str),pd.to_numeric(base["candidate_rank"],errors="coerce")))
    for i,r in candidates.iterrows():
        ident=directed_pair(r["regulator"],r["target"]); nr=natural.get(ident)
        if nr is not None and pd.notna(nr): candidates.at[i,"candidate_rank"]=int(nr)
    if candidates[["regulator","target"]].duplicated().any(): raise RuntimeError("Duplicate blind DAGMA candidates")
    cfg,defs=dagma_config(root)

    # Verify that the genuine third-party DAGMA package is importable before
    # any expensive reconstruction starts.
    import importlib
    dagma_pkg = importlib.import_module("dagma")
    dagma_linear = importlib.import_module("dagma.linear")
    dagma_pkg_file = getattr(dagma_pkg, "__file__", None)
    dagma_pkg_path = (
        str(Path(dagma_pkg_file).resolve()) if dagma_pkg_file else ""
    )
    if dagma_pkg_path == str((root / "adapters" / "dagma.py").resolve()):
        raise RuntimeError(
            "DAGMA import shadowing persists: top-level 'dagma' resolves to "
            f"{dagma_pkg_path}"
        )
    if not hasattr(dagma_linear, "DagmaLinear"):
        raise RuntimeError(
            "Third-party dagma.linear imported but DagmaLinear is unavailable"
        )
    print(
        f"[DAGMA IMPORT] package={dagma_pkg_path or 'namespace-package'} "
        f"linear={getattr(dagma_linear, '__file__', None)}",
        flush=True,
    )

    adapter=DAGMANativeAuditAdapter(cfg); cache=shared_cache(ds,"dagma",seed,subtype); ctx=AuditContext(run_id=run.name,dataset=dataset,subtype=subtype,output_dir=method_out(run,"dagma"),cache_dir=cache,random_seed=int(seed)+subtype*10007+DAGMA_OFFSET,bootstrap_repeats=int(defs["bootstrap"]),delete_repeats=int(defs["delete"]),delete_fraction=float(defs["delete_fraction"]),extra_config={"false_edge_injection":True,"labels_hidden":True,"reference_blind":True,"baseline_source":str(clean_audited(ds,"dagma"))})
    # DAGMA FEI reuses the frozen baseline matrix and therefore bypasses
    # adapter.build_network().  The unchanged adapter still writes its final
    # reconstruction_diagnostics.json under:
    #   context.cache_dir/subtype_<s>/dagma/
    # build_network() would normally create that directory.  Create it here
    # explicitly, matching the historical BRCA Expanded4 FEI driver.
    dagma_adapter_cache = cache / f"subtype_{subtype}" / "dagma"
    dagma_adapter_cache.mkdir(parents=True, exist_ok=True)
    art=NetworkArtifact(method="dagma",subtype=subtype,candidate_edges=base.drop(columns=["_identity"]).copy(),network_object={"W":W,"genes":genes,"baseline_fit_metadata":{"source":"frozen_clean_multicancer_native_output","acyclicity_verified":True}},metadata={"n_samples":len(X),"n_genes":len(genes),"candidate_edges":len(base),"network_variant":"linear_l2","fei_baseline_reused":True}); adapter.validate_inputs(X,labels=None,context=ctx)
    original=dagma_module._fit_dagma_matrix
    def cached(expression_arg,config_arg): return dagma_cached_fit(original,expression_arg,config_arg,cache)
    dagma_module._fit_dagma_matrix=cached; hb=Heartbeat(f"DAGMA {dataset} s{subtype} r{ratio} seed{seed}").start()
    try:
        try:
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=int(args.dagma_threads)):
                audited=adapter.audit_candidates(X,art,candidates,ctx)
        except ImportError:
            audited=adapter.audit_candidates(X,art,candidates,ctx)

        diagnostics_path = (
            dagma_adapter_cache / "reconstruction_diagnostics.json"
        )
        if not diagnostics_path.is_file():
            raise FileNotFoundError(
                f"Missing DAGMA reconstruction diagnostics: {diagnostics_path}"
            )
        diagnostics = read_json(diagnostics_path)

        boot_req = int(
            diagnostics.get("bootstrap_requested", ctx.bootstrap_repeats)
        )
        boot_ok = int(diagnostics.get("bootstrap_successes", -1))
        del_req = int(
            diagnostics.get("delete_requested", ctx.delete_repeats)
        )
        del_ok = int(diagnostics.get("delete_successes", -1))

        boot_rate = (
            float(boot_ok) / float(boot_req) if boot_req > 0 else 1.0
        )
        del_rate = (
            float(del_ok) / float(del_req) if del_req > 0 else 1.0
        )
        min_rate = float(cfg.min_success_rate)
        reconstruction_gate = {
            "bootstrap_requested": boot_req,
            "bootstrap_successes": boot_ok,
            "bootstrap_success_rate": boot_rate,
            "delete_requested": del_req,
            "delete_successes": del_ok,
            "delete_success_rate": del_rate,
            "min_success_rate": min_rate,
            "passed": bool(
                boot_ok >= 0
                and del_ok >= 0
                and boot_rate >= min_rate
                and del_rate >= min_rate
            ),
        }

        print(
            "[DAGMA RECONSTRUCTION GATE] "
            f"bootstrap={boot_ok}/{boot_req} ({boot_rate:.3f}) "
            f"delete={del_ok}/{del_req} ({del_rate:.3f}) "
            f"required>={min_rate:.3f}",
            flush=True,
        )

        if not reconstruction_gate["passed"]:
            boot_fail = diagnostics.get("bootstrap_failures", [])
            del_fail = diagnostics.get("delete_failures", [])
            raise RuntimeError(
                "DAGMA reconstruction success below frozen minimum; "
                f"bootstrap={boot_ok}/{boot_req}, "
                f"delete={del_ok}/{del_req}, "
                f"first_bootstrap_failure="
                f"{boot_fail[0] if boot_fail else None}, "
                f"first_delete_failure="
                f"{del_fail[0] if del_fail else None}"
            )

        audited=dagma_absent_policy(audited)

        base_present = pd.to_numeric(
            audited["base_edge_score"], errors="coerce"
        ).ne(0.0)
        for col in (
            "selection_rate",
            "score_stability",
            "rank_stability",
            "sign_direction_consistency",
            "sample_removal_retention",
        ):
            vals = pd.to_numeric(
                audited.loc[base_present, col], errors="coerce"
            )
            if int(np.isfinite(vals).sum()) != int(base_present.sum()):
                raise RuntimeError(
                    "DAGMA retained-original metric is non-finite after "
                    f"successful reconstruction: {col} "
                    f"finite={int(np.isfinite(vals).sum())}/"
                    f"{int(base_present.sum())}"
                )
    finally:
        hb.stop(); dagma_module._fit_dagma_matrix=original

    return finalize_output(
        audited,
        run=run,
        ds=ds,
        dataset=dataset,
        method="dagma",
        subtype=subtype,
        ratio=ratio,
        seed=seed,
        extra={
            "effective_config":cfg.to_dict(),
            "reconstruction_defaults":defs,
            "shared_rebuild_cache":str(cache),
            "dagma_adapter_diagnostics_dir":str(dagma_adapter_cache),
            "dagma_adapter_cache_dir_compatibility_fix":
                "EXPLICIT_MKDIR_BECAUSE_FEI_BYPASSES_BUILD_NETWORK",
            "dagma_import_resolution_policy":
                "FRAMEWORK_ROOT_ONLY;_ADAPTER_DIR_NEVER_TOP_LEVEL_SYS_PATH",
            "dagma_third_party_package":dagma_pkg_path,
            "reconstruction_success_gate":reconstruction_gate,
            "baseline_acyclicity_verified":True,
            "baseline_absent_policy":
                "N/A for baseline-specific weight/sign/rank/ablation metrics; "
                "reconstruction support retained.",
        },
    )


def resolve_repo(manifest: dict[str,Any], override: Optional[Path], default: Path, token: str) -> Path:
    if override is not None:
        p=override.resolve()
        if not p.exists():
            raise FileNotFoundError(p)
        return p

    if default.exists():
        return default.resolve()

    hits=[]
    for hint,p in recursive_paths(manifest):
        if not p.is_dir():
            continue
        low_hint=hint.lower()
        low_name=p.name.lower()

        # A run/result/intermediate directory can contain the method name but is
        # not the implementation repository.
        path_low=str(p).lower()
        if any(x in path_low for x in (
            "/runs/",
            "/_intermediate/",
            "/cache/",
            "/validation/",
        )):
            continue

        if (
            "repo" in low_hint
            or token.lower() in low_hint
            or token.lower() in low_name
        ):
            hits.append(p.resolve())

    hits=list(dict.fromkeys(hits))
    if len(hits)==1:
        return hits[0]

    raise RuntimeError(
        f"Cannot uniquely resolve {token} repo; pass explicit CLI override. "
        f"source_repo_candidates={hits[:10]}"
    )


def resolve_grnformer_tf(manifest: dict[str,Any], override: Optional[Path]) -> Path:
    if override is not None:
        p=override.resolve();
        if not p.is_file(): raise FileNotFoundError(p)
        return p
    hits=[]
    for hint,p in recursive_paths(manifest):
        h=(hint+" "+p.name).lower()
        if p.is_file() and p.suffix.lower() in {".txt",".csv",".tsv"} and ("tf_file" in hint.lower() or "tf_annotation" in hint.lower() or "transcription" in h): hits.append(p)
    hits=list(dict.fromkeys(hits))
    if len(hits)==1: return hits[0]
    raise RuntimeError(f"Cannot uniquely resolve GRNFormer TF file; pass --grnformer-tf-file. candidates={hits[:10]}")


def resolve_checkpoint(manifest: dict[str,Any], override: Optional[Path]) -> Optional[Path]:
    if override is not None:
        p=override.resolve();
        if not p.is_file(): raise FileNotFoundError(p)
        return p
    hits=[]
    for hint,p in recursive_paths(manifest):
        if p.is_file() and p.suffix.lower() in {".pt",".pth",".ckpt"} and "checkpoint" in hint.lower(): hits.append(p)
    hits=list(dict.fromkeys(hits)); return hits[0] if len(hits)==1 else None


def run_grnformer(args, ds, prov, run, dataset, subtype, ratio, seed):
    root=args.root.resolve()
    for p in (root,root/"adapters",root/"bridge"):
        if str(p) not in sys.path: sys.path.insert(0,str(p))
    import grnformer_native
    blind=load_blind(run,"grnformer",subtype); broot=artifact_root(prov,dataset,subtype,"grnformer"); fullp=broot/f"subtype_{subtype}"/"scored_skeleton_ranking.csv"
    if not fullp.is_file(): raise FileNotFoundError(fullp)
    full=pd.read_csv(fullp); fa,fb=endpoint_columns(full,False); fmap={canonical_pair(a,b):str(full.iloc[i]["skeleton_key"]) for i,(a,b) in enumerate(zip(fa,fb))}; bids=identities(blind,"grnformer"); keys=[]; slots={}
    for pos,ident in enumerate(bids.astype(str)):
        if ident not in fmap: raise KeyError(f"GRNFormer blind skeleton absent from frozen fullfit: {ident}")
        key=fmap[ident]; keys.append(key); slots[key]=int(pd.to_numeric(blind.iloc[pos]["candidate_rank"],errors="raise"))
    original=grnformer_native.GRNFormerAdapter.extract_candidates
    def forced_extract(self,artifact,top_n_skeletons):
        sk=artifact["skeletons"].copy(); lookup=sk.set_index("skeleton_key",drop=False); missing=[k for k in keys if k not in lookup.index]
        if missing: raise RuntimeError(f"GRNFormer forced candidates absent from rebuild scored universe: {missing[:10]}")
        selected=lookup.loc[keys].copy(); selected=selected.to_frame().T if isinstance(selected,pd.Series) else selected; selected=selected.reset_index(drop=True); selected["candidate_rank"]=[slots[str(k)] for k in selected["skeleton_key"]]; selected["forced_candidate_slot"]=selected["candidate_rank"]; selected["false_edge_injection_candidate_mode"]="FORCED_POST_CANDIDATE_REPLACEMENT"; selected=selected.sort_values(["candidate_rank","skeleton_key"],kind="mergesort").reset_index(drop=True)
        ordered=sk.sort_values(["skeleton_score","skeleton_key"],ascending=[False,True],kind="mergesort").reset_index(drop=True); idx=min(max(int(top_n_skeletons)-1,0),len(ordered)-1); boundary=float(ordered.iloc[idx]["skeleton_score"]); selected["audit_candidate_target_n"]=int(top_n_skeletons); selected["audit_boundary_score"]=boundary; selected["boundary_ties_inclusive"]=False; return selected,boundary
    grnformer_native.GRNFormerAdapter.extract_candidates=forced_extract
    manifest=clean_manifest(ds,"grnformer"); tf=resolve_grnformer_tf(manifest,args.grnformer_tf_file); repo=resolve_repo(manifest,args.grnformer_repo,DEFAULT_GRNFORMER_REPO,"grnformer"); ckpt=resolve_checkpoint(manifest,args.grnformer_checkpoint)
    if ckpt is None:
        fallback=repo/"Trainings"/"GRNFormer_epoch=26_valid_loss=0.645546.ckpt"
        if fallback.is_file(): ckpt=fallback.resolve()
    if ckpt is None: raise RuntimeError("Cannot resolve frozen GRNFormer checkpoint; pass --grnformer-checkpoint")
    runnerp=root/"scripts/grnformer_native_audit.py"; runner=load_module(runnerp,f"step220_grnformer_{dataset}_{subtype}"); out=method_out(run,"grnformer"); work=shared_cache(ds,"grnformer",seed,subtype).parent; k=len(blind)

    # The historical Stage91 runner is algorithmically reusable, but its
    # read_expression() layer contains the frozen BRCA-102 assertion.  The
    # multi-cancer formal contract already replaced that driver-level hard-code
    # with Step126F expression_supported_v1 inputs (GBM/LGG/OV have different
    # fixed gene universes).  Patch ONLY the runner input readers in-memory;
    # GRNFormer adapter/bridge, checkpoint, TF annotation, full-fit artifact,
    # bootstrap/deletion logic and Native-status rules remain unchanged.
    mc_expr, mc_labels = load_expression_labels(
        Path(ds["expression_path"]),
        Path(ds["labels_path"]),
    )
    available_subtypes = sorted(
        mc_labels["subtype"].astype(int).unique().tolist()
    )
    if int(subtype) not in available_subtypes:
        raise RuntimeError(
            f"GRNFormer subtype {subtype} absent from dataset labels; "
            f"available={available_subtypes}"
        )
    if mc_expr.shape[1] < 2:
        raise RuntimeError(
            f"GRNFormer expression-supported universe too small: "
            f"{mc_expr.shape[1]} genes"
        )

    original_runner_read_expression = getattr(
        runner, "read_expression", None
    )
    original_runner_read_labels = getattr(
        runner, "read_labels", None
    )
    if original_runner_read_expression is None or original_runner_read_labels is None:
        raise AttributeError(
            "Historical GRNFormer runner lacks read_expression/read_labels"
        )

    def _multicancer_grnformer_read_expression(_path):
        # Return a fresh frame because the historical runner may mutate it.
        return mc_expr.copy()

    def _multicancer_grnformer_read_labels(_path):
        # Historical Stage91 expects an array-like object for np.where().
        return mc_labels["subtype"].to_numpy(dtype=int, copy=True)

    runner.read_expression = _multicancer_grnformer_read_expression
    runner.read_labels = _multicancer_grnformer_read_labels

    argv=[str(runnerp),"--root",str(root),"--expression_csv",str(ds["expression_path"]),"--labels_csv",str(ds["labels_path"]),"--tf_file",str(tf),"--step90_dir",str(broot),"--subtypes",str(subtype),"--audit_top_n",str(k),"--benchmark_k",str(min(30,k)),"--base_seed",str(seed),"--cuda_visible_devices",str(args.cuda_index),"--work_dir",str(work),"--publish_dir",str(out),"--grnformer_repo",str(repo),"--grnformer_python",str(sys.executable),"--checkpoint",str(ckpt)]
    old=sys.argv[:]
    try:
        sys.argv=argv
        runner.main()
    finally:
        sys.argv=old
        runner.read_expression = original_runner_read_expression
        runner.read_labels = original_runner_read_labels
        grnformer_native.GRNFormerAdapter.extract_candidates=original
    ap=out/"audited_edges.parquet"
    if not ap.is_file(): raise FileNotFoundError(ap)
    audited=pd.read_parquet(ap)
    return finalize_output(audited,run=run,ds=ds,dataset=dataset,method="grnformer",subtype=subtype,ratio=ratio,seed=seed,extra={"tf_file":str(tf),"checkpoint":str(ckpt) if ckpt else None,"grnformer_repo":str(repo),"frozen_fullfit_root":str(broot),"frozen_fullfit_artifact":str(fullp),"shared_work_dir":str(work),"audit_candidate_count":k,"multicancer_input_reader_policy":"STEP126F_EXPRESSION_SUPPORTED_V1_BYPASS_BRCA102_DRIVER_ASSERTION_ONLY","expression_gene_count":int(mc_expr.shape[1]),"available_subtypes":available_subtypes},notes=["Frozen GRNFormer full-fit scores are reused; blind forced candidates are evaluated against natural bootstrap/deletion reranking."])


def required_constant(mod: Any, name: str):
    if not hasattr(mod,name): raise AttributeError(f"{mod.__name__} missing {name}")
    return getattr(mod,name)


def run_regdiffusion(args, ds, prov, run, dataset, subtype, ratio, seed):
    root=args.root.resolve(); mod=load_module(root/"scripts/regdiffusion_native_audit.py",f"step220_regdiff_{dataset}_{subtype}"); Xdf=subtype_expression(ds,subtype); genes=Xdf.columns.to_numpy(str); X=Xdf.to_numpy(np.float32); n=len(X); base=load_blind(run,"regdiffusion",subtype).copy()
    # normalize skeleton schema without calling old BRCA input loaders
    if "skeleton_key" not in base.columns:
        a,b=endpoint_columns(base,False); base["skeleton_key"]=["--".join(sorted((str(x),str(y)))) for x,y in zip(a,b)]
    if "source" not in base.columns or "target" not in base.columns:
        a,b=endpoint_columns(base,False); base["source"]=a.astype(str); base["target"]=b.astype(str)
    if "abs_weight" not in base.columns:
        fp=artifact_root(prov,dataset,subtype,"regdiffusion")/f"subtype_{subtype}"/"skeleton_scores_fullfit.parquet"; full=pd.read_parquet(fp); fa,fb=endpoint_columns(full,False); fmap={canonical_pair(a,b):r for (a,b),(_,r) in zip(zip(fa,fb),full.iterrows())}; vals=[]
        for ident in identities(base,"regdiffusion"): vals.append(float(fmap[str(ident)]["abs_weight"]))
        base["abs_weight"]=vals
    nboot=int(required_constant(mod,"N_BOOT")); ndel=int(required_constant(mod,"N_DELETE")); dfrac=float(required_constant(mod,"DELETE_FRAC")); minrate=float(required_constant(mod,"MIN_SUCCESS_RATE")); small=int(required_constant(mod,"SMALL_SUBTYPE_THRESHOLD")); manifest=clean_manifest(ds,"regdiffusion"); repo=resolve_repo(manifest,args.regdiffusion_repo,DEFAULT_REGDIFFUSION_REPO,"regdiffusion"); rd=mod.import_regdiffusion(repo); cache=shared_cache(ds,"regdiffusion",seed,subtype); reps=[]; recs=[]; errs=[]
    for r in range(nboot):
        ss=int(seed+subtype*100000+1000+r); ms=int(seed+subtype*100000+11000+r); rng=np.random.default_rng(ss); xr=X[rng.integers(0,n,size=n,endpoint=False)]; cp=cache/"bootstrap"/f"b{r:03d}.parquet"; cp.parent.mkdir(parents=True,exist_ok=True); t=time.perf_counter()
        try:
            if cp.is_file(): sk=pd.read_parquet(cp); reused=True
            else: _,sk=mod.fit_regdiffusion(rd,xr,genes,args.device,ms); sk.to_parquet(cp,index=False); reused=False
            rec,meta=mod.summarize_rebuild(base,sk,"bootstrap",r,ms); recs.append(rec); reps.append({**meta,"sample_seed":ss,"runtime_sec":time.perf_counter()-t,"success":True,"cache_reused":reused,"error":None}); print(f"[RegDiff BOOT {r+1}/{nboot}] reused={reused}",flush=True)
        except Exception as exc: reps.append({"replicate_type":"bootstrap","replicate_index":r,"model_seed":ms,"sample_seed":ss,"runtime_sec":time.perf_counter()-t,"success":False,"cache_reused":False,"error":repr(exc)}); errs.append({"phase":"bootstrap","replicate":r,"error":repr(exc),"traceback":traceback.format_exc()}); print(f"[RegDiff BOOT FAIL {r}] {exc!r}",flush=True)
    nremove=max(1,int(round(n*dfrac)))
    for r in range(ndel):
        ss=int(seed+subtype*100000+21000+r); ms=int(seed+subtype*100000+31000+r); rng=np.random.default_rng(ss); rem=np.sort(rng.choice(n,size=nremove,replace=False)); keep=np.ones(n,bool); keep[rem]=False; xr=X[keep]; cp=cache/"deletion"/f"d{r:03d}.parquet"; cp.parent.mkdir(parents=True,exist_ok=True); t=time.perf_counter()
        try:
            if cp.is_file(): sk=pd.read_parquet(cp); reused=True
            else: _,sk=mod.fit_regdiffusion(rd,xr,genes,args.device,ms); sk.to_parquet(cp,index=False); reused=False
            rec,meta=mod.summarize_rebuild(base,sk,"deletion",r,ms); recs.append(rec); reps.append({**meta,"sample_seed":ss,"runtime_sec":time.perf_counter()-t,"success":True,"cache_reused":reused,"error":None}); print(f"[RegDiff DEL {r+1}/{ndel}] reused={reused}",flush=True)
        except Exception as exc: reps.append({"replicate_type":"deletion","replicate_index":r,"model_seed":ms,"sample_seed":ss,"runtime_sec":time.perf_counter()-t,"success":False,"cache_reused":False,"error":repr(exc)}); errs.append({"phase":"deletion","replicate":r,"error":repr(exc),"traceback":traceback.format_exc()}); print(f"[RegDiff DEL FAIL {r}] {exc!r}",flush=True)
    repsdf=pd.DataFrame(reps); bs=int((repsdf["replicate_type"].eq("bootstrap")&repsdf["success"].astype(bool)).sum()); dsuc=int((repsdf["replicate_type"].eq("deletion")&repsdf["success"].astype(bool)).sum()); br=bs/nboot; dr=dsuc/ndel; ok=br>=minrate and dr>=minrate; long=pd.concat(recs,ignore_index=True) if recs else pd.DataFrame(); rows=[]
    for r in base.itertuples(index=False):
        key=str(r.skeleton_key); q=long.loc[long["skeleton_key"].astype(str).eq(key)].copy(); qb=q[q["replicate_type"].eq("bootstrap")]; qd=q[q["replicate_type"].eq("deletion")]; selected=q[q["selected_top300"].astype(bool)] if len(q) else q; allr=pd.to_numeric(q["rebuild_rank"],errors="coerce") if len(q) else pd.Series(dtype=float); selr=pd.to_numeric(selected["rebuild_rank"],errors="coerce") if len(selected) else pd.Series(dtype=float); ga=getattr(r,"gene_a",str(key).split("--")[0]); gb=getattr(r,"gene_b",str(key).split("--")[-1])
        rows.append({"method":"regdiffusion","method_family":"diffusion_grn","subtype":subtype,"n_samples":n,"small_subtype_flag":bool(n<small),"skeleton_key":key,"gene_a":str(ga),"gene_b":str(gb),"base_source":str(r.source),"base_target":str(r.target),"base_weight":float(getattr(r,"weight",np.nan)),"base_abs_weight":float(r.abs_weight),"candidate_rank":int(r.candidate_rank),"native_full_rank":float_or_nan(getattr(r,"native_full_rank",np.nan)),"bootstrap_support":float(qb["selected_top300"].mean()) if len(qb) else 0.0,"deletion_support":float(qd["selected_top300"].mean()) if len(qd) else 0.0,"direction_consistency":float(selected["same_direction_as_base"].mean()) if len(selected) else 0.0,"rebuild_rank_median_all":float(allr.median()) if len(allr) else np.nan,"rebuild_rank_iqr_all":float(allr.quantile(.75)-allr.quantile(.25)) if len(allr) else np.nan,"rebuild_rank_median_when_selected":float(selr.median()) if len(selr) else np.nan,"selected_rebuild_count":len(selected),"successful_rebuild_count":len(q),"bootstrap_success_rate":br,"deletion_success_rate":dr,"audit_success_rate":float((bs+dsuc)/(nboot+ndel)),"biological_sign_interpretation":False,"native_status":None})
    audited=pd.DataFrame(rows); audited["native_status"]=[mod.status_for_row(r,ok) for r in audited.itertuples(index=False)]
    return finalize_output(audited,run=run,ds=ds,dataset=dataset,method="regdiffusion",subtype=subtype,ratio=ratio,seed=seed,extra={"repo":str(repo),"shared_rebuild_cache":str(cache),"bootstrap_repeats":nboot,"deletion_repeats":ndel,"delete_fraction":dfrac,"bootstrap_success_rate":br,"deletion_success_rate":dr,"rebuild_errors":errs})


def resolve_giraffe_prior(manifest: dict[str,Any], kind: str, override: Optional[Path]) -> Path:
    if override is not None:
        p=override.resolve()
        if not p.is_file():
            raise FileNotFoundError(p)
        return p
    hits=[]
    for hint,p in recursive_paths(manifest):
        if not p.is_file() or p.suffix.lower()!=".csv":
            continue
        text=(hint+" "+p.name).lower()
        if kind=="motif" and ("motif" in text or "cisbp" in text):
            hits.append(p)
        if kind=="ppi" and ("ppi" in text or "physical" in text):
            hits.append(p)
    hits=list(dict.fromkeys(hits))
    if len(hits)==1:
        return hits[0]
    raise RuntimeError(
        f"Cannot uniquely resolve GIRAFFE {kind} prior; "
        f"pass --giraffe-{kind}-prior. candidates={hits[:10]}"
    )


def resolve_giraffe_prior_dataset(
    ds: dict[str,Any],
    dataset: str,
    manifest: dict[str,Any],
    kind: str,
    override: Optional[Path],
) -> Path:
    """
    Prefer clean Native provenance. If formal publication retained only the
    three Native files, fall back strictly to the frozen expression-supported
    input directory for this dataset.
    """
    try:
        return resolve_giraffe_prior(manifest, kind, override)
    except Exception as primary_exc:
        if override is not None:
            raise

        base = Path(ds["expression_path"]).resolve().parent
        if kind == "motif":
            pats = (
                "*giraffe*motif*.csv",
                "*motif*prior*.csv",
                "*motif*.csv",
            )
        else:
            pats = (
                "*giraffe*ppi*.csv",
                "*ppi*prior*.csv",
                "*ppi*.csv",
            )

        hits=[]
        for pat in pats:
            hits.extend(
                p.resolve() for p in base.glob(pat)
                if p.is_file()
            )
        hits=list(dict.fromkeys(hits))
        if len(hits)==1:
            return hits[0]

        raise RuntimeError(
            f"{dataset}: cannot resolve frozen GIRAFFE {kind} prior from "
            f"clean Native provenance or {base}. "
            f"primary={primary_exc!r}; fallback_candidates={hits[:10]}"
        )


def _recursive_numeric(obj: Any, keys: set[str]) -> Optional[float]:
    if isinstance(obj, dict):
        for k,v in obj.items():
            if str(k).lower() in keys:
                try:
                    return float(v)
                except Exception:
                    pass
        for v in obj.values():
            got=_recursive_numeric(v,keys)
            if got is not None:
                return got
    elif isinstance(obj,list):
        for v in obj:
            got=_recursive_numeric(v,keys)
            if got is not None:
                return got
    return None


def giraffe_clean_seed(manifest: dict[str,Any], subtype: int) -> tuple[int,str]:
    base=_recursive_numeric(manifest,{"base_seed"})
    if base is None:
        # Frozen framework default used by the formal GIRAFFE full-fit.
        base=2024.0
        source="FROZEN_FRAMEWORK_DEFAULT_2024"
    else:
        source="CLEAN_GIRAFFE_MANIFEST_BASE_SEED"
    return int(base)+int(subtype)*10007, source


def historical_giraffe_fullfit(
    prov: pd.DataFrame,
    dataset: str,
    subtype: int,
) -> Optional[Path]:
    try:
        root=artifact_root(prov,dataset,subtype,"giraffe")
        p=root/f"subtype_{subtype}"/"skeleton_candidates.csv"
        return p.resolve() if p.is_file() else None
    except Exception:
        return None


def giraffe_clean_fullfit_table(
    *,
    args,
    ds: dict[str,Any],
    prov: pd.DataFrame,
    dataset: str,
    subtype: int,
    manifest: dict[str,Any],
    mod,
    Giraffe,
    X: np.ndarray,
    genes: list[str],
    tfs: list[str],
    motif: np.ndarray,
    ppi: np.ndarray,
) -> tuple[pd.DataFrame,dict[str,Any]]:
    """
    Recover the full clean GIRAFFE skeleton ranking.

    Priority:
      1) historical frozen skeleton_candidates.csv, if retained;
      2) a deterministic clean full-fit rebuilt from the frozen formal
         expression/prior/seed contract, cached once per dataset/subtype.

    This reconstruction is reference-blind and is not an FEI-label operation.
    """
    hp=historical_giraffe_fullfit(prov,dataset,subtype)
    if hp is not None:
        table=pd.read_csv(hp).copy()
        return table,{
            "mode":"REUSE_HISTORICAL_FROZEN_FULLFIT",
            "path":str(hp),
            "sha256":sha256_file(hp),
            "clean_seed":None,
        }

    cache=(
        Path(ds["fei_root"]).resolve()
        / "_shared_native_cache"
        / "giraffe_clean_fullfit"
        / f"subtype_{subtype}"
    )
    cache.mkdir(parents=True,exist_ok=True)
    cp=cache/"skeleton_candidates.parquet"
    mp=cache/"run_manifest.json"
    clean_seed,seed_source=giraffe_clean_seed(manifest,subtype)

    if cp.is_file() and mp.is_file():
        cm=read_json(mp)
        if (
            cm.get("dataset")==dataset
            and int(cm.get("subtype",-1))==int(subtype)
            and int(cm.get("clean_seed",-1))==int(clean_seed)
            and cm.get("reference_evidence_map_read") is False
            and cm.get("fei_labels_read") is False
        ):
            table=pd.read_parquet(cp).copy()
            return table,{
                "mode":"REUSE_REFERENCE_BLIND_CLEAN_FULLFIT_CACHE",
                "path":str(cp),
                "sha256":sha256_file(cp),
                "clean_seed":clean_seed,
                "seed_source":seed_source,
            }

    t0=time.perf_counter()
    R,_=mod.fit_giraffe(
        Giraffe,
        X,
        motif.copy(),
        ppi.copy(),
        clean_seed,
    )
    table=mod.skeleton_table(R,genes,tfs,motif)
    table.to_parquet(cp,index=False)
    cm={
        "protocol":PROTOCOL,
        "created_at_utc":now_utc(),
        "purpose":"REFERENCE_BLIND_CLEAN_GIRAFFE_FULLFIT_RECONSTRUCTION_FOR_FEI_NATIVE",
        "dataset":dataset,
        "subtype":int(subtype),
        "clean_seed":int(clean_seed),
        "seed_source":seed_source,
        "rows":int(len(table)),
        "runtime_sec":float(time.perf_counter()-t0),
        "reference_evidence_map_read":False,
        "benchmark_n1_n1cf_read":False,
        "synthetic_truth_read":False,
        "fei_labels_read":False,
        "candidate_selection_changed":False,
        "output":str(cp),
        "output_sha256":sha256_file(cp),
    }
    write_json(cm,mp)
    return table,{
        "mode":"RECONSTRUCT_REFERENCE_BLIND_CLEAN_FULLFIT",
        "path":str(cp),
        "sha256":sha256_file(cp),
        "clean_seed":clean_seed,
        "seed_source":seed_source,
    }


def run_giraffe(args, ds, prov, run, dataset, subtype, ratio, seed):
    root=args.root.resolve()
    mod=load_module(
        root/"scripts/giraffe_native_audit.py",
        f"step220_giraffe_{dataset}_{subtype}",
    )
    manifest=clean_manifest(ds,"giraffe")
    repo=resolve_repo(
        manifest,args.giraffe_repo,DEFAULT_GIRAFFE_REPO,"giraffe"
    )
    if str(repo) not in sys.path:
        sys.path.insert(0,str(repo))
    from giraffe import Giraffe

    motifp=resolve_giraffe_prior_dataset(
        ds,dataset,manifest,"motif",args.giraffe_motif_prior
    )
    ppip=resolve_giraffe_prior_dataset(
        ds,dataset,manifest,"ppi",args.giraffe_ppi_prior
    )
    Xdf=subtype_expression(ds,subtype)
    genes=list(Xdf.columns.astype(str))
    motifdf=mod.read_matrix(motifp)
    ppidf=mod.read_matrix(ppip)
    motifdf=motifdf.loc[genes]
    tfs=list(motifdf.columns)
    ppidf=ppidf.loc[tfs,tfs]
    motif=motifdf.to_numpy(float)
    ppi=ppidf.to_numpy(float)
    X=Xdf.loc[:,genes].to_numpy(float).T
    n=X.shape[1]

    blind=load_blind(run,"giraffe",subtype).copy()
    if "skeleton_key" not in blind.columns:
        a,b=endpoint_columns(blind,False)
        blind["skeleton_key"]=[
            "--".join(sorted((str(x),str(y))))
            for x,y in zip(a,b)
        ]

    # Recover actual clean full-fit model-native fields for every forced
    # candidate. Injected GIRAFFE candidates must not receive fabricated zero
    # scores merely because the historical intermediate table was cleaned.
    full,full_meta=giraffe_clean_fullfit_table(
        args=args,
        ds=ds,
        prov=prov,
        dataset=dataset,
        subtype=subtype,
        manifest=manifest,
        mod=mod,
        Giraffe=Giraffe,
        X=X,
        genes=genes,
        tfs=tfs,
        motif=motif,
        ppi=ppi,
    )
    if "skeleton_key" not in full.columns:
        fa,fb=endpoint_columns(full,False)
        full["skeleton_key"]=[
            "--".join(sorted((str(x),str(y))))
            for x,y in zip(fa,fb)
        ]
    full_ids=identities(full,"giraffe")
    if full_ids.duplicated().any():
        raise RuntimeError(
            f"{dataset}/s{subtype}/giraffe: duplicate identities in clean full-fit."
        )
    lookup=full.copy()
    lookup["_fei_identity"]=full_ids.astype(str).to_numpy()
    lookup=lookup.set_index("_fei_identity",drop=False)

    blind_ids=identities(blind,"giraffe").astype(str)
    missing=sorted(set(blind_ids)-set(lookup.index.astype(str)))
    if missing:
        raise RuntimeError(
            f"{dataset}/s{subtype}/giraffe: forced candidates outside clean "
            f"full-fit admissible ranking. examples={missing[:20]}"
        )

    rows=[]
    for pos,ident in enumerate(blind_ids):
        rec=lookup.loc[str(ident)]
        if isinstance(rec,pd.DataFrame):
            if len(rec)!=1:
                raise RuntimeError(
                    f"Non-unique GIRAFFE full-fit identity: {ident}"
                )
            rec=rec.iloc[0]
        d=rec.to_dict()
        natural_rank=int(pd.to_numeric(d["candidate_rank"],errors="raise"))
        forced_slot=int(
            pd.to_numeric(blind.iloc[pos]["candidate_rank"],errors="raise")
        )
        d["native_full_rank"]=natural_rank
        d["candidate_rank"]=forced_slot
        d["forced_candidate_slot"]=forced_slot
        rows.append(d)

    base=pd.DataFrame(rows)
    base=mod.normalize_formal_topk_schema(base,subtype)

    nboot=int(required_constant(mod,"BOOTSTRAP_REPEATS"))
    ndel=int(required_constant(mod,"DELETE_REPEATS"))
    dfrac=float(required_constant(mod,"DELETE_FRACTION"))
    minrate=float(required_constant(mod,"MIN_SUCCESS_RATE"))
    small=int(required_constant(mod,"SMALL_SUBTYPE_THRESHOLD"))
    cache=shared_cache(ds,"giraffe",seed,subtype)
    boots=[]
    dels=[]
    bf=dfail=0

    for b in range(nboot):
        ss=int(seed+subtype*100000+b)
        rng=np.random.default_rng(ss)
        idx=rng.integers(0,n,size=n)
        ms=int(seed+1000000+subtype*10000+b)
        cp=cache/"bootstrap"/f"b{b:03d}.parquet"
        cp.parent.mkdir(parents=True,exist_ok=True)
        try:
            if cp.is_file():
                table=pd.read_parquet(cp)
                reused=True
            else:
                R,_=mod.fit_giraffe(
                    Giraffe,X[:,idx],motif.copy(),ppi.copy(),ms
                )
                table=mod.skeleton_table(R,genes,tfs,motif)
                table.to_parquet(cp,index=False)
                reused=False
            boots.append(mod.rebuild_record(table))
            print(
                f"[GIRAFFE BOOT {b+1}/{nboot}] reused={reused}",
                flush=True,
            )
        except Exception as exc:
            bf+=1
            print(f"[GIRAFFE BOOT FAIL {b}] {exc!r}",flush=True)

    keepn=max(2,int(round(n*(1-dfrac))))
    for d in range(ndel):
        ss=int(seed+200000+subtype*100000+d)
        rng=np.random.default_rng(ss)
        idx=np.sort(rng.choice(n,size=keepn,replace=False))
        ms=int(seed+2000000+subtype*10000+d)
        cp=cache/"deletion"/f"d{d:03d}.parquet"
        cp.parent.mkdir(parents=True,exist_ok=True)
        try:
            if cp.is_file():
                table=pd.read_parquet(cp)
                reused=True
            else:
                R,_=mod.fit_giraffe(
                    Giraffe,X[:,idx],motif.copy(),ppi.copy(),ms
                )
                table=mod.skeleton_table(R,genes,tfs,motif)
                table.to_parquet(cp,index=False)
                reused=False
            dels.append(mod.rebuild_record(table))
            print(
                f"[GIRAFFE DEL {d+1}/{ndel}] reused={reused}",
                flush=True,
            )
        except Exception as exc:
            dfail+=1
            print(f"[GIRAFFE DEL FAIL {d}] {exc!r}",flush=True)

    br=len(boots)/nboot
    dr=len(dels)/ndel
    ok=br>=minrate and dr>=minrate
    rows=[]
    for r in base.itertuples(index=False):
        key=str(r.skeleton_key)
        bs=str(r.source)
        bt=str(r.target)
        bw=float(r.weight)
        ba=abs(bw)
        bsign=int(r.sign)
        prior=bool(r.direct_motif_prior_support)

        brec=[x.get(key) for x in boots if key in x]
        drec=[x.get(key) for x in dels if key in x]
        bootsup=float(np.mean([x["in_topk"] for x in brec])) if brec else 0.0
        delsup=float(np.mean([x["in_topk"] for x in drec])) if drec else 0.0
        selected=[
            x for x in (brec+drec)
            if x["in_topk"]
        ]
        dirc=float(np.mean([
            x["source"]==bs and x["target"]==bt for x in selected
        ])) if selected else 0.0
        signc=float(np.mean([
            x["sign"]==bsign for x in selected
        ])) if selected else 0.0
        ratios=[
            x["abs_weight"]/max(ba,1e-12) for x in selected
        ]
        ranks=[x["rank"] for x in selected]
        status=mod.classify_native(
            bootsup,delsup,signc,dirc,ok
        )
        rows.append({
            "method":"giraffe",
            "method_family":"biologically_informed_matrix_factorization",
            "subtype":subtype,
            "n_samples":n,
            "small_subtype":bool(n<small),
            "gene_a":str(r.gene_a),
            "gene_b":str(r.gene_b),
            "source":bs,
            "target":bt,
            "skeleton_key":key,
            "candidate_rank":int(r.candidate_rank),
            "native_full_rank":float_or_nan(
                getattr(r,"native_full_rank",np.nan)
            ),
            "base_edge_score":ba,
            "base_weight":bw,
            "base_sign":bsign,
            "direct_motif_prior_support":prior,
            "bootstrap_support":bootsup,
            "sample_deletion_support":delsup,
            "direction_consistency":dirc,
            "sign_consistency":signc,
            "rebuild_abs_weight_ratio_median":mod.safe_median(ratios),
            "rebuild_rank_median":mod.safe_median(ranks),
            "bootstrap_success_rate":br,
            "deletion_success_rate":dr,
            "necessity_score":np.nan,
            "edge_sufficiency_score":np.nan,
            "necessity_evidence_status":"NOT_APPLICABLE_METHOD_SPECIFIC",
            "native_evidence_mode":"EXTERNAL_PRIOR_CONDITIONED_SAMPLE_STABILITY",
            "native_status":status,
            "warning_flags":mod.warning_flags(
                bootsup,signc,prior
            ),
            "information_condition":
                "target_expression_plus_cisbp_motif_plus_string_physical_ppi",
            "independent_evidence_eligibility":
                "CONDITIONAL_EXTERNAL_PRIOR",
            "graph_context_family_vote_eligibility":
                "NOT_ELIGIBLE_AS_INDEPENDENT_CF",
            "prior_context":
                "DIRECT_MOTIF_SEEDED" if prior
                else "NOT_DIRECT_MOTIF_SEEDED",
        })

    audited=pd.DataFrame(rows)
    return finalize_output(
        audited,
        run=run,
        ds=ds,
        dataset=dataset,
        method="giraffe",
        subtype=subtype,
        ratio=ratio,
        seed=seed,
        extra={
            "giraffe_repo":str(repo),
            "motif_prior":str(motifp),
            "motif_prior_sha256":sha256_file(motifp),
            "ppi_prior":str(ppip),
            "ppi_prior_sha256":sha256_file(ppip),
            "clean_fullfit_recovery":full_meta,
            "shared_rebuild_cache":str(cache),
            "bootstrap_repeats":nboot,
            "deletion_repeats":ndel,
            "bootstrap_success_rate":br,
            "deletion_success_rate":dr,
            "bootstrap_failures":bf,
            "deletion_failures":dfail,
            "external_prior_conditioned":True,
        },
        notes=[
            "GIRAFFE forced candidates recover their actual clean full-fit "
            "model-native score/direction/sign before sample-resampling audit.",
            "If the historical skeleton_candidates.csv was cleaned after formal "
            "publication, the clean full-fit is deterministically reconstructed "
            "from frozen expression/prior/seed provenance and cached.",
        ],
    )


# Resource preflight + dispatch + batch orchestrator

def tree_env_check(python: Path) -> dict[str,Any]:
    if not python.is_file(): raise FileNotFoundError(python)
    code='''import importlib,json,sys\nmods={}\nfor n in ["numpy","pandas","sklearn","dask","distributed","arboreto"]:\n    try:\n        m=importlib.import_module(n); mods[n]=getattr(m,"__version__","IMPORT_OK")\n    except Exception as e:\n        mods[n]="ERROR:"+repr(e)\nprint(json.dumps({"python":sys.executable,"mods":mods}))\n'''
    cp=subprocess.run([str(python),"-c",code],text=True,capture_output=True)
    return {"returncode":cp.returncode,"stdout":cp.stdout.strip(),"stderr":cp.stderr.strip(),"passed":cp.returncode==0 and "ERROR:" not in cp.stdout}


def preflight_unit(args, ds, prov, run: Path, dataset: str, method: str, subtype: int) -> dict[str,Any]:
    blind=load_blind(run,method,subtype); manp=clean_method_dir(ds,method)/"run_manifest.json"; audp=clean_audited(ds,method)
    if not manp.is_file(): raise FileNotFoundError(manp)
    details={"blind_rows":len(blind),"blind_sha256":sha256_file(run/"candidate_tables_blind"/f"{method}.parquet"),"clean_manifest":str(manp),"clean_audited":str(audp)}
    manifest=read_json(manp)
    if method=="wgcna":
        inv,sel,powp=_wgcna_paths(manifest,provenance_row(prov,dataset,subtype,"wgcna")); details.update(network_inventory=str(inv),candidate_selection=str(sel),frozen_power=str(powp))
    elif method in TREE_METHODS:
        final=args.root.resolve()/"network_assets"/dataset/method/f"subtype_{subtype}"/"final"; _,net=read_pair(final,"full_directed_network"); _,cand=read_pair(final,"candidate_edges_per_target"); details.update(tree_final=str(final),full_network=str(net),source_candidates=str(cand),execution_python=str(args.tree_grn_python.resolve()))
    elif method=="gesubnet":
        c=resolve_gesubnet_config(manifest)
        for k in ("asset_dir","legacy_engine_path"):
            p=Path(c[k]).resolve()
            if not p.exists(): raise FileNotFoundError(p)
        details.update(asset_dir=c["asset_dir"],legacy_engine_path=c["legacy_engine_path"])
    elif method=="dagma":
        cfg,defs=dagma_config(args.root.resolve()); details.update(effective_config=cfg.to_dict(),reconstruction_defaults=defs)
    elif method=="grnformer":
        details["fullfit_root"]=str(artifact_root(prov,dataset,subtype,method)); tf=resolve_grnformer_tf(manifest,args.grnformer_tf_file); repo=resolve_repo(manifest,args.grnformer_repo,DEFAULT_GRNFORMER_REPO,"grnformer"); ckpt=resolve_checkpoint(manifest,args.grnformer_checkpoint)
        if ckpt is None:
            fallback=repo/"Trainings"/"GRNFormer_epoch=26_valid_loss=0.645546.ckpt"
            if fallback.is_file(): ckpt=fallback.resolve()
        if ckpt is None: raise RuntimeError("Cannot resolve frozen GRNFormer checkpoint")
        details["tf_file"]=str(tf); details["repo"]=str(repo); details["checkpoint"]=str(ckpt)
    elif method=="regdiffusion":
        details["fullfit_root"]=str(artifact_root(prov,dataset,subtype,method)); details["repo"]=str(resolve_repo(manifest,args.regdiffusion_repo,DEFAULT_REGDIFFUSION_REPO,"regdiffusion")); rp=args.root.resolve()/"scripts/regdiffusion_native_audit.py"
        if not rp.is_file(): raise FileNotFoundError(rp)
    elif method=="giraffe":
        repo=resolve_repo(
            manifest,args.giraffe_repo,DEFAULT_GIRAFFE_REPO,"giraffe"
        )
        motifp=resolve_giraffe_prior_dataset(
            ds,dataset,manifest,"motif",args.giraffe_motif_prior
        )
        ppip=resolve_giraffe_prior_dataset(
            ds,dataset,manifest,"ppi",args.giraffe_ppi_prior
        )
        runner=args.root.resolve()/"scripts/giraffe_native_audit.py"
        if not runner.is_file():
            raise FileNotFoundError(runner)
        hp=historical_giraffe_fullfit(prov,dataset,subtype)
        clean_seed,seed_source=giraffe_clean_seed(manifest,subtype)
        details.update(
            repo=str(repo),
            motif_prior=str(motifp),
            ppi_prior=str(ppip),
            fullfit_mode=(
                "REUSE_HISTORICAL_FROZEN_FULLFIT"
                if hp is not None
                else "RECONSTRUCT_REFERENCE_BLIND_CLEAN_FULLFIT_AT_RUNTIME"
            ),
            historical_fullfit=str(hp) if hp is not None else "",
            clean_fullfit_seed=int(clean_seed),
            clean_seed_source=seed_source,
            native_runner=str(runner),
        )
    return details


def run_unit(args, contract, prov):
    dataset=args.unit_dataset.upper(); method=args.unit_method.lower(); subtype=int(args.unit_subtype); ratio=float(args.unit_ratio); seed=int(args.unit_seed); run=Path(args.unit_run_dir).resolve(); ds=ds_contract(contract,dataset)
    load_blind(run,method,subtype)
    print("="*96,flush=True); print(f"[STEP220 UNIT] {dataset}/{method}/s{subtype}/r{ratio}/seed{seed}",flush=True); print(f"[PYTHON] {sys.executable}",flush=True); print("="*96,flush=True)
    if args.resume and completed(run, method, ds):
        old_manifest = read_json(run/"01_native_audit"/method/"run_manifest.json")
        old_protocol = str(
            old_manifest.get("fei_extension", {}).get(
                "protocol", old_manifest.get("protocol", "UNKNOWN")
            )
        )
        print(
            f"[SKIP] verified scientifically compatible complete output "
            f"(existing_protocol={old_protocol}, current_protocol={PROTOCOL})",
            flush=True,
        )
        return read_json(
            run/"01_native_audit"/method/"validation_report.json"
        )
    out=run/"01_native_audit"/method
    if out.exists() and any(out.iterdir()):
        if not args.archive_incompatible: raise RuntimeError(f"Incomplete/incompatible output exists: {out}. Use --archive-incompatible.")
        archive_incompatible(run,method)
    if method in {"pearson","spearman"}: return run_correlation(args,ds,run,dataset,method,subtype,ratio,seed)
    if method=="wgcna": return run_wgcna(args,ds,prov,run,dataset,subtype,ratio,seed)
    if method in TREE_METHODS: return run_tree(args,ds,run,dataset,method,subtype,ratio,seed)
    if method=="gesubnet": return run_gesubnet(args,ds,run,dataset,subtype,ratio,seed)
    if method=="dagma": return run_dagma(args,ds,run,dataset,subtype,ratio,seed)
    if method=="grnformer": return run_grnformer(args,ds,prov,run,dataset,subtype,ratio,seed)
    if method=="regdiffusion": return run_regdiffusion(args,ds,prov,run,dataset,subtype,ratio,seed)
    if method=="giraffe": return run_giraffe(args,ds,prov,run,dataset,subtype,ratio,seed)
    raise ValueError(method)


def method_selector(v: str) -> int:
    s=str(v).strip().lower()
    if s.isdigit():
        i=int(s)
        if 0<=i<len(METHODS): return i
    if s in METHOD_INDEX: return METHOD_INDEX[s]
    raise argparse.ArgumentTypeError(f"Choose method name or index 0..{len(METHODS)-1}: {v}")


def selected_methods(args) -> list[str]:
    if args.methods:
        chosen=set(x.lower() for x in args.methods); return [m for m in METHODS if m in chosen]
    lo,hi=int(args.from_method),int(args.to_method)
    if lo>hi: raise ValueError("from-method > to-method")
    return METHODS[lo:hi+1]


def unit_command(args, row: pd.Series, interpreter: Path) -> list[str]:
    cmd=[str(interpreter),"-u",str(Path(__file__).resolve()),"--root",str(args.root.resolve()),"--step200-dir",str(args.step200_dir.resolve()),"--step210-dir",str(args.step210_dir.resolve()),"--output-dir",str(args.output_dir.resolve()),"--tree-grn-python",str(args.tree_grn_python.resolve()),"--device",args.device,"--cuda-index",str(args.cuda_index),"--n-workers",str(args.n_workers),"--threads-per-worker",str(args.threads_per_worker),"--memory-limit",args.memory_limit,"--n-jobs",str(args.n_jobs),"--dagma-threads",str(args.dagma_threads),"--unit","--unit-dataset",str(row["dataset"]),"--unit-method",str(row["method"]),"--unit-subtype",str(int(row["subtype"])),"--unit-ratio",str(float(row["ratio"])),"--unit-seed",str(int(row["seed"])),"--unit-run-dir",str(row["run_dir"])]
    cmd.append("--resume" if args.resume else "--no-resume")
    if args.archive_incompatible: cmd.append("--archive-incompatible")
    for flag,val in (("--grnformer-repo",args.grnformer_repo),("--grnformer-checkpoint",args.grnformer_checkpoint),("--grnformer-tf-file",args.grnformer_tf_file),("--regdiffusion-repo",args.regdiffusion_repo),("--giraffe-repo",args.giraffe_repo),("--giraffe-motif-prior",args.giraffe_motif_prior),("--giraffe-ppi-prior",args.giraffe_ppi_prior)):
        if val is not None: cmd += [flag,str(Path(val).resolve())]
    return cmd


def stream_command(cmd: list[str], log: Path, env: Optional[dict[str,str]] = None) -> int:
    log.parent.mkdir(parents=True,exist_ok=True); print("[CMD] "+" ".join(cmd),flush=True)
    with log.open("a",encoding="utf-8") as f:
        f.write(f"\n[{now_utc()}] CMD {' '.join(cmd)}\n")
        f.flush()
        p=subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert p.stdout is not None
        for line in p.stdout:
            print(line,end="",flush=True)
            f.write(line)
            f.flush()
        return int(p.wait())


def child_env_for_method(args, method: str) -> dict[str,str]:
    env=os.environ.copy()
    if method=="dagma":
        n=str(int(args.dagma_threads))
        for k in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "BLIS_NUM_THREADS",
        ):
            env[k]=n
        env.setdefault("OMP_WAIT_POLICY","PASSIVE")
    return env


def batch(args, contract, execution, prov):
    out=args.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True); methods=selected_methods(args); datasets=[x.upper() for x in args.datasets] if args.datasets else [str(x).upper() for x in contract["formal_grid"]["datasets"]]
    rows=execution[execution["dataset"].astype(str).str.upper().isin(datasets)&execution["method"].astype(str).str.lower().isin(methods)].copy(); na=rows[rows["planned_action"].astype(str).eq("PROPAGATE_NA_NO_RUN")].copy(); na.to_csv(out/"fei_native_na_units.csv",index=False); runnable=rows[rows["planned_action"].astype(str).eq("RUN_FEI")].copy()
    if runnable.empty: raise RuntimeError("No RUN_FEI units selected")
    runnable["method_order"]=runnable["method"].map(METHOD_INDEX); runnable=runnable.sort_values(["method_order","dataset","seed","subtype","ratio"],kind="mergesort").reset_index(drop=True); treecheck=tree_env_check(args.tree_grn_python.resolve())
    if TREE_METHODS.intersection(methods) and not treecheck["passed"]: raise RuntimeError(f"Tree-GRN environment failed: {treecheck}")
    if args.preflight_only:
        unique=runnable.drop_duplicates(["dataset","method","subtype"]); pre=[]
        for _,r in unique.iterrows():
            dataset=str(r["dataset"]).upper(); method=str(r["method"]).lower(); subtype=int(r["subtype"]); run=Path(str(r["run_dir"])).resolve()
            try: detail=preflight_unit(args,ds_contract(contract,dataset),prov,run,dataset,method,subtype); pre.append({"dataset":dataset,"method":method,"subtype":subtype,"status":"PASS","details":json.dumps(detail,ensure_ascii=False,default=str),"error":""})
            except Exception as exc: pre.append({"dataset":dataset,"method":method,"subtype":subtype,"status":"FAIL","details":"","error":f"{type(exc).__name__}: {exc}"})
        pdf=pd.DataFrame(pre); pp=out/"fei_native_preflight.csv"; pdf.to_csv(pp,index=False); fail=pdf[pdf["status"].eq("FAIL")]; pm={"protocol":PROTOCOL,"created_at_utc":now_utc(),"mode":"PREFLIGHT_ONLY","status":"PASS" if fail.empty else "FAIL","datasets":datasets,"methods":methods,"tree_environment":treecheck,"resource_units":len(pdf),"failed_units":len(fail),"reference_evidence_map_read":False,"native_audit_executed":False,"preflight_csv":str(pp)}; write_json(pm,out/"preflight_manifest.json"); print(f"[STEP220 PREFLIGHT] {pm['status']} resources={len(pdf)} failures={len(fail)}",flush=True)
        if not fail.empty: raise RuntimeError(f"Step220 preflight failed; inspect {pp}")
        return
    status=[]; sp=out/"fei_native_execution_status.csv"
    for pos,r in runnable.iterrows():
        dataset=str(r["dataset"]).upper(); method=str(r["method"]).lower(); subtype=int(r["subtype"]); ratio=float(r["ratio"]); seed=int(r["seed"]); run=Path(str(r["run_dir"])).resolve()
        if args.resume and completed(run,method): rec={"dataset":dataset,"method":method,"subtype":subtype,"ratio":ratio,"seed":seed,"status":"SKIPPED_COMPLETE","returncode":0,"runtime_sec":0.0,"run_dir":str(run),"log":""}; status.append(rec); pd.DataFrame(status).to_csv(sp,index=False); print(f"[SKIP {pos+1}/{len(runnable)}] {dataset}/{method}/s{subtype}/r{ratio}/seed{seed}",flush=True); continue
        interpreter=args.tree_grn_python.resolve() if method in TREE_METHODS else Path(sys.executable).resolve()
        log=out/"logs"/dataset/method/f"s{subtype}_r{fmt_ratio(ratio)}_seed{seed}.log"
        cmd=unit_command(args,r,interpreter)
        print(f"\n[RUN {pos+1}/{len(runnable)}] {dataset}/{method}/s{subtype}/r{ratio}/seed{seed}",flush=True)
        t=time.time()
        raw_rc=stream_command(cmd,log,env=child_env_for_method(args,method))
        verified_after_nonzero=False
        effective_rc=raw_rc
        if raw_rc!=0:
            try:
                unit_ds=ds_contract(contract,dataset)
                verified_after_nonzero=completed(run,method,unit_ds)
            except Exception:
                verified_after_nonzero=False
            if verified_after_nonzero:
                effective_rc=0
                print(
                    f"[RECOVER] child returncode={raw_rc}, but finalized output "
                    f"passes scientific completion verification; accepting unit.",
                    flush=True,
                )
        rec={
            "dataset":dataset,
            "method":method,
            "subtype":subtype,
            "ratio":ratio,
            "seed":seed,
            "status":(
                "PASSED_VERIFIED_AFTER_NONZERO_EXIT"
                if verified_after_nonzero
                else "PASSED" if effective_rc==0
                else "FAILED"
            ),
            "returncode":effective_rc,
            "raw_returncode":raw_rc,
            "verified_after_nonzero_exit":bool(verified_after_nonzero),
            "runtime_sec":time.time()-t,
            "run_dir":str(run),
            "log":str(log),
        }
        status.append(rec)
        pd.DataFrame(status).to_csv(sp,index=False)
        if effective_rc!=0 and args.fail_fast:
            break
    sdf=pd.DataFrame(status); failures=sdf[sdf["returncode"].ne(0)] if not sdf.empty else pd.DataFrame(); done=int(sdf["returncode"].eq(0).sum()) if not sdf.empty else 0; expected=len(runnable); final="PASS" if done==expected and failures.empty else "FAIL"; manifest={"protocol":PROTOCOL,"created_at_utc":now_utc(),"status":final,"root":str(args.root.resolve()),"step200_dir":str(args.step200_dir.resolve()),"step210_dir":str(args.step210_dir.resolve()),"datasets":datasets,"methods":methods,"execution_order":"method -> dataset -> seed -> subtype -> ratio","tree_environment":treecheck,"counts":{"selected_run_units":expected,"completed_or_skipped":done,"failed_units":len(failures),"propagated_na_units":len(na)},"scientific_semantics":{"candidate_tables_blind_only_for_native_audit":True,"labels_read_only_after_audit_for_validation":True,"reference_evidence_map_read":False,"benchmark_n1_n1cf_read":False,"synthetic_truth_read":False,"clean_baselines_modified":False,"brca_framework_modified":False,"giraffe_missing_intermediate_policy":"RECONSTRUCT_REFERENCE_BLIND_CLEAN_FULLFIT_FROM_FROZEN_CONTRACT","dagma_preflight_import_fix":"FRAMEWORK_ROOT_INSERTED_BEFORE_ADAPTER_IMPORT","grnformer_repo_resolution_fix":"FROZEN_EXTERNAL_REPO_CASE_CORRECT_AND_RUN_DIRS_EXCLUDED","endpoint_resolution_fix":"REQUIRE_COMPLETE_NONEMPTY_ENDPOINT_COLUMNS_BEFORE_SELECTION","resume_compatibility_policy":"SCIENTIFIC_HASH_AND_FIREWALL_COMPATIBILITY_ACROSS_STEP220_PATCH_VERSIONS","dagma_diagnostics_dir_fix":"EXPLICIT_ADAPTER_SUBTYPE_DAGMA_MKDIR_WHEN_BUILD_NETWORK_BYPASSED","dagma_native_exit_stability":"PREIMPORT_THREAD_ENV_PLUS_VERIFIED_FAST_EXIT_PLUS_PARENT_POSTEXIT_VERIFICATION","grnformer_multicancer_input_fix":"PATCH_STAGE91_INPUT_READERS_TO_STEP126F_CONTRACT_ONLY;_CORE_ADAPTER_UNCHANGED","dagma_import_shadow_fix":"REMOVE_FRAMEWORK_ADAPTER_DIR_FROM_TOP_LEVEL_SYS_PATH_AND_VERIFY_DAGMA_LINEAR","dagma_reconstruction_gate":"FAIL_UNIT_IF_BOOTSTRAP_OR_DELETION_SUCCESS_BELOW_FROZEN_MINIMUM","grnformer_forced_extract_index_fix":"RESET_LOOKUP_INDEX_AFTER_LOC_TO_REMOVE_SKELETON_KEY_INDEX_COLUMN_AMBIGUITY"},"execution_status_csv":str(sp),"na_units_csv":str(out/"fei_native_na_units.csv")}; write_json(manifest,out/"run_manifest.json"); summary=["# Step220 Multi-Cancer FEI Native Audit v1.9","",f"- Status: **{final}**",f"- Datasets: `{', '.join(datasets)}`",f"- Methods: `{', '.join(methods)}`",f"- Selected RUN_FEI units: `{expected}`",f"- Completed/skipped: `{done}`",f"- Failed: `{len(failures)}`",f"- Propagated N/A: `{len(na)}`","","## Evidence firewall","","- Native Audit consumes blind candidate tables only: `True`","- Injection labels read only after audit for structural validation: `True`","- Reference Evidence Map read: `False`","- Benchmark/N1/N1-CF read: `False`","- Synthetic Truth read: `False`","","## Environment routing","",f"- Main Python: `{sys.executable}`",f"- Tree-GRN Python: `{args.tree_grn_python.resolve()}`","","## Next","","After Step220 PASS, proceed to Step230 contaminated Native Registry while preserving Step210 N/A states.",""]; (out/"summary.md").write_text("\n".join(summary),encoding="utf-8"); print(f"[STEP220] status={final} completed={done}/{expected} NA={len(na)} failures={len(failures)}",flush=True)
    if final!="PASS": raise RuntimeError("Step220 incomplete; inspect fei_native_execution_status.csv")


def build_parser():
    ap=argparse.ArgumentParser(description="Step220 generic multi-cancer FEI Native execution v1.9"); ap.add_argument("--root",type=Path,default=DEFAULT_ROOT); ap.add_argument("--step200-dir",type=Path,default=DEFAULT_STEP200); ap.add_argument("--step210-dir",type=Path,default=DEFAULT_STEP210); ap.add_argument("--output-dir",type=Path,default=DEFAULT_OUT); ap.add_argument("--tree-grn-python",type=Path,default=DEFAULT_TREE_PY); ap.add_argument("--datasets",nargs="+",default=None,choices=["GBM","LGG","OV","gbm","lgg","ov"]); ap.add_argument("--methods",nargs="+",default=None,choices=METHODS); ap.add_argument("--from-method",type=method_selector,default=0); ap.add_argument("--to-method",type=method_selector,default=len(METHODS)-1); ap.add_argument("--resume",action=argparse.BooleanOptionalAction,default=True); ap.add_argument("--fail-fast",action="store_true"); ap.add_argument("--archive-incompatible",action="store_true"); ap.add_argument("--preflight-only",action="store_true"); ap.add_argument("--device",default="cuda:0"); ap.add_argument("--cuda-index",default="0"); ap.add_argument("--n-workers",type=int,default=4); ap.add_argument("--threads-per-worker",type=int,default=1); ap.add_argument("--memory-limit",default="4GB"); ap.add_argument("--n-jobs",type=int,default=4); ap.add_argument("--dagma-threads",type=int,default=4); ap.add_argument("--grnformer-repo",type=Path,default=None); ap.add_argument("--grnformer-checkpoint",type=Path,default=None); ap.add_argument("--grnformer-tf-file",type=Path,default=None); ap.add_argument("--regdiffusion-repo",type=Path,default=None); ap.add_argument("--giraffe-repo",type=Path,default=None); ap.add_argument("--giraffe-motif-prior",type=Path,default=None); ap.add_argument("--giraffe-ppi-prior",type=Path,default=None); ap.add_argument("--unit",action="store_true"); ap.add_argument("--unit-dataset"); ap.add_argument("--unit-method"); ap.add_argument("--unit-subtype",type=int); ap.add_argument("--unit-ratio",type=float); ap.add_argument("--unit-seed",type=int); ap.add_argument("--unit-run-dir",type=Path); return ap


def main():
    args=build_parser().parse_args()
    if args.unit and args.unit_method=="dagma":
        for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS"): os.environ[k]=str(args.dagma_threads)
    contract,plan,execution,prov=load_contracts(args.step200_dir.resolve(),args.step210_dir.resolve())
    if args.unit:
        required={"unit_dataset":args.unit_dataset,"unit_method":args.unit_method,"unit_subtype":args.unit_subtype,"unit_ratio":args.unit_ratio,"unit_seed":args.unit_seed,"unit_run_dir":args.unit_run_dir}; miss=[k for k,v in required.items() if v is None]
        if miss: raise ValueError("Internal unit missing: "+", ".join(miss))
        dataset=args.unit_dataset.upper(); method=args.unit_method.lower(); subtype=int(args.unit_subtype); ratio=float(args.unit_ratio); seed=int(args.unit_seed); run=Path(args.unit_run_dir).resolve(); q=execution[(execution["dataset"].astype(str).str.upper()==dataset)&(execution["method"].astype(str).str.lower()==method)&pd.to_numeric(execution["subtype"],errors="coerce").eq(subtype)&pd.to_numeric(execution["ratio"],errors="coerce").eq(ratio)&pd.to_numeric(execution["seed"],errors="coerce").eq(seed)]
        if len(q)!=1 or str(q.iloc[0]["planned_action"])!="RUN_FEI": raise RuntimeError(f"Unit not authorized by Step210: rows={len(q)}")
        if Path(str(q.iloc[0]["run_dir"])).resolve()!=run: raise RuntimeError("run_dir differs from Step210 contract")
        result=run_unit(args,contract,prov)
        if method=="dagma":
            unit_ds=ds_contract(contract,dataset)
            if not completed(run,method,unit_ds):
                raise RuntimeError(
                    "DAGMA unit returned but finalized output did not pass "
                    "scientific completion verification."
                )
            print(
                "[DAGMA SAFE EXIT] finalized output verified; bypassing native "
                "interpreter teardown.",
                flush=True,
            )
            try:
                sys.stdout.flush()
                sys.stderr.flush()
            finally:
                os._exit(0)
        return
    batch(args,contract,execution,prov)


if __name__=="__main__": main()
