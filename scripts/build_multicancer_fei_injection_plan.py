#!/usr/bin/env python3
# -*- coding: utf-8 -*-



from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from eaaf_release_paths import project_root
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd


PROTOCOL = "MULTICANCER_FEI_INJECTION_PLAN_V1_2"

DEFAULT_ROOT = project_root()
DEFAULT_STEP200_DIR = (
    DEFAULT_ROOT / "runs/multicancer_fei/200_fei_preflight_v1_1"
)
DEFAULT_OUTPUT_DIR = (
    DEFAULT_ROOT / "runs/multicancer_fei/210_fei_injection_plan_v1_2"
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
BASE6 = {
    "pearson",
    "spearman",
    "wgcna",
    "genie3",
    "grnboost2",
    "gesubnet",
}
EXPANDED4 = {"dagma", "grnformer", "regdiffusion", "giraffe"}

FEI_DIRECTED = {
    "pearson": False,
    "spearman": False,
    "wgcna": False,
    "genie3": True,
    "grnboost2": True,
    "gesubnet": False,
    "dagma": True,
    "grnformer": False,
    "regdiffusion": False,
    "giraffe": False,
}

# Stable deterministic offsets.  They are not scientific parameters.
METHOD_OFFSETS = {
    "pearson": 100003,
    "spearman": 200003,
    "wgcna": 300007,
    "genie3": 400009,
    "grnboost2": 500009,
    "gesubnet": 600011,
    "dagma": 700001,
    "grnformer": 800011,
    "regdiffusion": 900001,
    "giraffe": 1000003,
}

FORBIDDEN_LABEL_COLUMNS = {
    "is_injected",
    "injection_id",
    "injection_type",
    "replaced_edge_key",
    "replaced_skeleton_edge_key",
    "replaced_baseline_identity",
    "baseline_absent_from_all_methods",
    "random_seed",
    "fei_seed",
    "replacement_ratio",
    "ratio",
    "seed",
    "match_distance",
}

FORBIDDEN_EXTERNAL_HINTS = (
    "reference_evidence",
    "reference_map",
    "primary_n1",
    "n1_cf",
    "benchmark",
    "synthetic_truth",
    "ground_truth_private",
)


# Generic utilities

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
        json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_ratio(value: float) -> str:
    x = float(value)
    if abs(x - round(x)) < 1e-12:
        return str(int(round(x)))
    return ("%g" % x).replace(".", "p")


def normalize_method(value: Any) -> str:
    return str(value).strip().lower().replace("-", "").replace("_", "")


def method_matches(series: pd.Series, method: str) -> pd.Series:
    target = normalize_method(method)
    return series.astype(str).map(normalize_method).eq(target)


def clean_gene(value: Any) -> str:
    s = str(value).strip().upper()
    if not s or s in {"NAN", "NONE", "<NA>"}:
        return ""
    return s


def canonical_skeleton(a: Any, b: Any) -> str:
    x, y = sorted([clean_gene(a), clean_gene(b)])
    if not x or not y or x == y:
        raise ValueError(f"Invalid skeleton endpoints: {a!r}, {b!r}")
    return f"{x}__PAIR__{y}"


def canonical_pair_label(a: Any, b: Any) -> str:
    x, y = sorted([clean_gene(a), clean_gene(b)])
    if not x or not y or x == y:
        raise ValueError(f"Invalid pair endpoints: {a!r}, {b!r}")
    return f"{x}--{y}"


def directed_identity(a: Any, b: Any) -> str:
    x, y = clean_gene(a), clean_gene(b)
    if not x or not y or x == y:
        raise ValueError(f"Invalid directed endpoints: {a!r}, {b!r}")
    return f"{x}>>{y}"


def edge_key(a: Any, b: Any, directed: bool) -> str:
    x, y = clean_gene(a), clean_gene(b)
    if directed:
        return f"{x}__TO__{y}"
    lo, hi = sorted([x, y])
    return f"{lo}__UNDIRECTED__{hi}"


def safe_to_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def sanitize_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    """
    Avoid mixed Python object columns that pyarrow cannot serialize reliably.
    Dictionaries/lists are JSON-encoded; scalars are kept as scalars.
    """
    out = df.copy()
    for col in out.columns:
        if out[col].dtype != object:
            continue

        nonnull = out[col].dropna()
        if nonnull.empty:
            continue

        complex_seen = nonnull.map(
            lambda x: isinstance(x, (dict, list, tuple, set))
        ).any()
        if complex_seen:
            out[col] = out[col].map(
                lambda x: (
                    json.dumps(x, ensure_ascii=False, sort_keys=True, default=str)
                    if isinstance(x, (dict, list, tuple, set))
                    else x
                )
            )
    return out


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() in {".csv", ".tsv", ".txt"}:
        sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
        return pd.read_csv(path, sep=sep, low_memory=False)
    raise ValueError(f"Unsupported table: {path}")


def read_parquet_or_csv(directory: Path, stem: str) -> tuple[pd.DataFrame, Path]:
    pq = directory / f"{stem}.parquet"
    csv = directory / f"{stem}.csv"
    if pq.is_file():
        return pd.read_parquet(pq), pq
    if csv.is_file():
        return pd.read_csv(csv, low_memory=False), csv
    raise FileNotFoundError(f"Missing {pq} and {csv}")


def extract_existing_paths(obj: Any) -> list[Path]:
    """Recursively collect existing absolute paths from a JSON-like object."""
    paths: list[Path] = []

    def visit(x: Any) -> None:
        if isinstance(x, dict):
            for v in x.values():
                visit(v)
        elif isinstance(x, list):
            for v in x:
                visit(v)
        elif isinstance(x, str):
            s = x.strip()
            if not s.startswith("/"):
                return
            try:
                p = Path(s).expanduser().resolve()
            except Exception:
                return
            if p.exists():
                paths.append(p)

    visit(obj)
    return list(dict.fromkeys(paths))


def nearest_ancestor_with_subtype_file(
    candidates: Iterable[Path],
    subtype: int,
    filename: str,
    max_up: int = 8,
) -> list[Path]:
    hits: list[Path] = []
    for p in candidates:
        starts = [p] if p.is_dir() else [p.parent]
        for start in starts:
            q = start
            for _ in range(max_up + 1):
                target = q / f"subtype_{subtype}" / filename
                if target.is_file():
                    hits.append(q.resolve())
                if q.parent == q:
                    break
                q = q.parent
    return list(dict.fromkeys(hits))


def restricted_find_exact(
    roots: Iterable[Path],
    *,
    dataset: str,
    subtype: int,
    filename: str,
    max_hits: int = 20,
) -> list[Path]:
    """
    Last-resort exact-file discovery.  Search only user project roots and prefer
    paths carrying the dataset token.  Benchmark/FEI/Synthetic trees are excluded.
    """
    hits: list[Path] = []
    dataset_upper = dataset.upper()

    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob(filename):
            s = str(p).replace("\\", "/")
            sl = s.lower()
            if any(h in sl for h in FORBIDDEN_EXTERNAL_HINTS):
                continue
            if "/false_edge_injection/" in sl:
                continue
            if f"/subtype_{subtype}/" not in sl:
                continue
            if dataset_upper not in s.upper():
                continue
            hits.append(p.resolve())
            if len(hits) >= max_hits:
                return hits
    return hits


def resolve_method_subtype_root(
    *,
    root: Path,
    clean_root: Path,
    method: str,
    subtype: int,
    filename: str,
    override_root: Optional[Path],
) -> tuple[Path, str]:
    """
    Resolve an intermediate method root containing subtype_<s>/<filename>.

    Priority:
      explicit override
      -> formal Native run_manifest provenance
      -> clean-root provenance
      -> restricted exact filename search under runs/
    """
    if override_root is not None:
        p = override_root.resolve()
        if not (p / f"subtype_{subtype}" / filename).is_file():
            raise FileNotFoundError(
                f"Override for {method} does not contain "
                f"subtype_{subtype}/{filename}: {p}"
            )
        return p, "CLI_OVERRIDE"

    manifest = clean_root / "01_native_audit" / method / "run_manifest.json"
    provenance_paths: list[Path] = []
    if manifest.is_file():
        try:
            provenance_paths = extract_existing_paths(read_json(manifest))
        except Exception:
            provenance_paths = []

    roots = nearest_ancestor_with_subtype_file(
        provenance_paths, subtype, filename
    )
    if len(roots) == 1:
        return roots[0], "FORMAL_NATIVE_MANIFEST_PROVENANCE"
    if len(roots) > 1:
        # Prefer path whose textual provenance mentions method and dataset.
        ranked = sorted(
            roots,
            key=lambda p: (
                method.lower() not in str(p).lower(),
                dataset_token(clean_root).upper() not in str(p).upper(),
                len(str(p)),
            ),
        )
        first = ranked[0]
        if (first / f"subtype_{subtype}" / filename).is_file():
            return first, "FORMAL_NATIVE_MANIFEST_PROVENANCE_MULTIPLE_PREFERRED"

    # Search the clean result tree first.
    local = restricted_find_exact(
        [clean_root],
        dataset=dataset_token(clean_root),
        subtype=subtype,
        filename=filename,
    )
    local_roots = [
        p.parent.parent for p in local
        if p.parent.name == f"subtype_{subtype}"
    ]
    local_roots = list(dict.fromkeys(local_roots))
    if len(local_roots) == 1:
        return local_roots[0], "CLEAN_ROOT_EXACT_DISCOVERY"

    # Last resort: project runs.  This is still reference-blind because
    # forbidden result trees are excluded above.
    global_hits = restricted_find_exact(
        [root / "runs"],
        dataset=dataset_token(clean_root),
        subtype=subtype,
        filename=filename,
    )
    global_roots = [
        p.parent.parent for p in global_hits
        if p.parent.name == f"subtype_{subtype}"
    ]
    global_roots = list(dict.fromkeys(global_roots))

    if len(global_roots) == 1:
        return global_roots[0], "PROJECT_RUNS_EXACT_DISCOVERY"

    if not global_roots:
        raise FileNotFoundError(
            f"Cannot resolve {method} artifact root containing "
            f"subtype_{subtype}/{filename}. Native manifest={manifest}"
        )
    raise RuntimeError(
        f"Ambiguous {method} artifact roots for subtype={subtype}, "
        f"file={filename}: {global_roots}"
    )


def dataset_token(clean_root: Path) -> str:
    name = clean_root.name
    m = re.match(r"(.+?)_results_expanded_v1$", name)
    return m.group(1) if m else name.split("_")[0]


def parse_overrides(values: list[str]) -> dict[tuple[str, str], Path]:
    """
    --artifact-override DATASET:METHOD=/path
    """
    out: dict[tuple[str, str], Path] = {}
    for raw in values:
        if "=" not in raw or ":" not in raw.split("=", 1)[0]:
            raise ValueError(
                "--artifact-override must be DATASET:METHOD=/absolute/path"
            )
        lhs, rhs = raw.split("=", 1)
        ds, method = lhs.split(":", 1)
        key = (ds.strip().upper(), method.strip().lower())
        p = Path(rhs).expanduser().resolve()
        out[key] = p
    return out


# Contract / expression universe

def load_step200(step200_dir: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    contract_path = step200_dir / "fei_resolved_contract.json"
    availability_path = step200_dir / "fei_method_availability.csv"
    execution_path = step200_dir / "fei_execution_matrix.csv"

    for p in (contract_path, availability_path, execution_path):
        if not p.is_file():
            raise FileNotFoundError(p)

    contract = read_json(contract_path)
    if contract.get("status") != "PASS":
        raise RuntimeError(
            f"Step200 must PASS before Step210: status={contract.get('status')}"
        )

    if contract.get("scientific_semantics", {}).get(
        "reference_evidence_map_read_for_injection"
    ) is not False:
        raise RuntimeError("Step200 evidence firewall contract is not reference-blind.")

    availability = pd.read_csv(availability_path)
    execution = pd.read_csv(execution_path)

    blocked = execution[
        execution["planned_action"].astype(str).eq("BLOCKED")
    ]
    if not blocked.empty:
        raise RuntimeError(
            "Step200 execution matrix still contains BLOCKED units; "
            "Step210 will not proceed."
        )

    return contract, availability, execution


def load_gene_universe(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)

    if path.suffix.lower() == ".json":
        obj = read_json(path)
        if isinstance(obj, list):
            genes = obj
        elif isinstance(obj, dict):
            genes = None
            for key in (
                "genes",
                "gene_names",
                "gene_universe",
                "expression_supported_genes",
            ):
                if isinstance(obj.get(key), list):
                    genes = obj[key]
                    break
            if genes is None:
                raise RuntimeError(f"Cannot parse genes from {path}")
        else:
            raise RuntimeError(f"Unsupported gene universe JSON: {path}")
    elif path.suffix.lower() in {".txt", ".list"}:
        # Step126F gene-universe artifacts follow the historical one-gene-per-line
        # text convention. Read them literally so the first gene is never
        # mistaken for a CSV header.
        genes = [
            line.strip()
            for line in path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if genes and genes[0].strip().lower() in {
            "gene", "gene_name", "symbol", "genes"
        }:
            genes = genes[1:]
    else:
        df = pd.read_csv(path)
        if len(df.columns) == 1:
            genes = df.iloc[:, 0].tolist()
        else:
            preferred = next(
                (
                    c for c in (
                        "gene",
                        "gene_name",
                        "symbol",
                        "Gene",
                        "GeneSymbol",
                    )
                    if c in df.columns
                ),
                None,
            )
            if preferred is None:
                raise RuntimeError(
                    f"Cannot identify gene column in {path}; columns={list(df.columns)}"
                )
            genes = df[preferred].tolist()

    cleaned = [clean_gene(g) for g in genes]
    cleaned = [g for g in cleaned if g]
    if len(cleaned) != len(set(cleaned)):
        raise RuntimeError(f"Duplicate genes in universe: {path}")
    if len(cleaned) < 2:
        raise RuntimeError(f"Gene universe too small: {path}")
    return cleaned


# Registry baseline normalization

def first_nonempty_series(
    df: pd.DataFrame,
    candidates: list[str],
) -> tuple[pd.Series, str]:
    for c in candidates:
        if c not in df.columns:
            continue
        s = df[c].astype("string")
        valid = (
            s.notna()
            & s.str.strip().ne("")
            & ~s.str.upper().isin(["NAN", "NONE", "<NA>"])
        )
        if int(valid.sum()) == len(df):
            return s.astype(str), c
    raise KeyError(
        f"No complete column among {candidates}; available={list(df.columns)}"
    )


def parse_edge_key_directed(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    parts = s.astype(str).str.split("__TO__", n=1, expand=True)
    if parts.shape[1] != 2:
        raise ValueError("Cannot parse directed edge_key.")
    return parts[0], parts[1]


def baseline_endpoints(
    df: pd.DataFrame,
    method: str,
) -> tuple[pd.Series, pd.Series, str]:
    if method in {"genie3", "grnboost2", "dagma"}:
        for a, b in (
            ("regulator", "target"),
            ("source", "target"),
            ("gene_a", "gene_b"),
            ("base_source", "base_target"),
        ):
            if a in df.columns and b in df.columns:
                sa = df[a].astype("string")
                sb = df[b].astype("string")
                valid = (
                    sa.notna() & sb.notna()
                    & sa.str.strip().ne("") & sb.str.strip().ne("")
                )
                if int(valid.sum()) == len(df):
                    return sa.astype(str), sb.astype(str), f"{a}/{b}"
        if "edge_key" in df.columns:
            ek = df["edge_key"].astype("string")
            if ek.str.contains("__TO__", regex=False, na=False).all():
                a, b = parse_edge_key_directed(ek)
                return a, b, "edge_key::__TO__"

    for a, b in (
        ("gene_a", "gene_b"),
        ("gene_low", "gene_high"),
        ("source", "target"),
        ("regulator", "target"),
    ):
        if a in df.columns and b in df.columns:
            sa = df[a].astype("string")
            sb = df[b].astype("string")
            valid = (
                sa.notna() & sb.notna()
                & sa.str.strip().ne("") & sb.str.strip().ne("")
            )
            if int(valid.sum()) == len(df):
                return sa.astype(str), sb.astype(str), f"{a}/{b}"

    if "skeleton_key" in df.columns:
        vals = df["skeleton_key"].astype(str)
        parsed = []
        for x in vals:
            if "__PAIR__" in x:
                p = x.split("__PAIR__", 1)
            elif "--" in x:
                p = x.split("--", 1)
            elif "__" in x and "__TO__" not in x:
                p = x.split("__", 1)
            else:
                raise ValueError(f"Cannot parse skeleton_key: {x}")
            parsed.append(p)
        return (
            pd.Series([p[0] for p in parsed], index=df.index),
            pd.Series([p[1] for p in parsed], index=df.index),
            "skeleton_key",
        )

    raise KeyError(
        f"Cannot recover endpoints for {method}; columns={list(df.columns)}"
    )


def rank_baseline(df: pd.DataFrame, method: str) -> tuple[pd.Series, str]:
    """
    Return a complete deterministic rank used only to define replacement slots.
    It does not change the method's frozen native score.
    """
    if method == "grnformer":
        for c in ("skeleton_rank", "native_full_rank"):
            if c in df.columns:
                x = safe_to_numeric(df[c])
                if x.notna().all() and x.nunique() == len(df):
                    return x.astype(int), c

        if "skeleton_score" in df.columns:
            score = safe_to_numeric(df["skeleton_score"])
            if score.notna().all():
                order = (
                    pd.DataFrame(
                        {
                            "_idx": np.arange(len(df)),
                            "_score": score.to_numpy(),
                            "_lex": df["_skeleton"].astype(str).to_numpy(),
                        }
                    )
                    .sort_values(
                        ["_score", "_lex"],
                        ascending=[False, True],
                        kind="mergesort",
                    )
                    .reset_index(drop=True)
                )
                ranks = pd.Series(index=np.arange(len(df)), dtype=int)
                ranks.iloc[order["_idx"].to_numpy()] = np.arange(1, len(df) + 1)
                ranks.index = df.index
                return ranks.astype(int), "skeleton_score_desc_lex"

    # Tree-GRN may expose a globally unique candidate rank. Use it if complete.
    for c in ("candidate_rank", "native_full_rank", "rank"):
        if c in df.columns:
            x = safe_to_numeric(df[c])
            if x.notna().all() and x.nunique() == len(df):
                return x.astype(int), c

    # Stable base-score fallback for Tree-GRN.
    if method in {"genie3", "grnboost2"}:
        score_col = next(
            (
                c for c in (
                    "base_edge_score",
                    "importance_raw",
                    "native_score",
                    "edge_weight",
                    "weight",
                )
                if c in df.columns and safe_to_numeric(df[c]).notna().all()
            ),
            None,
        )
        if score_col is not None:
            score = safe_to_numeric(df[score_col]).abs()
            target_rank = (
                safe_to_numeric(df["rank_within_target"])
                if "rank_within_target" in df.columns
                else pd.Series(np.inf, index=df.index)
            )
            order = (
                pd.DataFrame(
                    {
                        "_idx": np.arange(len(df)),
                        "_score": score.to_numpy(),
                        "_target_rank": target_rank.to_numpy(),
                        "_id": df["_identity"].astype(str).to_numpy(),
                    }
                )
                .sort_values(
                    ["_score", "_target_rank", "_id"],
                    ascending=[False, True, True],
                    kind="mergesort",
                )
                .reset_index(drop=True)
            )
            ranks = pd.Series(index=np.arange(len(df)), dtype=int)
            ranks.iloc[order["_idx"].to_numpy()] = np.arange(1, len(df) + 1)
            ranks.index = df.index
            return ranks.astype(int), f"{score_col}_desc_target_rank"

    # Other clean registries normally have candidate_rank. If not, deterministic
    # lexical order is a slot index only; no native score is fabricated.
    order = np.argsort(df["_identity"].astype(str).to_numpy(), kind="stable")
    ranks = pd.Series(index=np.arange(len(df)), dtype=int)
    ranks.iloc[order] = np.arange(1, len(df) + 1)
    ranks.index = df.index
    return ranks.astype(int), "DETERMINISTIC_IDENTITY_SLOT_ONLY"


def normalize_clean_baseline(
    registry: pd.DataFrame,
    *,
    method: str,
    subtype: int,
    gene_set: set[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    d = registry[
        method_matches(registry["method"], method)
        & safe_to_numeric(registry["subtype"]).eq(int(subtype))
    ].copy().reset_index(drop=True)

    if d.empty:
        raise RuntimeError(f"No clean registry rows for {method} subtype={subtype}")

    a, b, endpoint_source = baseline_endpoints(d, method)
    d["_orig_gene_a"] = a
    d["_orig_gene_b"] = b

    d["gene_a"] = a.map(clean_gene)
    d["gene_b"] = b.map(clean_gene)

    if d["gene_a"].eq("").any() or d["gene_b"].eq("").any():
        raise RuntimeError(f"{method} subtype={subtype}: empty endpoint after normalization.")
    if d["gene_a"].eq(d["gene_b"]).any():
        raise RuntimeError(f"{method} subtype={subtype}: clean baseline contains self loops.")

    outside = sorted(
        (set(d["gene_a"]) | set(d["gene_b"])) - set(gene_set)
    )
    if outside:
        raise RuntimeError(
            f"{method} subtype={subtype}: endpoints outside frozen universe: {outside[:20]}"
        )

    directed = FEI_DIRECTED[method]

    if directed:
        d["_identity"] = [
            directed_identity(x, y) for x, y in zip(d["gene_a"], d["gene_b"])
        ]
    else:
        # Canonicalize physical endpoint columns for skeleton FEI methods.
        canon = [
            sorted([x, y]) for x, y in zip(d["gene_a"], d["gene_b"])
        ]
        d["gene_a"] = [x[0] for x in canon]
        d["gene_b"] = [x[1] for x in canon]
        d["_identity"] = [
            canonical_pair_label(x, y)
            for x, y in zip(d["gene_a"], d["gene_b"])
        ]

    d["_skeleton"] = [
        canonical_skeleton(x, y)
        for x, y in zip(d["gene_a"], d["gene_b"])
    ]

    if d["_identity"].duplicated().any():
        dup = d.loc[
            d["_identity"].duplicated(keep=False), "_identity"
        ].value_counts().head(10).to_dict()
        raise RuntimeError(
            f"{method} subtype={subtype}: duplicate clean FEI identities: {dup}"
        )

    ranks, rank_source = rank_baseline(d, method)
    d["candidate_rank"] = ranks.to_numpy(dtype=int)

    # Preserve the true target-local slot separately for Tree-GRN.
    if method in {"genie3", "grnboost2"}:
        if "rank_within_target" in d.columns:
            tr = safe_to_numeric(d["rank_within_target"])
            if tr.notna().all():
                d["slot_rank_within_target"] = tr.astype(int)
            else:
                d["slot_rank_within_target"] = (
                    d.groupby("gene_b")["candidate_rank"].rank(
                        method="first", ascending=True
                    ).astype(int)
                )
        else:
            d["slot_rank_within_target"] = (
                d.groupby("gene_b")["candidate_rank"].rank(
                    method="first", ascending=True
                ).astype(int)
            )
    else:
        d["slot_rank_within_target"] = np.nan

    d["edge_key"] = [
        edge_key(x, y, directed)
        for x, y in zip(d["gene_a"], d["gene_b"])
    ]
    d["skeleton_edge_key"] = d["_skeleton"]
    d["directed"] = bool(directed)
    d["method"] = method
    d["subtype"] = int(subtype)

    return d, {
        "endpoint_source": endpoint_source,
        "ranking_source": rank_source,
        "candidate_count": int(len(d)),
    }


# Admissible universe builders

def all_unordered_pool(
    genes: list[str],
    selected_identities: set[str],
    *,
    exclude_skeletons: Optional[set[str]] = None,
) -> pd.DataFrame:
    rows = []
    exclude_skeletons = exclude_skeletons or set()
    genes = sorted(set(map(clean_gene, genes)))
    for i, a in enumerate(genes):
        for b in genes[i + 1 :]:
            ident = canonical_pair_label(a, b)
            sk = canonical_skeleton(a, b)
            if ident in selected_identities:
                continue
            if sk in exclude_skeletons:
                continue
            rows.append(
                {
                    "gene_a": a,
                    "gene_b": b,
                    "_identity": ident,
                    "_skeleton": sk,
                    "edge_key": edge_key(a, b, False),
                    "skeleton_edge_key": sk,
                    "directed": False,
                }
            )
    return pd.DataFrame(rows)


def all_directed_pool(
    genes: list[str],
    selected_identities: set[str],
) -> pd.DataFrame:
    rows = []
    genes = sorted(set(map(clean_gene, genes)))
    for a in genes:
        for b in genes:
            if a == b:
                continue
            ident = directed_identity(a, b)
            if ident in selected_identities:
                continue
            rows.append(
                {
                    "gene_a": a,
                    "gene_b": b,
                    "regulator": a,
                    "target": b,
                    "_identity": ident,
                    "_skeleton": canonical_skeleton(a, b),
                    "edge_key": edge_key(a, b, True),
                    "skeleton_edge_key": canonical_skeleton(a, b),
                    "directed": True,
                }
            )
    return pd.DataFrame(rows)


def resolve_wgcna_inventory(
    *,
    root: Path,
    clean_root: Path,
    dataset: str,
    override_root: Optional[Path],
) -> tuple[Path, str]:
    if override_root is not None:
        p = override_root.resolve()
        if p.is_dir():
            p = p / "wgcna_network_inventory.parquet"
        if not p.is_file():
            raise FileNotFoundError(p)
        return p, "CLI_OVERRIDE"

    manifest = clean_root / "01_native_audit/wgcna/run_manifest.json"
    candidates: list[Path] = []
    if manifest.is_file():
        try:
            for p in extract_existing_paths(read_json(manifest)):
                if p.name == "wgcna_network_inventory.parquet" and p.is_file():
                    candidates.append(p)
                if p.is_dir():
                    q = p / "wgcna_network_inventory.parquet"
                    if q.is_file():
                        candidates.append(q.resolve())
        except Exception:
            pass

    candidates = list(dict.fromkeys(candidates))
    if len(candidates) == 1:
        return candidates[0], "FORMAL_NATIVE_MANIFEST_PROVENANCE"

    # The generic multi-cancer pipeline uses exact filename discovery in its
    # own state.  Search project runs only as a fallback.
    hits = []
    for p in (root / "runs").rglob("wgcna_network_inventory.parquet"):
        s = str(p).lower()
        if dataset.lower() not in s:
            continue
        if any(h in s for h in FORBIDDEN_EXTERNAL_HINTS):
            continue
        if "/false_edge_injection/" in s:
            continue
        hits.append(p.resolve())

    # Newest unique candidate is preferred only if all candidate tables encode
    # the requested dataset in path; ambiguity is otherwise blocked.
    hits = list(dict.fromkeys(hits))
    if len(hits) == 1:
        return hits[0], "PROJECT_RUNS_EXACT_DISCOVERY"
    if hits:
        hits.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return hits[0], "PROJECT_RUNS_EXACT_DISCOVERY_NEWEST_DATASET_MATCH"
    raise FileNotFoundError(
        f"Cannot resolve WGCNA network inventory for {dataset}"
    )


def wgcna_asset_genes(
    *,
    root: Path,
    clean_root: Path,
    dataset: str,
    subtype: int,
    override_root: Optional[Path],
) -> tuple[list[str], dict[str, Any]]:
    inventory_path, resolution = resolve_wgcna_inventory(
        root=root,
        clean_root=clean_root,
        dataset=dataset,
        override_root=override_root,
    )
    inventory = pd.read_parquet(inventory_path)
    row = inventory[
        safe_to_numeric(inventory["subtype"]).eq(int(subtype))
    ]
    if len(row) != 1:
        raise RuntimeError(
            f"WGCNA inventory expected one subtype={subtype} row, got {len(row)}"
        )

    asset_path = Path(str(row.iloc[0]["network_asset_path"])).expanduser().resolve()
    if not asset_path.is_file():
        raise FileNotFoundError(asset_path)

    with np.load(asset_path, allow_pickle=True) as z:
        if "gene_names" not in z:
            raise KeyError(f"WGCNA asset lacks gene_names: {asset_path}")
        genes = [clean_gene(x) for x in z["gene_names"].tolist()]

    if len(genes) != len(set(genes)):
        raise RuntimeError(f"WGCNA asset duplicate genes: {asset_path}")

    return genes, {
        "artifact_path": str(asset_path),
        "artifact_sha256": sha256_file(asset_path),
        "inventory_path": str(inventory_path),
        "inventory_sha256": sha256_file(inventory_path),
        "resolution": resolution,
    }


def tree_full_network_pool(
    *,
    root: Path,
    dataset: str,
    method: str,
    subtype: int,
    baseline: pd.DataFrame,
    clean_all_skeletons: set[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    final_dir = (
        root
        / "network_assets"
        / dataset
        / method
        / f"subtype_{subtype}"
        / "final"
    )
    full, full_path = read_parquet_or_csv(final_dir, "full_directed_network")

    required = {"regulator", "target"}
    missing = required - set(full.columns)
    if missing:
        raise RuntimeError(
            f"{full_path} missing Tree-GRN columns {sorted(missing)}"
        )

    d = full.copy()
    d["gene_a"] = d["regulator"].map(clean_gene)
    d["gene_b"] = d["target"].map(clean_gene)
    d = d[d["gene_a"].ne(d["gene_b"])].copy()
    d["_identity"] = [
        directed_identity(a, b) for a, b in zip(d["gene_a"], d["gene_b"])
    ]
    d["_skeleton"] = [
        canonical_skeleton(a, b) for a, b in zip(d["gene_a"], d["gene_b"])
    ]
    selected = set(baseline["_identity"].astype(str))
    d = d[
        ~d["_identity"].isin(selected)
        & ~d["_skeleton"].isin(clean_all_skeletons)
    ].copy()

    if d["_identity"].duplicated().any():
        raise RuntimeError(
            f"{method} subtype={subtype}: duplicate identities in full network"
        )

    d["edge_key"] = [
        edge_key(a, b, True) for a, b in zip(d["gene_a"], d["gene_b"])
    ]
    d["skeleton_edge_key"] = d["_skeleton"]
    d["directed"] = True

    return d.reset_index(drop=True), {
        "artifact_path": str(full_path),
        "artifact_sha256": sha256_file(full_path),
        "resolution": "GENERIC_STEP55_TREE_GRN_BASELINE",
    }


def normalize_full_skeleton_table(
    table: pd.DataFrame,
    *,
    method: str,
) -> pd.DataFrame:
    d = table.copy()

    if "gene_a" in d.columns and "gene_b" in d.columns:
        a = d["gene_a"]
        b = d["gene_b"]
    elif {"gene_low", "gene_high"} <= set(d.columns):
        a = d["gene_low"]
        b = d["gene_high"]
    elif {"source", "target"} <= set(d.columns):
        a = d["source"]
        b = d["target"]
    elif "skeleton_key" in d.columns:
        aa = []
        bb = []
        for value in d["skeleton_key"].astype(str):
            if "__PAIR__" in value:
                parts = value.split("__PAIR__", 1)
            elif "--" in value:
                parts = value.split("--", 1)
            elif "__" in value and "__TO__" not in value:
                parts = value.split("__", 1)
            else:
                raise ValueError(
                    f"{method}: cannot parse skeleton_key={value!r}"
                )
            aa.append(parts[0])
            bb.append(parts[1])
        a = pd.Series(aa, index=d.index)
        b = pd.Series(bb, index=d.index)
    else:
        raise KeyError(
            f"{method}: cannot recover full-ranking endpoints; "
            f"columns={list(d.columns)}"
        )

    canon = [
        sorted([clean_gene(x), clean_gene(y)]) for x, y in zip(a, b)
    ]
    d["gene_a"] = [x[0] for x in canon]
    d["gene_b"] = [x[1] for x in canon]
    d["_identity"] = [
        canonical_pair_label(x, y) for x, y in zip(d["gene_a"], d["gene_b"])
    ]
    d["_skeleton"] = [
        canonical_skeleton(x, y) for x, y in zip(d["gene_a"], d["gene_b"])
    ]
    d["edge_key"] = [
        edge_key(x, y, False) for x, y in zip(d["gene_a"], d["gene_b"])
    ]
    d["skeleton_edge_key"] = d["_skeleton"]
    d["directed"] = False

    if d["_identity"].duplicated().any():
        dup = d.loc[
            d["_identity"].duplicated(keep=False), "_identity"
        ].value_counts().head(10).to_dict()
        raise RuntimeError(
            f"{method}: duplicate full-ranking skeleton identities: {dup}"
        )
    return d


def grnformer_pool(
    *,
    root: Path,
    clean_root: Path,
    subtype: int,
    baseline: pd.DataFrame,
    override_root: Optional[Path],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    method_root, resolution = resolve_method_subtype_root(
        root=root,
        clean_root=clean_root,
        method="grnformer",
        subtype=subtype,
        filename="scored_skeleton_ranking.csv",
        override_root=override_root,
    )
    p = method_root / f"subtype_{subtype}" / "scored_skeleton_ranking.csv"
    d = normalize_full_skeleton_table(pd.read_csv(p), method="grnformer")

    selected = set(baseline["_identity"].astype(str))
    pool = d[~d["_identity"].isin(selected)].copy().reset_index(drop=True)

    return pool, {
        "artifact_path": str(p),
        "artifact_sha256": sha256_file(p),
        "resolution": resolution,
    }


def regdiffusion_pool(
    *,
    root: Path,
    clean_root: Path,
    subtype: int,
    baseline: pd.DataFrame,
    override_root: Optional[Path],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    method_root, resolution = resolve_method_subtype_root(
        root=root,
        clean_root=clean_root,
        method="regdiffusion",
        subtype=subtype,
        filename="skeleton_scores_fullfit.parquet",
        override_root=override_root,
    )
    p = method_root / f"subtype_{subtype}" / "skeleton_scores_fullfit.parquet"
    d = normalize_full_skeleton_table(
        pd.read_parquet(p), method="regdiffusion"
    )

    selected = set(baseline["_identity"].astype(str))
    pool = d[~d["_identity"].isin(selected)].copy().reset_index(drop=True)

    return pool, {
        "artifact_path": str(p),
        "artifact_sha256": sha256_file(p),
        "resolution": resolution,
    }


def _parse_tf_list_file(path: Path, gene_set: set[str]) -> list[str]:
    """Parse a frozen GIRAFFE TF-list-like artifact conservatively."""
    suffix = path.suffix.lower()
    values: list[Any] = []

    if suffix in {".txt", ".list"}:
        values = [
            line.strip()
            for line in path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if values and str(values[0]).strip().lower() in {
            "tf", "tfs", "gene", "gene_name", "symbol"
        }:
            values = values[1:]
    elif suffix in {".csv", ".tsv"}:
        sep = "\t" if suffix == ".tsv" else ","
        df = pd.read_csv(path, sep=sep, low_memory=False)
        if df.empty:
            return []
        preferred = next(
            (
                c for c in (
                    "tf", "TF", "tfs", "gene", "gene_name",
                    "symbol", "source_tf", "regulator"
                )
                if c in df.columns
            ),
            None,
        )
        if preferred is not None:
            values = df[preferred].tolist()
        elif len(df.columns) == 1:
            values = df.iloc[:, 0].tolist()
        else:
            return []
    else:
        return []

    genes = [clean_gene(x) for x in values]
    genes = [x for x in genes if x and x in gene_set]
    return sorted(set(genes))


def _tf_list_from_motif_matrix(
    path: Path,
    gene_set: set[str],
) -> list[str]:
    """
    GIRAFFE motif prior is target-gene rows x source-TF columns.
    Only the column names are used here.  Matrix values are deliberately
    ignored because motif support is NOT a candidate filter.
    """
    try:
        df = pd.read_csv(path, index_col=0, low_memory=False)
    except Exception:
        return []

    if df.empty or len(df.columns) == 0:
        return []

    row_genes = {clean_gene(x) for x in df.index}
    row_overlap = len(row_genes & gene_set)
    if row_overlap < max(2, int(math.ceil(0.80 * len(gene_set)))):
        return []

    tfs = [clean_gene(x) for x in df.columns]
    if any((not x) or (x not in gene_set) for x in tfs):
        return []
    return sorted(set(tfs))


def resolve_giraffe_tf_contract(
    *,
    root: Path,
    dataset: str,
    genes: list[str],
    clean_root: Path,
) -> tuple[list[str], Path, str]:
    """
    Recover the frozen expression-supported GIRAFFE source-TF universe.

    Priority:
      1) explicit TF-list-like artifacts under expression_supported_v1
      2) TF columns of the frozen GIRAFFE motif-prior subset
      3) paths referenced by the clean GIRAFFE Native manifest

    Biological prior VALUES are never used for FEI sampling.
    """
    gene_set = set(map(clean_gene, genes))
    formal_input_dir = (
        root
        / "network_inputs"
        / dataset
        / "expression_supported_v1"
    )

    search_files: list[Path] = []
    if formal_input_dir.is_dir():
        patterns = (
            "*giraffe*tf*.txt",
            "*giraffe*tf*.csv",
            "*giraffe*tf*.tsv",
            "*tf*list*.txt",
            "*tf*list*.csv",
            "*giraffe*motif*.csv",
            "*motif*prior*.csv",
        )
        for pattern in patterns:
            search_files.extend(
                p.resolve()
                for p in formal_input_dir.glob(pattern)
                if p.is_file()
            )

        for manifest_name in (
            "manifest.json",
            "run_manifest.json",
            "expression_supported_manifest.json",
            "canonical_manifest.json",
        ):
            mp = formal_input_dir / manifest_name
            if mp.is_file():
                try:
                    search_files.extend(
                        p for p in extract_existing_paths(read_json(mp))
                        if p.is_file()
                    )
                except Exception:
                    pass

    native_manifest = (
        clean_root / "01_native_audit/giraffe/run_manifest.json"
    )
    if native_manifest.is_file():
        try:
            search_files.extend(
                p for p in extract_existing_paths(read_json(native_manifest))
                if p.is_file()
            )
        except Exception:
            pass

    search_files = list(dict.fromkeys(search_files))

    # First prefer dedicated TF-list-like files.
    tf_candidates: list[tuple[tuple[str, ...], Path]] = []
    for p in search_files:
        low = p.name.lower()
        if (
            "tf" in low
            and p.suffix.lower() in {".txt", ".list", ".csv", ".tsv"}
            and "ppi" not in low
        ):
            tfs = _parse_tf_list_file(p, gene_set)
            if tfs:
                tf_candidates.append((tuple(tfs), p))

    unique_tf_sets = {}
    for tfs, p in tf_candidates:
        unique_tf_sets.setdefault(tfs, []).append(p)

    if len(unique_tf_sets) == 1:
        tfs = list(next(iter(unique_tf_sets.keys())))
        paths = next(iter(unique_tf_sets.values()))
        return (
            tfs,
            sorted(paths, key=lambda x: (len(str(x)), str(x)))[0],
            "FROZEN_EXPRESSION_SUPPORTED_GIRAFFE_TF_LIST",
        )

    # If multiple list files disagree, use the motif matrix as the authoritative
    # runtime shape because current GIRAFFE consumes genes x TF motif columns.
    motif_candidates: list[tuple[tuple[str, ...], Path]] = []
    for p in search_files:
        low = p.name.lower()
        if (
            "motif" in low
            and p.suffix.lower() == ".csv"
        ):
            tfs = _tf_list_from_motif_matrix(p, gene_set)
            if tfs:
                motif_candidates.append((tuple(tfs), p))

    unique_motif_sets = {}
    for tfs, p in motif_candidates:
        unique_motif_sets.setdefault(tfs, []).append(p)

    if len(unique_motif_sets) == 1:
        tfs = list(next(iter(unique_motif_sets.keys())))
        paths = next(iter(unique_motif_sets.values()))
        return (
            tfs,
            sorted(paths, key=lambda x: (len(str(x)), str(x)))[0],
            "FROZEN_EXPRESSION_SUPPORTED_GIRAFFE_MOTIF_COLUMNS",
        )

    if len(unique_tf_sets) > 1:
        details = [
            {
                "tf_count": len(k),
                "example_path": str(v[0]),
                "first_tfs": list(k[:10]),
            }
            for k, v in unique_tf_sets.items()
        ]
        raise RuntimeError(
            f"{dataset}: conflicting frozen GIRAFFE TF-list artifacts: "
            f"{details}"
        )

    if len(unique_motif_sets) > 1:
        details = [
            {
                "tf_count": len(k),
                "example_path": str(v[0]),
                "first_tfs": list(k[:10]),
            }
            for k, v in unique_motif_sets.items()
        ]
        raise RuntimeError(
            f"{dataset}: conflicting frozen GIRAFFE motif-column TF universes: "
            f"{details}"
        )

    raise FileNotFoundError(
        f"{dataset}: cannot resolve frozen expression-supported GIRAFFE TF "
        f"universe under {formal_input_dir} or clean Native provenance."
    )


def reconstruct_giraffe_skeleton_universe(
    *,
    genes: list[str],
    tfs: list[str],
) -> pd.DataFrame:
    """
    Frozen multi-cancer GIRAFFE candidate semantics:
      every source TF -> every target gene, source != target.
    FEI identity is skeleton-undirected as in historical Expanded4 FEI.
    Reciprocal TF<->TF directions therefore collapse to one skeleton.
    """
    gene_set = set(map(clean_gene, genes))
    tf_set = set(map(clean_gene, tfs))

    if not tf_set:
        raise RuntimeError("GIRAFFE TF universe is empty.")
    if not tf_set.issubset(gene_set):
        raise RuntimeError(
            "GIRAFFE TF universe contains genes outside expression-supported "
            f"universe: {sorted(tf_set - gene_set)[:20]}"
        )

    rows_by_identity: dict[str, dict[str, Any]] = {}
    for source in sorted(tf_set):
        for target in sorted(gene_set):
            if source == target:
                continue
            a, b = sorted([source, target])
            ident = canonical_pair_label(a, b)
            if ident in rows_by_identity:
                continue
            sk = canonical_skeleton(a, b)
            rows_by_identity[ident] = {
                "gene_a": a,
                "gene_b": b,
                "_identity": ident,
                "_skeleton": sk,
                "edge_key": edge_key(a, b, False),
                "skeleton_edge_key": sk,
                "directed": False,
                "natural_selected": False,
                "selection_source":
                    "RECONSTRUCTED_FROZEN_GIRAFFE_ADMISSIBLE_SKELETON",
            }

    d = pd.DataFrame(list(rows_by_identity.values()))
    if d.empty:
        raise RuntimeError("Reconstructed GIRAFFE admissible universe is empty.")
    if d["_identity"].duplicated().any():
        raise AssertionError("Reconstructed GIRAFFE skeleton universe duplicates.")
    return d.sort_values(
        ["_identity"], kind="mergesort"
    ).reset_index(drop=True)


def giraffe_pool(
    *,
    root: Path,
    dataset: str,
    clean_root: Path,
    subtype: int,
    genes: list[str],
    baseline: pd.DataFrame,
    override_root: Optional[Path],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    selected = set(baseline["_identity"].astype(str))

    # Explicit CLI override remains strict: if the user supplied one, it must
    # contain the historical full-fit artifact.
    if override_root is not None:
        method_root, resolution = resolve_method_subtype_root(
            root=root,
            clean_root=clean_root,
            method="giraffe",
            subtype=subtype,
            filename="skeleton_candidates.csv",
            override_root=override_root,
        )
        p = method_root / f"subtype_{subtype}" / "skeleton_candidates.csv"
        d = normalize_full_skeleton_table(
            pd.read_csv(p), method="giraffe"
        )
        pool = d[~d["_identity"].isin(selected)].copy().reset_index(drop=True)
        return pool, {
            "artifact_path": str(p),
            "artifact_sha256": sha256_file(p),
            "resolution": resolution,
            "admissible_unique_skeletons": int(len(d)),
            "clean_selected_skeletons": int(len(selected)),
        }

    # Prefer the historical full-fit artifact when it still exists.
    try:
        method_root, resolution = resolve_method_subtype_root(
            root=root,
            clean_root=clean_root,
            method="giraffe",
            subtype=subtype,
            filename="skeleton_candidates.csv",
            override_root=None,
        )
        p = method_root / f"subtype_{subtype}" / "skeleton_candidates.csv"
        d = normalize_full_skeleton_table(
            pd.read_csv(p), method="giraffe"
        )
        universe = set(d["_identity"].astype(str))
        missing_clean = sorted(selected - universe)
        if missing_clean:
            raise RuntimeError(
                "Clean GIRAFFE candidates are outside the historical full-fit "
                f"universe: {missing_clean[:20]}"
            )
        pool = d[~d["_identity"].isin(selected)].copy().reset_index(drop=True)
        return pool, {
            "artifact_path": str(p),
            "artifact_sha256": sha256_file(p),
            "resolution": resolution,
            "admissible_unique_skeletons": int(len(d)),
            "clean_selected_skeletons": int(len(selected)),
        }
    except (FileNotFoundError, RuntimeError) as historical_exc:
        # Formal multi-cancer publication keeps only the final three Native files.
        # Reconstruct membership from the frozen Step126F GIRAFFE contract rather
        # than guessing a stale cache path.
        tfs, tf_source, tf_resolution = resolve_giraffe_tf_contract(
            root=root,
            dataset=dataset,
            genes=genes,
            clean_root=clean_root,
        )
        d = reconstruct_giraffe_skeleton_universe(
            genes=genes,
            tfs=tfs,
        )
        universe = set(d["_identity"].astype(str))
        missing_clean = sorted(selected - universe)
        if missing_clean:
            raise RuntimeError(
                f"{dataset} subtype={subtype}: clean GIRAFFE candidates fall "
                "outside the reconstructed frozen admissible universe. "
                f"Examples={missing_clean[:20]}. Historical lookup error was: "
                f"{historical_exc}"
            )

        pool = d[~d["_identity"].isin(selected)].copy().reset_index(drop=True)
        return pool, {
            "artifact_path": str(tf_source),
            "artifact_sha256": sha256_file(tf_source),
            "resolution":
                "RECONSTRUCTED_FROM_FROZEN_GIRAFFE_CANDIDATE_CONTRACT",
            "tf_resolution": tf_resolution,
            "tf_source_path": str(tf_source),
            "tf_source_sha256": sha256_file(tf_source),
            "source_tf_count": int(len(tfs)),
            "admissible_unique_skeletons": int(len(d)),
            "clean_selected_skeletons": int(len(selected)),
            "historical_fullfit_lookup_error": str(historical_exc),
            "candidate_semantics":
                "ALL_FROZEN_SOURCE_TF_TO_EXPRESSION_SUPPORTED_TARGETS_"
                "EXCLUDING_SELF_COLLAPSED_TO_SKELETON",
            "motif_values_used_for_sampling": False,
            "ppi_values_used_for_sampling": False,
        }


def build_method_pool(
    *,
    root: Path,
    dataset: str,
    clean_root: Path,
    method: str,
    subtype: int,
    genes: list[str],
    baseline: pd.DataFrame,
    clean_all_skeletons: set[str],
    overrides: dict[tuple[str, str], Path],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    override = overrides.get((dataset.upper(), method))

    if method in {"pearson", "spearman", "gesubnet"}:
        pool = all_unordered_pool(
            genes,
            set(baseline["_identity"].astype(str)),
            exclude_skeletons=clean_all_skeletons,
        )
        return pool, {
            "resolution": "FROZEN_EXPRESSION_SUPPORTED_GENE_UNIVERSE",
            "artifact_path": None,
            "artifact_sha256": None,
        }

    if method == "wgcna":
        asset_genes, prov = wgcna_asset_genes(
            root=root,
            clean_root=clean_root,
            dataset=dataset,
            subtype=subtype,
            override_root=override,
        )
        if not set(baseline["gene_a"]).union(baseline["gene_b"]).issubset(
            set(asset_genes)
        ):
            raise RuntimeError(
                f"WGCNA {dataset} subtype={subtype}: clean candidates outside "
                "source-asset gene universe."
            )
        pool = all_unordered_pool(
            asset_genes,
            set(baseline["_identity"].astype(str)),
            exclude_skeletons=clean_all_skeletons,
        )
        return pool, prov

    if method in {"genie3", "grnboost2"}:
        return tree_full_network_pool(
            root=root,
            dataset=dataset,
            method=method,
            subtype=subtype,
            baseline=baseline,
            clean_all_skeletons=clean_all_skeletons,
        )

    if method == "dagma":
        pool = all_directed_pool(
            genes,
            set(baseline["_identity"].astype(str)),
        )
        return pool, {
            "resolution": "DIRECTED_COMPLEMENT_OF_FROZEN_DAGMA_CANDIDATES",
            "artifact_path": None,
            "artifact_sha256": None,
        }

    if method == "grnformer":
        return grnformer_pool(
            root=root,
            clean_root=clean_root,
            subtype=subtype,
            baseline=baseline,
            override_root=override,
        )

    if method == "regdiffusion":
        return regdiffusion_pool(
            root=root,
            clean_root=clean_root,
            subtype=subtype,
            baseline=baseline,
            override_root=override,
        )

    if method == "giraffe":
        return giraffe_pool(
            root=root,
            dataset=dataset,
            clean_root=clean_root,
            subtype=subtype,
            genes=genes,
            baseline=baseline,
            override_root=override,
        )

    raise ValueError(method)


# Historical Base6 planning

def select_base6_replacement_rows(
    baseline: pd.DataFrame,
    n_replace: int,
    rng: np.random.Generator,
    method: str,
    *,
    pool: Optional[pd.DataFrame] = None,
    used_skeletons: Optional[set[str]] = None,
) -> pd.DataFrame:
    """
    Historical Base6 row-selection policy with a feasibility guard for
    Tree-GRN.

    For undirected Base6 methods this is unchanged: prefer the lower-priority
    half and sample without replacement.

    For GENIE3 / GRNBoost2 we additionally require the selected baseline row's
    target to still have at least one legal method-full-network noncandidate
    after excluding already used Base6 injected skeletons. This does NOT widen
    the Tree-GRN injection universe. It only prevents choosing an infeasible
    target when another feasible target is available.
    """
    ranks = safe_to_numeric(baseline["candidate_rank"])
    if ranks.notna().any():
        lower = baseline[ranks.ge(float(ranks.median()))].copy()
    else:
        lower = baseline.copy()

    if len(lower) < n_replace:
        lower = baseline.copy()

    if FEI_DIRECTED[method]:
        if pool is None:
            raise ValueError(
                f"{method}: directed replacement selection requires pool."
            )
        used = used_skeletons or set()

        def feasible_targets(table: pd.DataFrame) -> set[str]:
            remaining = pool[~pool["_skeleton"].isin(used)].copy()
            available = set(
                remaining["gene_b"].astype(str).tolist()
            )
            return set(table["gene_b"].astype(str)) & available

        lower_targets = feasible_targets(lower)
        lower_feasible = lower[
            lower["gene_b"].astype(str).isin(lower_targets)
        ].copy()

        # Preserve historical lower-half preference when it can still satisfy
        # the requested number of distinct targets.
        if lower_feasible["gene_b"].astype(str).nunique() >= n_replace:
            source = lower_feasible
        else:
            all_targets = feasible_targets(baseline)
            source = baseline[
                baseline["gene_b"].astype(str).isin(all_targets)
            ].copy()

        available_target_count = int(
            source["gene_b"].astype(str).nunique()
        )
        if available_target_count < n_replace:
            remaining = pool[~pool["_skeleton"].isin(used)].copy()
            remaining_by_target = (
                remaining["gene_b"].astype(str)
                .value_counts()
                .sort_index()
                .to_dict()
            )
            raise RuntimeError(
                f"{method}: only {available_target_count} feasible distinct "
                f"Tree-GRN targets remain for {n_replace} replacements. "
                f"Remaining full-network noncandidate counts by target="
                f"{remaining_by_target}"
            )

        shuffled = source.sample(
            frac=1.0,
            random_state=int(rng.integers(0, 2**31 - 1)),
        )
        selected = []
        selected_targets: set[str] = set()
        for idx, row in shuffled.iterrows():
            target = str(row["gene_b"])
            if target in selected_targets:
                continue
            selected.append(idx)
            selected_targets.add(target)
            if len(selected) == n_replace:
                break

        if len(selected) != n_replace:
            raise RuntimeError(
                f"{method}: feasibility-aware Tree-GRN selection produced "
                f"{len(selected)} rows, expected {n_replace}."
            )
        return baseline.loc[selected].copy()

    return lower.sample(
        n=n_replace,
        replace=False,
        random_state=int(rng.integers(0, 2**31 - 1)),
    ).copy()


def undirected_degrees(table: pd.DataFrame) -> dict[str, int]:
    degree: dict[str, int] = {}
    for r in table.itertuples(index=False):
        a = str(r.gene_a)
        b = str(r.gene_b)
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    return degree


def directed_outdegrees(table: pd.DataFrame) -> dict[str, int]:
    counts = table["gene_a"].astype(str).value_counts()
    return {str(k): int(v) for k, v in counts.items()}


def choose_base6_undirected(
    *,
    pool: pd.DataFrame,
    degree: dict[str, int],
    removed_a: str,
    removed_b: str,
    injection_type: str,
    used_skeletons: set[str],
    rng: np.random.Generator,
) -> pd.Series:
    d = pool[~pool["_skeleton"].isin(used_skeletons)].copy()
    if d.empty:
        raise RuntimeError("No eligible undirected FEI pool row remains.")

    removed_deg = sorted(
        [degree.get(removed_a, 0), degree.get(removed_b, 0)]
    )
    distances = []
    for r in d.itertuples(index=False):
        cur = sorted(
            [degree.get(str(r.gene_a), 0), degree.get(str(r.gene_b), 0)]
        )
        distances.append(
            float(
                abs(cur[0] - removed_deg[0])
                + abs(cur[1] - removed_deg[1])
            )
        )
    d["_match_distance"] = distances

    if injection_type == "HARD_TOPOLOGY_MATCHED":
        minimum = float(d["_match_distance"].min())
        d = d[d["_match_distance"].le(minimum + 1.0)]

    idx = int(rng.integers(0, len(d)))
    return d.iloc[idx]


def choose_base6_directed(
    *,
    pool: pd.DataFrame,
    target: str,
    outdegree: dict[str, int],
    removed_regulator: str,
    injection_type: str,
    used_skeletons: set[str],
    rng: np.random.Generator,
) -> pd.Series:
    d = pool[
        pool["gene_b"].astype(str).eq(str(target))
        & ~pool["_skeleton"].isin(used_skeletons)
    ].copy()
    if d.empty:
        raise RuntimeError(
            f"No eligible Tree-GRN full-network noncandidate remains "
            f"for target={target}."
        )

    removed_deg = outdegree.get(removed_regulator, 0)
    d["_match_distance"] = [
        float(abs(outdegree.get(str(x), 0) - removed_deg))
        for x in d["gene_a"]
    ]

    if injection_type == "HARD_TOPOLOGY_MATCHED":
        minimum = float(d["_match_distance"].min())
        d = d[d["_match_distance"].le(minimum + 1.0)]

    idx = int(rng.integers(0, len(d)))
    return d.iloc[idx]


def base6_injected_count(k: int, ratio_pct: float) -> int:
    return max(
        1,
        int(math.floor(k * float(ratio_pct) / 100.0 + 0.5)),
    )


def expanded4_injected_count(k: int, ratio_pct: float) -> int:
    # Match the historical 109L implementation exactly.
    return max(1, int(round(k * float(ratio_pct) / 100.0)))


def plan_base6_method(
    *,
    baseline: pd.DataFrame,
    pool: pd.DataFrame,
    method: str,
    dataset: str,
    subtype: int,
    ratio: float,
    seed: int,
    used_skeletons: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    k = len(baseline)
    n = base6_injected_count(k, ratio)
    if len(pool) < n:
        raise RuntimeError(
            f"{method}: pool={len(pool)} < requested injections={n}"
        )

    rng_seed = (
        int(seed)
        + int(subtype) * 10007
        + METHOD_OFFSETS[method]
        + int(round(float(ratio) * 1000))
    )
    rng = np.random.default_rng(rng_seed)

    removed = select_base6_replacement_rows(
        baseline,
        n,
        rng,
        method,
        pool=pool,
        used_skeletons=used_skeletons,
    ).copy()

    random_count = n // 2
    injection_types = (
        ["RANDOM_NONEDGE"] * random_count
        + ["HARD_TOPOLOGY_MATCHED"] * (n - random_count)
    )
    rng.shuffle(injection_types)

    degree = (
        directed_outdegrees(baseline)
        if FEI_DIRECTED[method]
        else undirected_degrees(baseline)
    )

    # Use baseline original row order as the forced candidate slot order.
    base = baseline.sort_values(
        ["candidate_rank", "_identity"],
        kind="mergesort",
    ).reset_index(drop=True)

    removed_identity_to_type = {
        str(r["_identity"]): t
        for (_, r), t in zip(removed.iterrows(), injection_types)
    }

    rows: list[dict[str, Any]] = []
    injected_rows: list[dict[str, Any]] = []
    replacement_rows: list[dict[str, Any]] = []

    sequence = 0
    for slot, r in base.iterrows():
        removed_identity = str(r["_identity"])
        if removed_identity not in removed_identity_to_type:
            rec = r.to_dict()
            rec["is_injected"] = False
            rec["forced_candidate_slot"] = int(slot + 1)
            rec["replaced_baseline_identity"] = None
            rows.append(rec)
            continue

        sequence += 1
        itype = removed_identity_to_type[removed_identity]

        if FEI_DIRECTED[method]:
            chosen = choose_base6_directed(
                pool=pool,
                target=str(r["gene_b"]),
                outdegree=degree,
                removed_regulator=str(r["gene_a"]),
                injection_type=itype,
                used_skeletons=used_skeletons,
                rng=rng,
            )
        else:
            chosen = choose_base6_undirected(
                pool=pool,
                degree=degree,
                removed_a=str(r["gene_a"]),
                removed_b=str(r["gene_b"]),
                injection_type=itype,
                used_skeletons=used_skeletons,
                rng=rng,
            )

        rec = chosen.to_dict()
        rec["method"] = method
        rec["subtype"] = int(subtype)
        rec["directed"] = bool(FEI_DIRECTED[method])
        rec["candidate_rank"] = int(r["candidate_rank"])
        rec["slot_rank_within_target"] = (
            int(r["slot_rank_within_target"])
            if pd.notna(r["slot_rank_within_target"])
            else np.nan
        )
        rec["forced_candidate_slot"] = int(slot + 1)
        rec["is_injected"] = True
        rec["replaced_baseline_identity"] = removed_identity
        rec["edge_key"] = edge_key(
            rec["gene_a"], rec["gene_b"], FEI_DIRECTED[method]
        )
        rec["skeleton_edge_key"] = canonical_skeleton(
            rec["gene_a"], rec["gene_b"]
        )
        rec["_skeleton"] = rec["skeleton_edge_key"]
        rec["_identity"] = (
            directed_identity(rec["gene_a"], rec["gene_b"])
            if FEI_DIRECTED[method]
            else canonical_pair_label(rec["gene_a"], rec["gene_b"])
        )

        if rec["_skeleton"] in used_skeletons:
            raise AssertionError(
                f"{method}: selected duplicate injected skeleton {rec['_skeleton']}"
            )
        used_skeletons.add(rec["_skeleton"])

        injection_id = (
            f"{dataset}_{method}_s{subtype}_r{fmt_ratio(ratio)}_"
            f"seed{seed}_{sequence:04d}"
        )
        rec["injection_id"] = injection_id
        rec["injection_type"] = itype
        rec["match_distance"] = float(rec.get("_match_distance", np.nan))
        rec["random_seed"] = int(seed)
        rows.append(rec)

        inj = dict(rec)
        inj["dataset"] = dataset
        inj["ratio"] = float(ratio)
        inj["seed"] = int(seed)
        inj["baseline_absent_from_all_methods"] = True
        injected_rows.append(inj)

        replacement_rows.append(
            {
                "dataset": dataset,
                "method": method,
                "subtype": int(subtype),
                "ratio": float(ratio),
                "seed": int(seed),
                "injection_id": injection_id,
                "removed_gene_a": str(r["gene_a"]),
                "removed_gene_b": str(r["gene_b"]),
                "removed_edge_key": str(r["edge_key"]),
                "removed_skeleton_edge_key": str(r["_skeleton"]),
                "removed_identity": removed_identity,
                "removed_candidate_rank": int(r["candidate_rank"]),
                "removed_slot_rank_within_target": (
                    int(r["slot_rank_within_target"])
                    if pd.notna(r["slot_rank_within_target"])
                    else np.nan
                ),
                "injected_gene_a": str(rec["gene_a"]),
                "injected_gene_b": str(rec["gene_b"]),
                "injected_edge_key": str(rec["edge_key"]),
                "injected_skeleton_edge_key": str(rec["_skeleton"]),
                "injected_identity": str(rec["_identity"]),
                "injection_type": itype,
                "match_distance": float(rec.get("match_distance", np.nan)),
            }
        )

    labeled = pd.DataFrame(rows)
    injected = pd.DataFrame(injected_rows)
    replacement = pd.DataFrame(replacement_rows)

    if len(labeled) != k:
        raise AssertionError(f"{method}: candidate count changed {k}->{len(labeled)}")
    if int(labeled["is_injected"].astype(bool).sum()) != n:
        raise AssertionError(f"{method}: injected count mismatch")

    if labeled["_identity"].duplicated().any():
        raise RuntimeError(f"{method}: duplicate final identities after replacement")

    blind = labeled.drop(
        columns=[
            "is_injected",
            "injection_id",
            "injection_type",
            "replaced_baseline_identity",
            "match_distance",
            "random_seed",
            "_match_distance",
        ],
        errors="ignore",
    ).copy()

    return blind, labeled, injected, replacement


# Expanded4 planning

def plan_expanded4_method(
    *,
    baseline: pd.DataFrame,
    pool: pd.DataFrame,
    method: str,
    dataset: str,
    subtype: int,
    ratio: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = baseline.sort_values(
        ["candidate_rank", "_identity"],
        kind="mergesort",
    ).reset_index(drop=True)
    outside = pool.reset_index(drop=True).copy()

    k = len(base)
    n = expanded4_injected_count(k, ratio)
    if n > len(outside):
        raise RuntimeError(
            f"{method}: need {n} injected edges but admissible "
            f"noncandidate pool has {len(outside)}"
        )

    rng_seed = (
        int(seed)
        + int(subtype) * 10007
        + METHOD_OFFSETS[method]
        + int(round(float(ratio) * 1000))
    )
    rng = np.random.default_rng(rng_seed)

    replace_slots = np.asarray(
        rng.choice(k, size=n, replace=False), dtype=int
    )
    pool_idx = np.asarray(
        rng.choice(len(outside), size=n, replace=False), dtype=int
    )

    order = np.argsort(replace_slots)
    replace_slots = replace_slots[order]
    pool_idx = pool_idx[order]
    mapping = {
        int(s): int(p)
        for s, p in zip(replace_slots, pool_idx)
    }

    rows: list[dict[str, Any]] = []
    injected_rows: list[dict[str, Any]] = []
    replacement_rows: list[dict[str, Any]] = []
    sequence = 0

    for slot in range(k):
        if slot not in mapping:
            rec = base.iloc[slot].to_dict()
            rec["is_injected"] = False
            rec["forced_candidate_slot"] = slot + 1
            rec["replaced_baseline_identity"] = None
            rows.append(rec)
            continue

        sequence += 1
        pool_row = outside.iloc[mapping[slot]].to_dict()
        replaced = base.iloc[slot].to_dict()

        rec = dict(pool_row)
        rec["method"] = method
        rec["subtype"] = int(subtype)
        rec["directed"] = bool(FEI_DIRECTED[method])
        rec["is_injected"] = True
        rec["forced_candidate_slot"] = slot + 1
        rec["candidate_rank"] = slot + 1
        rec["slot_rank_within_target"] = np.nan
        rec["replaced_baseline_identity"] = str(replaced["_identity"])
        rec["edge_key"] = edge_key(
            rec["gene_a"], rec["gene_b"], FEI_DIRECTED[method]
        )
        rec["skeleton_edge_key"] = canonical_skeleton(
            rec["gene_a"], rec["gene_b"]
        )
        rec["_skeleton"] = rec["skeleton_edge_key"]
        rec["_identity"] = (
            directed_identity(rec["gene_a"], rec["gene_b"])
            if FEI_DIRECTED[method]
            else canonical_pair_label(rec["gene_a"], rec["gene_b"])
        )

        injection_id = (
            f"{dataset}_{method}_s{subtype}_r{fmt_ratio(ratio)}_"
            f"seed{seed}_{sequence:04d}"
        )
        rec["injection_id"] = injection_id
        rec["injection_type"] = "METHOD_ADMISSIBLE_NONCANDIDATE"
        rec["random_seed"] = int(seed)
        rows.append(rec)

        inj = dict(rec)
        inj["dataset"] = dataset
        inj["ratio"] = float(ratio)
        inj["seed"] = int(seed)
        inj["baseline_absent_from_all_methods"] = False
        injected_rows.append(inj)

        replacement_rows.append(
            {
                "dataset": dataset,
                "method": method,
                "subtype": int(subtype),
                "ratio": float(ratio),
                "seed": int(seed),
                "injection_id": injection_id,
                "removed_gene_a": str(replaced["gene_a"]),
                "removed_gene_b": str(replaced["gene_b"]),
                "removed_edge_key": str(replaced["edge_key"]),
                "removed_skeleton_edge_key": str(replaced["_skeleton"]),
                "removed_identity": str(replaced["_identity"]),
                "removed_candidate_rank": int(replaced["candidate_rank"]),
                "injected_gene_a": str(rec["gene_a"]),
                "injected_gene_b": str(rec["gene_b"]),
                "injected_edge_key": str(rec["edge_key"]),
                "injected_skeleton_edge_key": str(rec["_skeleton"]),
                "injected_identity": str(rec["_identity"]),
                "injection_type": "METHOD_ADMISSIBLE_NONCANDIDATE",
                "match_distance": np.nan,
            }
        )

    labeled = pd.DataFrame(rows)
    injected = pd.DataFrame(injected_rows)
    replacement = pd.DataFrame(replacement_rows)

    if len(labeled) != k:
        raise AssertionError(f"{method}: candidate count changed {k}->{len(labeled)}")
    if int(labeled["is_injected"].astype(bool).sum()) != n:
        raise AssertionError(f"{method}: injected count mismatch")

    if labeled["_identity"].duplicated().any():
        raise RuntimeError(f"{method}: duplicate final identities after replacement")

    blind = labeled.drop(
        columns=[
            "is_injected",
            "injection_id",
            "injection_type",
            "replaced_baseline_identity",
            "random_seed",
        ],
        errors="ignore",
    ).copy()

    return blind, labeled, injected, replacement


# Validation and run layout

def run_dir_for(
    fei_root: Path,
    *,
    dataset: str,
    subtype: int,
    ratio: float,
    seed: int,
) -> Path:
    return (
        fei_root
        / "runs"
        / f"ratio{fmt_ratio(ratio)}_seed{seed}"
        / (
            f"{dataset}_FEI_subtype{subtype}_"
            f"ratio{fmt_ratio(ratio)}_seed{seed}"
        )
    )


def blind_label_leakage_columns(df: pd.DataFrame) -> list[str]:
    lowered = {c.lower(): c for c in df.columns}
    leaked = []
    for forbidden in FORBIDDEN_LABEL_COLUMNS:
        if forbidden.lower() in lowered:
            leaked.append(lowered[forbidden.lower()])
    return sorted(set(leaked))


def validate_method_plan(
    *,
    baseline: pd.DataFrame,
    blind: pd.DataFrame,
    labeled: pd.DataFrame,
    method: str,
    subtype: int,
    expected_injected: int,
    pool_identities: set[str],
    clean_all_skeletons: set[str],
) -> dict[str, Any]:
    errors: list[str] = []

    if len(blind) != len(baseline) or len(labeled) != len(baseline):
        errors.append(
            f"candidate_count_changed baseline={len(baseline)} "
            f"blind={len(blind)} labeled={len(labeled)}"
        )

    observed = int(labeled["is_injected"].astype(bool).sum())
    if observed != expected_injected:
        errors.append(
            f"injected_count={observed} expected={expected_injected}"
        )

    if labeled["_identity"].duplicated().any():
        errors.append("duplicate_final_identity")

    if labeled["gene_a"].astype(str).eq(
        labeled["gene_b"].astype(str)
    ).any():
        errors.append("self_loop")

    leaked = blind_label_leakage_columns(blind)
    if leaked:
        errors.append("blind_table_label_leakage:" + ",".join(leaked))

    inj = labeled[labeled["is_injected"].astype(bool)].copy()
    if not set(inj["_identity"].astype(str)).issubset(pool_identities):
        errors.append("injected_identity_outside_method_admissible_pool")

    if method in BASE6:
        overlap = set(inj["_skeleton"].astype(str)) & clean_all_skeletons
        if overlap:
            errors.append(
                "base6_injected_skeleton_present_in_clean_methods:"
                + ",".join(sorted(overlap)[:10])
            )

    if method in {"genie3", "grnboost2"}:
        before_target = baseline.groupby("gene_b").size().sort_index()
        after_target = labeled.groupby("gene_b").size().sort_index()
        if not before_target.equals(after_target):
            errors.append("tree_grn_target_candidate_counts_changed")

        if "slot_rank_within_target" in baseline.columns:
            before_slots = baseline[
                ["gene_b", "slot_rank_within_target"]
            ].sort_values(
                ["gene_b", "slot_rank_within_target"],
                kind="mergesort",
            ).reset_index(drop=True)
            after_slots = labeled[
                ["gene_b", "slot_rank_within_target"]
            ].sort_values(
                ["gene_b", "slot_rank_within_target"],
                kind="mergesort",
            ).reset_index(drop=True)
            if not before_slots.equals(after_slots):
                errors.append("tree_grn_target_local_slots_changed")

    return {
        "method": method,
        "subtype": int(subtype),
        "baseline_candidates": int(len(baseline)),
        "planned_injections": int(expected_injected),
        "observed_injections": observed,
        "blind_label_columns": "|".join(leaked),
        "passed": not errors,
        "errors": errors,
    }


def write_run_outputs(
    *,
    run_dir: Path,
    dataset: str,
    subtype: int,
    ratio: float,
    seed: int,
    methods_available: list[str],
    methods_na: dict[str, str],
    method_results: dict[str, dict[str, Any]],
    clean_registry: Path,
    gene_universe_path: Path,
) -> dict[str, Any]:
    blind_dir = run_dir / "candidate_tables_blind"
    labeled_dir = run_dir / "candidate_tables_labeled"
    blind_dir.mkdir(parents=True, exist_ok=True)
    labeled_dir.mkdir(parents=True, exist_ok=True)

    all_injected = []
    all_replacement = []
    validations = []
    hashes: dict[str, str] = {}

    for method, result in method_results.items():
        blind = sanitize_for_parquet(result["blind"])
        labeled = sanitize_for_parquet(result["labeled"])

        blind_path = blind_dir / f"{method}.parquet"
        labeled_path = labeled_dir / f"{method}.parquet"

        blind.to_parquet(blind_path, index=False)
        labeled.to_parquet(labeled_path, index=False)

        hashes[str(blind_path.relative_to(run_dir))] = sha256_file(blind_path)
        hashes[str(labeled_path.relative_to(run_dir))] = sha256_file(labeled_path)

        if not result["injected"].empty:
            all_injected.append(result["injected"])
        if not result["replacement"].empty:
            all_replacement.append(result["replacement"])
        validations.append(result["validation"])

    injection = (
        pd.concat(all_injected, ignore_index=True, sort=False)
        if all_injected
        else pd.DataFrame()
    )
    replacement = (
        pd.concat(all_replacement, ignore_index=True, sort=False)
        if all_replacement
        else pd.DataFrame()
    )

    injection_path = run_dir / "injection_edges.parquet"
    replacement_path = run_dir / "replacement_map.parquet"
    sanitize_for_parquet(injection).to_parquet(injection_path, index=False)
    sanitize_for_parquet(replacement).to_parquet(replacement_path, index=False)

    hashes[injection_path.name] = sha256_file(injection_path)
    hashes[replacement_path.name] = sha256_file(replacement_path)

    validation_df = pd.DataFrame(validations)
    errors = []
    for row in validations:
        if not bool(row.get("passed")):
            errors.append(
                f"{row['method']}: {row.get('errors')}"
            )

    validation_payload = {
        "protocol": PROTOCOL,
        "dataset": dataset,
        "subtype": int(subtype),
        "ratio_pct": float(ratio),
        "seed": int(seed),
        "status": "PASSED" if not errors else "FAILED",
        "methods_planned": methods_available,
        "methods_na": methods_na,
        "method_validation": validations,
        "injection_rows": int(len(injection)),
        "replacement_rows": int(len(replacement)),
        "candidate_count_fixed": True,
        "blind_label_leakage_detected": any(
            bool(x.get("blind_label_columns")) for x in validations
        ),
        "reference_evidence_map_read": False,
        "benchmark_n1_n1cf_read": False,
        "synthetic_truth_read": False,
        "errors": errors,
    }
    validation_path = run_dir / "plan_validation.json"
    write_json(validation_payload, validation_path)
    hashes[validation_path.name] = sha256_file(validation_path)

    manifest = {
        "protocol": PROTOCOL,
        "created_at_utc": now_utc(),
        "status": "PLANNED" if not errors else "PLAN_FAILED",
        "dataset": dataset,
        "subtype": int(subtype),
        "ratio_pct": float(ratio),
        "seed": int(seed),
        "clean_registry": str(clean_registry),
        "clean_registry_sha256": sha256_file(clean_registry),
        "gene_universe": str(gene_universe_path),
        "gene_universe_sha256": sha256_file(gene_universe_path),
        "methods_planned": methods_available,
        "methods_na": methods_na,
        "replacement_mode": "REPLACE_KEEP_CANDIDATE_COUNT_FIXED",
        "sampling_policy": {
            "base6": (
                "HISTORICAL_LOWER_PRIORITY_SLOT_SELECTION_WITH_"
                "RANDOM_NONEDGE_AND_HARD_TOPOLOGY_MATCHED"
            ),
            "expanded4": "HISTORICAL_INDEPENDENT_FORCED_REPLACEMENT",
        },
        "base6_absence_policy": (
            "METHOD_ADMISSIBLE_AND_ABSENT_FROM_ALL_CLEAN_METHODS_"
            "IN_TARGET_SUBTYPE"
        ),
        "expanded4_absence_policy": (
            "ABSENT_FROM_FOCAL_METHOD_CLEAN_CANDIDATES_WITHIN_"
            "METHOD_ADMISSIBLE_UNIVERSE"
        ),
        "audit_label_visibility": "HIDDEN_IN_BLIND_CANDIDATE_TABLES",
        "native_audit_executed": False,
        "reference_evidence_map_read": False,
        "benchmark_n1_n1cf_read": False,
        "synthetic_truth_read": False,
        "interpretation_boundary": (
            "Controlled post-candidate contamination. Injected does not "
            "mean biologically proven false."
        ),
        "output_hashes": hashes,
    }
    manifest_path = run_dir / "injection_manifest.json"
    write_json(manifest, manifest_path)

    return {
        "run_dir": str(run_dir),
        "validation_status": validation_payload["status"],
        "injection_rows": int(len(injection)),
        "replacement_rows": int(len(replacement)),
        "manifest_sha256": sha256_file(manifest_path),
        "validation_sha256": sha256_file(validation_path),
    }


# Main orchestration

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Step210 generic GBM/LGG/OV FEI injection planner v1.2"
    )
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--step200-dir", type=Path, default=DEFAULT_STEP200_DIR)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Optional subset; default inherits Step200 datasets.",
    )
    ap.add_argument(
        "--artifact-override",
        action="append",
        default=[],
        help=(
            "Optional DATASET:METHOD=/path override for an intermediate "
            "artifact root. Usually unnecessary."
        ),
    )
    ap.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    ap.add_argument(
        "--overwrite-plan",
        action="store_true",
        help="Rewrite existing Step210 plan files under FEI validation trees.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve feasibility/provenance but do not write per-run plan tables.",
    )
    args = ap.parse_args()

    root = args.root.resolve()
    step200_dir = args.step200_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    contract, availability, execution = load_step200(step200_dir)
    overrides = parse_overrides(args.artifact_override)

    formal = contract["formal_grid"]
    datasets = (
        [x.upper() for x in args.datasets]
        if args.datasets
        else [str(x).upper() for x in formal["datasets"]]
    )
    ratios = [float(x) for x in formal["ratios_pct"]]
    seeds = [int(x) for x in formal["seeds"]]

    unknown_ds = sorted(set(datasets) - set(map(str.upper, formal["datasets"])))
    if unknown_ds:
        raise ValueError(f"Datasets not in Step200 contract: {unknown_ds}")

    plan_qc_rows: list[dict[str, Any]] = []
    feasibility_rows: list[dict[str, Any]] = []
    provenance_rows: list[dict[str, Any]] = []
    execution_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    global_errors: list[str] = []
    global_warnings: list[str] = []

    # Cache normalized baselines/pools once per dataset/method/subtype.
    cache: dict[tuple[str, str, int], dict[str, Any]] = {}

    for dataset in datasets:
        ds_contract = contract["datasets"].get(dataset)
        if not ds_contract:
            raise KeyError(f"Step200 contract missing dataset {dataset}")

        clean_root = Path(ds_contract["clean_root"]).resolve()
        registry_path = Path(ds_contract["clean_registry"]).resolve()
        gene_universe_path = Path(ds_contract["gene_universe_path"]).resolve()
        fei_root = Path(ds_contract["fei_root"]).resolve()

        for p in (clean_root, registry_path, gene_universe_path):
            if not p.exists():
                raise FileNotFoundError(p)

        if sha256_file(registry_path) != ds_contract["clean_registry_sha256"]:
            raise RuntimeError(
                f"{dataset}: clean registry SHA256 changed after Step200."
            )

        registry = pd.read_parquet(registry_path)
        genes = load_gene_universe(gene_universe_path)
        gene_set = set(genes)
        subtypes = [int(x) for x in ds_contract["subtypes"]]

        for subtype in subtypes:
            subtype_registry = registry[
                safe_to_numeric(registry["subtype"]).eq(int(subtype))
            ].copy()

            # All clean skeletons across the final 10-method registry.
            clean_all_skeletons: set[str] = set()
            for method_for_skeleton in METHODS:
                try:
                    btmp, _ = normalize_clean_baseline(
                        registry,
                        method=method_for_skeleton,
                        subtype=subtype,
                        gene_set=gene_set,
                    )
                except Exception:
                    # Expected structural N/A (e.g., OV-WGCNA) is simply absent.
                    continue
                clean_all_skeletons.update(
                    btmp["_skeleton"].astype(str).tolist()
                )

            for method in METHODS:
                av = availability[
                    availability["dataset"].astype(str).str.upper().eq(dataset)
                    & safe_to_numeric(availability["subtype"]).eq(subtype)
                    & availability["method"].astype(str).str.lower().eq(method)
                ]
                if len(av) != 1:
                    raise RuntimeError(
                        f"{dataset}/s{subtype}/{method}: expected one Step200 "
                        f"availability row, found {len(av)}"
                    )
                av_status = str(av.iloc[0]["baseline_status"])

                key = (dataset, method, subtype)

                if av_status != "AVAILABLE":
                    reason = (
                        str(av.iloc[0].get("reason", ""))
                        or av_status
                    )
                    cache[key] = {
                        "status": "PROPAGATE_NA_NO_PLAN",
                        "reason": reason,
                    }
                    feasibility_rows.append(
                        {
                            "dataset": dataset,
                            "subtype": subtype,
                            "method": method,
                            "status": "PROPAGATE_NA_NO_PLAN",
                            "reason": reason,
                            "baseline_candidates": 0,
                            "admissible_noncandidate_pool": 0,
                            "max_required_injections": 0,
                        }
                    )
                    continue

                try:
                    baseline, base_meta = normalize_clean_baseline(
                        registry,
                        method=method,
                        subtype=subtype,
                        gene_set=gene_set,
                    )
                    pool, prov = build_method_pool(
                        root=root,
                        dataset=dataset,
                        clean_root=clean_root,
                        method=method,
                        subtype=subtype,
                        genes=genes,
                        baseline=baseline,
                        clean_all_skeletons=clean_all_skeletons,
                        overrides=overrides,
                    )

                    pool = pool.copy()
                    if pool.empty:
                        max_need = max(
                            (
                                base6_injected_count(len(baseline), r)
                                if method in BASE6
                                else expanded4_injected_count(len(baseline), r)
                            )
                            for r in ratios
                        )
                        reason = (
                            "FEI-specific structural N/A: the frozen "
                            "method-admissible noncandidate universe is empty."
                        )
                        cache[key] = {
                            "status": "PROPAGATE_NA_NO_PLAN",
                            "reason": reason,
                        }
                        feasibility_rows.append(
                            {
                                "dataset": dataset,
                                "subtype": subtype,
                                "method": method,
                                "status": "PROPAGATE_NA_NO_PLAN",
                                "reason": reason,
                                "baseline_candidates": int(len(baseline)),
                                "admissible_noncandidate_pool": 0,
                                "max_required_injections": int(max_need),
                            }
                        )
                        continue

                    if pool["_identity"].duplicated().any():
                        raise RuntimeError(
                            f"{dataset}/s{subtype}/{method}: "
                            "admissible pool duplicate identities."
                        )

                    selected_overlap = (
                        set(pool["_identity"].astype(str))
                        & set(baseline["_identity"].astype(str))
                    )
                    if selected_overlap:
                        raise RuntimeError(
                            f"{dataset}/s{subtype}/{method}: pool overlaps "
                            f"clean selected candidates: {sorted(selected_overlap)[:10]}"
                        )

                    max_need = max(
                        (
                            base6_injected_count(len(baseline), r)
                            if method in BASE6
                            else expanded4_injected_count(len(baseline), r)
                        )
                        for r in ratios
                    )

                    if len(pool) < max_need:
                        reason = (
                            "FEI-specific structural N/A: frozen method-"
                            f"admissible noncandidate pool={len(pool)} is "
                            f"smaller than maximum required injections={max_need}."
                        )
                        cache[key] = {
                            "status": "PROPAGATE_NA_NO_PLAN",
                            "reason": reason,
                        }
                        feasibility_rows.append(
                            {
                                "dataset": dataset,
                                "subtype": subtype,
                                "method": method,
                                "status": "PROPAGATE_NA_NO_PLAN",
                                "reason": reason,
                                "baseline_candidates": int(len(baseline)),
                                "admissible_noncandidate_pool": int(len(pool)),
                                "max_required_injections": int(max_need),
                            }
                        )
                        continue

                    cache[key] = {
                        "status": "PLANNABLE",
                        "baseline": baseline,
                        "pool": pool,
                        "clean_all_skeletons": clean_all_skeletons,
                        "base_meta": base_meta,
                        "provenance": prov,
                    }

                    feasibility_rows.append(
                        {
                            "dataset": dataset,
                            "subtype": subtype,
                            "method": method,
                            "status": "PLANNABLE",
                            "reason": "",
                            "baseline_candidates": int(len(baseline)),
                            "admissible_noncandidate_pool": int(len(pool)),
                            "max_required_injections": int(max_need),
                        }
                    )
                    provenance_rows.append(
                        {
                            "dataset": dataset,
                            "subtype": subtype,
                            "method": method,
                            "baseline_endpoint_source": base_meta["endpoint_source"],
                            "baseline_ranking_source": base_meta["ranking_source"],
                            "pool_resolution": prov.get("resolution"),
                            "artifact_path": prov.get("artifact_path"),
                            "artifact_sha256": prov.get("artifact_sha256"),
                            "inventory_path": prov.get("inventory_path"),
                            "inventory_sha256": prov.get("inventory_sha256"),
                        }
                    )

                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"
                    cache[key] = {
                        "status": "BLOCKED",
                        "reason": reason,
                    }
                    feasibility_rows.append(
                        {
                            "dataset": dataset,
                            "subtype": subtype,
                            "method": method,
                            "status": "BLOCKED",
                            "reason": reason,
                            "baseline_candidates": np.nan,
                            "admissible_noncandidate_pool": np.nan,
                            "max_required_injections": np.nan,
                        }
                    )
                    global_errors.append(
                        f"{dataset}/s{subtype}/{method}: {reason}"
                    )

        # Do not write plans for this dataset until every available method has
        # either a valid pool or an explicit structural N/A.
        ds_feas = [
            x for x in feasibility_rows if x["dataset"] == dataset
        ]
        if any(x["status"] == "BLOCKED" for x in ds_feas):
            continue

        for ratio in ratios:
            for seed in seeds:
                for subtype in subtypes:
                    run_dir = run_dir_for(
                        fei_root,
                        dataset=dataset,
                        subtype=subtype,
                        ratio=ratio,
                        seed=seed,
                    )

                    manifest_path = run_dir / "injection_manifest.json"
                    validation_path = run_dir / "plan_validation.json"

                    if (
                        args.resume
                        and not args.overwrite_plan
                        and manifest_path.is_file()
                        and validation_path.is_file()
                    ):
                        try:
                            val = read_json(validation_path)
                            man = read_json(manifest_path)
                            if (
                                val.get("status") == "PASSED"
                                and man.get("protocol") == PROTOCOL
                                and int(man.get("seed")) == seed
                                and int(man.get("subtype")) == subtype
                                and float(man.get("ratio_pct")) == float(ratio)
                            ):
                                # Reconstruct the method-level execution
                                # matrix even on resume so Step220 always sees a
                                # complete 12-subtype × 10-method × ratio × seed
                                # contract.
                                planned_methods = [
                                    str(x).lower()
                                    for x in man.get("methods_planned", [])
                                ]
                                na_methods = {
                                    str(k).lower(): str(v)
                                    for k, v in man.get("methods_na", {}).items()
                                }
                                for method in METHODS:
                                    if method in planned_methods:
                                        execution_rows.append(
                                            {
                                                "dataset": dataset,
                                                "subtype": subtype,
                                                "method": method,
                                                "ratio": ratio,
                                                "seed": seed,
                                                "planned_action": "RUN_FEI",
                                                "reason": "",
                                                "run_dir": str(run_dir),
                                            }
                                        )
                                    elif method in na_methods:
                                        execution_rows.append(
                                            {
                                                "dataset": dataset,
                                                "subtype": subtype,
                                                "method": method,
                                                "ratio": ratio,
                                                "seed": seed,
                                                "planned_action": "PROPAGATE_NA_NO_RUN",
                                                "reason": na_methods[method],
                                                "run_dir": str(run_dir),
                                            }
                                        )
                                    else:
                                        execution_rows.append(
                                            {
                                                "dataset": dataset,
                                                "subtype": subtype,
                                                "method": method,
                                                "ratio": ratio,
                                                "seed": seed,
                                                "planned_action": "BLOCKED",
                                                "reason": (
                                                    "Existing Step210 manifest "
                                                    "does not classify this method."
                                                ),
                                                "run_dir": str(run_dir),
                                            }
                                        )
                                run_rows.append(
                                    {
                                        "dataset": dataset,
                                        "subtype": subtype,
                                        "ratio": ratio,
                                        "seed": seed,
                                        "run_dir": str(run_dir),
                                        "status": "SKIPPED_ALREADY_PLANNED",
                                    }
                                )
                                continue
                        except Exception:
                            pass

                    method_results: dict[str, dict[str, Any]] = {}
                    methods_na: dict[str, str] = {}
                    methods_available: list[str] = []

                    # Historical Base6 uses a run-global injected skeleton set.
                    used_base6_skeletons: set[str] = set()

                    # Constrained allocation order for the shared Base6
                    # injected-skeleton namespace. Tree-GRN methods must satisfy
                    # target-preserving full-network membership and therefore
                    # receive legal skeletons before the less-constrained
                    # undirected Base6 methods. Expanded4 remains independent.
                    planning_order = [
                        "genie3",
                        "grnboost2",
                        "pearson",
                        "spearman",
                        "wgcna",
                        "gesubnet",
                        "dagma",
                        "grnformer",
                        "regdiffusion",
                        "giraffe",
                    ]

                    for method in planning_order:
                        key = (dataset, method, subtype)
                        state = cache[key]
                        if state["status"] != "PLANNABLE":
                            methods_na[method] = state["reason"]
                            for unit_seed in [seed]:
                                execution_rows.append(
                                    {
                                        "dataset": dataset,
                                        "subtype": subtype,
                                        "method": method,
                                        "ratio": ratio,
                                        "seed": unit_seed,
                                        "planned_action": "PROPAGATE_NA_NO_RUN",
                                        "reason": state["reason"],
                                        "run_dir": str(run_dir),
                                    }
                                )
                            continue

                        baseline = state["baseline"]
                        pool = state["pool"]
                        clean_all_skeletons = state["clean_all_skeletons"]

                        if method in BASE6:
                            blind, labeled, injected, replacement = (
                                plan_base6_method(
                                    baseline=baseline,
                                    pool=pool,
                                    method=method,
                                    dataset=dataset,
                                    subtype=subtype,
                                    ratio=ratio,
                                    seed=seed,
                                    used_skeletons=used_base6_skeletons,
                                )
                            )
                            expected = base6_injected_count(
                                len(baseline), ratio
                            )
                        else:
                            blind, labeled, injected, replacement = (
                                plan_expanded4_method(
                                    baseline=baseline,
                                    pool=pool,
                                    method=method,
                                    dataset=dataset,
                                    subtype=subtype,
                                    ratio=ratio,
                                    seed=seed,
                                )
                            )
                            expected = expanded4_injected_count(
                                len(baseline), ratio
                            )

                        validation = validate_method_plan(
                            baseline=baseline,
                            blind=blind,
                            labeled=labeled,
                            method=method,
                            subtype=subtype,
                            expected_injected=expected,
                            pool_identities=set(pool["_identity"].astype(str)),
                            clean_all_skeletons=clean_all_skeletons,
                        )
                        method_results[method] = {
                            "blind": blind,
                            "labeled": labeled,
                            "injected": injected,
                            "replacement": replacement,
                            "validation": validation,
                        }
                        methods_available.append(method)

                        plan_qc_rows.append(
                            {
                                "dataset": dataset,
                                "subtype": subtype,
                                "method": method,
                                "ratio": ratio,
                                "seed": seed,
                                "candidate_count": int(len(labeled)),
                                "injected_count": int(
                                    labeled["is_injected"].astype(bool).sum()
                                ),
                                "expected_injected_count": int(expected),
                                "pool_count": int(len(pool)),
                                "plan_passed": bool(validation["passed"]),
                                "errors": json.dumps(
                                    validation["errors"],
                                    ensure_ascii=False,
                                ),
                                "run_dir": str(run_dir),
                            }
                        )

                        execution_rows.append(
                            {
                                "dataset": dataset,
                                "subtype": subtype,
                                "method": method,
                                "ratio": ratio,
                                "seed": seed,
                                "planned_action": (
                                    "RUN_FEI"
                                    if validation["passed"]
                                    else "BLOCKED"
                                ),
                                "reason": (
                                    ""
                                    if validation["passed"]
                                    else json.dumps(
                                        validation["errors"],
                                        ensure_ascii=False,
                                    )
                                ),
                                "run_dir": str(run_dir),
                            }
                        )

                    if args.dry_run:
                        run_rows.append(
                            {
                                "dataset": dataset,
                                "subtype": subtype,
                                "ratio": ratio,
                                "seed": seed,
                                "run_dir": str(run_dir),
                                "status": "DRY_RUN_RESOLVED",
                            }
                        )
                        continue

                    run_dir.mkdir(parents=True, exist_ok=True)
                    run_info = write_run_outputs(
                        run_dir=run_dir,
                        dataset=dataset,
                        subtype=subtype,
                        ratio=ratio,
                        seed=seed,
                        methods_available=methods_available,
                        methods_na=methods_na,
                        method_results=method_results,
                        clean_registry=registry_path,
                        gene_universe_path=gene_universe_path,
                    )
                    run_rows.append(
                        {
                            "dataset": dataset,
                            "subtype": subtype,
                            "ratio": ratio,
                            "seed": seed,
                            "status": run_info["validation_status"],
                            **run_info,
                        }
                    )

    feasibility_df = pd.DataFrame(feasibility_rows)
    provenance_df = pd.DataFrame(provenance_rows)
    plan_qc_df = pd.DataFrame(plan_qc_rows)
    execution_df = pd.DataFrame(execution_rows)
    run_df = pd.DataFrame(run_rows)

    feasibility_path = output_dir / "fei_plan_feasibility.csv"
    provenance_path = output_dir / "fei_plan_artifact_provenance.csv"
    qc_path = output_dir / "fei_plan_qc.csv"
    execution_path = output_dir / "fei_plan_execution_matrix.csv"
    runs_path = output_dir / "fei_plan_runs.csv"

    feasibility_df.to_csv(feasibility_path, index=False)
    provenance_df.to_csv(provenance_path, index=False)
    plan_qc_df.to_csv(qc_path, index=False)
    execution_df.to_csv(execution_path, index=False)
    run_df.to_csv(runs_path, index=False)

    blocked_feasibility = (
        int(feasibility_df["status"].eq("BLOCKED").sum())
        if not feasibility_df.empty
        else 0
    )
    plannable = (
        int(feasibility_df["status"].eq("PLANNABLE").sum())
        if not feasibility_df.empty
        else 0
    )
    na_method_subtypes = (
        int(
            feasibility_df["status"]
            .eq("PROPAGATE_NA_NO_PLAN")
            .sum()
        )
        if not feasibility_df.empty
        else 0
    )

    runnable_units = (
        int(execution_df["planned_action"].eq("RUN_FEI").sum())
        if not execution_df.empty
        else 0
    )
    na_units = (
        int(
            execution_df["planned_action"]
            .eq("PROPAGATE_NA_NO_RUN")
            .sum()
        )
        if not execution_df.empty
        else 0
    )
    blocked_units = (
        int(execution_df["planned_action"].eq("BLOCKED").sum())
        if not execution_df.empty
        else 0
    )

    run_failed = (
        int(run_df["status"].eq("FAILED").sum())
        if not run_df.empty and "status" in run_df.columns
        else 0
    )

    status = (
        "PASS"
        if blocked_feasibility == 0
        and blocked_units == 0
        and run_failed == 0
        and not global_errors
        else "FAIL"
    )

    manifest = {
        "protocol": PROTOCOL,
        "created_at_utc": now_utc(),
        "status": status,
        "root": str(root),
        "step200_dir": str(step200_dir),
        "step200_contract_sha256": sha256_file(
            step200_dir / "fei_resolved_contract.json"
        ),
        "datasets": datasets,
        "methods": METHODS,
        "ratios_pct": ratios,
        "seeds": seeds,
        "sampling_policy": {
            "base6": (
                "historical lower-priority slot selection; "
                "RANDOM_NONEDGE + HARD_TOPOLOGY_MATCHED; "
                "independent across ratios"
            ),
            "expanded4": (
                "historical independent forced replacement from method-"
                "admissible noncandidate universe"
            ),
        },
        "scientific_semantics": {
            "candidate_count_fixed": True,
            "labels_hidden_during_native_audit": True,
            "reference_evidence_map_read": False,
            "benchmark_n1_n1cf_read": False,
            "synthetic_truth_read": False,
            "biological_false_claim": False,
            "clean_baselines_modified": False,
            "brca_framework_modified": False,
            "unavailable_is_zero": False,
            "giraffe_admissible_universe_policy": (
                "Prefer historical full-fit skeleton_candidates when retained; "
                "otherwise reconstruct membership exactly from the frozen "
                "expression-supported source-TF x target-gene contract. "
                "Motif/PPI values are not candidate filters and are not used "
                "for FEI sampling."
            ),
            "base6_shared_skeleton_allocation_policy": (
                "Within each dataset/subtype/ratio/seed run, Base6 injected "
                "skeletons remain globally unique. Tree-GRN methods are "
                "allocated first because they have the strictest admissible "
                "universe (same target + frozen full directed network). "
                "Tree-GRN replacement targets are selected only from targets "
                "with at least one remaining legal noncandidate. No universe "
                "is widened and target-local slots are preserved."
            ),
        },
        "counts": {
            "plannable_method_subtypes": plannable,
            "na_method_subtypes": na_method_subtypes,
            "blocked_method_subtypes": blocked_feasibility,
            "runnable_method_level_units": runnable_units,
            "propagate_na_method_level_units": na_units,
            "blocked_method_level_units": blocked_units,
            "run_directories_recorded": int(len(run_df)),
        },
        "outputs": {
            "feasibility": str(feasibility_path),
            "provenance": str(provenance_path),
            "plan_qc": str(qc_path),
            "execution_matrix": str(execution_path),
            "runs": str(runs_path),
        },
        "output_hashes": {
            p.name: sha256_file(p)
            for p in (
                feasibility_path,
                provenance_path,
                qc_path,
                execution_path,
                runs_path,
            )
        },
        "errors": global_errors,
        "warnings": global_warnings,
    }
    manifest_path = output_dir / "run_manifest.json"
    write_json(manifest, manifest_path)

    summary_lines = [
        "# Step210 Multi-Cancer FEI Injection Plan v1.2",
        "",
        f"- Status: **{status}**",
        f"- Datasets: `{', '.join(datasets)}`",
        f"- Methods: `{len(METHODS)}`",
        f"- Ratios: `{ratios}`",
        f"- Seeds: `{seeds}`",
        f"- Plannable method/subtype units: `{plannable}`",
        f"- Structural/FEI-specific N/A method/subtype units: `{na_method_subtypes}`",
        f"- Blocked method/subtype units: `{blocked_feasibility}`",
        f"- Runnable method-level FEI units: `{runnable_units}`",
        f"- Propagated N/A method-level units: `{na_units}`",
        f"- Blocked method-level units: `{blocked_units}`",
        "",
        "## Frozen semantics",
        "",
        "- Candidate count preserved: `True`",
        "- Native-Audit blind tables contain injection labels: `False`",
        "- Reference Evidence Map used for injection: `False`",
        "- Benchmark / N1 / N1-CF used for injection: `False`",
        "- Synthetic Truth used for injection: `False`",
        "- Clean baselines modified: `False`",
        "- Injected edge interpreted as biologically false: `False`",
        "",
        "Base6 keeps the historical topology-aware/random noncandidate design. "
        "WGCNA uses the subtype source-asset gene set, and Tree-GRN uses the "
        "frozen full directed network. Expanded4 keeps the historical independent "
        "method-admissible noncandidate replacement policy.",
        "",
        "## Next stage",
        "",
        "If this Step210 manifest is PASS, proceed to Step220 Native FEI execution. "
        "Step220 must consume only candidate_tables_blind/ during Native Audit and "
        "must route GENIE3/GRNBoost2 through the frozen tree_grn Python interpreter.",
        "",
    ]
    if not feasibility_df.empty:
        counts = (
            feasibility_df.groupby(["dataset", "status"])
            .size()
            .reset_index(name="method_subtype_count")
        )
        summary_lines += [
            "## Feasibility by dataset",
            "",
            counts.to_markdown(index=False),
            "",
        ]

    if global_errors:
        summary_lines += [
            "## Errors",
            "",
            *[f"- {x}" for x in global_errors],
            "",
        ]

    summary_path = output_dir / "summary.md"
    summary_path.write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    print("=" * 88)
    print(f"[STEP210] status={status}")
    print(f"[OUTPUT] {summary_path}")
    print(f"[OUTPUT] {manifest_path}")
    print(f"[OUTPUT] {feasibility_path}")
    print(f"[OUTPUT] {execution_path}")
    print(
        f"[EXECUTION COUNTS] RUN_FEI={runnable_units} "
        f"NA={na_units} BLOCKED={blocked_units}"
    )
    print(
        f"[FEASIBILITY COUNTS] PLANNABLE={plannable} "
        f"NA={na_method_subtypes} BLOCKED={blocked_feasibility}"
    )
    if blocked_feasibility:
        print("[FEASIBILITY BLOCKED DETAILS]")
        blocked_view = feasibility_df[
            feasibility_df["status"].eq("BLOCKED")
        ]
        for r in blocked_view.itertuples(index=False):
            print(
                f"  - {r.dataset}/s{r.subtype}/{r.method}: {r.reason}",
                flush=True,
            )
    print("=" * 88)

    if status != "PASS":
        raise RuntimeError(
            "Step210 did not PASS. Feasibility-blocked details were printed "
            "above and are also stored in fei_plan_feasibility.csv."
        )


if __name__ == "__main__":
    main()
