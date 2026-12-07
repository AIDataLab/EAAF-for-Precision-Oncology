#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from eaaf_release_paths import project_root, relocate_manifest_paths
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd


ROOT = project_root()
DATASET = "SGT_DREAM4_FULL_seed20260811"
RUN = (
    ROOT
    / "runs/BRCA_results/validation/synthetic_ground_truth/runs"
    / DATASET
)

PREPARED = (
    ROOT
    / "runs/BRCA_results/validation/synthetic_ground_truth"
    / "_expanded10_qc/02_new4_scientific_eligibility_v1_1/prepared_inputs"
)
ASSET_DIR = RUN / "00_data/assets"
GENES_NPY = RUN / "00_data/assets/global/gene_names.npy"
EXTERNAL = (
    RUN
    / "03_synthetic_external_knowledge"
    / "synthetic_pair_external_evidence.parquet"
)
TRUTH = RUN / "90_ground_truth_private/truth_pair_universe.parquet"
FROZEN_POLICY = (
    RUN
    / "00_protocol/policy_v2_frozen"
    / "54_run_sgt_evidence_policy_v2.py"
)

BASE6_HIST = RUN / "01_native_audit"

CORR_RUNNER = ROOT / "scripts/correlation_native_audit.py"
WGCNA_RUNNER = ROOT / "scripts/wgcna_native_audit.py"
TREE_RUNNER = ROOT / "scripts/tree_grn_native_audit_unified.py"
GESUBNET_RUNNER = ROOT / "scripts/gesubnet_native_audit.py"

CORE_SERVER = ROOT / "scripts/dream4_legacy_launch.py"

SEEDS = [20260729, 20260730, 20260731, 20260801, 20260802]
BASE6_METHODS = [
    "pearson", "spearman", "wgcna",
    "genie3", "grnboost2", "gesubnet",
]
ALL_METHODS = BASE6_METHODS + [
    "dagma", "grnformer", "regdiffusion",
]

MULTISEED_ROOT = RUN / "multiseed_expanded9_full9_v2_1"
SUMMARY_DIR = MULTISEED_ROOT / "_summary"

EXPECTED_POLICY_SHA = (
    "8183c48749979a08c3f354ca9c35cc5563c4dc41e73773a0338c1352c1a6ae49"
)
EXPECTED_EXTERNAL_SHA = (
    "0eba6f5d424438d7a611394242593ca51447f6eaf55eb7444b35964894980336"
)
EXPECTED_STEP58_SHA = (
    "93c0337cc739f32214aae7a1165fa72ea715204256fae3486bd594631fceb944"
)

KEY_METRICS = [
    "candidate_union_precision",
    "primary_precision",
    "primary_enrichment_vs_candidate",
    "primary_truth_retention",
    "primary_nontruth_promotion",
    "supported_truth_retention_A_B_C",
]

DISPLAY = {
    "candidate_union_precision": "Candidate truth precision",
    "primary_precision": "Primary precision",
    "primary_enrichment_vs_candidate": "Primary truth enrichment",
    "primary_truth_retention": "Candidate-truth retention",
    "primary_nontruth_promotion": "Candidate-nontruth promotion",
    "supported_truth_retention_A_B_C": "Supported truth retention",
}


def utcnow() -> str:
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


def load_json(path: Path) -> dict:
    return relocate_manifest_paths(json.loads(path.read_text(encoding="utf-8")), ROOT)


def assert_seed(seed: int) -> None:
    if seed not in SEEDS:
        raise ValueError(f"Seed must be one of {SEEDS}; got {seed}")


def seed_root(seed: int) -> Path:
    return MULTISEED_ROOT / f"seed_{seed}"


def base6_dir(seed: int) -> Path:
    return seed_root(seed) / "01_base6_native"


def logs_dir(seed: int) -> Path:
    return seed_root(seed) / "_logs"


def protocol_dir(seed: int) -> Path:
    return seed_root(seed) / "_protocol_sources/full9"


def full9_manifest(seed: int) -> Path:
    return seed_root(seed) / "full9_seed_manifest.json"


def is_full9_complete(seed: int) -> bool:
    p = full9_manifest(seed)
    if not p.exists():
        return False
    try:
        return load_json(p).get("status") == "PASS"
    except Exception:
        return False


def run_cmd(
    cmd: List[str],
    log_path: Path,
    env: Optional[dict] = None,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("[CMD]", " ".join(cmd), flush=True)
    t0 = time.time()
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n" + "=" * 100 + "\n")
        log.write("COMMAND:\n" + " ".join(cmd) + "\n")
        log.write("START_UTC: " + utcnow() + "\n\n")
        log.flush()
        cp = subprocess.run(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
        log.write(
            "\nRETURN_CODE: %d\nELAPSED_SEC: %.3f\nEND_UTC: %s\n"
            % (cp.returncode, time.time() - t0, utcnow())
        )
    if cp.returncode != 0:
        raise RuntimeError(
            f"Command failed with returncode={cp.returncode}; see {log_path}"
        )


def make_env(args) -> dict:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(args.n_workers)
    env["MKL_NUM_THREADS"] = str(args.threads_per_worker)
    env["OPENBLAS_NUM_THREADS"] = str(args.threads_per_worker)
    env["NUMEXPR_NUM_THREADS"] = str(args.threads_per_worker)
    env["VECLIB_MAXIMUM_THREADS"] = str(args.threads_per_worker)
    return env


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_core():
    sibling = Path(__file__).resolve().parent / "dream4_multiseed_core.py"
    source = sibling if sibling.exists() else CORE_SERVER
    if not source.exists():
        raise FileNotFoundError(
            "Full9 v2.0 requires the bundled dream4_multiseed_core.py "
            f"or server copy {CORE_SERVER}"
        )
    return import_module(source, "sgt_multiseed_core_v1_1")


def validate_audited_edges(path: Path, method: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    if df.empty:
        raise RuntimeError(f"{method}: empty audited_edges.parquet")
    if "subtype" not in df.columns:
        raise RuntimeError(f"{method}: subtype column missing")
    if "native_status" not in df.columns:
        raise RuntimeError(f"{method}: native_status column missing")

    subtypes = sorted(
        pd.to_numeric(df["subtype"], errors="raise")
        .astype(int)
        .unique()
        .tolist()
    )
    if subtypes != [0, 1, 2, 3, 4]:
        raise RuntimeError(
            f"{method}: expected subtypes 0..4, got {subtypes}"
        )

    if "method" in df.columns:
        methods = set(df["method"].astype(str).str.lower().unique())
        if methods != {method}:
            raise RuntimeError(
                f"{method}: audited table method values={sorted(methods)}"
            )

    return {
        "rows": int(len(df)),
        "subtypes": subtypes,
        "sha256": sha256_file(path),
        "native_status_counts": (
            df["native_status"].astype(str).value_counts().to_dict()
        ),
    }


def method_complete(seed: int, method: str) -> bool:
    p = base6_dir(seed) / method / "audited_edges.parquet"
    try:
        validate_audited_edges(p, method)
        return True
    except Exception:
        return False


def locate_fresh_method_output(
    dataset_tag: str,
    method: str,
    started: float,
) -> Tuple[Path, Path]:
    """
    Find the fresh RunManager output created by a formal historical runner.

    Search is constrained to top-level runs whose names contain the unique
    dataset tag, then validated by reading the parquet method/subtype columns.
    """
    candidates: List[Tuple[float, Path, Path]] = []

    for top in ROOT.joinpath("runs").glob(f"*{dataset_tag}*"):
        try:
            mtime = top.stat().st_mtime
        except FileNotFoundError:
            continue
        if mtime < started - 5:
            continue

        for p in top.rglob("audited_edges.parquet"):
            try:
                df = pd.read_parquet(
                    p,
                    columns=[
                        c for c in ["method", "subtype"]
                        if c in pd.read_parquet(p).columns
                    ],
                )
            except Exception:
                try:
                    df = pd.read_parquet(p)
                except Exception:
                    continue

            if "method" in df.columns:
                vals = set(df["method"].astype(str).str.lower().unique())
                if vals != {method}:
                    continue

            if "subtype" in df.columns:
                ss = sorted(
                    pd.to_numeric(df["subtype"], errors="coerce")
                    .dropna()
                    .astype(int)
                    .unique()
                    .tolist()
                )
                if ss != [0, 1, 2, 3, 4]:
                    continue

            candidates.append(
                (p.stat().st_mtime, top, p)
            )

    if not candidates:
        raise FileNotFoundError(
            f"Cannot locate fresh audited_edges.parquet for method={method}, "
            f"dataset_tag={dataset_tag}."
        )

    _, top, p = max(candidates, key=lambda x: x[0])
    return top, p


def copy_fresh_method_output(
    seed: int,
    method: str,
    dataset_tag: str,
    started: float,
    command: List[str],
) -> dict:
    top, src_edges = locate_fresh_method_output(
        dataset_tag,
        method,
        started,
    )
    dest = base6_dir(seed) / method
    dest.mkdir(parents=True, exist_ok=True)

    shutil.copy2(src_edges, dest / "audited_edges.parquet")

    # Copy the nearest useful summary/manifest when available, but keep our own
    # provenance manifest as authoritative for this multi-seed experiment.
    summaries = sorted(
        top.rglob("summary.md"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    manifests = sorted(
        top.rglob("run_manifest.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if summaries:
        shutil.copy2(summaries[0], dest / "source_summary.md")
    if manifests:
        shutil.copy2(manifests[0], dest / "source_run_manifest.json")

    qc = validate_audited_edges(
        dest / "audited_edges.parquet",
        method,
    )
    provenance = {
        "method": method,
        "outer_seed": seed,
        "status": "PASS",
        "created_at_utc": utcnow(),
        "formal_native_audit_executed_this_seed": True,
        "fresh_source_run": str(top),
        "fresh_source_edges": str(src_edges),
        "copied_edges": str(dest / "audited_edges.parquet"),
        "copied_edges_sha256": qc["sha256"],
        "rows": qc["rows"],
        "subtypes": qc["subtypes"],
        "command": command,
        "private_truth_read": False,
    }
    write_json(
        provenance,
        dest / "multiseed_provenance.json",
    )
    return provenance


def recursive_find_dict(obj: Any, required: set) -> Optional[dict]:
    if isinstance(obj, dict):
        if required.issubset(obj.keys()):
            return obj
        for value in obj.values():
            found = recursive_find_dict(value, required)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = recursive_find_dict(value, required)
            if found is not None:
                return found
    return None


def historical_manifest_candidates(method: str) -> List[Path]:
    out: List[Path] = []

    direct = BASE6_HIST / method / "run_manifest.json"
    if direct.exists():
        out.append(direct)

    for p in BASE6_HIST.rglob("run_manifest.json"):
        if method in str(p).lower() and p not in out:
            out.append(p)

    for p in ROOT.joinpath("runs").glob(
        f"{DATASET}*native_audit*{method}*"
    ):
        for q in p.rglob("run_manifest.json"):
            if q not in out:
                out.append(q)

    return sorted(
        out,
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def discover_wgcna_contract() -> dict:
    required_meta = {
        "asset_dir",
        "network_inventory",
        "candidate_edges",
        "candidate_selection_manifest",
        "frozen_power_manifest",
    }
    errors = []

    for p in historical_manifest_candidates("wgcna"):
        try:
            obj = load_json(p)
            meta = recursive_find_dict(obj, required_meta)
            if meta is None:
                errors.append(f"{p}: required metadata not found")
                continue

            paths = {
                k: Path(str(meta[k])).resolve()
                for k in required_meta
            }
            missing = [str(x) for x in paths.values() if not x.exists()]
            if missing:
                errors.append(
                    f"{p}: referenced paths missing: {missing}"
                )
                continue

            return {
                "manifest": str(p),
                "manifest_sha256": sha256_file(p),
                **{k: str(v) for k, v in paths.items()},
            }
        except Exception as exc:
            errors.append(f"{p}: {type(exc).__name__}: {exc}")

    raise RuntimeError(
        "Could not reconstruct historical SGT WGCNA Native-Audit contract.\n"
        + "\n".join(errors[:20])
    )


def discover_gesubnet_contract() -> dict:
    """
    Recover the exact historical SGT GeSuBNet Native-Audit execution inputs.

    We require:
      native_config
      reproduction_result

    Optional native_config values are preserved when present.
    """
    errors = []

    for p in historical_manifest_candidates("gesubnet"):
        try:
            obj = load_json(p)
            node = recursive_find_dict(
                obj,
                {"native_config", "reproduction_result"},
            )
            if node is None:
                errors.append(
                    f"{p}: native_config/reproduction_result not found"
                )
                continue

            cfg = dict(node["native_config"])
            reproduction = Path(
                str(node["reproduction_result"])
            ).resolve()
            if not reproduction.exists():
                errors.append(
                    f"{p}: reproduction_result missing: {reproduction}"
                )
                continue

            needed_any = {
                "asset_dir",
                "candidate_edges_dir",
                "legacy_engine_path",
            }
            missing_cfg = [
                k for k in needed_any
                if not cfg.get(k)
            ]
            if missing_cfg:
                errors.append(
                    f"{p}: native_config missing {missing_cfg}"
                )
                continue

            required_paths = {
                "asset_dir": Path(str(cfg["asset_dir"])).resolve(),
                "candidate_edges_dir": Path(
                    str(cfg["candidate_edges_dir"])
                ).resolve(),
                "legacy_engine_path": Path(
                    str(cfg["legacy_engine_path"])
                ).resolve(),
            }
            missing_paths = [
                f"{k}={v}"
                for k, v in required_paths.items()
                if not v.exists()
            ]
            if missing_paths:
                errors.append(
                    f"{p}: referenced paths missing {missing_paths}"
                )
                continue

            return {
                "manifest": str(p),
                "manifest_sha256": sha256_file(p),
                "native_config": cfg,
                "reproduction_result": str(reproduction),
            }
        except Exception as exc:
            errors.append(f"{p}: {type(exc).__name__}: {exc}")

    raise RuntimeError(
        "Could not reconstruct historical SGT GeSuBNet Native-Audit contract.\n"
        + "\n".join(errors[:30])
    )


def tree_baseline_root() -> Path:
    p = BASE6_HIST / "pilot/tree_grn_assets"
    missing = []
    for method in ["genie3", "grnboost2"]:
        for subtype in range(5):
            q = (
                p
                / method
                / f"subtype_{subtype}"
                / "final/candidate_edges_per_target.csv"
            )
            if not q.exists():
                missing.append(str(q))
    if missing:
        raise FileNotFoundError(
            "Historical SGT Tree-GRN baseline assets incomplete:\n- "
            + "\n- ".join(missing)
        )
    return p


def verify_static_assets() -> dict:
    required = [
        PREPARED / "expression_sample_by_gene.csv",
        PREPARED / "labels.csv",
        PREPARED / "all_genes_regulators.txt",
        ASSET_DIR / "global/expression_matrix.csv",
        ASSET_DIR / "global/labels.npy",
        ASSET_DIR / "global/gene_names.npy",
        GENES_NPY,
        EXTERNAL,
        TRUTH,
        FROZEN_POLICY,
        CORR_RUNNER,
        WGCNA_RUNNER,
        TREE_RUNNER,
        GESUBNET_RUNNER,
        ROOT / "scripts/frozen/evaluate_sgt_policy_v2_holdout.py",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required full9 multi-seed assets:\n- "
            + "\n- ".join(missing)
        )

    if sha256_file(FROZEN_POLICY) != EXPECTED_POLICY_SHA:
        raise RuntimeError("Frozen Policy-v2 SHA mismatch.")
    if sha256_file(EXTERNAL) != EXPECTED_EXTERNAL_SHA:
        raise RuntimeError("Synthetic external-evidence SHA mismatch.")
    step58 = ROOT / "scripts/frozen/evaluate_sgt_policy_v2_holdout.py"
    if sha256_file(step58) != EXPECTED_STEP58_SHA:
        raise RuntimeError("Historical Step58 SHA mismatch.")

    # Existing Base6 final outputs are provenance anchors only; they are NOT
    # reused as the per-seed Native results in v2.0.
    missing_hist = []
    for method in BASE6_METHODS:
        p = BASE6_HIST / method / "audited_edges.parquet"
        if not p.exists():
            missing_hist.append(str(p))
    if missing_hist:
        raise FileNotFoundError(
            "Historical Base6 SGT formal outputs missing:\n- "
            + "\n- ".join(missing_hist)
        )

    return {
        "wgcna_contract": discover_wgcna_contract(),
        "gesubnet_contract": discover_gesubnet_contract(),
        "tree_baseline_root": str(tree_baseline_root()),
    }


def run_correlation(seed: int, args, env: dict) -> List[dict]:
    todo = [
        m for m in ["pearson", "spearman"]
        if not (args.resume and method_complete(seed, m))
    ]
    if not todo:
        print(f"[SKIP] seed={seed} Pearson/Spearman already complete")
        return []

    dataset_tag = f"SGTMS_FULL9_{seed}_correlation"
    cmd = [
        sys.executable,
        str(CORR_RUNNER),
        "--root", str(ROOT),
        "--dataset", dataset_tag,
        "--asset_dir", str(ASSET_DIR),
        "--methods", "pearson,spearman",
        "--subtype", "all",
        "--orientation", "auto",
        "--top_k_candidates", "300",
        "--num_bootstrap", "100",
        "--num_delete_repeats", "30",
        "--delete_fraction", "0.20",
        "--num_random_controls", "200",
        "--influence_budget_fraction", "0.10",
        "--min_keep_fraction", "0.40",
        "--min_abs_correlation", "0.30",
        "--small_subtype_threshold", "30",
        "--seed", str(seed),
        "--preview_rows", "200",
    ]

    started = time.time()
    run_cmd(
        cmd,
        logs_dir(seed) / "01_base6_correlation.log",
        env=env,
    )
    out = []
    for method in ["pearson", "spearman"]:
        if method_complete(seed, method) and args.resume:
            continue
        out.append(
            copy_fresh_method_output(
                seed,
                method,
                dataset_tag,
                started,
                cmd,
            )
        )
    return out


def run_wgcna(seed: int, args, env: dict, contract: dict) -> List[dict]:
    method = "wgcna"
    if args.resume and method_complete(seed, method):
        print(f"[SKIP] seed={seed} WGCNA already complete")
        return []

    dataset_tag = f"SGTMS_FULL9_{seed}_wgcna"
    cmd = [
        sys.executable,
        str(WGCNA_RUNNER),
        "--root", str(ROOT),
        "--dataset", dataset_tag,
        "--asset_dir", contract["asset_dir"],
        "--network_inventory", contract["network_inventory"],
        "--candidate_edges", contract["candidate_edges"],
        "--candidate_selection_manifest",
        contract["candidate_selection_manifest"],
        "--frozen_power_manifest", contract["frozen_power_manifest"],
        "--subtype", "all",
        "--orientation", "auto",
        "--num_bootstrap", "100",
        "--num_delete_repeats", "30",
        "--delete_fraction", "0.20",
        "--min_success_rate", "0.90",
        "--min_aligned_gene_fraction", "0.95",
        "--small_subtype_threshold", "30",
        "--seed", str(seed),
        "--preview_rows", "200",
    ]

    started = time.time()
    run_cmd(
        cmd,
        logs_dir(seed) / "02_base6_wgcna.log",
        env=env,
    )
    return [
        copy_fresh_method_output(
            seed,
            method,
            dataset_tag,
            started,
            cmd,
        )
    ]


def run_tree_grn(seed: int, args, env: dict, baseline_root: Path) -> List[dict]:
    methods = [
        m for m in ["genie3", "grnboost2"]
        if not (args.resume and method_complete(seed, m))
    ]
    if not methods:
        print(f"[SKIP] seed={seed} Tree-GRN methods already complete")
        return []

    dataset_tag = f"SGTMS_FULL9_{seed}_treegrn"

    tree_python = (
        str(Path(args.tree_python).expanduser().resolve())
        if getattr(args, "tree_python", None)
        else sys.executable
    )
    if not Path(tree_python).exists():
        raise FileNotFoundError(
            f"Tree-GRN Python interpreter does not exist: {tree_python}"
        )

    cmd = [
        tree_python,
        str(TREE_RUNNER),
        "--root", str(ROOT),
        "--dataset", dataset_tag,
        "--expression_csv",
        str(PREPARED / "expression_sample_by_gene.csv"),
        "--labels_csv",
        str(PREPARED / "labels.csv"),
        "--baseline_root", str(baseline_root),
        "--methods", "genie3,grnboost2",
        "--subtype", "all",
        "--candidate_per_target", "3",
        "--num_bootstrap", "10",
        "--num_algorithm_seeds", "5",
        "--num_delete_repeats", "10",
        "--delete_fraction", "0.20",
        "--exact_top_k", "3",
        "--relaxed_top_k", "5",
        "--broad_top_k", "10",
        "--seed", str(seed),
        "--n_workers", str(args.n_workers),
        "--threads_per_worker", str(args.threads_per_worker),
        "--memory_limit", str(args.memory_limit),
        "--n_jobs", str(args.n_jobs),
        "--force_recompute_cache",
    ]

    started = time.time()
    run_cmd(
        cmd,
        logs_dir(seed) / "03_base6_tree_grn.log",
        env=env,
    )

    out = []
    for method in ["genie3", "grnboost2"]:
        if args.resume and method_complete(seed, method):
            continue
        out.append(
            copy_fresh_method_output(
                seed,
                method,
                dataset_tag,
                started,
                cmd,
            )
        )
    return out


def build_gesubnet_command(
    seed: int,
    args,
    contract: dict,
) -> Tuple[str, List[str]]:
    cfg = dict(contract["native_config"])
    dataset_tag = f"SGTMS_FULL9_{seed}_gesubnet"

    def cfgv(key: str, default: Any):
        value = cfg.get(key, default)
        return default if value is None else value

    cmd = [
        sys.executable,
        str(GESUBNET_RUNNER),
        "--root", str(ROOT),
        "--dataset", dataset_tag,
        "--asset_dir", str(cfg["asset_dir"]),
        "--candidate_edges_dir", str(cfg["candidate_edges_dir"]),
        "--legacy_engine", str(cfg["legacy_engine_path"]),
        "--reproduction_result", str(contract["reproduction_result"]),
        "--subtype", "all",
        "--top_k_candidates", str(cfgv("top_k_candidates", 30)),
        "--target_top_n", str(cfgv("target_top_n", 30)),
        "--graph_file_name", str(cfgv("graph_file_name", "rs_graph.pt")),
        "--prefer_step", str(cfgv("prefer_step", "step3")),
        "--score_backend", str(cfgv("score_backend", "dot")),
        "--num_hops", str(cfgv("num_hops", 2)),
        "--fidelity_top_k", str(cfgv("fidelity_top_k", 10)),
        "--num_random", str(cfgv("num_random", 200)),
        "--device", str(args.gesubnet_device),
        "--small_subtype_threshold",
        str(cfgv("small_subtype_threshold", 30)),
        "--seed", str(seed),
        "--preview_rows", "500",
    ]

    project_root = cfg.get("project_root")
    if project_root:
        cmd += ["--project_root", str(project_root)]

    return dataset_tag, cmd


def run_gesubnet(seed: int, args, env: dict, contract: dict) -> List[dict]:
    method = "gesubnet"
    if args.resume and method_complete(seed, method):
        print(f"[SKIP] seed={seed} GeSuBNet already complete")
        return []

    dataset_tag, cmd = build_gesubnet_command(
        seed,
        args,
        contract,
    )

    started = time.time()
    run_cmd(
        cmd,
        logs_dir(seed) / "04_base6_gesubnet.log",
        env=env,
    )
    return [
        copy_fresh_method_output(
            seed,
            method,
            dataset_tag,
            started,
            cmd,
        )
    ]


def validate_base6_seed(seed: int) -> pd.DataFrame:
    rows = []
    for method in BASE6_METHODS:
        p = base6_dir(seed) / method / "audited_edges.parquet"
        qc = validate_audited_edges(p, method)
        prov = base6_dir(seed) / method / "multiseed_provenance.json"
        if not prov.exists():
            raise FileNotFoundError(prov)
        pobj = load_json(prov)
        if pobj.get("formal_native_audit_executed_this_seed") is not True:
            raise RuntimeError(
                f"{method}: fresh Native-Audit execution not certified."
            )
        if int(pobj.get("outer_seed", -1)) != int(seed):
            raise RuntimeError(
                f"{method}: provenance seed mismatch."
            )

        rows.append(
            {
                "method": method,
                "outer_seed": seed,
                "rows": qc["rows"],
                "subtypes": ",".join(map(str, qc["subtypes"])),
                "audited_edges_sha256": qc["sha256"],
                "formal_native_audit_executed_this_seed": True,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(
        seed_root(seed) / "base6_full_seed_qc.csv",
        index=False,
    )
    return df


def configure_core_for_seed(core, seed: int):
    """
    Point the already-validated New3/downstream core at this seed's freshly
    rerun Base6 Native outputs.
    """
    core.MULTISEED_ROOT = MULTISEED_ROOT
    core.SUMMARY_DIR = SUMMARY_DIR
    core.BASE6_NATIVE = base6_dir(seed)
    core.PREPARED = PREPARED
    core.SEEDS = SEEDS


def run_one_seed(seed: int, args, contracts: dict) -> None:
    assert_seed(seed)

    if args.resume and is_full9_complete(seed):
        print(f"[SKIP] full9 seed={seed} already PASS")
        return

    root = seed_root(seed)
    root.mkdir(parents=True, exist_ok=True)

    write_json(
        {
            "protocol": "EXPANDED9_SGT_FULL9_MULTI_SEED_V2_1",
            "outer_seed": seed,
            "status": "RUNNING",
            "started_at_utc": utcnow(),
            "all_nine_native_audits_executed_per_seed": True,
            "private_truth_read_before_112I": False,
        },
        full9_manifest(seed),
    )

    env = make_env(args)

    # Base6: execute every formal Native Audit under this outer seed.
    provenance = []
    provenance += run_correlation(seed, args, env)
    provenance += run_wgcna(
        seed,
        args,
        env,
        contracts["wgcna_contract"],
    )
    provenance += run_tree_grn(
        seed,
        args,
        env,
        Path(contracts["tree_baseline_root"]),
    )
    provenance += run_gesubnet(
        seed,
        args,
        env,
        contracts["gesubnet_contract"],
    )

    base6_qc = validate_base6_seed(seed)

    # New3 + Registry -> Context -> External -> Policy -> Holdout truth.
    # Reuse the already validated v1.1 orchestration core, but substitute this
    # seed's fresh Base6 directory before invoking it.
    core = load_core()
    configure_core_for_seed(core, seed)

    # core.run_seed expects these argparse attributes.
    core_args = argparse.Namespace(
        resume=args.resume,
        dagma_threads=args.dagma_threads,
        cuda_visible_devices=args.cuda_visible_devices,
        regdiffusion_device=args.regdiffusion_device,
        n_workers=args.n_workers,
        threads_per_worker=args.threads_per_worker,
        memory_limit=args.memory_limit,
        n_jobs=args.n_jobs,
    )

    core.run_seed(core_args, seed)

    # Confirm New3 formal outputs are seed-specific and all nine methods reached
    # the final registry/evaluation chain.
    new3_dir = seed_root(seed) / "01_new3_native"
    new3_qc = []
    for method in ["dagma", "grnformer", "regdiffusion"]:
        p = new3_dir / method / "audited_edges.parquet"
        q = validate_audited_edges(p, method)
        new3_qc.append(
            {
                "method": method,
                "outer_seed": seed,
                "rows": q["rows"],
                "subtypes": ",".join(map(str, q["subtypes"])),
                "audited_edges_sha256": q["sha256"],
                "formal_native_audit_executed_this_seed": True,
            }
        )

    all_qc = pd.concat(
        [base6_qc, pd.DataFrame(new3_qc)],
        ignore_index=True,
    )
    if set(all_qc["method"]) != set(ALL_METHODS):
        raise RuntimeError(
            f"seed={seed}: full9 method coverage mismatch."
        )
    all_qc.to_csv(
        root / "all9_native_seed_qc.csv",
        index=False,
    )

    truth_validation = (
        root
        / "91_ground_truth_evaluation/policy_v2_holdout"
        / "validation.json"
    )
    if not truth_validation.exists():
        raise FileNotFoundError(truth_validation)
    if load_json(truth_validation).get("status") != "PASS":
        raise RuntimeError(
            f"seed={seed}: final holdout validation is not PASS."
        )

    # Correct the v1.1 core's narrower provenance statement in the per-seed
    # top-level record. We do not modify any scientific output.
    write_json(
        {
            "protocol": "EXPANDED9_SGT_FULL9_MULTI_SEED_V2_1",
            "outer_seed": seed,
            "status": "PASS",
            "completed_at_utc": utcnow(),
            "all_nine_native_audits_executed_per_seed": True,
            "methods": ALL_METHODS,
            "base6_native_reused": False,
            "new3_native_reused": False,
            "private_truth_first_opened_in_112I": True,
            "base6_qc": str(root / "base6_full_seed_qc.csv"),
            "all9_qc": str(root / "all9_native_seed_qc.csv"),
            "final_holdout_validation": str(truth_validation),
            "interpretation_boundary": (
                "Every method's formal Native Audit was executed for this "
                "outer seed. Upstream base models/assets remain frozen when "
                "the method's formal Native-Audit contract defines them as "
                "fixed (notably GeSuBNet saved GCN assets and historical "
                "candidate/source contracts)."
            ),
        },
        full9_manifest(seed),
    )

    print(f"[PASS] FULL9 seed={seed} complete")


def preflight(args) -> None:
    contracts = verify_static_assets()

    # Validate historical formal runners expose the seed/options we rely on.
    checks = {
        str(CORR_RUNNER): [
            "--seed", "--methods", "--subtype", "--num_bootstrap",
        ],
        str(WGCNA_RUNNER): [
            "--seed", "--network_inventory", "--candidate_edges",
        ],
        str(TREE_RUNNER): [
            "--seed", "--baseline_root", "--num_algorithm_seeds",
            "--force_recompute_cache",
        ],
        str(GESUBNET_RUNNER): [
            "--seed", "--candidate_edges_dir", "--reproduction_result",
        ],
    }

    contract_rows = []
    for path_s, tokens in checks.items():
        p = Path(path_s)
        text = p.read_text(encoding="utf-8")
        missing = [tok for tok in tokens if tok not in text]
        if missing:
            raise RuntimeError(
                f"{p} missing required CLI tokens: {missing}"
            )
        contract_rows.append(
            {
                "runner": str(p),
                "sha256": sha256_file(p),
                "required_cli_tokens_found": True,
            }
        )

    # Dry-load the downstream core.
    core = load_core()

    out = MULTISEED_ROOT / "_preflight"
    out.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(contract_rows).to_csv(
        out / "formal_runner_inventory.csv",
        index=False,
    )

    write_json(
        {
            "protocol": "EXPANDED9_SGT_FULL9_MULTI_SEED_V2_1",
            "status": "PASS",
            "created_at_utc": utcnow(),
            "seeds": args.seeds,
            "all_nine_native_audits_executed_per_seed": True,
            "methods": ALL_METHODS,
            "prepared_inputs": str(PREPARED),
            "wgcna_contract": contracts["wgcna_contract"],
            "gesubnet_contract": contracts["gesubnet_contract"],
            "tree_baseline_root": contracts["tree_baseline_root"],
            "frozen_policy_sha256": sha256_file(FROZEN_POLICY),
            "synthetic_external_sha256": sha256_file(EXTERNAL),
            "step58_sha256": sha256_file(
                ROOT / "scripts/frozen/evaluate_sgt_policy_v2_holdout.py"
            ),
            "truth_content_read": False,
            "downstream_core": str(
                Path(core.__file__).resolve()
            ),
        },
        out / "preflight_manifest.json",
    )

    print("[PASS] FULL9 multi-seed preflight")
    print("[METHODS]", ", ".join(ALL_METHODS))
    print("[SEEDS]", args.seeds)
    print("[ALL NINE NATIVE AUDITS PER SEED] True")
    print("[PREPARED INPUTS]", PREPARED)
    print("[TREE BASELINE]", contracts["tree_baseline_root"])
    print("[WGCNA CONTRACT]", contracts["wgcna_contract"]["manifest"])
    print("[GESUBNET CONTRACT]", contracts["gesubnet_contract"]["manifest"])
    print("[TRUTH CONTENT READ] False")


def validate_all(args) -> None:
    rows = []
    for seed in args.seeds:
        assert_seed(seed)
        p = full9_manifest(seed)
        status = "MISSING"
        all9 = False
        if p.exists():
            try:
                obj = load_json(p)
                status = obj.get("status", "UNKNOWN")
                all9 = bool(
                    obj.get(
                        "all_nine_native_audits_executed_per_seed",
                        False,
                    )
                )
            except Exception:
                status = "UNREADABLE"

        rows.append(
            {
                "seed": seed,
                "status": status,
                "all_nine_native_audits_executed": all9,
            }
        )

    df = pd.DataFrame(rows)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        SUMMARY_DIR / "seed_validation_matrix.csv",
        index=False,
    )
    print(df.to_string(index=False))

    if not (
        df["status"].eq("PASS")
        & df["all_nine_native_audits_executed"]
    ).all():
        raise RuntimeError(
            "Not all requested seeds have PASS full9 provenance."
        )

    print(f"[PASS] all {len(args.seeds)} FULL9 seeds validated")


def aggregate(args) -> None:
    validate_all(args)

    seed_rows = []
    per_condition = []

    for seed in args.seeds:
        eval_dir = (
            seed_root(seed)
            / "91_ground_truth_evaluation/policy_v2_holdout"
        )
        macro = pd.read_csv(
            eval_dir / "holdout_macro_mean_sd.csv"
        ).set_index("metric")
        per = pd.read_csv(
            eval_dir / "holdout_metrics_by_condition.csv"
        )

        row = {"seed": seed}
        for metric in KEY_METRICS:
            if metric not in macro.index:
                raise RuntimeError(
                    f"seed={seed}: missing metric {metric}"
                )
            row[metric] = float(
                macro.loc[metric, "macro_mean"]
            )
        seed_rows.append(row)

        per.insert(0, "seed", seed)
        per_condition.append(per)

    seed_df = pd.DataFrame(seed_rows)
    per_df = pd.concat(
        per_condition,
        ignore_index=True,
    )

    summary_rows = []
    table = {}
    for metric in KEY_METRICS:
        vals = pd.to_numeric(
            seed_df[metric],
            errors="raise",
        )
        mean = float(vals.mean())
        sd = float(vals.std(ddof=1))
        summary_rows.append(
            {
                "metric": metric,
                "display_name": DISPLAY[metric],
                "seed_mean": mean,
                "seed_sample_sd": sd,
                "n_seeds": len(vals),
                "min": float(vals.min()),
                "max": float(vals.max()),
            }
        )

        if metric == "primary_enrichment_vs_candidate":
            table[DISPLAY[metric]] = (
                f"{mean:.2f} ± {sd:.2f}×"
            )
        else:
            table[DISPLAY[metric]] = (
                f"{100 * mean:.2f} ± {100 * sd:.2f}%"
            )

    summary_df = pd.DataFrame(summary_rows)
    table_df = pd.DataFrame([table])

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    seed_df.to_csv(
        SUMMARY_DIR / "seed_level_macro_metrics.csv",
        index=False,
    )
    per_df.to_csv(
        SUMMARY_DIR / "all_seed_condition_metrics.csv",
        index=False,
    )
    summary_df.to_csv(
        SUMMARY_DIR / "multiseed_mean_sd.csv",
        index=False,
    )
    table_df.to_csv(
        SUMMARY_DIR / "multiseed_table.csv",
        index=False,
    )

    # Additional reproducibility inventory: show whether each method actually
    # changed numerically across outer seeds. Identical hashes are allowed and
    # informative for deterministic/formally fixed methods.
    hash_rows = []
    for seed in args.seeds:
        all9 = pd.read_csv(
            seed_root(seed) / "all9_native_seed_qc.csv"
        )
        for _, r in all9.iterrows():
            hash_rows.append(
                {
                    "seed": seed,
                    "method": r["method"],
                    "audited_edges_sha256": r[
                        "audited_edges_sha256"
                    ],
                    "rows": int(r["rows"]),
                }
            )
    hash_df = pd.DataFrame(hash_rows)
    hash_summary = (
        hash_df.groupby("method")
        .agg(
            distinct_native_output_hashes=(
                "audited_edges_sha256",
                "nunique",
            ),
            min_rows=("rows", "min"),
            max_rows=("rows", "max"),
        )
        .reset_index()
    )
    hash_df.to_csv(
        SUMMARY_DIR / "native_output_hashes_by_seed.csv",
        index=False,
    )
    hash_summary.to_csv(
        SUMMARY_DIR / "native_output_variability_summary.csv",
        index=False,
    )

    lines = [
        "# Expanded9 DREAM4 SGT — Full Nine-Method Multi-Seed Robustness",
        "",
        f"- Seeds: `{', '.join(map(str, args.seeds))}`",
        f"- Seed count: **{len(args.seeds)}**",
        "- Formal Native Audit executed for all 9 methods per seed: **Yes**",
        "- DREAM4 expression/truth: **fixed across seeds**",
        "- Synthetic external evidence: **fixed across seeds**",
        "- Frozen Policy-v2: **fixed across seeds**",
        "- Holdout conditions: **1–4**",
        "",
        "## Cross-seed headline table",
        "",
        table_df.to_markdown(index=False),
        "",
        "## Seed-level macro metrics",
        "",
        seed_df.to_markdown(index=False),
        "",
        "## Native-output variability by method",
        "",
        hash_summary.to_markdown(index=False),
        "",
        "For each outer seed, each headline metric is first macro-averaged "
        "over the four formal DREAM4 holdout conditions using the exact "
        "historical Step-58 definitions. The table then reports mean ± "
        "sample SD across the five outer seeds.",
        "",
        "Identical Native-output hashes across seeds are permitted. They mean "
        "that the formal method/audit path is deterministic under the frozen "
        "contract; they are not replaced with artificial randomness.",
        "",
        "GeSuBNet note: its formal Native Audit reuses the saved formal SGT "
        "GCN/graph assets and reruns structural perturbation/random controls; "
        "it does not retrain SELM/subtype GCN because retraining is outside "
        "the frozen GeSuBNet Native-Audit contract.",
        "",
    ]
    (SUMMARY_DIR / "summary.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    write_json(
        {
            "protocol": "EXPANDED9_SGT_FULL9_MULTI_SEED_V2_1",
            "status": "PASS",
            "created_at_utc": utcnow(),
            "seeds": args.seeds,
            "all_nine_native_audits_executed_per_seed": True,
            "methods": ALL_METHODS,
            "key_metrics": KEY_METRICS,
            "summary_dir": str(SUMMARY_DIR),
        },
        SUMMARY_DIR / "run_manifest.json",
    )

    print("[PASS] FULL9 multi-seed aggregation")
    print(table_df.to_string(index=False))
    print("[SUMMARY]", SUMMARY_DIR / "summary.md")



# v2.1 stage-wise execution

STAGE_ORDER = [
    "correlation_native",
    "wgcna_native",
    "tree_grn_native",
    "gesubnet_native",
    "new3_native",
    "native_registry",
    "graph_context",
    "synthetic_external",
    "policy_v2",
    "truth_eval",
]


def stage_receipt_path(seed: int, stage: str) -> Path:
    return (
        seed_root(seed)
        / "_stage_receipts"
        / f"{stage}.json"
    )


def write_stage_receipt(
    seed: int,
    stage: str,
    status: str,
    **extra,
) -> None:
    write_json(
        {
            "protocol": "EXPANDED9_SGT_FULL9_MULTI_SEED_V2_1",
            "seed": seed,
            "stage": stage,
            "status": status,
            "updated_at_utc": utcnow(),
            **extra,
        },
        stage_receipt_path(seed, stage),
    )


def load_core_for_seed(seed: int):
    core = load_core()
    configure_core_for_seed(core, seed)
    paths = core.stage_paths(seed)
    paths["root"].mkdir(parents=True, exist_ok=True)
    return core, paths


def new3_env(args) -> dict:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(args.dagma_threads)
    env["MKL_NUM_THREADS"] = str(args.dagma_threads)
    env["OPENBLAS_NUM_THREADS"] = str(args.dagma_threads)
    env["NUMEXPR_NUM_THREADS"] = str(args.dagma_threads)
    env["VECLIB_MAXIMUM_THREADS"] = str(args.dagma_threads)
    return env


def new3_complete(seed: int) -> bool:
    root = seed_root(seed) / "01_new3_native"
    try:
        for method in ["dagma", "grnformer", "regdiffusion"]:
            validate_audited_edges(
                root / method / "audited_edges.parquet",
                method,
            )
        return True
    except Exception:
        return False


def registry_complete(seed: int) -> bool:
    p = (
        seed_root(seed)
        / "02_native_registry"
        / "unified_native_edges_expanded9_v1_0.parquet"
    )
    manifest = (
        seed_root(seed)
        / "02_native_registry"
        / "run_manifest.json"
    )
    return p.exists() and manifest.exists()


def json_status_pass(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        return load_json(path).get("status") == "PASS"
    except Exception:
        return False


def context_complete(seed: int) -> bool:
    return json_status_pass(
        seed_root(seed)
        / "cache/03_graph_context"
        / "expanded10_context_validation.json"
    )


def external_complete(seed: int) -> bool:
    return json_status_pass(
        seed_root(seed)
        / "04_synthetic_external_validation"
        / "validation.json"
    )


def policy_complete(seed: int) -> bool:
    return json_status_pass(
        seed_root(seed)
        / "05_final_integration_v2_frozen"
        / "validation.json"
    )


def truth_complete(seed: int) -> bool:
    return json_status_pass(
        seed_root(seed)
        / "91_ground_truth_evaluation/policy_v2_holdout"
        / "validation.json"
    )


def run_new3_native_stage(seed: int, args) -> None:
    if args.resume and new3_complete(seed):
        print(f"[SKIP] seed={seed} new3_native already complete")
        return

    # Registry later needs all Base6 methods. Fail early if a user tries to
    # start the downstream chain before finishing the environment-separated
    # Base6 Native Audit stages.
    validate_base6_seed(seed)

    core, paths = load_core_for_seed(seed)
    env = new3_env(args)

    patched_112d = paths["protocol"] / f"112D_seed_{seed}.py"
    core.patch_112d_for_seed(seed, patched_112d)

    common = [
        "--prepared-dir", str(PREPARED),
        "--out-dir", str(paths["new3"]),
    ]

    core.run_cmd(
        [sys.executable, str(patched_112d), "preflight", *common],
        paths["logs"] / "01_112D_preflight.log",
        env=env,
    )
    core.run_cmd(
        [
            sys.executable, str(patched_112d), "dagma",
            *common,
            "--resume",
            "--dagma-threads", str(args.dagma_threads),
        ],
        paths["logs"] / "02_112D_dagma.log",
        env=env,
    )
    core.run_cmd(
        [
            sys.executable, str(patched_112d), "grnformer",
            *common,
            "--resume",
            "--cuda-visible-devices",
            str(args.cuda_visible_devices),
        ],
        paths["logs"] / "03_112D_grnformer.log",
        env=env,
    )
    core.run_cmd(
        [
            sys.executable, str(patched_112d), "regdiffusion",
            *common,
            "--resume",
            "--regdiffusion-device",
            str(args.regdiffusion_device),
            "--regdiffusion-base-seed", str(seed),
        ],
        paths["logs"] / "04_112D_regdiffusion.log",
        env=env,
    )
    core.run_cmd(
        [sys.executable, str(patched_112d), "validate", *common],
        paths["logs"] / "05_112D_validate.log",
        env=env,
    )

    rows = []
    for method in ["dagma", "grnformer", "regdiffusion"]:
        q = validate_audited_edges(
            paths["new3"] / method / "audited_edges.parquet",
            method,
        )
        rows.append(
            {
                "method": method,
                "rows": q["rows"],
                "sha256": q["sha256"],
            }
        )
    write_stage_receipt(
        seed,
        "new3_native",
        "PASS",
        outputs=rows,
        private_truth_read=False,
    )
    print(f"[PASS] seed={seed} new3_native")


def run_registry_stage(seed: int, args) -> None:
    if args.resume and registry_complete(seed):
        print(f"[SKIP] seed={seed} native_registry already complete")
        return

    validate_base6_seed(seed)
    if not new3_complete(seed):
        raise RuntimeError(
            f"seed={seed}: new3_native is incomplete; run that stage first."
        )

    core, paths = load_core_for_seed(seed)
    env = new3_env(args)

    common = [
        "--base6-native-dir", str(base6_dir(seed)),
        "--new3-native-dir", str(paths["new3"]),
        "--genes-npy", str(GENES_NPY),
        "--out-dir", str(paths["registry"]),
    ]
    for idx, command in enumerate(
        ["preflight", "build", "validate"],
        start=1,
    ):
        core.run_cmd(
            [
                sys.executable,
                str(core.S112E),
                command,
                *common,
            ],
            paths["logs"] / f"1{idx}_112E_{command}.log",
            env=env,
        )

    if not registry_complete(seed):
        raise RuntimeError(
            f"seed={seed}: native_registry output validation failed."
        )
    write_stage_receipt(
        seed,
        "native_registry",
        "PASS",
        private_truth_read=False,
    )
    print(f"[PASS] seed={seed} native_registry")


def run_context_stage(seed: int, args) -> None:
    if args.resume and context_complete(seed):
        print(f"[SKIP] seed={seed} graph_context already complete")
        return
    if not registry_complete(seed):
        raise RuntimeError(
            f"seed={seed}: native_registry incomplete."
        )

    core, paths = load_core_for_seed(seed)
    env = new3_env(args)

    registry_file = (
        paths["registry"]
        / "unified_native_edges_expanded9_v1_0.parquet"
    )
    registry_manifest = paths["registry"] / "run_manifest.json"

    common = [
        "--registry", str(registry_file),
        "--registry-manifest", str(registry_manifest),
        "--genes-npy", str(GENES_NPY),
        "--protocol-dir", str(paths["context_protocol"]),
        "--compat-registry",
        str(paths["context_protocol"] / "compat_registry.parquet"),
        "--gene-universe-json",
        str(paths["context_protocol"] / "gene_universe.json"),
        "--launcher",
        str(paths["context_protocol"] / "step15_launcher.py"),
        "--isolated-run",
        str(paths["context_protocol"] / "_isolated_step15_run"),
        "--formal-dir", str(paths["context"]),
        "--cache-dir", str(paths["context_cache"]),
        "--matched-controls", "100",
    ]
    for idx, command in enumerate(
        ["preflight", "run", "validate"],
        start=1,
    ):
        core.run_cmd(
            [
                sys.executable,
                str(core.S112F),
                command,
                *common,
            ],
            paths["logs"] / f"2{idx}_112F_{command}.log",
            env=env,
        )

    validation = (
        paths["context_cache"]
        / "expanded10_context_validation.json"
    )
    counts = core.read_context_counts(validation)
    write_stage_receipt(
        seed,
        "graph_context",
        "PASS",
        candidate_counts_by_condition=counts,
        private_truth_read=False,
    )
    print(f"[PASS] seed={seed} graph_context")


def run_external_stage(seed: int, args) -> None:
    if args.resume and external_complete(seed):
        print(f"[SKIP] seed={seed} synthetic_external already complete")
        return
    if not context_complete(seed):
        raise RuntimeError(
            f"seed={seed}: graph_context incomplete."
        )

    core, paths = load_core_for_seed(seed)
    env = new3_env(args)
    context_validation = (
        paths["context_cache"]
        / "expanded10_context_validation.json"
    )
    counts = core.read_context_counts(context_validation)

    patched = paths["protocol"] / f"112G_seed_{seed}.py"
    core.replace_dict_assignment(
        core.S112G,
        patched,
        "EXPECTED_CONTEXT_COUNTS",
        counts,
    )

    common = [
        "--context",
        str(paths["context"] / "context_audited_edges.parquet"),
        "--context-validation", str(context_validation),
        "--external", str(EXTERNAL),
        "--out-dir", str(paths["external"]),
    ]
    for idx, command in enumerate(
        ["preflight", "run", "validate"],
        start=1,
    ):
        core.run_cmd(
            [
                sys.executable,
                str(patched),
                command,
                *common,
            ],
            paths["logs"] / f"3{idx}_112G_{command}.log",
            env=env,
        )

    if not external_complete(seed):
        raise RuntimeError(
            f"seed={seed}: synthetic external validation did not PASS."
        )
    write_stage_receipt(
        seed,
        "synthetic_external",
        "PASS",
        candidate_counts_by_condition=counts,
        private_truth_read=False,
    )
    print(f"[PASS] seed={seed} synthetic_external")


def run_policy_stage(seed: int, args) -> None:
    if args.resume and policy_complete(seed):
        print(f"[SKIP] seed={seed} policy_v2 already complete")
        return
    if not external_complete(seed):
        raise RuntimeError(
            f"seed={seed}: synthetic_external incomplete."
        )

    core, paths = load_core_for_seed(seed)
    env = new3_env(args)
    context_validation = (
        paths["context_cache"]
        / "expanded10_context_validation.json"
    )
    counts = core.read_context_counts(context_validation)

    patched = paths["protocol"] / f"112H_seed_{seed}.py"
    core.replace_dict_assignment(
        core.S112H,
        patched,
        "EXPECTED_COUNTS",
        counts,
    )

    common = [
        "--input",
        str(
            paths["external"]
            / "synthetic_external_evidence_all_conditions.parquet"
        ),
        "--input-validation",
        str(paths["external"] / "validation.json"),
        "--frozen-policy", str(FROZEN_POLICY),
        "--out-dir", str(paths["policy"]),
    ]
    for idx, command in enumerate(
        ["preflight", "run", "validate"],
        start=1,
    ):
        core.run_cmd(
            [
                sys.executable,
                str(patched),
                command,
                *common,
            ],
            paths["logs"] / f"4{idx}_112H_{command}.log",
            env=env,
        )

    if not policy_complete(seed):
        raise RuntimeError(
            f"seed={seed}: Frozen Policy-v2 stage did not PASS."
        )
    write_stage_receipt(
        seed,
        "policy_v2",
        "PASS",
        candidate_counts_by_condition=counts,
        private_truth_read=False,
    )
    print(f"[PASS] seed={seed} policy_v2")


def finalize_all9_qc(seed: int) -> pd.DataFrame:
    base6_qc = validate_base6_seed(seed)
    new3_dir = seed_root(seed) / "01_new3_native"
    rows = []
    for method in ["dagma", "grnformer", "regdiffusion"]:
        q = validate_audited_edges(
            new3_dir / method / "audited_edges.parquet",
            method,
        )
        rows.append(
            {
                "method": method,
                "outer_seed": seed,
                "rows": q["rows"],
                "subtypes": ",".join(map(str, q["subtypes"])),
                "audited_edges_sha256": q["sha256"],
                "formal_native_audit_executed_this_seed": True,
            }
        )

    all_qc = pd.concat(
        [base6_qc, pd.DataFrame(rows)],
        ignore_index=True,
    )
    if set(all_qc["method"]) != set(ALL_METHODS):
        raise RuntimeError(
            f"seed={seed}: full9 method coverage mismatch."
        )
    all_qc.to_csv(
        seed_root(seed) / "all9_native_seed_qc.csv",
        index=False,
    )
    return all_qc


def run_truth_stage(seed: int, args) -> None:
    if args.resume and truth_complete(seed) and is_full9_complete(seed):
        print(f"[SKIP] seed={seed} truth_eval already complete")
        return
    if not policy_complete(seed):
        raise RuntimeError(
            f"seed={seed}: policy_v2 incomplete."
        )

    core, paths = load_core_for_seed(seed)
    env = new3_env(args)
    context_validation = (
        paths["context_cache"]
        / "expanded10_context_validation.json"
    )
    counts = core.read_context_counts(context_validation)

    patched = paths["protocol"] / f"112I_seed_{seed}.py"
    core.replace_dict_assignment(
        core.S112I,
        patched,
        "EXPECTED_FINAL_COUNTS",
        counts,
    )

    common = [
        "--final",
        str(
            paths["policy"]
            / "final_audited_edges_v2_all_conditions.parquet"
        ),
        "--final-validation",
        str(paths["policy"] / "validation.json"),
        "--final-manifest",
        str(paths["policy"] / "run_manifest.json"),
        "--truth", str(TRUTH),
        "--historical-evaluator",
        str(ROOT / "scripts/frozen/evaluate_sgt_policy_v2_holdout.py"),
        "--out-dir", str(paths["truth_eval"]),
    ]
    for idx, command in enumerate(
        ["preflight", "run", "validate"],
        start=1,
    ):
        core.run_cmd(
            [
                sys.executable,
                str(patched),
                command,
                *common,
            ],
            paths["logs"] / f"5{idx}_112I_{command}.log",
            env=env,
        )

    validation = paths["truth_eval"] / "validation.json"
    if not json_status_pass(validation):
        raise RuntimeError(
            f"seed={seed}: final holdout validation is not PASS."
        )

    finalize_all9_qc(seed)

    write_json(
        {
            "protocol": "EXPANDED9_SGT_FULL9_MULTI_SEED_V2_1",
            "outer_seed": seed,
            "status": "PASS",
            "completed_at_utc": utcnow(),
            "all_nine_native_audits_executed_per_seed": True,
            "methods": ALL_METHODS,
            "base6_native_reused": False,
            "new3_native_reused": False,
            "private_truth_first_opened_in_truth_eval": True,
            "all9_qc": str(
                seed_root(seed) / "all9_native_seed_qc.csv"
            ),
            "final_holdout_validation": str(validation),
        },
        full9_manifest(seed),
    )
    write_stage_receipt(
        seed,
        "truth_eval",
        "PASS",
        private_truth_read=True,
        candidate_counts_by_condition=counts,
    )
    print(f"[PASS] seed={seed} truth_eval + FULL9 finalization")


def run_selected_stage(
    seed: int,
    stage: str,
    args,
    contracts: dict,
) -> None:
    assert_seed(seed)
    if stage not in STAGE_ORDER:
        raise ValueError(
            f"Unknown stage={stage}; choices={STAGE_ORDER}"
        )

    print("=" * 100)
    print(f"[STAGE] seed={seed} stage={stage}")
    print(f"[DRIVER PYTHON] {sys.executable}")
    if stage == "tree_grn_native":
        print(
            "[TREE-GRN PYTHON]",
            args.tree_python or sys.executable,
        )
    print("=" * 100)

    env = make_env(args)

    if stage == "correlation_native":
        run_correlation(seed, args, env)
        if not all(
            method_complete(seed, m)
            for m in ["pearson", "spearman"]
        ):
            raise RuntimeError(
                f"seed={seed}: correlation native audit incomplete."
            )
        write_stage_receipt(
            seed, stage, "PASS", private_truth_read=False
        )

    elif stage == "wgcna_native":
        run_wgcna(
            seed,
            args,
            env,
            contracts["wgcna_contract"],
        )
        if not method_complete(seed, "wgcna"):
            raise RuntimeError(
                f"seed={seed}: WGCNA native audit incomplete."
            )
        write_stage_receipt(
            seed, stage, "PASS", private_truth_read=False
        )

    elif stage == "tree_grn_native":
        run_tree_grn(
            seed,
            args,
            env,
            Path(contracts["tree_baseline_root"]),
        )
        if not all(
            method_complete(seed, m)
            for m in ["genie3", "grnboost2"]
        ):
            raise RuntimeError(
                f"seed={seed}: Tree-GRN native audit incomplete."
            )
        write_stage_receipt(
            seed,
            stage,
            "PASS",
            tree_python=str(
                Path(args.tree_python).expanduser().resolve()
                if args.tree_python
                else Path(sys.executable).resolve()
            ),
            private_truth_read=False,
        )

    elif stage == "gesubnet_native":
        run_gesubnet(
            seed,
            args,
            env,
            contracts["gesubnet_contract"],
        )
        if not method_complete(seed, "gesubnet"):
            raise RuntimeError(
                f"seed={seed}: GeSuBNet native audit incomplete."
            )
        write_stage_receipt(
            seed, stage, "PASS", private_truth_read=False
        )

    elif stage == "new3_native":
        run_new3_native_stage(seed, args)

    elif stage == "native_registry":
        run_registry_stage(seed, args)

    elif stage == "graph_context":
        run_context_stage(seed, args)

    elif stage == "synthetic_external":
        run_external_stage(seed, args)

    elif stage == "policy_v2":
        run_policy_stage(seed, args)

    elif stage == "truth_eval":
        run_truth_stage(seed, args)


def run_stage_range(
    seed: int,
    from_stage: str,
    to_stage: str,
    args,
    contracts: dict,
) -> None:
    if from_stage not in STAGE_ORDER:
        raise ValueError(
            f"--from-stage must be one of {STAGE_ORDER}"
        )
    if to_stage not in STAGE_ORDER:
        raise ValueError(
            f"--to-stage must be one of {STAGE_ORDER}"
        )

    i = STAGE_ORDER.index(from_stage)
    j = STAGE_ORDER.index(to_stage)
    if i > j:
        raise ValueError(
            "--from-stage must not come after --to-stage."
        )

    selected = STAGE_ORDER[i : j + 1]
    print("[RANGE]", " -> ".join(selected))
    for stage in selected:
        run_selected_stage(
            seed,
            stage,
            args,
            contracts,
        )


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "command",
        choices=[
            "preflight",
            "run-stage",
            "run-range",
            "run-tree-grn",
            "run-seed",
            "run-all",
            "validate",
            "aggregate",
            "all",
        ],
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=None,
    )
    ap.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=SEEDS,
    )
    ap.add_argument(
        "--resume",
        action="store_true",
    )

    # Shared CPU/resource settings.
    ap.add_argument(
        "--n-workers",
        type=int,
        default=4,
    )
    ap.add_argument(
        "--threads-per-worker",
        type=int,
        default=1,
    )
    ap.add_argument(
        "--memory-limit",
        default="4GB",
    )
    ap.add_argument(
        "--n-jobs",
        type=int,
        default=4,
    )

    # New3 core settings.
    ap.add_argument(
        "--dagma-threads",
        type=int,
        default=4,
    )
    ap.add_argument(
        "--cuda-visible-devices",
        default="0",
    )
    ap.add_argument(
        "--regdiffusion-device",
        default="cuda:0",
    )

    # Base6 GeSuBNet device.
    ap.add_argument(
        "--gesubnet-device",
        default="cuda:0",
    )

    # v2.1: environment-separated/stage-wise execution.
    ap.add_argument(
        "--stage",
        choices=STAGE_ORDER,
        default=None,
        help="Single stage for run-stage.",
    )
    ap.add_argument(
        "--from-stage",
        choices=STAGE_ORDER,
        default=None,
        help="First inclusive stage for run-range.",
    )
    ap.add_argument(
        "--to-stage",
        choices=STAGE_ORDER,
        default=None,
        help="Last inclusive stage for run-range.",
    )
    ap.add_argument(
        "--tree-python",
        default=None,
        help=(
            "Optional Python executable for GENIE3/GRNBoost2 formal Native "
            "Audit. This allows Tree-GRN to run in a separate virtual/conda "
            "environment without activating that environment for the driver."
        ),
    )

    return ap.parse_args()


def main():
    args = parse_args()

    for seed in args.seeds:
        assert_seed(seed)

    if args.command == "preflight":
        preflight(args)
        return

    contracts = verify_static_assets()

    if args.command == "run-stage":
        if args.seed is None:
            raise ValueError("--seed is required for run-stage")
        if args.stage is None:
            raise ValueError("--stage is required for run-stage")
        run_selected_stage(
            args.seed,
            args.stage,
            args,
            contracts,
        )

    elif args.command == "run-range":
        if args.seed is None:
            raise ValueError("--seed is required for run-range")
        if args.from_stage is None or args.to_stage is None:
            raise ValueError(
                "--from-stage and --to-stage are required for run-range"
            )
        run_stage_range(
            args.seed,
            args.from_stage,
            args.to_stage,
            args,
            contracts,
        )

    elif args.command == "run-tree-grn":
        if args.seed is None:
            raise ValueError("--seed is required for run-tree-grn")
        run_selected_stage(
            args.seed,
            "tree_grn_native",
            args,
            contracts,
        )

    elif args.command == "run-seed":
        if args.seed is None:
            raise ValueError("--seed is required for run-seed")
        run_one_seed(args.seed, args, contracts)

    elif args.command == "run-all":
        for seed in args.seeds:
            run_one_seed(seed, args, contracts)

    elif args.command == "validate":
        validate_all(args)

    elif args.command == "aggregate":
        aggregate(args)

    elif args.command == "all":
        preflight(args)
        for seed in args.seeds:
            run_one_seed(seed, args, contracts)
        validate_all(args)
        aggregate(args)


if __name__ == "__main__":
    main()
