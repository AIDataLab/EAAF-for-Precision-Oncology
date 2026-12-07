#!/usr/bin/env python3

# -*- coding: utf-8 -*-

from __future__ import annotations



import argparse

import hashlib

import json

import os

import shutil

import subprocess

import sys

import time

from datetime import datetime, timezone

from pathlib import Path

from eaaf_release_paths import project_root, relocate_manifest_paths, resolve_release_path, select_project_root

from typing import Any



import numpy as np

import pandas as pd





DEFAULT_ROOT = project_root()

DEFAULT_STEP126F = (

    DEFAULT_ROOT

    / "runs/multicancer_portability/126F_expression_supported_universe_v1_0"

)



IMPLEMENTED_STEPS = [

    (10, "correlation", "Pearson + Spearman formal Native Audit"),

    (20, "wgcna_power", "WGCNA stability-based power selection"),

    (30, "wgcna_network", "WGCNA fixed-power network construction"),

    (40, "wgcna_candidates", "WGCNA candidate generation"),

    (50, "wgcna_native", "WGCNA formal Native Audit"),

    (55, "tree_grn_baseline", "Build/validate dataset-specific GENIE3/GRNBoost2 baseline assets"),

    (60, "genie3", "GENIE3 formal Native Audit"),

    (70, "grnboost2", "GRNBoost2 formal Native Audit"),

    (80, "dagma", "DAGMA formal Native Audit"),

    (90, "grnformer", "GRNFormer formal Native Audit"),

    (100, "regdiffusion", "RegDiffusion generic full-fit + formal Native Audit"),

    (110, "giraffe", "GIRAFFE Step126F-prior full-fit + formal Native Audit"),

    (120, "gesubnet", "GeSuBNet existing-asset intersection + structural Native Audit"),

    (130, "validate_native", "10-method formal Native QC with method-availability semantics"),

    (140, "unified_registry", "10-method Native Registry and unified audited-edge table"),

    (150, "graph_context", "10-method multi-cancer Graph Context Audit with strict evidence-independence policy"),

    (160, "external_validation", "External biological validation via frozen STRING/Reactome Stage17+18 runners"),

    (170, "final_integration", "Final multi-layer A-F evidence integration via frozen Stage19 with strict cross-family adapter"),

    (180, "evidence_aware_benchmark", "Dataset-specific 10-method Evidence-Aware Benchmark: frozen Reference v0.2 semantics, capacity-aware Top30, degree-matched null, N1/N1-CF"),

]



RESERVED_STEPS = []



STEP_BY_NUM = {n: (name, desc) for n, name, desc in IMPLEMENTED_STEPS + RESERVED_STEPS}

STEP_BY_NAME = {name: n for n, name, _ in IMPLEMENTED_STEPS + RESERVED_STEPS}

IMPLEMENTED_NUMS = {n for n, _, _ in IMPLEMENTED_STEPS}



EXPECTED_STEP126F_STATUS = "FIXED_EXPRESSION_SUPPORTED_UNIVERSES_READY"



BASE_SEED = 2024

NATIVE_K = 300

WGCNA_UNAVAILABLE_STATUS = "UNAVAILABLE_STABILITY_GATE"
WGCNA_DOWNSTREAM_SKIP_STATUS = "SKIPPED_UPSTREAM_UNAVAILABLE"

DEFAULT_GRNFORMER_REPO = resolve_release_path('/data/WJR/gesubnet_agent/external/GRNformer')
DEFAULT_GRNFORMER_TF = DEFAULT_GRNFORMER_REPO / "reference/human-tfs.csv"
DEFAULT_GRNFORMER_CHECKPOINT = (
    DEFAULT_GRNFORMER_REPO
    / "Trainings/GRNFormer_epoch=26_valid_loss=0.645546.ckpt"
)
GRNFORMER_TF_SHA256 = "8f7d29d0cd4ee3c365cca33a9e52d0fd48431e70e5d64be2ee3971954936b03e"
GRNFORMER_CHECKPOINT_SHA256 = "bc4478660f906df1e23fac6572df579daf54b207427cd3b7d8b2539cb563f359"
GRNFORMER_FROZEN_REPO_COMMIT = "1512b33e26f799e1def313e24791269a58fa7c32"

DEFAULT_REGDIFFUSION_REPO = resolve_release_path('/data/WJR/gesubnet_agent/external/RegDiffusion')
REGDIFFUSION_FULLFIT_SHIM = "regdiffusion_formal_fullfit_generic.py"
REGDIFFUSION_NATIVE_SHIM = "regdiffusion_native_audit_generic.py"
REGDIFFUSION_LEGACY_FULLFIT = "regdiffusion_formal_fullfit.py"
REGDIFFUSION_LEGACY_NATIVE = "regdiffusion_native_audit.py"

DEFAULT_GIRAFFE_REPO = resolve_release_path('/data/WJR/gesubnet_agent/external/giraffe')
GIRAFFE_FULLFIT_SHIM = "giraffe_formal_fullfit_generic.py"
GIRAFFE_NATIVE_SHIM = "giraffe_native_audit_generic.py"
GIRAFFE_LEGACY_FULLFIT = "giraffe_formal_fullfit.py"
GIRAFFE_LEGACY_NATIVE = "giraffe_native_audit.py"

# GeSuBNet frozen structural-Native resources. The saved subtype GCN is reused;
# no SELM/GCN retraining or patient-bootstrap retraining is performed.
DEFAULT_GESUBNET_PROJECT_ROOT = resolve_release_path('/data/WJR/GeSubNet')
DEFAULT_GESUBNET_ASSET_BASE = resolve_release_path('/data/WJR/gesubnet_agent/explain_assets')
DEFAULT_GESUBNET_CANDIDATE_BASE = resolve_release_path('/data/WJR/gesubnet_agent/1_explainer')
DEFAULT_GESUBNET_LEGACY_ENGINE = resolve_release_path('/data/WJR/gesubnet_agent/model_runners/gesubnet/structural_perturbation.py')
DEFAULT_GESUBNET_REPRODUCTION = (
    DEFAULT_ROOT / "asset_inventory/gesubnet_r4b_reproduction/gesubnet_reproduction_result.json"
)
GESUBNET_CANDIDATE_SHIM = "prepare_gesubnet_candidates_generic.py"
GESUBNET_LEGACY_RUNNER = "gesubnet_native_audit.py"
GESUBNET_TOP_K = 30
GESUBNET_SEED = 42





def now_utc() -> str:

    return datetime.now(timezone.utc).isoformat()





def stamp() -> str:

    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")





def sha256(path: Path) -> str:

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





def read_json(path: Path) -> dict:

    return relocate_manifest_paths(json.loads(path.read_text(encoding="utf-8")))





def parse_step_selector(value: str | int) -> int:

    s = str(value).strip().lower()

    if s.isdigit():

        n = int(s)

        if n not in STEP_BY_NUM:

            raise argparse.ArgumentTypeError(

                f"Unknown step number {n}. Use --list-steps."

            )

        return n

    if s not in STEP_BY_NAME:

        raise argparse.ArgumentTypeError(

            f"Unknown step name {s!r}. Use --list-steps."

        )

    return STEP_BY_NAME[s]





def list_steps() -> None:

    print("Implemented:")

    for n, name, desc in IMPLEMENTED_STEPS:

        print(f"  {n:>3}  {name:<18} {desc}")

    if RESERVED_STEPS:
        print("\nReserved / not executable:")
        for n, name, desc in RESERVED_STEPS:
            print(f"  {n:>3}  {name:<18} {desc}")





def load_dataset_contract(step126f_root: Path, dataset: str, *, root: Path | None = None) -> dict:

    manifest_path = step126f_root / "run_manifest.json"

    registry_path = step126f_root / "analysis_universe_registry.csv"

    if not manifest_path.exists():

        raise FileNotFoundError(manifest_path)

    if not registry_path.exists():

        raise FileNotFoundError(registry_path)



    m = read_json(manifest_path)

    if m.get("status") != EXPECTED_STEP126F_STATUS:

        raise RuntimeError(

            "Step126F has not frozen the expression-supported universes. "

            f"Observed status={m.get('status')!r}"

        )



    reg = pd.read_csv(registry_path)

    hit = reg[reg["dataset"].astype(str).str.upper() == dataset.upper()]

    if len(hit) != 1:

        raise RuntimeError(

            f"Expected exactly one {dataset} row in analysis_universe_registry.csv; "

            f"found {len(hit)}"

        )

    r = hit.iloc[0]



    expression = resolve_release_path(r["expression_path"], root).resolve()

    labels = resolve_release_path(r["labels_path"], root).resolve()

    genes = resolve_release_path(r["gene_universe_path"], root).resolve()

    for p in [expression, labels, genes]:

        if not p.exists():

            raise FileNotFoundError(p)



    expr = pd.read_csv(expression)

    lab = pd.read_csv(labels)

    if "sample_id" not in expr.columns:

        raise RuntimeError(f"{dataset}: formal expression lacks sample_id")

    if not {"sample_id", "subtype"}.issubset(lab.columns):

        raise RuntimeError(f"{dataset}: labels lack sample_id/subtype")

    if expr["sample_id"].astype(str).tolist() != lab["sample_id"].astype(str).tolist():

        raise RuntimeError(f"{dataset}: expression/label sample order mismatch")



    gene_list = [

        x.strip().upper()

        for x in genes.read_text(encoding="utf-8").splitlines()

        if x.strip()

    ]

    actual_genes = [str(c).strip().upper() for c in expr.columns if c != "sample_id"]

    if actual_genes != gene_list:

        raise RuntimeError(f"{dataset}: formal expression genes != gene universe")



    subtypes = sorted(

        pd.to_numeric(lab["subtype"], errors="raise").astype(int).unique().tolist()

    )



    return {

        "dataset": dataset.upper(),

        "expression": expression,

        "labels": labels,

        "genes": genes,

        "gene_list": gene_list,

        "gene_count": len(gene_list),

        "subtypes": subtypes,

        "sample_count": len(expr),

        "step126f_manifest": manifest_path,

        "analysis_registry": registry_path,

    }





def official_native_root(framework_root: Path, dataset: str) -> Path:

    return framework_root / "runs" / f"{dataset}_results_expanded_v1" / "01_native_audit"





def method_publish_complete(framework_root: Path, dataset: str, method: str) -> bool:

    d = official_native_root(framework_root, dataset) / method

    return all((d / f).is_file() for f in [

        "summary.md", "audited_edges.parquet", "run_manifest.json"

    ])





def archive_if_needed(path: Path, force: bool) -> None:

    if not path.exists() or not any(path.iterdir()):

        return

    if not force:

        raise FileExistsError(

            f"Output already exists: {path}. Use --resume to skip or --force-stage "

            "to archive and rerun."

        )

    archive = path.parent / f"{path.name}__archived_{stamp()}"

    shutil.move(str(path), str(archive))

    print(f"[ARCHIVE] {path} -> {archive}", flush=True)





def annotate_and_copy_three(

    *,

    source_edges: Path,

    source_summary: Path,

    source_manifest: Path,

    publish_dir: Path,

    extension: dict,

    force: bool,

) -> None:

    archive_if_needed(publish_dir, force=force)

    publish_dir.mkdir(parents=True, exist_ok=True)



    for p in [source_edges, source_summary, source_manifest]:

        if not p.exists():

            raise FileNotFoundError(p)



    shutil.copy2(source_edges, publish_dir / "audited_edges.parquet")

    shutil.copy2(source_summary, publish_dir / "summary.md")



    manifest = read_json(source_manifest)

    manifest["multicancer_orchestrator_extension"] = extension

    write_json(manifest, publish_dir / "run_manifest.json")





def prepare_legacy_asset_contract(

    framework_root: Path,

    contract: dict,

) -> Path:

    """

    BRCA correlation/WGCNA runners read expression_matrix.csv with index_col=0.

    Therefore materialize: sample_id | gene1 | ... | geneN.

    """

    dataset = contract["dataset"]

    asset_dir = (

        framework_root

        / "network_inputs"

        / dataset

        / "legacy_native_assets_expression_supported_v1"

    )

    g = asset_dir / "global"

    g.mkdir(parents=True, exist_ok=True)



    expr = pd.read_csv(contract["expression"])

    labels = pd.read_csv(contract["labels"])



    out_expr = g / "expression_matrix.csv"

    out_genes = g / "gene_names.npy"

    out_labels = g / "labels.npy"



    expr.to_csv(out_expr, index=False)

    np.save(out_genes, np.asarray(contract["gene_list"], dtype=object))

    np.save(

        out_labels,

        pd.to_numeric(labels["subtype"], errors="raise").astype(int).to_numpy(),

    )



    # Exact old-runner viewpoint.

    legacy = pd.read_csv(out_expr, index_col=0)

    expected = (contract["sample_count"], contract["gene_count"])

    if legacy.shape != expected:

        raise RuntimeError(

            f"{dataset}: legacy asset shape {legacy.shape} != {expected}"

        )

    if [str(c).strip().upper() for c in legacy.columns] != contract["gene_list"]:

        raise RuntimeError(f"{dataset}: legacy asset gene order mismatch")



    return asset_dir





def command_prefix_for_tree(args) -> list[str]:

    if args.tree_grn_python is not None:

        p = Path(args.tree_grn_python).expanduser().resolve()

        if not p.exists():

            raise FileNotFoundError(

                f"--tree-grn-python does not exist: {p}"

            )

        return [str(p)]



    if args.tree_grn_conda_env:

        conda = shutil.which(args.conda_exe) or args.conda_exe

        return [

            str(conda), "run", "--no-capture-output",

            "-n", str(args.tree_grn_conda_env), "python",

        ]



    return [sys.executable]





def validate_tree_environment(prefix: list[str], cwd: Path, dry_run: bool) -> None:

    code = (

        "import sys; "

        "import numpy,pandas,sklearn,dask,distributed,arboreto; "

        "print('TREE_GRN_ENV_OK', sys.executable); "

        "print('numpy', numpy.__version__); "

        "print('pandas', pandas.__version__)"

    )

    cmd = prefix + ["-c", code]

    print("[TREE ENV CHECK] " + " ".join(cmd), flush=True)

    if not dry_run:

        subprocess.run(cmd, check=True, cwd=cwd)





def run_command(

    cmd: list[str],

    *,

    cwd: Path,

    log_path: Path,

    dry_run: bool,

    env: dict[str, str] | None = None,

) -> None:

    print("[RUN] " + " ".join(map(str, cmd)), flush=True)

    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("a", encoding="utf-8") as log:

        log.write(f"\n[{now_utc()}]\n")

        log.write(" ".join(map(str, cmd)) + "\n")

        log.flush()

        if not dry_run:

            subprocess.run(

                list(map(str, cmd)),

                check=True,

                cwd=cwd,

                env=env,

                stdout=None,

                stderr=None,

            )





def newest_matching_run(runs_root: Path, pattern: str, after: float | None = None) -> Path:

    hits = [p for p in runs_root.glob(pattern) if p.is_dir()]

    if after is not None:

        hits = [p for p in hits if p.stat().st_mtime >= after - 5]

    if not hits:

        raise FileNotFoundError(

            f"No run directory matching {pattern!r} under {runs_root}"

        )

    return max(hits, key=lambda p: p.stat().st_mtime)





def locate_latest_wgcna_artifact(

    framework_root: Path,

    dataset: str,

    run_stage: str,

    filename: str,

) -> Path:

    pattern = f"{dataset}_{run_stage}_wgcna_*"

    runs_root = framework_root / "runs"

    hits = []

    for run in runs_root.glob(pattern):

        if not run.is_dir():

            continue

        matches = list(run.rglob(filename))

        for m in matches:

            if m.is_file():

                hits.append((m.stat().st_mtime, m))

    if not hits:

        raise FileNotFoundError(

            f"Cannot discover {filename} from {pattern}"

        )

    return max(hits, key=lambda x: x[0])[1]





def state_paths(work_root: Path) -> tuple[Path, Path]:

    return work_root / "state.json", work_root / "commands.log"





def load_state(path: Path, dataset: str) -> dict:

    if path.exists():

        x = read_json(path)

        if x.get("dataset") != dataset:

            raise RuntimeError(

                f"State dataset={x.get('dataset')} but requested {dataset}"

            )

        return x

    return {

        "dataset": dataset,

        "created_utc": now_utc(),

        "updated_utc": now_utc(),

        "steps": {},

    }





def save_state(state: dict, path: Path) -> None:

    state["updated_utc"] = now_utc()

    write_json(state, path)





def step_correlation(args, contract, asset_dir, state, state_file, command_log):

    root = args.root.resolve()

    dataset = contract["dataset"]

    methods = ["pearson", "spearman"]



    if args.resume and all(

        method_publish_complete(root, dataset, m) for m in methods

    ):

        print("[SKIP] correlation: Pearson and Spearman formal outputs already complete.")

        state["steps"]["10"] = {

            "name": "correlation",

            "status": "SKIPPED_ALREADY_COMPLETE",

            "updated_utc": now_utc(),

        }

        save_state(state, state_file)

        return



    runner = root / "scripts/correlation_native_audit.py"

    if not runner.exists():

        raise FileNotFoundError(runner)



    token = f"{dataset}_GENERIC_ESV1"

    before = time.time()

    cmd = [

        sys.executable, str(runner),

        "--root", str(root),

        "--dataset", token,

        "--asset_dir", str(asset_dir),

        "--methods", "pearson,spearman",

        "--subtype", "all",

        "--orientation", "samples_by_genes",

        "--top_k_candidates", "300",

        "--num_bootstrap", "100",

        "--num_delete_repeats", "30",

        "--delete_fraction", "0.2",

        "--num_random_controls", "200",

        "--influence_budget_fraction", "0.1",

        "--min_keep_fraction", "0.4",

        "--min_abs_correlation", "0.3",

        "--small_subtype_threshold", "30",

        "--seed", str(args.base_seed),

        "--preview_rows", "200",

    ]

    run_command(

        cmd, cwd=root, log_path=command_log, dry_run=args.dry_run

    )

    if args.dry_run:

        return



    for method in methods:

        source = newest_matching_run(

            root / "runs",

            f"{token}_native_audit_{method}_*",

            after=before,

        )

        method_out = source / "01_native_audit" / method / "outputs"

        edges = method_out / "audited_edges.parquet"

        summary = method_out / "summary.md"

        manifest = source / "run_manifest.json"



        pub = official_native_root(root, dataset) / method

        annotate_and_copy_three(

            source_edges=edges,

            source_summary=summary,

            source_manifest=manifest,

            publish_dir=pub,

            force=args.force_stage,

            extension={

                "dataset": dataset,

                "analysis_universe": "expression_supported_v1",

                "gene_count": contract["gene_count"],

                "orchestrator_step": 10,

                "orchestrator_name": "correlation",

                "reference_map_used": False,

                "benchmark_performed": False,

            },

        )



    state["steps"]["10"] = {

        "name": "correlation",

        "status": "PASS",

        "updated_utc": now_utc(),

    }

    save_state(state, state_file)






def _wgcna_manifest_from_state_or_latest(root: Path, dataset: str, state: dict) -> tuple[Path, dict]:
    """Resolve the WGCNA power-selection manifest without pretending a provisional power is frozen."""
    s = state.get("steps", {}).get("20", {})
    for key in ("frozen_power_manifest", "power_manifest"):
        raw = s.get(key)
        if raw:
            p = Path(raw)
            if p.exists():
                return p, read_json(p)

    p = locate_latest_wgcna_artifact(
        root, dataset, "power_stability",
        "wgcna_stability_selected_power.json",
    )
    return p, read_json(p)


def _record_wgcna_unavailable(
    *,
    state: dict,
    state_file: Path,
    manifest_path: Path,
    payload: dict,
    reused: bool,
) -> None:
    state["steps"]["20"] = {
        "name": "wgcna_power",
        "status": WGCNA_UNAVAILABLE_STATUS,
        "method": "wgcna",
        "method_available": False,
        "power_is_frozen": False,
        "selected_power": (
            int(payload["selected_power"])
            if payload.get("selected_power") is not None else None
        ),
        "selection_status": payload.get("selection_status"),
        "selection_reason": payload.get("selection_reason"),
        "power_manifest": str(manifest_path),
        "selected_metrics": payload.get("selected_metrics"),
        "candidate_powers": payload.get("candidate_powers"),
        "scientific_interpretation": (
            "No candidate soft-threshold power passed every preregistered WGCNA "
            "stability gate. The provisional fallback is retained for diagnostics only "
            "and must not be used for formal network construction or Native Audit."
        ),
        "reused_existing_manifest": bool(reused),
        "updated_utc": now_utc(),
    }
    save_state(state, state_file)


def _wgcna_unavailable_info(root: Path, dataset: str, state: dict) -> dict | None:
    s = state.get("steps", {}).get("20", {})
    if s.get("status") == WGCNA_UNAVAILABLE_STATUS:
        return dict(s)

    try:
        p, x = _wgcna_manifest_from_state_or_latest(root, dataset, state)
    except FileNotFoundError:
        return None

    if x.get("power_is_frozen") is not True:
        return {
            "status": WGCNA_UNAVAILABLE_STATUS,
            "method_available": False,
            "power_is_frozen": False,
            "selected_power": x.get("selected_power"),
            "selection_status": x.get("selection_status"),
            "selection_reason": x.get("selection_reason"),
            "power_manifest": str(p),
            "selected_metrics": x.get("selected_metrics"),
            "candidate_powers": x.get("candidate_powers"),
        }
    return None


def _skip_wgcna_downstream(
    *,
    step_num: int,
    step_name: str,
    root: Path,
    dataset: str,
    state: dict,
    state_file: Path,
) -> bool:
    info = _wgcna_unavailable_info(root, dataset, state)
    if info is None:
        return False

    state["steps"][str(step_num)] = {
        "name": step_name,
        "status": WGCNA_DOWNSTREAM_SKIP_STATUS,
        "method": "wgcna",
        "method_available": False,
        "upstream_step": 20,
        "upstream_status": WGCNA_UNAVAILABLE_STATUS,
        "power_manifest": info.get("power_manifest"),
        "selection_status": info.get("selection_status"),
        "reason": (
            "Formal WGCNA processing skipped because Step20 did not freeze a "
            "soft-threshold power under the preregistered stability gates."
        ),
        "updated_utc": now_utc(),
    }
    save_state(state, state_file)
    print(
        f"[SKIP] {step_name}: WGCNA unavailable under stability gate; "
        f"manifest={info.get('power_manifest')}; "
        f"selection_status={info.get('selection_status')}",
        flush=True,
    )
    return True


def step_wgcna_power(args, contract, asset_dir, state, state_file, command_log):

    root = args.root.resolve()

    dataset = contract["dataset"]



    if args.resume:

        try:

            p = locate_latest_wgcna_artifact(

                root, dataset, "power_stability",

                "wgcna_stability_selected_power.json",

            )

            x = read_json(p)

            if x.get("power_is_frozen") is True:

                print(f"[SKIP] wgcna_power: reuse frozen manifest {p}")

                state["steps"]["20"] = {

                    "name": "wgcna_power",

                    "status": "REUSED_FROZEN",

                    "selected_power": int(x["selected_power"]),

                    "frozen_power_manifest": str(p),

                    "updated_utc": now_utc(),

                }

                save_state(state, state_file)

                return

            # A completed but non-frozen Step20 is a valid method-availability
            # outcome, not an engineering exception. Reuse it under --resume.
            if x.get("power_is_frozen") is not True:

                _record_wgcna_unavailable(
                    state=state,
                    state_file=state_file,
                    manifest_path=p,
                    payload=x,
                    reused=True,
                )

                print(
                    "[WGCNA UNAVAILABLE] no soft-threshold power passed all "
                    f"stability gates; manifest={p}; "
                    f"status={x.get('selection_status')}",
                    flush=True,
                )

                return

        except FileNotFoundError:

            pass



    runner = root / "scripts/wgcna_power_stability.py"

    cmd = [

        sys.executable, str(runner),

        "--root", str(root),

        "--dataset", dataset,

        "--asset_dir", str(asset_dir),

        "--subtype", "all",

        "--orientation", "samples_by_genes",

        "--candidate_powers", args.wgcna_candidate_powers,

        "--bootstrap_repeats", str(args.wgcna_power_bootstrap),

        "--delete_repeats", str(args.wgcna_power_delete),

        "--delete_fraction", "0.2",

        "--correlation_method", "pearson",

        "--network_type", "signed",

        "--min_module_size", "10",

        "--deep_split", "2",

        "--merge_cut_height", "0.25",

        "--module_cut_backend", "dynamic_tree_cut",

        "--min_success_rate", "0.9",

        "--min_aligned_gene_fraction", "0.95",

        "--min_median_ari", "0.5",

        "--min_median_module_jaccard", "0.5",

        "--min_median_tom_spearman", "0.7",

        "--min_base_mean_connectivity", "1.0",

        "--scale_free_r2_target", "0.8",

        "--small_subtype_threshold", "30",

        "--seed", str(args.base_seed),

    ]

    run_command(

        cmd, cwd=root, log_path=command_log, dry_run=args.dry_run

    )

    if args.dry_run:

        return



    p = locate_latest_wgcna_artifact(

        root, dataset, "power_stability",

        "wgcna_stability_selected_power.json",

    )

    x = read_json(p)

    if x.get("power_is_frozen") is not True:

        _record_wgcna_unavailable(
            state=state,
            state_file=state_file,
            manifest_path=p,
            payload=x,
            reused=False,
        )

        print(
            "[WGCNA UNAVAILABLE] no soft-threshold power passed all "
            f"preregistered stability gates; manifest={p}; "
            f"status={x.get('selection_status')}. "
            "The provisional fallback is diagnostic only; Steps30/40/50 will be skipped.",
            flush=True,
        )

        return



    state["steps"]["20"] = {

        "name": "wgcna_power",

        "status": "PASS",

        "selected_power": int(x["selected_power"]),

        "frozen_power_manifest": str(p),

        "updated_utc": now_utc(),

    }

    save_state(state, state_file)





def resolve_frozen_power(root: Path, dataset: str, state: dict) -> tuple[int, Path]:

    s = state.get("steps", {}).get("20", {})

    if s.get("frozen_power_manifest"):

        p = Path(s["frozen_power_manifest"])

        if p.exists():

            x = read_json(p)

            if x.get("power_is_frozen") is True:

                return int(x["selected_power"]), p



    p = locate_latest_wgcna_artifact(

        root, dataset, "power_stability",

        "wgcna_stability_selected_power.json",

    )

    x = read_json(p)

    if x.get("power_is_frozen") is not True:

        raise RuntimeError(f"Latest WGCNA power manifest is not frozen: {p}")

    return int(x["selected_power"]), p





def step_wgcna_network(args, contract, asset_dir, state, state_file, command_log):

    root = args.root.resolve()

    dataset = contract["dataset"]

    if _skip_wgcna_downstream(
        step_num=30,
        step_name="wgcna_network",
        root=root,
        dataset=dataset,
        state=state,
        state_file=state_file,
    ):
        return

    power, power_manifest = resolve_frozen_power(root, dataset, state)



    if args.resume:

        try:

            inv = locate_latest_wgcna_artifact(

                root, dataset, "network_construction",

                "wgcna_network_inventory.parquet",

            )

            gm = locate_latest_wgcna_artifact(

                root, dataset, "network_construction",

                "wgcna_gene_modules.parquet",

            )

            print(f"[SKIP] wgcna_network: reuse {inv.parent}")

            state["steps"]["30"] = {

                "name": "wgcna_network",

                "status": "REUSED",

                "network_inventory": str(inv),

                "gene_modules": str(gm),

                "selected_power": power,

                "frozen_power_manifest": str(power_manifest),

                "updated_utc": now_utc(),

            }

            save_state(state, state_file)

            return

        except FileNotFoundError:

            pass



    runner = root / "scripts/wgcna_network_construction.py"

    cmd = [

        sys.executable, str(runner),

        "--root", str(root),

        "--dataset", dataset,

        "--asset_dir", str(asset_dir),

        "--subtype", "all",

        "--orientation", "samples_by_genes",

        "--correlation_method", "pearson",

        "--network_type", "signed",

        "--powers", str(power),

        "--power_mode", "fixed",

        "--fixed_power", str(power),

        "--min_module_size", "10",

        "--deep_split", "2",

        "--merge_cut_height", "0.25",

        "--module_cut_backend", "dynamic_tree_cut",

        "--small_subtype_threshold", "30",

        "--seed", str(args.base_seed),

    ]

    run_command(

        cmd, cwd=root, log_path=command_log, dry_run=args.dry_run

    )

    if args.dry_run:

        return



    inv = locate_latest_wgcna_artifact(

        root, dataset, "network_construction",

        "wgcna_network_inventory.parquet",

    )

    gm = locate_latest_wgcna_artifact(

        root, dataset, "network_construction",

        "wgcna_gene_modules.parquet",

    )

    state["steps"]["30"] = {

        "name": "wgcna_network",

        "status": "PASS",

        "network_inventory": str(inv),

        "gene_modules": str(gm),

        "selected_power": power,

        "frozen_power_manifest": str(power_manifest),

        "updated_utc": now_utc(),

    }

    save_state(state, state_file)





def resolve_wgcna_network_inputs(root: Path, dataset: str, state: dict) -> tuple[Path, Path]:

    s = state.get("steps", {}).get("30", {})

    inv = Path(s["network_inventory"]) if s.get("network_inventory") else None

    gm = Path(s["gene_modules"]) if s.get("gene_modules") else None

    if inv is None or not inv.exists():

        inv = locate_latest_wgcna_artifact(

            root, dataset, "network_construction",

            "wgcna_network_inventory.parquet",

        )

    if gm is None or not gm.exists():

        gm = locate_latest_wgcna_artifact(

            root, dataset, "network_construction",

            "wgcna_gene_modules.parquet",

        )

    return inv, gm





def step_wgcna_candidates(args, contract, asset_dir, state, state_file, command_log):

    del asset_dir

    root = args.root.resolve()

    dataset = contract["dataset"]

    if _skip_wgcna_downstream(
        step_num=40,
        step_name="wgcna_candidates",
        root=root,
        dataset=dataset,
        state=state,
        state_file=state_file,
    ):
        return

    power, power_manifest = resolve_frozen_power(root, dataset, state)

    inv, gm = resolve_wgcna_network_inputs(root, dataset, state)



    if args.resume:

        try:

            cand = locate_latest_wgcna_artifact(

                root, dataset, "candidate_generation",

                "wgcna_candidate_edges.parquet",

            )

            sel = locate_latest_wgcna_artifact(

                root, dataset, "candidate_generation",

                "wgcna_candidate_selection.json",

            )

            print(f"[SKIP] wgcna_candidates: reuse {cand.parent}")

            state["steps"]["40"] = {

                "name": "wgcna_candidates",

                "status": "REUSED",

                "candidate_edges": str(cand),

                "candidate_selection_manifest": str(sel),

                "updated_utc": now_utc(),

            }

            save_state(state, state_file)

            return

        except FileNotFoundError:

            pass



    runner = root / "scripts/wgcna_candidate_generation.py"

    cmd = [

        sys.executable, str(runner),

        "--root", str(root),

        "--dataset", dataset,

        "--network_inventory", str(inv),

        "--gene_modules", str(gm),

        "--frozen_power_manifest", str(power_manifest),

        "--subtype", "all",

        "--top_k_per_subtype", str(NATIVE_K),

        "--min_edges_per_module", "20",

        "--module_tom_quantile", "0.75",

        "--preview_rows", "200",

    ]

    run_command(

        cmd, cwd=root, log_path=command_log, dry_run=args.dry_run

    )

    if args.dry_run:

        return



    cand = locate_latest_wgcna_artifact(

        root, dataset, "candidate_generation",

        "wgcna_candidate_edges.parquet",

    )

    sel = locate_latest_wgcna_artifact(

        root, dataset, "candidate_generation",

        "wgcna_candidate_selection.json",

    )

    state["steps"]["40"] = {

        "name": "wgcna_candidates",

        "status": "PASS",

        "candidate_edges": str(cand),

        "candidate_selection_manifest": str(sel),

        "selected_power": power,

        "updated_utc": now_utc(),

    }

    save_state(state, state_file)





def resolve_wgcna_candidates(root: Path, dataset: str, state: dict) -> tuple[Path, Path]:

    s = state.get("steps", {}).get("40", {})

    cand = Path(s["candidate_edges"]) if s.get("candidate_edges") else None

    sel = Path(s["candidate_selection_manifest"]) if s.get("candidate_selection_manifest") else None

    if cand is None or not cand.exists():

        cand = locate_latest_wgcna_artifact(

            root, dataset, "candidate_generation",

            "wgcna_candidate_edges.parquet",

        )

    if sel is None or not sel.exists():

        sel = locate_latest_wgcna_artifact(

            root, dataset, "candidate_generation",

            "wgcna_candidate_selection.json",

        )

    return cand, sel





def step_wgcna_native(args, contract, asset_dir, state, state_file, command_log):

    root = args.root.resolve()

    dataset = contract["dataset"]

    if _skip_wgcna_downstream(
        step_num=50,
        step_name="wgcna_native",
        root=root,
        dataset=dataset,
        state=state,
        state_file=state_file,
    ):
        return

    if args.resume and method_publish_complete(root, dataset, "wgcna"):

        print("[SKIP] wgcna_native: formal output already complete.")

        state["steps"]["50"] = {

            "name": "wgcna_native",

            "status": "SKIPPED_ALREADY_COMPLETE",

            "updated_utc": now_utc(),

        }

        save_state(state, state_file)

        return



    _, power_manifest = resolve_frozen_power(root, dataset, state)

    inv, _ = resolve_wgcna_network_inputs(root, dataset, state)

    cand, sel = resolve_wgcna_candidates(root, dataset, state)



    runner = root / "scripts/wgcna_native_audit.py"

    before = time.time()

    cmd = [

        sys.executable, str(runner),

        "--root", str(root),

        "--dataset", dataset,

        "--asset_dir", str(asset_dir),

        "--network_inventory", str(inv),

        "--candidate_edges", str(cand),

        "--candidate_selection_manifest", str(sel),

        "--frozen_power_manifest", str(power_manifest),

        "--subtype", "all",

        "--orientation", "samples_by_genes",

        "--num_bootstrap", "100",

        "--num_delete_repeats", "30",

        "--delete_fraction", "0.2",

        "--min_success_rate", "0.9",

        "--min_aligned_gene_fraction", "0.95",

        "--small_subtype_threshold", "30",

        "--seed", str(args.base_seed),

        "--preview_rows", "200",

    ]

    run_command(

        cmd, cwd=root, log_path=command_log, dry_run=args.dry_run

    )

    if args.dry_run:

        return



    source = newest_matching_run(

        root / "runs",

        f"{dataset}_native_audit_wgcna_*",

        after=before,

    )

    method_out = source / "01_native_audit/wgcna/outputs"

    pub = official_native_root(root, dataset) / "wgcna"

    annotate_and_copy_three(

        source_edges=method_out / "audited_edges.parquet",

        source_summary=method_out / "summary.md",

        source_manifest=source / "run_manifest.json",

        publish_dir=pub,

        force=args.force_stage,

        extension={

            "dataset": dataset,

            "analysis_universe": "expression_supported_v1",

            "gene_count": contract["gene_count"],

            "orchestrator_step": 50,

            "orchestrator_name": "wgcna_native",

            "reference_map_used": False,

            "benchmark_performed": False,

        },

    )

    state["steps"]["50"] = {

        "name": "wgcna_native",

        "status": "PASS",

        "source_run": str(source),

        "published_dir": str(pub),

        "updated_utc": now_utc(),

    }

    save_state(state, state_file)







def tree_baseline_root(root: Path, dataset: str) -> Path:

    return root / "network_assets" / dataset





def tree_baseline_method_complete(

    root: Path,

    dataset: str,

    method: str,

    subtypes: list[int],

    gene_count: int,

    candidate_per_target: int = 3,

) -> bool:

    """Validate the real Tree-GRN adapter baseline contract.

    A valid baseline is defined by the two tables consumed by
    ``TreeGRNNativeAuditAdapter`` for every subtype:

    - ``full_directed_network.(parquet|csv)``
    - ``candidate_edges_per_target.(parquet|csv)``

    ``baseline_manifest.json`` is intentionally NOT required here.  Some
    dataset-specific Step55 builders persist provenance/QC at the dataset root
    rather than inside every ``final/`` directory, while the Native Adapter
    itself does not consume a per-subtype baseline manifest.

    The validation is dataset-generic: expected candidate count is
    ``gene_count * candidate_per_target`` rather than a BRCA-specific constant.
    """

    base = tree_baseline_root(root, dataset)

    required_network_columns = {
        "regulator",
        "target",
        "importance_raw",
        "importance_target_normalized",
        "rank_within_target",
    }

    required_candidate_columns = {
        "regulator",
        "target",
        "rank_within_target",
    }

    expected_candidates = int(gene_count) * int(candidate_per_target)

    def _read_table(final_dir: Path, stem: str) -> tuple[pd.DataFrame | None, Path | None]:
        parquet_path = final_dir / f"{stem}.parquet"
        csv_path = final_dir / f"{stem}.csv"

        if parquet_path.is_file():
            return pd.read_parquet(parquet_path), parquet_path
        if csv_path.is_file():
            return pd.read_csv(csv_path), csv_path
        return None, None

    for subtype in subtypes:
        final_dir = base / method / f"subtype_{subtype}" / "final"

        if not final_dir.is_dir():
            print(
                f"[TREE BASELINE QC] {method} subtype={subtype}: "
                f"missing directory {final_dir}",
                flush=True,
            )
            return False

        try:
            network, network_path = _read_table(
                final_dir, "full_directed_network"
            )
            candidates, candidate_path = _read_table(
                final_dir, "candidate_edges_per_target"
            )
        except Exception as exc:
            print(
                f"[TREE BASELINE QC] {method} subtype={subtype}: "
                f"failed to read baseline tables: {type(exc).__name__}: {exc}",
                flush=True,
            )
            return False

        if network is None:
            print(
                f"[TREE BASELINE QC] {method} subtype={subtype}: missing "
                f"full_directed_network.parquet/csv under {final_dir}",
                flush=True,
            )
            return False

        if candidates is None:
            print(
                f"[TREE BASELINE QC] {method} subtype={subtype}: missing "
                f"candidate_edges_per_target.parquet/csv under {final_dir}",
                flush=True,
            )
            return False

        missing_network_columns = sorted(
            required_network_columns - set(network.columns)
        )
        if missing_network_columns:
            print(
                f"[TREE BASELINE QC] {method} subtype={subtype}: "
                f"{network_path.name} missing columns {missing_network_columns}",
                flush=True,
            )
            return False

        missing_candidate_columns = sorted(
            required_candidate_columns - set(candidates.columns)
        )
        if missing_candidate_columns:
            print(
                f"[TREE BASELINE QC] {method} subtype={subtype}: "
                f"{candidate_path.name} missing columns {missing_candidate_columns}",
                flush=True,
            )
            return False

        if len(candidates) != expected_candidates:
            print(
                f"[TREE BASELINE QC] {method} subtype={subtype}: candidate rows "
                f"{len(candidates)} != expected {expected_candidates} "
                f"({gene_count} genes x {candidate_per_target})",
                flush=True,
            )
            return False

        target_count = int(candidates["target"].nunique())
        if target_count != int(gene_count):
            print(
                f"[TREE BASELINE QC] {method} subtype={subtype}: target coverage "
                f"{target_count} != expected {gene_count}",
                flush=True,
            )
            return False

        per_target = candidates.groupby("target", dropna=False).size()
        if len(per_target) != int(gene_count) or not per_target.eq(
            int(candidate_per_target)
        ).all():
            observed = per_target.value_counts().sort_index().to_dict()
            print(
                f"[TREE BASELINE QC] {method} subtype={subtype}: invalid "
                f"per-target candidate counts {observed}; expected "
                f"{candidate_per_target} for every target",
                flush=True,
            )
            return False

        if candidates[["regulator", "target"]].duplicated().any():
            print(
                f"[TREE BASELINE QC] {method} subtype={subtype}: duplicate "
                "candidate directed edges detected",
                flush=True,
            )
            return False

        if (
            candidates["regulator"].astype(str)
            == candidates["target"].astype(str)
        ).any():
            print(
                f"[TREE BASELINE QC] {method} subtype={subtype}: candidate "
                "self-loops detected",
                flush=True,
            )
            return False

        if network[["regulator", "target"]].duplicated().any():
            print(
                f"[TREE BASELINE QC] {method} subtype={subtype}: duplicate "
                "full-network directed edges detected",
                flush=True,
            )
            return False

        if (
            network["regulator"].astype(str)
            == network["target"].astype(str)
        ).any():
            print(
                f"[TREE BASELINE QC] {method} subtype={subtype}: full-network "
                "self-loops detected",
                flush=True,
            )
            return False

    return True





def step_tree_baseline(

    args, contract, asset_dir, state, state_file, command_log, tree_prefix

):

    del asset_dir

    root = args.root.resolve()

    dataset = contract["dataset"]

    baseline_root = tree_baseline_root(root, dataset)



    if args.resume and all(

        tree_baseline_method_complete(

            root, dataset, method, contract["subtypes"],

            contract["gene_count"], 3

        )

        for method in ["genie3", "grnboost2"]

    ):

        print(

            f"[SKIP] tree_grn_baseline: dataset-specific baselines complete at "

            f"{baseline_root}"

        )

        state["steps"]["55"] = {

            "name": "tree_grn_baseline",

            "status": "SKIPPED_ALREADY_COMPLETE",

            "baseline_root": str(baseline_root),

            "updated_utc": now_utc(),

        }

        save_state(state, state_file)

        return



    builder = root / "scripts" / "build_tree_grn_baselines.py"

    if not builder.exists():

        raise FileNotFoundError(

            f"Missing Tree-GRN baseline builder: {builder}"

        )



    cmd = tree_prefix + [

        str(builder),

        "--dataset", dataset,

        "--expression_csv", str(contract["expression"]),

        "--labels_csv", str(contract["labels"]),

        "--baseline_root", str(baseline_root),

        "--methods", "genie3,grnboost2",

        "--subtype", "all",

        "--candidate_per_target", "3",

        "--seed", str(args.base_seed),

        "--n_workers", str(args.tree_n_workers),

        "--threads_per_worker", str(args.tree_threads_per_worker),

        "--memory_limit", str(args.tree_memory_limit),

    ]

    if args.force_stage:

        cmd.append("--force")



    run_command(

        cmd, cwd=root, log_path=command_log, dry_run=args.dry_run

    )

    if args.dry_run:

        return



    missing = [

        method for method in ["genie3", "grnboost2"]

        if not tree_baseline_method_complete(

            root, dataset, method, contract["subtypes"],

            contract["gene_count"], 3

        )

    ]

    if missing:

        raise RuntimeError(

            "Tree-GRN dataset baseline incomplete after builder: "

            + ", ".join(missing)

        )



    state["steps"]["55"] = {

        "name": "tree_grn_baseline",

        "status": "PASS",

        "baseline_root": str(baseline_root),

        "inventory": str(

            baseline_root / "tree_grn_baseline_inventory.csv"

        ),

        "updated_utc": now_utc(),

    }

    save_state(state, state_file)





def step_tree_method(

    args, contract, method, step_num, state, state_file, command_log, tree_prefix

):

    root = args.root.resolve()

    dataset = contract["dataset"]



    if args.resume and method_publish_complete(root, dataset, method):

        print(f"[SKIP] {method}: formal output already complete.")

        state["steps"][str(step_num)] = {

            "name": method,

            "status": "SKIPPED_ALREADY_COMPLETE",

            "updated_utc": now_utc(),

        }

        save_state(state, state_file)

        return



    baseline_root = tree_baseline_root(root, dataset)

    if not tree_baseline_method_complete(

        root,

        dataset,

        method,

        contract["subtypes"],

        contract["gene_count"],

        candidate_per_target=3,

    ):

        raise RuntimeError(

            f"{method}: dataset-specific Tree-GRN baseline is missing or incomplete. "

            f"Run --from-step 55 --to-step 55 first. Expected root: {baseline_root}"

        )



    runner = root / "scripts/tree_grn_native_audit_unified.py"

    if not runner.exists():

        raise FileNotFoundError(runner)



    # Important: use the ACTUAL CLI of 13_run_tree_grn_native_audit_unified.py.

    # It does NOT accept --run_id/--subtypes/--base_seed.

    before = time.time()

    cmd = tree_prefix + [

        str(runner),

        "--root", str(root),

        "--dataset", dataset,

        "--expression_csv", str(contract["expression"]),

        "--labels_csv", str(contract["labels"]),

        "--baseline_root", str(baseline_root),

        "--methods", method,

        "--subtype", "all",

        "--candidate_per_target", "3",

        "--num_bootstrap", "10",

        "--num_algorithm_seeds", "5",

        "--num_delete_repeats", "10",

        "--delete_fraction", "0.2",

        "--exact_top_k", "3",

        "--relaxed_top_k", "5",

        "--broad_top_k", "10",

        "--rediscovery_top_k", "5",

        "--permutation_repeats", "5",

        "--control_rank_start", "4",

        "--control_rank_end", "25",

        "--small_subtype_threshold", "30",

        "--n_workers", str(args.tree_n_workers),

        "--threads_per_worker", str(args.tree_threads_per_worker),

        "--memory_limit", str(args.tree_memory_limit),

        "--n_jobs", str(args.tree_n_jobs),

        "--seed", str(args.base_seed),

        "--preview_rows", "200",

    ]

    run_command(

        cmd, cwd=root, log_path=command_log, dry_run=args.dry_run

    )

    if args.dry_run:

        return



    # The unified runner uses RunManager and creates its own run_id.

    source = newest_matching_run(

        root / "runs",

        f"{dataset}_native_audit_{method}_*",

        after=before,

    )

    method_out = source / "01_native_audit" / method / "outputs"

    edges = method_out / "audited_edges.parquet"

    summary = method_out / "summary.md"

    manifest = source / "run_manifest.json"

    if not (edges.exists() and summary.exists() and manifest.exists()):

        raise RuntimeError(

            f"{method}: unified runner completed but expected RunManager "

            f"three-file outputs are incomplete under {source}"

        )



    audited = pd.read_parquet(edges)

    got_subtypes = sorted(

        pd.to_numeric(audited["subtype"], errors="raise")

        .astype(int).unique().tolist()

    )

    if got_subtypes != contract["subtypes"]:

        raise RuntimeError(

            f"{method}: subtype mismatch {got_subtypes} != {contract['subtypes']}"

        )

    endpoints = (

        set(audited["gene_a"].astype(str).str.upper())

        | set(audited["gene_b"].astype(str).str.upper())

    )

    outside = sorted(endpoints - set(contract["gene_list"]))

    if outside:

        raise RuntimeError(

            f"{method}: endpoints outside frozen analysis universe: {outside[:20]}"

        )



    expected_per_subtype = int(contract["gene_count"]) * 3

    counts = audited.groupby("subtype").size().to_dict()

    bad_counts = {

        int(s): int(counts.get(s, 0))

        for s in contract["subtypes"]

        if int(counts.get(s, 0)) != expected_per_subtype

    }

    if bad_counts:

        raise RuntimeError(

            f"{method}: Tree-GRN candidate count must be "

            f"gene_count*3={expected_per_subtype} per subtype; observed={bad_counts}"

        )



    pub = official_native_root(root, dataset) / method

    annotate_and_copy_three(

        source_edges=edges,

        source_summary=summary,

        source_manifest=manifest,

        publish_dir=pub,

        force=args.force_stage,

        extension={

            "dataset": dataset,

            "analysis_universe": "expression_supported_v1",

            "gene_count": contract["gene_count"],

            "orchestrator_step": step_num,

            "orchestrator_name": method,

            "executed_via_prefix": tree_prefix,

            "tree_grn_baseline_root": str(baseline_root),

            "candidate_per_target": 3,

            "expected_candidates_per_subtype": expected_per_subtype,

            "reference_map_used": False,

            "benchmark_performed": False,

        },

    )



    state["steps"][str(step_num)] = {

        "name": method,

        "status": "PASS",

        "source_run": str(source),

        "published_dir": str(pub),

        "tree_grn_baseline_root": str(baseline_root),

        "interpreter_prefix": tree_prefix,

        "candidate_rows_by_subtype": {

            str(k): int(v) for k, v in counts.items()

        },

        "updated_utc": now_utc(),

    }

    save_state(state, state_file)





def load_dagma_frozen_protocol(args, root: Path) -> tuple[dict, Path]:

    config_path = (
        Path(args.dagma_frozen_config).expanduser().resolve()
        if args.dagma_frozen_config is not None
        else (
            root
            / "runs/BRCA_results_expanded_v1"
            / "01_dagma_registration_preflight_v1_0"
            / "dagma_formal_config_v1_0.json"
        )
    )

    if not config_path.is_file():
        raise FileNotFoundError(
            "Frozen DAGMA protocol config is missing: " + str(config_path)
        )

    cfg = read_json(config_path)
    if cfg.get("config_version") != "DAGMA_FORMAL_BRCA_V1_0":
        raise RuntimeError(
            "Unexpected DAGMA frozen protocol version: "
            f"{cfg.get('config_version')!r}; expected 'DAGMA_FORMAL_BRCA_V1_0'. "
            f"Path={config_path}"
        )

    model = cfg.get("model", {})
    audit = cfg.get("formal_native_audit", {})

    model_keys = [
        "lambda1", "w_threshold", "T", "mu_init", "mu_factor",
        "warm_iter", "max_iter", "lr", "checkpoint", "variance_tol",
    ]
    audit_keys = [
        "bootstrap_repeats", "delete_repeats", "delete_fraction",
        "min_success_rate", "small_subtype_threshold", "random_seed",
    ]
    missing = [
        f"model.{k}" for k in model_keys if k not in model
    ] + [
        f"formal_native_audit.{k}" for k in audit_keys if k not in audit
    ]
    if missing:
        raise RuntimeError(
            "Frozen DAGMA protocol is incomplete: " + ", ".join(missing)
        )

    frozen_seed = int(audit["random_seed"])
    if int(args.base_seed) != frozen_seed:
        raise RuntimeError(
            f"DAGMA frozen protocol seed={frozen_seed}, but --base-seed={args.base_seed}. "
            "Do not change the frozen scientific protocol for the multi-cancer transfer."
        )

    return cfg, config_path


def step_dagma(args, contract, asset_dir, state, state_file, command_log):

    del asset_dir

    root = args.root.resolve()

    dataset = contract["dataset"]



    if args.resume and method_publish_complete(root, dataset, "dagma"):

        print("[SKIP] dagma: formal output already complete.")

        state["steps"]["80"] = {

            "name": "dagma",

            "status": "SKIPPED_ALREADY_COMPLETE",

            "updated_utc": now_utc(),

        }

        save_state(state, state_file)

        return



    runner = root / "scripts/dagma_native_audit.py"
    if not runner.is_file():
        raise FileNotFoundError(runner)
    cfg, frozen_config_path = load_dagma_frozen_protocol(args, root)
    model = cfg["model"]
    audit = cfg["formal_native_audit"]

    pub = official_native_root(root, dataset) / "dagma"

    archive_if_needed(pub, force=args.force_stage)

    print(
        "[DAGMA FROZEN PROTOCOL] "
        f"config={frozen_config_path} "
        f"sha256={sha256(frozen_config_path)}",
        flush=True,
    )
    print(
        "[DAGMA PARAMS] "
        f"lambda1={model['lambda1']} w_threshold={model['w_threshold']} "
        f"T={model['T']} warm_iter={model['warm_iter']} "
        f"max_iter={model['max_iter']} bootstrap={audit['bootstrap_repeats']} "
        f"delete={audit['delete_repeats']} seed={audit['random_seed']}",
        flush=True,
    )

    # Explicitly pass the frozen Step75/76 DAGMA protocol.  Do not rely on
    # dagma_native_audit.py defaults, because adapter defaults may differ
    # from the preregistered formal BRCA protocol.
    cmd = [

        sys.executable, str(runner),

        "--root", str(root),

        "--dataset", dataset,

        "--expression_csv", str(contract["expression"]),

        "--labels_csv", str(contract["labels"]),

        "--subtype", "all",

        "--publish_dir", str(pub),

        "--lambda1", str(model["lambda1"]),

        "--w_threshold", str(model["w_threshold"]),

        "--T", str(model["T"]),

        "--mu_init", str(model["mu_init"]),

        "--mu_factor", str(model["mu_factor"]),

        "--warm_iter", str(model["warm_iter"]),

        "--max_iter", str(model["max_iter"]),

        "--lr", str(model["lr"]),

        "--checkpoint", str(model["checkpoint"]),

        "--num_bootstrap", str(audit["bootstrap_repeats"]),

        "--num_delete_repeats", str(audit["delete_repeats"]),

        "--delete_fraction", str(audit["delete_fraction"]),

        "--variance_tol", str(model["variance_tol"]),

        "--min_success_rate", str(audit["min_success_rate"]),

        "--small_subtype_threshold", str(audit["small_subtype_threshold"]),

        "--seed", str(audit["random_seed"]),

        "--preview_rows", "30",

    ]

    dagma_env = os.environ.copy()
    dagma_env.update({
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "NUMEXPR_NUM_THREADS": "4",
        "VECLIB_MAXIMUM_THREADS": "4",
    })

    run_command(

        cmd, cwd=root, log_path=command_log, dry_run=args.dry_run, env=dagma_env

    )

    if args.dry_run:

        return



    if not method_publish_complete(root, dataset, "dagma"):

        raise RuntimeError(

            f"DAGMA completed but formal three-file output is incomplete: {pub}"

        )



    # Record the exact frozen protocol source in the published manifest.
    manifest_path = pub / "run_manifest.json"
    manifest = read_json(manifest_path)
    # Correct provenance at the dataset-driver layer. The frozen legacy runner
    # may contain BRCA-oriented metadata text, but the executed input contract
    # here is the dataset-specific expression_supported_v1 universe.
    manifest["dataset"] = dataset
    manifest["multicancer_orchestrator_extension"] = {
        "dataset": dataset,
        "analysis_universe": "expression_supported_v1",
        "gene_count": contract["gene_count"],
        "orchestrator_step": 80,
        "orchestrator_name": "dagma",
        "dagma_frozen_protocol": str(frozen_config_path),
        "dagma_frozen_protocol_sha256": sha256(frozen_config_path),
        "reference_map_used": False,
        "benchmark_performed": False,
    }
    write_json(manifest, manifest_path)

    state["steps"]["80"] = {

        "name": "dagma",

        "status": "PASS",

        "published_dir": str(pub),

        "updated_utc": now_utc(),

    }

    save_state(state, state_file)





def resolve_endpoint_columns(df: pd.DataFrame) -> tuple[str, str]:
    for a, b in [
        ("gene_a", "gene_b"),
        ("source", "target"),
        ("source_gene", "target_gene"),
        ("regulator", "target"),
    ]:
        if a in df.columns and b in df.columns:
            return a, b
    raise KeyError(
        "Cannot resolve audited-edge endpoint columns; observed="
        + ",".join(map(str, df.columns))
    )


def _git_head(repo: Path) -> str | None:
    try:
        cp = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return cp.stdout.strip() or None
    except Exception:
        return None


def resolve_grnformer_resources(args) -> tuple[Path, Path, Path, str, str | None]:
    repo = Path(args.grnformer_repo).expanduser().resolve()
    tf_file = Path(args.grnformer_tf_file).expanduser().resolve()
    checkpoint = Path(args.grnformer_checkpoint).expanduser().resolve()
    python_exe = (
        str(Path(args.grnformer_python).expanduser().resolve())
        if args.grnformer_python
        else sys.executable
    )

    for p in [repo, tf_file, checkpoint, Path(python_exe)]:
        if not p.exists():
            raise FileNotFoundError(p)
    if not (repo / "infer_grn.py").is_file():
        raise FileNotFoundError(repo / "infer_grn.py")

    tf_hash = sha256(tf_file)
    ckpt_hash = sha256(checkpoint)
    if tf_hash != GRNFORMER_TF_SHA256:
        raise RuntimeError(
            "GRNFormer TF annotation hash differs from the Step126B1 frozen resource: "
            f"{tf_hash} != {GRNFORMER_TF_SHA256}; path={tf_file}"
        )
    if ckpt_hash != GRNFORMER_CHECKPOINT_SHA256:
        raise RuntimeError(
            "GRNFormer checkpoint hash differs from the Step126B1 frozen resource: "
            f"{ckpt_hash} != {GRNFORMER_CHECKPOINT_SHA256}; path={checkpoint}"
        )

    commit = _git_head(repo)
    if commit is not None and commit != GRNFORMER_FROZEN_REPO_COMMIT:
        raise RuntimeError(
            "GRNFormer repository HEAD differs from the Step126B1 frozen commit: "
            f"{commit} != {GRNFORMER_FROZEN_REPO_COMMIT}; repo={repo}"
        )

    return repo, tf_file, checkpoint, python_exe, commit


def validate_grnformer_python(python_exe: str, repo: Path, cwd: Path, dry_run: bool) -> None:
    code = (
        "import sys; import torch, numpy, pandas; "
        "print('GRNFORMER_ENV_OK', sys.executable); "
        "print('torch', torch.__version__); "
        "print('cuda', torch.cuda.is_available())"
    )
    cmd = [python_exe, "-c", code]
    print("[GRNFORMER ENV CHECK] " + " ".join(cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, check=True, cwd=cwd)


def grnformer_paths(root: Path, dataset: str) -> tuple[Path, Path]:
    expanded = root / "runs" / f"{dataset}_results_expanded_v1"
    fullfit = expanded / "_intermediate" / "grnformer_fullfit_v1_0"
    work = expanded / "_work" / "grnformer_native_audit_v1_0"
    return fullfit, work


def preserve_grnformer_fullfit_cache(
    *,
    fullfit_dir: Path,
    work_dir: Path,
    subtypes: list[int],
) -> dict[str, str]:
    """Preserve only method-native full-fit score artifacts for later resume/FEI reuse."""
    kept: dict[str, str] = {}
    for subtype in subtypes:
        dst = fullfit_dir / f"subtype_{subtype}"
        directed = dst / "scored_directed_candidates.csv"
        skeleton = dst / "scored_skeleton_ranking.csv"
        if directed.is_file() and skeleton.is_file():
            kept[str(subtype)] = str(dst)
            continue

        src = work_dir / f"subtype_{subtype}" / "full"
        src_directed = src / "scored_directed_candidates.csv"
        src_skeleton = src / "scored_skeleton_ranking.csv"
        if not (src_directed.is_file() and src_skeleton.is_file()):
            raise RuntimeError(
                f"GRNFormer subtype={subtype}: completed Native Audit but full-fit cache "
                f"cannot be found under {dst} or {src}."
            )
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_directed, directed)
        shutil.copy2(src_skeleton, skeleton)
        kept[str(subtype)] = str(dst)
    return kept


def step_grnformer(args, contract, asset_dir, state, state_file, command_log):
    del asset_dir
    root = args.root.resolve()
    dataset = contract["dataset"]
    method = "grnformer"

    if args.resume and method_publish_complete(root, dataset, method):
        print("[SKIP] grnformer: formal output already complete.")
        state["steps"]["90"] = {
            "name": method,
            "status": "SKIPPED_ALREADY_COMPLETE",
            "updated_utc": now_utc(),
        }
        save_state(state, state_file)
        return

    runner = root / "scripts/grnformer_native_audit_generic.py"
    legacy_runner = root / "scripts/grnformer_native_audit.py"
    if not runner.is_file():
        raise FileNotFoundError(runner)

    repo, tf_file, checkpoint, grnformer_python, repo_commit = resolve_grnformer_resources(args)
    validate_grnformer_python(
        grnformer_python,
        repo,
        cwd=root,
        dry_run=args.dry_run,
    )

    pub = official_native_root(root, dataset) / method
    archive_if_needed(pub, force=args.force_stage)

    fullfit_dir, work_dir = grnformer_paths(root, dataset)
    fullfit_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Step126E2 established that LGG/OV/GBM expression_supported_v1 has no
    # remaining globally/subtype-constant genes.  GRNFormer capacity is thus
    # determined by the frozen TF annotation intersected with this fixed universe.
    cmd = [
        sys.executable, str(runner),
        "--root", str(root),
        "--grnformer_repo", str(repo),
        "--grnformer_python", str(grnformer_python),
        "--expression_csv", str(contract["expression"]),
        "--labels_csv", str(contract["labels"]),
        "--tf_file", str(tf_file),
        "--checkpoint", str(checkpoint),
        "--step90_dir", str(fullfit_dir),
        "--subtypes", *[str(s) for s in contract["subtypes"]],
        "--audit_top_n", "300",
        "--benchmark_k", "30",
        "--n_bootstrap", "30",
        "--n_deletion", "20",
        "--deletion_fraction", "0.20",
        "--min_success_rate", "0.80",
        "--small_subtype_threshold", "30",
        "--base_seed", str(args.base_seed),
        "--coexpression_threshold", "0.1",
        "--max_subgraph_size", "100",
        "--cuda_visible_devices", str(args.grnformer_cuda_index),
        "--work_dir", str(work_dir),
        "--publish_dir", str(pub),
    ]

    print(
        "[GRNFORMER FROZEN RESOURCES] "
        f"tf={tf_file} tf_sha256={sha256(tf_file)} "
        f"checkpoint={checkpoint} checkpoint_sha256={sha256(checkpoint)} "
        f"repo_commit={repo_commit or 'UNAVAILABLE'}",
        flush=True,
    )
    print(
        "[GRNFORMER PARAMS] audit_top_n=300 benchmark_k=30 "
        "bootstrap=30 deletion=20 deletion_fraction=0.20 "
        f"seed={args.base_seed} cuda_visible_devices={args.grnformer_cuda_index}",
        flush=True,
    )

    run_command(cmd, cwd=root, log_path=command_log, dry_run=args.dry_run)
    if args.dry_run:
        return

    if not method_publish_complete(root, dataset, method):
        raise RuntimeError(
            f"GRNFormer completed but formal three-file output is incomplete: {pub}"
        )

    edges_path = pub / "audited_edges.parquet"
    audited = pd.read_parquet(edges_path)
    if "subtype" not in audited.columns:
        raise KeyError("GRNFormer audited_edges.parquet lacks subtype column.")
    got_subtypes = sorted(
        pd.to_numeric(audited["subtype"], errors="raise").astype(int).unique().tolist()
    )
    if got_subtypes != contract["subtypes"]:
        raise RuntimeError(
            f"GRNFormer subtype mismatch {got_subtypes} != {contract['subtypes']}"
        )

    a_col, b_col = resolve_endpoint_columns(audited)
    endpoints = (
        set(audited[a_col].astype(str).str.upper())
        | set(audited[b_col].astype(str).str.upper())
    )
    outside = sorted(endpoints - set(contract["gene_list"]))
    if outside:
        raise RuntimeError(
            f"GRNFormer endpoints outside frozen analysis universe: {outside[:20]}"
        )

    counts = {
        int(k): int(v)
        for k, v in audited.groupby("subtype").size().to_dict().items()
    }
    too_small = {
        s: counts.get(s, 0)
        for s in contract["subtypes"]
        if counts.get(s, 0) < 300
    }
    if too_small:
        raise RuntimeError(
            "GRNFormer Native candidate rows are below frozen Top-300 target. "
            f"Observed={too_small}. Boundary ties may increase, but never decrease, "
            "the candidate count for these datasets."
        )

    fullfit_cache = preserve_grnformer_fullfit_cache(
        fullfit_dir=fullfit_dir,
        work_dir=work_dir,
        subtypes=contract["subtypes"],
    )

    manifest_path = pub / "run_manifest.json"
    manifest = read_json(manifest_path)
    manifest["multicancer_orchestrator_extension"] = {
        "dataset": dataset,
        "analysis_universe": "expression_supported_v1",
        "gene_count": contract["gene_count"],
        "orchestrator_step": 90,
        "orchestrator_name": method,
        "frozen_tf_file": str(tf_file),
        "frozen_tf_sha256": sha256(tf_file),
        "frozen_checkpoint": str(checkpoint),
        "frozen_checkpoint_sha256": sha256(checkpoint),
        "frozen_repo_commit": GRNFORMER_FROZEN_REPO_COMMIT,
        "observed_repo_commit": repo_commit,
        "grnformer_python": grnformer_python,
        "generic_runner": str(runner),
        "generic_runner_sha256": sha256(runner),
        "legacy_runner": str(legacy_runner),
        "legacy_runner_sha256": sha256(legacy_runner),
        "generic_input_shim": "grnformer-native-generic-shim-1.1",
        "legacy_brca_shape_assertions_used": False,
        "fullfit_cache": fullfit_cache,
        "audit_top_n": 300,
        "boundary_ties_inclusive": True,
        "bootstrap_repeats": 30,
        "delete_repeats": 20,
        "delete_fraction": 0.20,
        "reference_map_used": False,
        "benchmark_performed": False,
        "external_pretrained_model": True,
        "independent_evidence_eligibility": "CONDITIONAL",
    }
    write_json(manifest, manifest_path)

    state["steps"]["90"] = {
        "name": method,
        "status": "PASS",
        "published_dir": str(pub),
        "candidate_rows_by_subtype": {str(k): v for k, v in counts.items()},
        "fullfit_dir": str(fullfit_dir),
        "work_dir": str(work_dir),
        "grnformer_python": grnformer_python,
        "updated_utc": now_utc(),
    }
    save_state(state, state_file)



def resolve_regdiffusion_resources(args) -> tuple[Path, str]:
    repo = Path(args.regdiffusion_repo).expanduser().resolve()
    if not (repo / "regdiffusion" / "trainer.py").is_file():
        raise FileNotFoundError(repo / "regdiffusion" / "trainer.py")
    python_exe = (
        str(Path(args.regdiffusion_python).expanduser().resolve())
        if args.regdiffusion_python
        else sys.executable
    )
    if not Path(python_exe).is_file():
        raise FileNotFoundError(python_exe)
    return repo, python_exe


def validate_regdiffusion_python(
    python_exe: str, repo: Path, cwd: Path, dry_run: bool
) -> None:
    code = (
        "import sys; import torch,numpy,pandas; "
        "print('REGDIFFUSION_ENV_OK', sys.executable); "
        "print('torch', torch.__version__); "
        "print('cuda', torch.cuda.is_available()); "
        "print('repo', r'" + str(repo) + "')"
    )
    cmd = [python_exe, "-c", code]
    print("[REGDIFFUSION ENV CHECK] " + " ".join(cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, check=True, cwd=cwd)


def regdiffusion_paths(root: Path, dataset: str) -> tuple[Path, Path]:
    expanded = root / "runs" / f"{dataset}_results_expanded_v1"
    fullfit = expanded / "_intermediate" / "regdiffusion_fullfit_v1_1"
    native_work = expanded / "_work" / "regdiffusion_native_audit_v1_1"
    return fullfit, native_work


def regdiffusion_fullfit_complete(fullfit_dir: Path, subtypes: list[int]) -> bool:
    if not (fullfit_dir / "run_manifest.json").is_file():
        return False
    for subtype in subtypes:
        d = fullfit_dir / f"subtype_{subtype}"
        needed = [
            d / "adjacency_fullfit.npy",
            d / "directed_scores_fullfit.parquet",
            d / "skeleton_scores_fullfit.parquet",
            d / "native_candidates_top300.parquet",
        ]
        if not all(p.is_file() for p in needed):
            return False
        try:
            cand = pd.read_parquet(d / "native_candidates_top300.parquet")
        except Exception:
            return False
        if len(cand) != 300:
            return False
    return True


def step_regdiffusion(args, contract, asset_dir, state, state_file, command_log):
    del asset_dir
    root = args.root.resolve()
    dataset = contract["dataset"]
    method = "regdiffusion"

    if args.resume and method_publish_complete(root, dataset, method):
        print("[SKIP] regdiffusion: formal output already complete.")
        state["steps"]["100"] = {
            "name": method,
            "status": "SKIPPED_ALREADY_COMPLETE",
            "updated_utc": now_utc(),
        }
        save_state(state, state_file)
        return

    repo, rd_python = resolve_regdiffusion_resources(args)
    validate_regdiffusion_python(rd_python, repo, cwd=root, dry_run=args.dry_run)

    scripts = root / "scripts"
    fullfit_runner = scripts / REGDIFFUSION_FULLFIT_SHIM
    native_runner = scripts / REGDIFFUSION_NATIVE_SHIM
    legacy_fullfit = scripts / REGDIFFUSION_LEGACY_FULLFIT
    legacy_native = scripts / REGDIFFUSION_LEGACY_NATIVE
    for p in [fullfit_runner, native_runner, legacy_fullfit, legacy_native]:
        if not p.is_file():
            raise FileNotFoundError(p)

    fullfit_dir, native_work = regdiffusion_paths(root, dataset)
    fullfit_dir.mkdir(parents=True, exist_ok=True)
    native_work.mkdir(parents=True, exist_ok=True)

    # Full-fit is deterministic under the frozen seed rule and is expensive.
    # Reuse only after checking every subtype has the expected method-native assets.
    if args.resume and regdiffusion_fullfit_complete(fullfit_dir, contract["subtypes"]):
        print(f"[SKIP] regdiffusion full-fit: reuse {fullfit_dir}", flush=True)
    else:
        if fullfit_dir.exists() and any(fullfit_dir.iterdir()):
            if args.force_stage:
                archive = fullfit_dir.parent / f"{fullfit_dir.name}__archived_{stamp()}"
                shutil.move(str(fullfit_dir), str(archive))
                print(f"[ARCHIVE] {fullfit_dir} -> {archive}", flush=True)
                fullfit_dir.mkdir(parents=True, exist_ok=True)
            elif not args.resume:
                raise FileExistsError(
                    f"Partial RegDiffusion full-fit exists: {fullfit_dir}. "
                    "Use --resume to reuse a complete cache or --force-stage to archive it."
                )

        cmd_full = [
            rd_python, str(fullfit_runner),
            "--legacy_runner", str(legacy_fullfit),
            "--repo", str(repo),
            "--expression_csv", str(contract["expression"]),
            "--labels_csv", str(contract["labels"]),
            "--dataset", dataset,
            "--subtypes", *[str(s) for s in contract["subtypes"]],
            "--device", str(args.regdiffusion_device),
            "--base_seed", str(args.base_seed),
            "--n_steps", "1000",
            "--native_k", "300",
            "--benchmark_k", "30",
            "--out_dir", str(fullfit_dir),
        ]
        run_command(cmd_full, cwd=root, log_path=command_log, dry_run=args.dry_run)
        if args.dry_run:
            return
        if not regdiffusion_fullfit_complete(fullfit_dir, contract["subtypes"]):
            raise RuntimeError(
                f"RegDiffusion generic full-fit completed but cache is incomplete: {fullfit_dir}"
            )

    # Native rebuilds are also expensive. Reuse the completed work output when present.
    native_three = [
        native_work / "audited_edges.parquet",
        native_work / "summary.md",
        native_work / "run_manifest.json",
    ]
    if args.resume and all(p.is_file() for p in native_three):
        print(f"[SKIP] regdiffusion Native rebuilds: reuse {native_work}", flush=True)
    else:
        if native_work.exists() and any(native_work.iterdir()):
            if args.force_stage:
                archive = native_work.parent / f"{native_work.name}__archived_{stamp()}"
                shutil.move(str(native_work), str(archive))
                print(f"[ARCHIVE] {native_work} -> {archive}", flush=True)
                native_work.mkdir(parents=True, exist_ok=True)
            elif not args.resume:
                raise FileExistsError(
                    f"Partial RegDiffusion Native work exists: {native_work}. "
                    "Use --force-stage to archive and rerun."
                )
            else:
                # Resume cannot safely infer completed individual stochastic rebuilds from
                # a partial legacy-style work tree, so preserve it and start a clean attempt.
                archive = native_work.parent / f"{native_work.name}__partial_{stamp()}"
                shutil.move(str(native_work), str(archive))
                print(f"[ARCHIVE PARTIAL] {native_work} -> {archive}", flush=True)
                native_work.mkdir(parents=True, exist_ok=True)

        cmd_native = [
            rd_python, str(native_runner),
            "--legacy_runner", str(legacy_native),
            "--repo", str(repo),
            "--expression_csv", str(contract["expression"]),
            "--labels_csv", str(contract["labels"]),
            "--dataset", dataset,
            "--subtypes", *[str(s) for s in contract["subtypes"]],
            "--fullfit_dir", str(fullfit_dir),
            "--device", str(args.regdiffusion_device),
            "--base_seed", str(args.base_seed),
            "--out_dir", str(native_work),
        ]
        run_command(cmd_native, cwd=root, log_path=command_log, dry_run=args.dry_run)
        if args.dry_run:
            return
        if not all(p.is_file() for p in native_three):
            raise RuntimeError(
                f"RegDiffusion Native Audit completed but three-file work output is incomplete: {native_work}"
            )

    audited = pd.read_parquet(native_work / "audited_edges.parquet")
    if "subtype" not in audited.columns:
        raise KeyError("RegDiffusion audited_edges.parquet lacks subtype column.")
    got_subtypes = sorted(
        pd.to_numeric(audited["subtype"], errors="raise").astype(int).unique().tolist()
    )
    if got_subtypes != contract["subtypes"]:
        raise RuntimeError(
            f"RegDiffusion subtype mismatch {got_subtypes} != {contract['subtypes']}"
        )
    a_col, b_col = resolve_endpoint_columns(audited)
    endpoints = (
        set(audited[a_col].astype(str).str.upper())
        | set(audited[b_col].astype(str).str.upper())
    )
    outside = sorted(endpoints - set(contract["gene_list"]))
    if outside:
        raise RuntimeError(
            f"RegDiffusion endpoints outside frozen analysis universe: {outside[:20]}"
        )
    counts = {
        int(k): int(v) for k, v in audited.groupby("subtype").size().to_dict().items()
    }
    if any(counts.get(s, 0) != 300 for s in contract["subtypes"]):
        raise RuntimeError(
            f"RegDiffusion formal Native candidate count must be exactly 300/subtype; observed={counts}"
        )

    pub = official_native_root(root, dataset) / method
    annotate_and_copy_three(
        source_edges=native_work / "audited_edges.parquet",
        source_summary=native_work / "summary.md",
        source_manifest=native_work / "run_manifest.json",
        publish_dir=pub,
        force=args.force_stage,
        extension={
            "dataset": dataset,
            "analysis_universe": "expression_supported_v1",
            "gene_count": contract["gene_count"],
            "orchestrator_step": 100,
            "orchestrator_name": method,
            "regdiffusion_repo": str(repo),
            "regdiffusion_python": rd_python,
            "device": str(args.regdiffusion_device),
            "generic_fullfit_runner": str(fullfit_runner),
            "generic_fullfit_runner_sha256": sha256(fullfit_runner),
            "generic_native_runner": str(native_runner),
            "generic_native_runner_sha256": sha256(native_runner),
            "legacy_fullfit_runner": str(legacy_fullfit),
            "legacy_fullfit_runner_sha256": sha256(legacy_fullfit),
            "legacy_native_runner": str(legacy_native),
            "legacy_native_runner_sha256": sha256(legacy_native),
            "legacy_brca_shape_assertions_used": False,
            "fullfit_dir": str(fullfit_dir),
            "native_work_dir": str(native_work),
            "native_k": 300,
            "benchmark_k": 30,
            "fullfit_steps": 1000,
            "bootstrap_repeats": 30,
            "delete_repeats": 20,
            "delete_fraction": 0.20,
            "reference_map_used": False,
            "benchmark_performed": False,
        },
    )

    state["steps"]["100"] = {
        "name": method,
        "status": "PASS",
        "published_dir": str(pub),
        "candidate_rows_by_subtype": {str(k): v for k, v in counts.items()},
        "fullfit_dir": str(fullfit_dir),
        "native_work_dir": str(native_work),
        "regdiffusion_python": rd_python,
        "device": str(args.regdiffusion_device),
        "updated_utc": now_utc(),
    }
    save_state(state, state_file)



def resolve_giraffe_resources(args) -> tuple[Path, str]:
    repo = Path(args.giraffe_repo).expanduser().resolve()
    if not repo.is_dir():
        raise FileNotFoundError(repo)
    py = (
        str(Path(args.giraffe_python).expanduser().resolve())
        if args.giraffe_python
        else sys.executable
    )
    if not Path(py).is_file():
        raise FileNotFoundError(py)
    return repo, py


def validate_giraffe_python(py: str, repo: Path, cwd: Path, dry_run: bool) -> None:
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(repo)!r}); "
        "from giraffe import Giraffe; "
        "import numpy,pandas; "
        "print('GIRAFFE_ENV_OK', sys.executable); "
        "print('numpy', numpy.__version__); print('pandas', pandas.__version__)"
    )
    cmd = [py, "-c", code]
    print("[GIRAFFE ENV CHECK] " + " ".join(cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, check=True, cwd=cwd)


def _pick_one_giraffe_prior(base: Path, kind: str, explicit: Path | None) -> Path:
    if explicit is not None:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(p)
        return p
    patterns = (
        ["*giraffe*motif*prior*.csv", "*giraffe*motif*.csv", "*motif*prior*.csv"]
        if kind == "motif"
        else ["*giraffe*ppi*prior*.csv", "*giraffe*ppi*.csv", "*ppi*prior*.csv"]
    )
    hits: list[Path] = []
    for pat in patterns:
        hits.extend(p.resolve() for p in base.glob(pat) if p.is_file())
        if hits:
            break
    unique = sorted(set(hits))
    if len(unique) != 1:
        raise RuntimeError(
            f"Cannot uniquely resolve GIRAFFE {kind} prior under {base}; "
            f"candidates={[str(x) for x in unique]}. "
            f"Use --giraffe-{kind}-prior explicitly."
        )
    return unique[0]


def resolve_giraffe_priors(args, contract) -> tuple[Path, Path]:
    base = Path(contract["expression"]).resolve().parent
    motif = _pick_one_giraffe_prior(base, "motif", args.giraffe_motif_prior)
    ppi = _pick_one_giraffe_prior(base, "ppi", args.giraffe_ppi_prior)

    # Strong contract check before any model fit.
    m = pd.read_csv(motif, index_col=0)
    p = pd.read_csv(ppi, index_col=0)
    m.index = [str(x).strip().upper() for x in m.index]
    m.columns = [str(x).strip().upper() for x in m.columns]
    p.index = [str(x).strip().upper() for x in p.index]
    p.columns = [str(x).strip().upper() for x in p.columns]
    genes = contract["gene_list"]
    missing = [g for g in genes if g not in m.index]
    if missing:
        raise RuntimeError(f"GIRAFFE motif subset lacks analysis genes: {missing[:20]}")
    tfs = list(m.columns)
    if not tfs:
        raise RuntimeError("GIRAFFE Step126F motif subset has zero source TFs.")
    outside_tfs = [t for t in tfs if t not in genes]
    if outside_tfs:
        raise RuntimeError(
            f"GIRAFFE Step126F source TFs outside analysis universe: {outside_tfs}"
        )
    if any(t not in p.index or t not in p.columns for t in tfs):
        raise RuntimeError("GIRAFFE PPI subset does not cover every motif source TF.")
    p = p.loc[tfs, tfs].apply(pd.to_numeric, errors="raise")
    if not np.allclose(p.to_numpy(float), p.to_numpy(float).T, atol=1e-8, rtol=0):
        raise RuntimeError("GIRAFFE Step126F PPI subset is not symmetric.")
    if not np.allclose(np.diag(p.to_numpy(float)), 1.0, atol=1e-8, rtol=0):
        raise RuntimeError("GIRAFFE Step126F PPI diagonal is not all ones.")
    return motif, ppi


def giraffe_capacity(contract, motif_prior: Path) -> tuple[int, int]:
    m = pd.read_csv(motif_prior, index_col=0)
    tfs = [str(c).strip().upper() for c in m.columns]
    genes = list(contract["gene_list"])
    keys = {
        "--".join(sorted((source, target)))
        for target in genes for source in tfs if source != target
    }
    return len(tfs), len(keys)


def giraffe_paths(root: Path, dataset: str) -> tuple[Path, Path]:
    expanded = root / "runs" / f"{dataset}_results_expanded_v1"
    fullfit = expanded / "_intermediate" / "giraffe_fullfit_v1_2"
    native_work = expanded / "_work" / "giraffe_native_audit_v1_2"
    return fullfit, native_work


def giraffe_fullfit_complete(fullfit_dir: Path, subtypes: list[int], effective_k: int) -> bool:
    mf = fullfit_dir / "run_manifest.json"
    if not mf.is_file():
        return False
    try:
        x = read_json(mf)
        if x.get("gate", {}).get("formal_fullfit_pass") is not True:
            return False
        if int(x.get("candidate_policy", {}).get("effective_native_k", -1)) != int(effective_k):
            return False
    except Exception:
        return False
    for subtype in subtypes:
        p = fullfit_dir / f"subtype_{subtype}" / "native_candidates.parquet"
        if not p.is_file():
            return False
        try:
            if len(pd.read_parquet(p)) != int(effective_k):
                return False
        except Exception:
            return False
    return True


def step_giraffe(args, contract, asset_dir, state, state_file, command_log):
    del asset_dir
    root = args.root.resolve()
    dataset = contract["dataset"]
    method = "giraffe"

    if args.resume and method_publish_complete(root, dataset, method):
        print("[SKIP] giraffe: formal output already complete.")
        state["steps"]["110"] = {
            "name": method,
            "status": "SKIPPED_ALREADY_COMPLETE",
            "updated_utc": now_utc(),
        }
        save_state(state, state_file)
        return

    repo, giraffe_python = resolve_giraffe_resources(args)
    validate_giraffe_python(giraffe_python, repo, cwd=root, dry_run=args.dry_run)
    motif_prior, ppi_prior = resolve_giraffe_priors(args, contract)
    source_tf_count, capacity = giraffe_capacity(contract, motif_prior)
    effective_k = min(NATIVE_K, int(capacity))
    if effective_k < 30:
        raise RuntimeError(
            f"GIRAFFE unique skeleton capacity {capacity} is below frozen benchmark K=30."
        )
    capacity_limited = effective_k < NATIVE_K
    print(
        f"[GIRAFFE CAPACITY] dataset={dataset} genes={contract['gene_count']} "
        f"source_tfs={source_tf_count} unique_skeletons={capacity} "
        f"requested_k={NATIVE_K} effective_k={effective_k} limited={capacity_limited}",
        flush=True,
    )

    scripts = root / "scripts"
    fullfit_runner = scripts / GIRAFFE_FULLFIT_SHIM
    native_runner = scripts / GIRAFFE_NATIVE_SHIM
    legacy_fullfit = scripts / GIRAFFE_LEGACY_FULLFIT
    legacy_native = scripts / GIRAFFE_LEGACY_NATIVE
    for p in [fullfit_runner, native_runner, legacy_fullfit, legacy_native]:
        if not p.is_file():
            raise FileNotFoundError(p)

    fullfit_dir, native_work = giraffe_paths(root, dataset)
    fullfit_dir.mkdir(parents=True, exist_ok=True)
    native_work.mkdir(parents=True, exist_ok=True)

    if args.resume and giraffe_fullfit_complete(
        fullfit_dir, contract["subtypes"], effective_k
    ):
        print(f"[SKIP] GIRAFFE full-fit: reuse {fullfit_dir}", flush=True)
    else:
        if fullfit_dir.exists() and any(fullfit_dir.iterdir()):
            archive = fullfit_dir.parent / f"{fullfit_dir.name}__archived_{stamp()}"
            if args.force_stage or args.resume:
                shutil.move(str(fullfit_dir), str(archive))
                print(f"[ARCHIVE] {fullfit_dir} -> {archive}", flush=True)
                fullfit_dir.mkdir(parents=True, exist_ok=True)
            else:
                raise FileExistsError(
                    f"Partial GIRAFFE full-fit exists: {fullfit_dir}. Use --resume or --force-stage."
                )
        cmd_full = [
            giraffe_python, str(fullfit_runner),
            "--legacy_runner", str(legacy_fullfit),
            "--giraffe_repo", str(repo),
            "--expression_csv", str(contract["expression"]),
            "--labels_csv", str(contract["labels"]),
            "--motif_prior", str(motif_prior),
            "--ppi_prior", str(ppi_prior),
            "--dataset", dataset,
            "--subtypes", *[str(x) for x in contract["subtypes"]],
            "--base_seed", str(args.base_seed),
            "--native_k", str(NATIVE_K),
            "--benchmark_k", "30",
            "--out_dir", str(fullfit_dir),
        ]
        run_command(cmd_full, cwd=root, log_path=command_log, dry_run=args.dry_run)
        if args.dry_run:
            return
        if not giraffe_fullfit_complete(fullfit_dir, contract["subtypes"], effective_k):
            raise RuntimeError(f"GIRAFFE full-fit cache incomplete: {fullfit_dir}")

    native_three = [
        native_work / "audited_edges.parquet",
        native_work / "summary.md",
        native_work / "run_manifest.json",
    ]
    if args.resume and all(p.is_file() for p in native_three):
        print(f"[SKIP] GIRAFFE Native Audit: reuse {native_work}", flush=True)
    else:
        # Keep cache on resume: the generic Step104 bridge supports replicate-level reuse.
        if native_work.exists() and any(native_work.iterdir()) and args.force_stage:
            archive = native_work.parent / f"{native_work.name}__archived_{stamp()}"
            shutil.move(str(native_work), str(archive))
            print(f"[ARCHIVE] {native_work} -> {archive}", flush=True)
            native_work.mkdir(parents=True, exist_ok=True)
        cmd_native = [
            giraffe_python, str(native_runner),
            "--legacy_runner", str(legacy_native),
            "--giraffe_repo", str(repo),
            "--expression_csv", str(contract["expression"]),
            "--labels_csv", str(contract["labels"]),
            "--motif_prior", str(motif_prior),
            "--ppi_prior", str(ppi_prior),
            "--formal_dir", str(fullfit_dir),
            "--dataset", dataset,
            "--subtypes", *[str(x) for x in contract["subtypes"]],
            "--base_seed", str(args.base_seed),
            "--requested_native_k", str(NATIVE_K),
            "--out_dir", str(native_work),
            "--resume" if args.resume else "--no-resume",
        ]
        run_command(cmd_native, cwd=root, log_path=command_log, dry_run=args.dry_run)
        if args.dry_run:
            return
        if not all(p.is_file() for p in native_three):
            raise RuntimeError(f"GIRAFFE Native three-file work output incomplete: {native_work}")

    audited = pd.read_parquet(native_work / "audited_edges.parquet")
    got_subtypes = sorted(
        pd.to_numeric(audited["subtype"], errors="raise").astype(int).unique().tolist()
    )
    if got_subtypes != contract["subtypes"]:
        raise RuntimeError(f"GIRAFFE subtype mismatch {got_subtypes} != {contract['subtypes']}")
    a_col, b_col = resolve_endpoint_columns(audited)
    endpoints = set(audited[a_col].astype(str).str.upper()) | set(audited[b_col].astype(str).str.upper())
    outside = sorted(endpoints - set(contract["gene_list"]))
    if outside:
        raise RuntimeError(f"GIRAFFE endpoints outside frozen analysis universe: {outside[:20]}")
    counts = {int(k): int(v) for k, v in audited.groupby("subtype").size().to_dict().items()}
    bad = {s: counts.get(s, 0) for s in contract["subtypes"] if counts.get(s, 0) != effective_k}
    if bad:
        raise RuntimeError(
            f"GIRAFFE candidate rows must equal effective K={effective_k}/subtype; observed={bad}"
        )

    pub = official_native_root(root, dataset) / method
    annotate_and_copy_three(
        source_edges=native_work / "audited_edges.parquet",
        source_summary=native_work / "summary.md",
        source_manifest=native_work / "run_manifest.json",
        publish_dir=pub,
        force=args.force_stage,
        extension={
            "dataset": dataset,
            "analysis_universe": "expression_supported_v1",
            "gene_count": contract["gene_count"],
            "source_tf_count": source_tf_count,
            "orchestrator_step": 110,
            "orchestrator_name": method,
            "giraffe_repo": str(repo),
            "giraffe_python": giraffe_python,
            "motif_prior": str(motif_prior),
            "motif_prior_sha256": sha256(motif_prior),
            "ppi_prior": str(ppi_prior),
            "ppi_prior_sha256": sha256(ppi_prior),
            "prior_source": "Step126F expression_supported_v1 subset; FIMO not rerun",
            "requested_native_k": NATIVE_K,
            "effective_native_k": effective_k,
            "unique_skeleton_capacity": capacity,
            "native_capacity_limited": capacity_limited,
            "benchmark_k": 30,
            "generic_fullfit_runner": str(fullfit_runner),
            "generic_fullfit_runner_sha256": sha256(fullfit_runner),
            "generic_native_runner": str(native_runner),
            "generic_native_runner_sha256": sha256(native_runner),
            "legacy_fullfit_runner": str(legacy_fullfit),
            "legacy_fullfit_runner_sha256": sha256(legacy_fullfit),
            "legacy_native_runner": str(legacy_native),
            "legacy_native_runner_sha256": sha256(legacy_native),
            "legacy_brca_shape_assertions_used": False,
            "reference_map_used": False,
            "benchmark_performed": False,
            "independent_evidence_eligibility": "CONDITIONAL_EXTERNAL_PRIOR",
            "graph_context_family_vote_eligibility": "NOT_ELIGIBLE_AS_INDEPENDENT_CF",
        },
    )
    state["steps"]["110"] = {
        "name": method,
        "status": "PASS",
        "published_dir": str(pub),
        "candidate_rows_by_subtype": {str(k): v for k, v in counts.items()},
        "requested_native_k": NATIVE_K,
        "effective_native_k": effective_k,
        "unique_skeleton_capacity": capacity,
        "native_capacity_limited": capacity_limited,
        "source_tf_count": source_tf_count,
        "fullfit_dir": str(fullfit_dir),
        "native_work_dir": str(native_work),
        "updated_utc": now_utc(),
    }
    save_state(state, state_file)



def _gesubnet_candidate_coverage(candidate_root: Path, subtypes: list[int], k: int) -> dict:
    gdir = candidate_root / "gesubnet"
    rows = {}
    complete = True
    ranked_count = 0
    topk_count = 0
    for subtype in subtypes:
        ranked = gdir / f"subtype_{subtype}_ranked_edges.csv"
        topk = gdir / f"subtype_{subtype}_candidate_edges_top{k}.csv"
        has_ranked = ranked.is_file()
        has_topk = topk.is_file()
        ranked_count += int(has_ranked)
        topk_count += int(has_topk)
        complete = complete and (has_ranked or has_topk)
        rows[str(subtype)] = {
            "ranked": str(ranked) if has_ranked else None,
            "topk": str(topk) if has_topk else None,
        }
    return {
        "root": str(candidate_root),
        "complete": bool(complete),
        "ranked_subtypes": int(ranked_count),
        "topk_subtypes": int(topk_count),
        "subtypes": rows,
    }


def _infer_gesubnet_candidate_root_from_file(path: Path) -> Path | None:
    # Expected contract: <candidate_root>/gesubnet/subtype_X_*.csv
    if path.parent.name.lower() == "gesubnet":
        return path.parent.parent.resolve()
    return None


def discover_gesubnet_candidate_root(root: Path, dataset: str, subtypes: list[int], k: int) -> tuple[Path | None, list[dict]]:
    candidates: list[Path] = []

    # Cheap, provenance-preserving conventional layouts first.
    conventional = [
        DEFAULT_GESUBNET_CANDIDATE_BASE / dataset / "candidate_edges",
        DEFAULT_GESUBNET_CANDIDATE_BASE / dataset.lower() / "candidate_edges",
        root / "network_assets" / dataset / "candidate_edges",
        root / "network_assets" / dataset / "gesubnet_candidates",
    ]
    for p in conventional:
        if p.exists():
            candidates.append(p.resolve())

    # Targeted discovery only under the historical explainer tree.  We do not
    # scan arbitrary run outputs or infer a new ranking from edge-score files.
    search_base = DEFAULT_GESUBNET_CANDIDATE_BASE
    if search_base.exists():
        probes = [
            f"subtype_{subtypes[0]}_ranked_edges.csv",
            f"subtype_{subtypes[0]}_candidate_edges_top{k}.csv",
        ]
        for pattern in probes:
            for hit in search_base.rglob(pattern):
                inferred = _infer_gesubnet_candidate_root_from_file(hit)
                if inferred is not None:
                    candidates.append(inferred)

    # Stable de-duplication.
    unique: list[Path] = []
    seen = set()
    for p in candidates:
        key = str(p)
        if key not in seen:
            seen.add(key)
            unique.append(p)

    reports = [_gesubnet_candidate_coverage(p, subtypes, k) for p in unique]
    complete = [r for r in reports if r["complete"]]
    if not complete:
        return None, reports

    # Prefer a complete root with deeper ranked exports for every subtype.
    complete.sort(
        key=lambda r: (r["ranked_subtypes"], r["topk_subtypes"], r["root"]),
        reverse=True,
    )
    best = complete[0]
    tied = [
        r for r in complete
        if (r["ranked_subtypes"], r["topk_subtypes"])
        == (best["ranked_subtypes"], best["topk_subtypes"])
    ]
    if len(tied) > 1:
        roots = "\n  - ".join(r["root"] for r in tied)
        raise RuntimeError(
            "Multiple equally complete GeSuBNet candidate roots were discovered. "
            "Select the intended provenance explicitly with --gesubnet-candidate-root:\n  - "
            + roots
        )
    return Path(best["root"]).resolve(), reports


def resolve_gesubnet_resources(args, contract):
    dataset = contract["dataset"]
    asset_dir = (
        args.gesubnet_asset_dir.expanduser().resolve()
        if args.gesubnet_asset_dir is not None
        else (DEFAULT_GESUBNET_ASSET_BASE / dataset / "GCN").resolve()
    )
    project_root = args.gesubnet_project_root.expanduser().resolve()
    legacy_engine = args.gesubnet_legacy_engine.expanduser().resolve()
    reproduction = args.gesubnet_reproduction_result.expanduser().resolve()
    python_exe = (
        str(Path(args.gesubnet_python).expanduser().resolve())
        if args.gesubnet_python
        else sys.executable
    )
    for p in [asset_dir, project_root, legacy_engine, reproduction]:
        if not p.exists():
            raise FileNotFoundError(p)

    if args.gesubnet_candidate_root is not None:
        candidate_root = args.gesubnet_candidate_root.expanduser().resolve()
        report = _gesubnet_candidate_coverage(candidate_root, contract["subtypes"], GESUBNET_TOP_K)
        if not candidate_root.exists() or not report["complete"]:
            raise FileNotFoundError(
                "Explicit --gesubnet-candidate-root is missing/incomplete under the required "
                f"<root>/gesubnet/subtype_* contract: {candidate_root}; coverage={report}"
            )
        print(f"[GESUBNET CANDIDATE ROOT] explicit {candidate_root}", flush=True)
    else:
        candidate_root, reports = discover_gesubnet_candidate_root(
            args.root.resolve(), dataset, contract["subtypes"], GESUBNET_TOP_K
        )
        if candidate_root is None:
            detail = json.dumps(reports, indent=2, ensure_ascii=False) if reports else "[]"
            raise FileNotFoundError(
                "GESUBNET_CANDIDATE_EXPORT_MISSING: no complete existing method-native "
                f"candidate export was found for dataset={dataset}. Step126A validated model/assets, "
                "not candidate exports. Step120 will not reconstruct candidate scores from edge_scores. "
                "Either point --gesubnet-candidate-root to an existing export (the argument must be "
                "the parent containing a gesubnet/ directory), or rerun only the frozen GeSuBNet "
                "candidate-export stage using the unchanged scoring/ranking logic. "
                f"Discovered partial roots: {detail}"
            )
        print(f"[GESUBNET CANDIDATE ROOT] auto-discovered {candidate_root}", flush=True)

    gene_names = asset_dir / "global" / "gene_names.npy"
    if not gene_names.is_file():
        raise FileNotFoundError(gene_names)
    discovered = sorted(
        int(p.name.replace("subtype_", ""))
        for p in asset_dir.iterdir()
        if p.is_dir() and p.name.startswith("subtype_")
        and p.name.replace("subtype_", "").isdigit()
    )
    if discovered != contract["subtypes"]:
        raise RuntimeError(
            f"GeSuBNet asset subtype mismatch: discovered={discovered}, expected={contract['subtypes']}"
        )
    return asset_dir, candidate_root, project_root, legacy_engine, reproduction, python_exe


def validate_gesubnet_python(python_exe: str, cwd: Path, dry_run: bool) -> None:
    code = (
        "import sys,torch; import torch_geometric; "
        "print('GESUBNET_ENV_OK', sys.executable); "
        "print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); "
        "print('torch_geometric', torch_geometric.__version__)"
    )
    cmd = [python_exe, "-c", code]
    print("[GESUBNET ENV CHECK] " + " ".join(cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, check=True, cwd=cwd)


def gesubnet_paths(root: Path, dataset: str) -> tuple[Path, Path]:
    base = root / "runs" / f"{dataset}_results_expanded_v1"
    staging = base / "_intermediate" / "gesubnet_candidates_expression_supported_v1"
    return staging, official_native_root(root, dataset) / "gesubnet"


def gesubnet_staging_complete(staging: Path, subtypes: list[int], k: int) -> bool:
    manifest = staging / "candidate_staging_manifest.json"
    if not manifest.is_file():
        return False
    try:
        x = read_json(manifest)
        if x.get("status") not in {"PASS", "PASS_CAPACITY_LIMITED"}:
            return False
        policy = x.get("scientific_policy", {})
        requested = policy.get("requested_top_k", policy.get("top_k", -1))
        if int(requested) != int(k):
            return False
        result_map = {int(r["subtype"]): r for r in x.get("results", [])}
    except Exception:
        return False
    for subtype in subtypes:
        p = staging / "gesubnet" / f"subtype_{subtype}_candidate_edges_top{k}.csv"
        if not p.is_file() or subtype not in result_map:
            return False
        try:
            effective = int(result_map[subtype].get("effective_top_k", result_map[subtype].get("selected_rows", -1)))
            if effective <= 0 or effective > int(k):
                return False
            if len(pd.read_csv(p)) != effective:
                return False
        except Exception:
            return False
    return True


def gesubnet_effective_k_by_subtype(staging: Path, subtypes: list[int], requested_k: int) -> dict[int, int]:
    manifest = staging / "candidate_staging_manifest.json"
    x = read_json(manifest)
    if x.get("status") not in {"PASS", "PASS_CAPACITY_LIMITED"}:
        raise RuntimeError(f"Invalid GeSuBNet staging status: {x.get('status')}")
    result_map = {int(r["subtype"]): r for r in x.get("results", [])}
    out = {}
    for subtype in subtypes:
        if subtype not in result_map:
            raise RuntimeError(f"GeSuBNet staging manifest missing subtype {subtype}")
        eff = int(result_map[subtype].get("effective_top_k", result_map[subtype].get("selected_rows", -1)))
        if eff <= 0 or eff > int(requested_k):
            raise RuntimeError(f"Invalid GeSuBNet effective K for subtype {subtype}: {eff}")
        out[int(subtype)] = eff
    return out


def find_reusable_gesubnet_run(
    root: Path,
    dataset: str,
    staging: Path,
    asset_dir: Path,
) -> Path | None:
    runs = [p for p in (root / "runs").glob(f"{dataset}_native_audit_gesubnet_*") if p.is_dir()]
    for run in sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True):
        edges = run / "01_native_audit/gesubnet/outputs/audited_edges.parquet"
        summary = run / "01_native_audit/gesubnet/outputs/summary.md"
        manifest = run / "run_manifest.json"
        if not (edges.is_file() and summary.is_file() and manifest.is_file()):
            continue
        try:
            x = read_json(manifest)
            md = x.get("metadata", {})
            cfg = md.get("native_config", {})
            cand = Path(cfg.get("candidate_edges_dir", "")).resolve()
            assets = Path(cfg.get("asset_dir", "")).resolve()
            if cand == staging.resolve() and assets == asset_dir.resolve():
                return run
        except Exception:
            continue
    return None


def step_gesubnet(args, contract, asset_dir_unused, state, state_file, command_log):
    del asset_dir_unused
    root = args.root.resolve()
    dataset = contract["dataset"]
    method = "gesubnet"

    if args.resume and method_publish_complete(root, dataset, method):
        print("[SKIP] gesubnet: formal output already complete.")
        state["steps"]["120"] = {
            "name": method,
            "status": "SKIPPED_ALREADY_COMPLETE",
            "updated_utc": now_utc(),
        }
        save_state(state, state_file)
        return

    asset_dir, candidate_root, project_root, legacy_engine, reproduction, python_exe = (
        resolve_gesubnet_resources(args, contract)
    )
    validate_gesubnet_python(python_exe, cwd=root, dry_run=args.dry_run)

    scripts = root / "scripts"
    stage_runner = scripts / GESUBNET_CANDIDATE_SHIM
    native_runner = scripts / GESUBNET_LEGACY_RUNNER
    for p in [stage_runner, native_runner]:
        if not p.is_file():
            raise FileNotFoundError(p)

    staging, pub = gesubnet_paths(root, dataset)
    if args.resume and gesubnet_staging_complete(staging, contract["subtypes"], GESUBNET_TOP_K):
        print(f"[SKIP] GeSuBNet candidate staging: reuse {staging}", flush=True)
    else:
        if staging.exists() and any(staging.iterdir()):
            archive = staging.parent / f"{staging.name}__archived_{stamp()}"
            if args.force_stage or args.resume:
                shutil.move(str(staging), str(archive))
                print(f"[ARCHIVE] {staging} -> {archive}", flush=True)
            else:
                raise FileExistsError(
                    f"Partial GeSuBNet candidate staging exists: {staging}. Use --resume or --force-stage."
                )
        staging.mkdir(parents=True, exist_ok=True)
        cmd_stage = [
            sys.executable, str(stage_runner),
            "--dataset", dataset,
            "--asset_dir", str(asset_dir),
            "--candidate_root", str(candidate_root),
            "--gene_universe", str(contract["genes"]),
            "--subtypes", *[str(x) for x in contract["subtypes"]],
            "--top_k", str(GESUBNET_TOP_K),
            "--out_dir", str(staging),
        ]
        run_command(cmd_stage, cwd=root, log_path=command_log, dry_run=args.dry_run)
        if args.dry_run:
            return
        if not gesubnet_staging_complete(staging, contract["subtypes"], GESUBNET_TOP_K):
            raise RuntimeError(f"GeSuBNet expression-supported candidate staging incomplete: {staging}")

    # Reuse a matching completed structural-audit run after a publish-only failure.
    source = find_reusable_gesubnet_run(root, dataset, staging, asset_dir) if args.resume else None
    if source is not None:
        print(f"[SKIP] GeSuBNet structural Native Audit: reuse {source}", flush=True)
    else:
        before = time.time()
        cmd_native = [
            python_exe, str(native_runner),
            "--root", str(root),
            "--dataset", dataset,
            "--project_root", str(project_root),
            "--asset_dir", str(asset_dir),
            "--candidate_edges_dir", str(staging),
            "--legacy_engine", str(legacy_engine),
            "--reproduction_result", str(reproduction),
            "--subtype", "all",
            "--top_k_candidates", str(GESUBNET_TOP_K),
            "--target_top_n", str(GESUBNET_TOP_K),
            "--graph_file_name", "rs_graph.pt",
            "--prefer_step", "step3",
            "--score_backend", "dot",
            "--num_hops", "2",
            "--fidelity_top_k", "10",
            "--num_random", "200",
            "--device", str(args.gesubnet_device),
            "--small_subtype_threshold", "30",
            "--seed", str(GESUBNET_SEED),
            "--preview_rows", "500",
        ]
        run_command(cmd_native, cwd=root, log_path=command_log, dry_run=args.dry_run)
        if args.dry_run:
            return
        source = newest_matching_run(
            root / "runs", f"{dataset}_native_audit_gesubnet_*", after=before
        )

    source_edges = source / "01_native_audit/gesubnet/outputs/audited_edges.parquet"
    source_summary = source / "01_native_audit/gesubnet/outputs/summary.md"
    source_manifest = source / "run_manifest.json"
    for p in [source_edges, source_summary, source_manifest]:
        if not p.is_file():
            raise FileNotFoundError(p)

    audited = pd.read_parquet(source_edges)
    if "subtype" not in audited.columns:
        raise RuntimeError("GeSuBNet audited_edges.parquet lacks subtype")
    got_subtypes = sorted(
        pd.to_numeric(audited["subtype"], errors="raise").astype(int).unique().tolist()
    )
    if got_subtypes != contract["subtypes"]:
        raise RuntimeError(f"GeSuBNet subtype mismatch {got_subtypes} != {contract['subtypes']}")
    a_col, b_col = resolve_endpoint_columns(audited)
    endpoints = set(audited[a_col].astype(str).str.upper()) | set(audited[b_col].astype(str).str.upper())
    outside = sorted(endpoints - set(contract["gene_list"]))
    if outside:
        raise RuntimeError(f"GeSuBNet audited endpoints outside frozen analysis universe: {outside[:20]}")
    counts = {int(k): int(v) for k, v in audited.groupby("subtype").size().to_dict().items()}
    effective_k = gesubnet_effective_k_by_subtype(staging, contract["subtypes"], GESUBNET_TOP_K)
    bad = {
        s: {"observed": counts.get(s, 0), "expected_effective_k": effective_k[s]}
        for s in contract["subtypes"]
        if counts.get(s, 0) != effective_k[s]
    }
    if bad:
        raise RuntimeError(
            "GeSuBNet formal candidate rows do not match capacity-aware effective K; "
            f"requested_top_k={GESUBNET_TOP_K}, mismatch={bad}"
        )

    staging_manifest = staging / "candidate_staging_manifest.json"
    staging_meta = read_json(staging_manifest)
    capacity_limited = any(int(effective_k[s]) < int(GESUBNET_TOP_K) for s in contract["subtypes"])
    annotate_and_copy_three(
        source_edges=source_edges,
        source_summary=source_summary,
        source_manifest=source_manifest,
        publish_dir=pub,
        force=args.force_stage,
        extension={
            "dataset": dataset,
            "analysis_universe": "expression_supported_v1",
            "gene_count": contract["gene_count"],
            "orchestrator_step": 120,
            "orchestrator_name": method,
            "asset_dir": str(asset_dir),
            "asset_gene_names_sha256": sha256(asset_dir / "global/gene_names.npy"),
            "candidate_source_root": str(candidate_root),
            "candidate_staging_root": str(staging),
            "candidate_staging_manifest": str(staging_manifest),
            "candidate_staging_manifest_sha256": sha256(staging_manifest),
            "candidate_eligibility_policy": (
                "preserve original GeSuBNet method-native ranking; filter endpoints to "
                "expression_supported_v1; select first effective K eligible unique skeletons, "
                "where effective K=min(requested Top-30, eligible method-native capacity); never pad edges"
            ),
            "requested_top_k_candidates": GESUBNET_TOP_K,
            "effective_top_k_by_subtype": {str(k): int(v) for k, v in effective_k.items()},
            "capacity_limited": bool(capacity_limited),
            "target_top_n": GESUBNET_TOP_K,
            "graph_file_name": "rs_graph.pt",
            "prefer_step": "step3",
            "score_backend": "dot",
            "num_hops": 2,
            "fidelity_top_k": 10,
            "num_random": 200,
            "seed": GESUBNET_SEED,
            "saved_subtype_gcn_reused": True,
            "model_retrained": False,
            "structural_perturbation_recomputed": True,
            "sample_resampling_recomputed": False,
            "legacy_engine": str(legacy_engine),
            "legacy_engine_sha256": sha256(legacy_engine),
            "legacy_runner": str(native_runner),
            "legacy_runner_sha256": sha256(native_runner),
            "generic_candidate_stager": str(stage_runner),
            "generic_candidate_stager_sha256": sha256(stage_runner),
            "legacy_reproduction_result": str(reproduction),
            "legacy_reproduction_result_sha256": sha256(reproduction),
            "legacy_reproduction_gate_scope": (
                "BRCA implementation/settings reproduction gate reused to verify frozen "
                "step3/rs_graph/dot semantics; not claimed as dataset-specific numeric reproduction"
            ),
            "reference_map_used": False,
            "benchmark_performed": False,
        },
    )
    state["steps"]["120"] = {
        "name": method,
        "status": "PASS",
        "published_dir": str(pub),
        "source_run": str(source),
        "asset_dir": str(asset_dir),
        "candidate_source_root": str(candidate_root),
        "candidate_staging_root": str(staging),
        "candidate_rows_by_subtype": {str(k): v for k, v in counts.items()},
        "requested_top_k": GESUBNET_TOP_K,
        "effective_top_k_by_subtype": {str(k): int(v) for k, v in effective_k.items()},
        "capacity_limited": bool(capacity_limited),
        "staging_status": staging_meta.get("status"),
        "model_retrained": False,
        "structural_perturbation_recomputed": True,
        "sample_resampling_recomputed": False,
        "updated_utc": now_utc(),
    }
    save_state(state, state_file)


# Step130 / Step140: ten-method Native QC and unified registry

FORMAL_METHODS = [
    "pearson", "spearman", "wgcna", "genie3", "grnboost2",
    "gesubnet", "dagma", "grnformer", "regdiffusion", "giraffe",
]

METHOD_STEP = {
    "pearson": 10, "spearman": 10, "wgcna": 50, "genie3": 60,
    "grnboost2": 70, "dagma": 80, "grnformer": 90,
    "regdiffusion": 100, "giraffe": 110, "gesubnet": 120,
}

METHOD_FAMILY = {
    "pearson": "correlation",
    "spearman": "correlation",
    "wgcna": "coexpression_module",
    "genie3": "tree_grn",
    "grnboost2": "tree_grn",
    "gesubnet": "subtype_gnn",
    "dagma": "causal_dag",
    "grnformer": "pretrained_graph_transformer_grn",
    "regdiffusion": "diffusion_grn",
    "giraffe": "prior_informed_regulatory_network",
}

METHOD_DIRECTED = {
    "pearson": False, "spearman": False, "wgcna": False,
    "genie3": True, "grnboost2": True, "gesubnet": False,
    "dagma": True, "grnformer": True, "regdiffusion": True,
    "giraffe": True,
}

METHOD_EVIDENCE_TYPE = {
    "pearson": "correlation_native",
    "spearman": "rank_correlation_native",
    "wgcna": "module_topology_native",
    "genie3": "predictive_tree_native",
    "grnboost2": "predictive_tree_native",
    "gesubnet": "structural_perturbation_native",
    "dagma": "observational_dag_native",
    "grnformer": "pretrained_model_native",
    "regdiffusion": "diffusion_rebuild_native",
    "giraffe": "prior_conditioned_rebuild_native",
}

METHOD_INDEPENDENT_EVIDENCE = {
    "pearson": "ELIGIBLE_METHOD_NATIVE",
    "spearman": "ELIGIBLE_METHOD_NATIVE",
    "wgcna": "ELIGIBLE_METHOD_NATIVE_IF_AVAILABLE",
    "genie3": "ELIGIBLE_METHOD_NATIVE",
    "grnboost2": "ELIGIBLE_METHOD_NATIVE",
    "gesubnet": "ELIGIBLE_METHOD_NATIVE",
    "dagma": "ELIGIBLE_METHOD_NATIVE_OBSERVATIONAL_DIRECTION_ONLY",
    "grnformer": "CONDITIONAL_PRETRAINED_MODEL",
    "regdiffusion": "ELIGIBLE_METHOD_NATIVE",
    "giraffe": "CONDITIONAL_EXTERNAL_PRIOR",
}

STATUS_COLUMN_CANDIDATES = [
    "native_status", "native_support_status", "native_reliability_status",
    "gesubnet_native_status", "audit_status", "status",
]

PRIMARY_METRIC_CANDIDATES = [
    "native_score", "native_abs_score", "base_prob", "importance_raw",
    "edge_weight", "weight", "score",
]

def tenmethod_qc_dir(root: Path, dataset: str) -> Path:
    return root / "runs" / f"{dataset}_results_expanded_v1" / "01_native_audit" / "_10method_qc"

def unified_registry_dir(root: Path, dataset: str) -> Path:
    return root / "runs" / f"{dataset}_results_expanded_v1" / "02_unified_registry"

def _manifest_extension(manifest: dict) -> dict:
    x = manifest.get("multicancer_orchestrator_extension")
    return x if isinstance(x, dict) else {}

def _capacity_policy(method: str, manifest: dict, subtypes: list[int]) -> tuple[int | None, dict[int, int], bool]:
    ext = _manifest_extension(manifest)
    if method == "giraffe":
        requested = ext.get("requested_native_k")
        effective = ext.get("effective_native_k")
        if effective is None:
            cp = manifest.get("candidate_policy", {}) if isinstance(manifest.get("candidate_policy"), dict) else {}
            requested = requested if requested is not None else cp.get("requested_native_k")
            effective = cp.get("effective_native_k")
        by = {} if effective is None else {int(s): int(effective) for s in subtypes}
        limited = bool(ext.get("native_capacity_limited", ext.get("capacity_limited", False)))
        if requested is not None and effective is not None:
            limited = limited or int(effective) < int(requested)
        return (int(requested) if requested is not None else None, by, limited)
    if method == "gesubnet":
        requested = ext.get("requested_top_k_candidates", ext.get("requested_top_k"))
        raw = ext.get("effective_top_k_by_subtype", {})
        by = {}
        if isinstance(raw, dict):
            for k, v in raw.items():
                try:
                    by[int(k)] = int(v)
                except Exception:
                    pass
        limited = bool(ext.get("capacity_limited", False))
        if requested is not None and by:
            limited = limited or any(v < int(requested) for v in by.values())
        return (int(requested) if requested is not None else None, by, limited)
    return None, {}, False

def _native_status_column(df: pd.DataFrame) -> str | None:
    for c in STATUS_COLUMN_CANDIDATES:
        if c in df.columns:
            return c
    return None

def _primary_metric_column(df: pd.DataFrame) -> str | None:
    for c in PRIMARY_METRIC_CANDIDATES:
        if c in df.columns:
            return c
    return None

def _edge_identity_series(df: pd.DataFrame, method: str, a_col: str, b_col: str) -> pd.Series:
    a = df[a_col].astype(str).str.strip().str.upper()
    b = df[b_col].astype(str).str.strip().str.upper()
    if METHOD_DIRECTED[method]:
        return a + "->" + b
    left = np.where(a <= b, a, b)
    right = np.where(a <= b, b, a)
    return pd.Series(left, index=df.index).astype(str) + "--" + pd.Series(right, index=df.index).astype(str)

def _wgcna_qc_unavailable(root: Path, dataset: str, state: dict) -> dict | None:
    info = _wgcna_unavailable_info(root, dataset, state)
    if info is None:
        return None
    return {
        "method": "wgcna",
        "method_family": METHOD_FAMILY["wgcna"],
        "availability_status": WGCNA_UNAVAILABLE_STATUS,
        "method_available": False,
        "capacity_limited": False,
        "requested_candidate_k": np.nan,
        "edge_count": 0,
        "subtype_count": 0,
        "expected_subtype_count": None,
        "qc_pass": True,
        "blocks_registry": False,
        "failure_class": "SCIENTIFIC_GATE",
        "formal_dir": str(official_native_root(root, dataset) / "wgcna"),
        "manifest_path": info.get("power_manifest"),
        "note": (
            "No soft-threshold power passed all preregistered WGCNA stability gates; "
            "the method is retained in the registry as scientifically unavailable and contributes no edges."
        ),
    }

def _inspect_available_method(root: Path, contract: dict, method: str) -> tuple[dict, list[dict]]:
    dataset = contract["dataset"]
    formal = official_native_root(root, dataset) / method
    edges_path = formal / "audited_edges.parquet"
    manifest_path = formal / "run_manifest.json"
    summary_path = formal / "summary.md"
    for p in [edges_path, manifest_path, summary_path]:
        if not p.is_file():
            raise FileNotFoundError(p)
    df = pd.read_parquet(edges_path)
    if len(df) == 0:
        raise RuntimeError(f"{method}: formal audited_edges.parquet is empty")
    if "subtype" not in df.columns:
        raise RuntimeError(f"{method}: audited_edges.parquet lacks subtype")
    manifest = read_json(manifest_path)
    a_col, b_col = resolve_endpoint_columns(df)
    subtype_series = pd.to_numeric(df["subtype"], errors="raise").astype(int)
    got_subtypes = sorted(subtype_series.unique().tolist())
    expected_subtypes = list(contract["subtypes"])
    if got_subtypes != expected_subtypes:
        raise RuntimeError(f"{method}: subtype mismatch {got_subtypes} != {expected_subtypes}")
    a = df[a_col].astype(str).str.strip().str.upper()
    b = df[b_col].astype(str).str.strip().str.upper()
    if (a.eq("") | b.eq("")).any():
        raise RuntimeError(f"{method}: blank edge endpoint detected")
    outside = sorted((set(a) | set(b)) - set(contract["gene_list"]))
    if outside:
        raise RuntimeError(f"{method}: endpoints outside expression_supported_v1: {outside[:20]}")
    edge_id = _edge_identity_series(df, method, a_col, b_col)
    dup_frame = pd.DataFrame({"subtype": subtype_series, "edge_id": edge_id})
    duplicate_rows = int(dup_frame.duplicated(["subtype", "edge_id"], keep=False).sum())
    if duplicate_rows:
        raise RuntimeError(f"{method}: {duplicate_rows} duplicate standardized edge rows detected")
    requested_k, effective_by_subtype, capacity_limited = _capacity_policy(method, manifest, expected_subtypes)
    counts = {int(k): int(v) for k, v in df.groupby(subtype_series).size().to_dict().items()}
    if effective_by_subtype:
        mismatch = {
            s: {"observed": counts.get(s, 0), "effective_k": effective_by_subtype.get(s)}
            for s in expected_subtypes
            if s not in effective_by_subtype or counts.get(s, 0) != effective_by_subtype.get(s)
        }
        if mismatch:
            raise RuntimeError(f"{method}: capacity-policy row-count mismatch: {mismatch}")
    status_col = _native_status_column(df)
    primary_col = _primary_metric_column(df)
    method_status = "AVAILABLE_CAPACITY_LIMITED" if capacity_limited else "AVAILABLE_PASS"
    method_row = {
        "method": method,
        "method_family": METHOD_FAMILY[method],
        "availability_status": method_status,
        "method_available": True,
        "capacity_limited": bool(capacity_limited),
        "requested_candidate_k": requested_k if requested_k is not None else np.nan,
        "edge_count": int(len(df)),
        "subtype_count": int(len(got_subtypes)),
        "expected_subtype_count": int(len(expected_subtypes)),
        "qc_pass": True,
        "blocks_registry": False,
        "failure_class": "NONE",
        "formal_dir": str(formal),
        "edges_path": str(edges_path),
        "manifest_path": str(manifest_path),
        "summary_path": str(summary_path),
        "edges_sha256": sha256(edges_path),
        "manifest_sha256": sha256(manifest_path),
        "status_column": status_col,
        "primary_metric_column": primary_col,
        "note": (
            "Formal Native Audit passed QC; candidate budget is capacity-limited and preserved without padding."
            if capacity_limited else "Formal Native Audit passed 10-method registry QC."
        ),
    }
    subtype_rows = []
    for s in expected_subtypes:
        sdf = df[subtype_series == s]
        row = {
            "method": method,
            "subtype": int(s),
            "edge_count": int(len(sdf)),
            "requested_candidate_k": requested_k if requested_k is not None else np.nan,
            "effective_candidate_k": effective_by_subtype.get(s, np.nan),
            "capacity_limited": bool(
                requested_k is not None and s in effective_by_subtype and effective_by_subtype[s] < requested_k
            ),
            "native_status_column": status_col,
            "native_status_unique": (
                "|".join(sorted(map(str, sdf[status_col].dropna().astype(str).unique().tolist())))
                if status_col else ""
            ),
            "qc_pass": True,
        }
        subtype_rows.append(row)
    return method_row, subtype_rows

def step_validate_native(args, contract, state, state_file):
    root = args.root.resolve()
    dataset = contract["dataset"]
    out = tenmethod_qc_dir(root, dataset)
    if args.resume and all((out / x).is_file() for x in [
        "method_native_qc.csv", "subtype_native_qc.csv", "summary.md", "run_manifest.json"
    ]):
        old = read_json(out / "run_manifest.json")
        if old.get("status") == "TEN_METHOD_NATIVE_QC_PASS":
            print(f"[SKIP] Step130 ten-method Native QC: reuse {out}", flush=True)
            state["steps"]["130"] = {
                "name": "validate_native", "status": "SKIPPED_ALREADY_COMPLETE",
                "qc_dir": str(out), "updated_utc": now_utc(),
            }
            save_state(state, state_file)
            return
    archive_if_needed(out, force=args.force_stage or args.resume)
    out.mkdir(parents=True, exist_ok=True)
    method_rows = []
    subtype_rows = []
    blockers = []
    for method in FORMAL_METHODS:
        if method == "wgcna" and not method_publish_complete(root, dataset, method):
            unavailable = _wgcna_qc_unavailable(root, dataset, state)
            if unavailable is not None:
                unavailable["expected_subtype_count"] = len(contract["subtypes"])
                method_rows.append(unavailable)
                for s in contract["subtypes"]:
                    subtype_rows.append({
                        "method": method, "subtype": int(s), "edge_count": 0,
                        "requested_candidate_k": np.nan, "effective_candidate_k": np.nan,
                        "capacity_limited": False, "native_status_column": "",
                        "native_status_unique": WGCNA_UNAVAILABLE_STATUS, "qc_pass": True,
                    })
                continue
        if not method_publish_complete(root, dataset, method):
            step_num = METHOD_STEP[method]
            step_state = state.get("steps", {}).get(str(step_num), {})
            observed = str(step_state.get("status", "NOT_RUN"))
            status = "FAILED_ENGINEERING" if observed == "FAIL" else "NOT_RUN_OR_NOT_PUBLISHED"
            row = {
                "method": method, "method_family": METHOD_FAMILY[method],
                "availability_status": status, "method_available": False,
                "capacity_limited": False, "requested_candidate_k": np.nan,
                "edge_count": 0, "subtype_count": 0,
                "expected_subtype_count": len(contract["subtypes"]),
                "qc_pass": False, "blocks_registry": True,
                "failure_class": "ENGINEERING_OR_NOT_RUN",
                "formal_dir": str(official_native_root(root, dataset) / method),
                "manifest_path": "",
                "note": f"Formal three-file Native output missing; orchestrator step status={observed}.",
            }
            method_rows.append(row)
            blockers.append(f"{method}:{status}")
            continue
        try:
            method_row, subrows = _inspect_available_method(root, contract, method)
            method_rows.append(method_row)
            subtype_rows.extend(subrows)
        except Exception as exc:
            method_rows.append({
                "method": method, "method_family": METHOD_FAMILY[method],
                "availability_status": "FAILED_NATIVE_QC", "method_available": True,
                "capacity_limited": False, "requested_candidate_k": np.nan,
                "edge_count": np.nan, "subtype_count": np.nan,
                "expected_subtype_count": len(contract["subtypes"]),
                "qc_pass": False, "blocks_registry": True,
                "failure_class": "FORMAL_OUTPUT_QC",
                "formal_dir": str(official_native_root(root, dataset) / method),
                "manifest_path": str(official_native_root(root, dataset) / method / "run_manifest.json"),
                "note": f"{type(exc).__name__}: {exc}",
            })
            blockers.append(f"{method}:FAILED_NATIVE_QC:{exc}")
    method_df = pd.DataFrame(method_rows)
    subtype_df = pd.DataFrame(subtype_rows)
    method_df.to_csv(out / "method_native_qc.csv", index=False)
    subtype_df.to_csv(out / "subtype_native_qc.csv", index=False)
    available = int(method_df["method_available"].fillna(False).astype(bool).sum())
    capacity_count = int((method_df["availability_status"] == "AVAILABLE_CAPACITY_LIMITED").sum())
    unavailable_science = int((method_df["availability_status"] == WGCNA_UNAVAILABLE_STATUS).sum())
    status = "TEN_METHOD_NATIVE_QC_PASS" if not blockers else "TEN_METHOD_NATIVE_QC_BLOCKED"
    summary_lines = [
        f"# {dataset} 10-method Native QC", "",
        f"- Status: `{status}`",
        f"- Methods registered in QC inventory: `{len(method_df)}`",
        f"- Methods with formal Native edges: `{available}`",
        f"- Capacity-limited available methods: `{capacity_count}`",
        f"- Scientific-gate unavailable methods: `{unavailable_science}`",
        f"- Registry blockers: `{len(blockers)}`", "",
        "## Method availability", "", method_df.to_markdown(index=False), "",
    ]
    if blockers:
        summary_lines += ["## Blocking issues", ""] + [f"- {x}" for x in blockers] + [""]
    (out / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")
    manifest = {
        "step": "130_TEN_METHOD_NATIVE_QC_V1_0",
        "created_utc": now_utc(), "status": status, "dataset": dataset,
        "analysis_universe": "expression_supported_v1",
        "gene_count": contract["gene_count"], "subtypes": contract["subtypes"],
        "methods": FORMAL_METHODS, "available_method_count": available,
        "capacity_limited_available_method_count": capacity_count,
        "scientific_gate_unavailable_method_count": unavailable_science,
        "blockers": blockers, "reference_map_used": False,
        "policy": {
            "scientific_unavailable_blocks_registry": False,
            "capacity_limited_blocks_registry": False,
            "missing_or_failed_formal_output_blocks_registry": True,
            "method_specific_missing_metrics_are_allowed": True,
            "edge_padding_allowed": False,
        },
        "outputs": {
            "method_native_qc": str(out / "method_native_qc.csv"),
            "subtype_native_qc": str(out / "subtype_native_qc.csv"),
            "summary": str(out / "summary.md"),
        },
    }
    write_json(manifest, out / "run_manifest.json")
    state["steps"]["130"] = {
        "name": "validate_native", "status": "PASS" if not blockers else "BLOCKED",
        "qc_dir": str(out), "available_method_count": available,
        "blockers": blockers, "updated_utc": now_utc(),
    }
    save_state(state, state_file)
    if blockers:
        raise RuntimeError(
            "Step130 10-method Native QC found registry blockers: " + "; ".join(blockers)
        )
    print(f"[PASS] Step130 ten-method Native QC -> {out}", flush=True)

def _standardize_for_registry(df: pd.DataFrame, method: str, manifest: dict, contract: dict) -> pd.DataFrame:
    out = df.copy()
    a_col, b_col = resolve_endpoint_columns(out)
    out["source_gene"] = out[a_col].astype(str).str.strip().str.upper()
    out["target_gene"] = out[b_col].astype(str).str.strip().str.upper()
    out["dataset"] = contract["dataset"]
    out["method"] = method
    out["method_family"] = METHOD_FAMILY[method]
    out["directed"] = METHOD_DIRECTED[method]
    out["edge_key"] = _edge_identity_series(out, method, "source_gene", "target_gene")
    out["native_evidence_type"] = METHOD_EVIDENCE_TYPE[method]
    out["independent_evidence_eligibility"] = METHOD_INDEPENDENT_EVIDENCE[method]
    status_col = _native_status_column(out)
    out["native_status_source_column"] = status_col or ""
    if status_col:
        out["native_status"] = out[status_col].astype("string")
    elif "native_status" not in out.columns:
        out["native_status"] = pd.Series([pd.NA] * len(out), dtype="string")
    primary_col = _primary_metric_column(out)
    out["native_primary_metric_name"] = primary_col or ""
    if primary_col:
        out["native_primary_metric_value"] = pd.to_numeric(out[primary_col], errors="coerce")
    else:
        out["native_primary_metric_value"] = np.nan
    requested, effective_by, limited = _capacity_policy(method, manifest, contract["subtypes"])
    out["requested_candidate_k"] = requested if requested is not None else np.nan
    subtype_num = pd.to_numeric(out["subtype"], errors="raise").astype(int)
    out["effective_candidate_k"] = [effective_by.get(int(s), np.nan) for s in subtype_num]
    out["capacity_limited"] = [
        bool(requested is not None and int(s) in effective_by and effective_by[int(s)] < requested)
        for s in subtype_num
    ] if effective_by else bool(limited)
    out["method_available"] = True
    out["method_availability_status"] = "AVAILABLE_CAPACITY_LIMITED" if limited else "AVAILABLE_PASS"
    ext = _manifest_extension(manifest)
    out["analysis_universe"] = "expression_supported_v1"
    out["source_run"] = str(ext.get("source_run", ext.get("source_run_dir", "")))
    out["source_manifest"] = ""
    return out

def step_unified_registry(args, contract, state, state_file):
    root = args.root.resolve()
    dataset = contract["dataset"]
    qc = tenmethod_qc_dir(root, dataset)
    qc_manifest_path = qc / "run_manifest.json"
    qc_method_path = qc / "method_native_qc.csv"
    if not qc_manifest_path.is_file() or not qc_method_path.is_file():
        raise RuntimeError("Step140 requires completed Step130 outputs; run --from-step 130 first.")
    qcm = read_json(qc_manifest_path)
    if qcm.get("status") != "TEN_METHOD_NATIVE_QC_PASS":
        raise RuntimeError(f"Step140 blocked because Step130 status={qcm.get('status')}")
    method_qc = pd.read_csv(qc_method_path)
    out = unified_registry_dir(root, dataset)
    if args.resume and all((out / x).is_file() for x in [
        "unified_audited_edges.parquet", "method_availability.csv", "registry_summary.md", "run_manifest.json"
    ]):
        old = read_json(out / "run_manifest.json")
        if old.get("status") == "UNIFIED_NATIVE_REGISTRY_PASS":
            print(f"[SKIP] Step140 unified registry: reuse {out}", flush=True)
            state["steps"]["140"] = {
                "name": "unified_registry", "status": "SKIPPED_ALREADY_COMPLETE",
                "registry_dir": str(out), "updated_utc": now_utc(),
            }
            save_state(state, state_file)
            return
    archive_if_needed(out, force=args.force_stage or args.resume)
    out.mkdir(parents=True, exist_ok=True)
    registry_tables = []
    source_records = []
    for method in FORMAL_METHODS:
        q = method_qc[method_qc["method"] == method]
        if len(q) != 1:
            raise RuntimeError(f"Step140 expected one Step130 method record for {method}; found {len(q)}")
        status = str(q.iloc[0]["availability_status"])
        if status == WGCNA_UNAVAILABLE_STATUS:
            continue
        if status not in {"AVAILABLE_PASS", "AVAILABLE_CAPACITY_LIMITED"}:
            raise RuntimeError(f"Step140 encountered non-registerable status for {method}: {status}")
        formal = official_native_root(root, dataset) / method
        edges_path = formal / "audited_edges.parquet"
        manifest_path = formal / "run_manifest.json"
        df = pd.read_parquet(edges_path)
        manifest = read_json(manifest_path)
        reg = _standardize_for_registry(df, method, manifest, contract)
        reg["source_manifest"] = str(manifest_path)
        reg["source_edges_path"] = str(edges_path)
        reg["source_manifest_sha256"] = sha256(manifest_path)
        reg["source_edges_sha256"] = sha256(edges_path)
        registry_tables.append(reg)
        source_records.append({
            "method": method, "availability_status": status,
            "edge_count": int(len(df)), "edges_path": str(edges_path),
            "edges_sha256": sha256(edges_path), "manifest_path": str(manifest_path),
            "manifest_sha256": sha256(manifest_path),
        })
    if not registry_tables:
        raise RuntimeError("Step140 found zero available method edge tables")
    unified = pd.concat(registry_tables, ignore_index=True, sort=False)
    # Stable front matter; retain every method-specific column after it.
    front = [
        "dataset", "method", "method_family", "subtype",
        "source_gene", "target_gene", "edge_key", "directed",
        "native_status", "native_status_source_column",
        "native_primary_metric_name", "native_primary_metric_value",
        "requested_candidate_k", "effective_candidate_k", "capacity_limited",
        "method_available", "method_availability_status",
        "native_evidence_type", "independent_evidence_eligibility",
        "analysis_universe", "source_manifest", "source_edges_path",
        "source_manifest_sha256", "source_edges_sha256",
    ]
    rest = [c for c in unified.columns if c not in front]
    unified = unified[front + rest]
    # Final registry integrity checks.
    if set(unified["method"].unique()) != set(method_qc.loc[method_qc["method_available"] == True, "method"].astype(str)):
        raise RuntimeError("Unified registry available-method set does not match Step130 inventory")
    outside = sorted((set(unified["source_gene"]) | set(unified["target_gene"])) - set(contract["gene_list"]))
    if outside:
        raise RuntimeError(f"Unified registry endpoints outside frozen universe: {outside[:20]}")
    dup = unified.duplicated(["method", "subtype", "edge_key"], keep=False)
    if dup.any():
        raise RuntimeError(f"Unified registry has {int(dup.sum())} duplicate method/subtype/edge rows")
    unified_path = out / "unified_audited_edges.parquet"
    unified.to_parquet(unified_path, index=False)
    availability = method_qc.copy()
    availability.to_csv(out / "method_availability.csv", index=False)
    per_method = unified.groupby("method").size().reset_index(name="registered_edge_count")
    per_subtype = unified.groupby(["method", "subtype"]).size().reset_index(name="registered_edge_count")
    available_count = int(availability["method_available"].fillna(False).astype(bool).sum())
    summary_lines = [
        f"# {dataset} Unified Native Registry", "",
        "- Status: `UNIFIED_NATIVE_REGISTRY_PASS`",
        f"- Methods inventoried: `{len(availability)}`",
        f"- Methods with registered edges: `{available_count}`",
        f"- Scientific-gate unavailable methods retained in availability table: `{int((availability['availability_status'] == WGCNA_UNAVAILABLE_STATUS).sum())}`",
        f"- Unified edge rows: `{len(unified)}`",
        f"- Analysis universe: `expression_supported_v1` ({contract['gene_count']} genes)", "",
        "## Method availability", "", availability.to_markdown(index=False), "",
        "## Registered edge counts", "", per_method.to_markdown(index=False), "",
        "## Registered subtype counts", "", per_subtype.to_markdown(index=False), "",
        "## Interpretation boundary", "",
        "The registry standardizes identifiers, provenance, availability and common metadata only. "
        "It does not force method-specific Native metrics onto a common numeric scale. Missing method-specific "
        "metrics remain missing/NaN, and capacity-limited methods are not padded with synthetic edges.", "",
    ]
    (out / "registry_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")
    manifest = {
        "step": "140_UNIFIED_NATIVE_REGISTRY_V1_0",
        "created_utc": now_utc(), "status": "UNIFIED_NATIVE_REGISTRY_PASS",
        "dataset": dataset, "analysis_universe": "expression_supported_v1",
        "gene_count": contract["gene_count"], "subtypes": contract["subtypes"],
        "methods_in_inventory": FORMAL_METHODS,
        "available_method_count": available_count,
        "unified_edge_count": int(len(unified)),
        "step130_manifest": str(qc_manifest_path),
        "step130_manifest_sha256": sha256(qc_manifest_path),
        "source_method_records": source_records,
        "registry_policy": {
            "no_common_numeric_rescaling": True,
            "missing_method_specific_metrics_remain_nan": True,
            "scientific_unavailability_retained_without_edges": True,
            "capacity_limited_methods_not_padded": True,
            "reference_map_used": False,
        },
        "outputs": {
            "unified_audited_edges": str(unified_path),
            "method_availability": str(out / "method_availability.csv"),
            "registry_summary": str(out / "registry_summary.md"),
        },
    }
    write_json(manifest, out / "run_manifest.json")
    state["steps"]["140"] = {
        "name": "unified_registry", "status": "PASS",
        "registry_dir": str(out), "available_method_count": available_count,
        "unified_edge_count": int(len(unified)), "updated_utc": now_utc(),
    }
    save_state(state, state_file)
    print(f"[PASS] Step140 unified registry -> {out}", flush=True)



def graph_context_dir(root: Path, dataset: str) -> Path:
    return root / "runs" / f"{dataset}_results_expanded_v1" / "03_graph_context"


def step_graph_context(args, contract, state, state_file, command_log):
    root = args.root.resolve()
    dataset = contract["dataset"]
    registry = unified_registry_dir(root, dataset)
    registry_manifest = registry / "run_manifest.json"
    registry_edges = registry / "unified_audited_edges.parquet"
    availability = registry / "method_availability.csv"
    for p in [registry_manifest, registry_edges, availability]:
        if not p.is_file():
            raise FileNotFoundError(f"Step150 requires completed Step140 output: {p}")
    rm = read_json(registry_manifest)
    if rm.get("status") != "UNIFIED_NATIVE_REGISTRY_PASS":
        raise RuntimeError(f"Step150 blocked because Step140 status={rm.get('status')}")

    runner = (
        args.graph_context_runner.resolve()
        if args.graph_context_runner is not None
        else (root / "scripts" / "multicancer_graph_context.py")
    )
    if not runner.is_file():
        raise FileNotFoundError(
            f"Graph Context runner not found: {runner}. Copy multicancer_graph_context.py into scripts/."
        )
    cmd = [
        sys.executable, str(runner),
        "--root", str(root),
        "--dataset", dataset,
        "--matched-controls", str(args.graph_context_matched_controls),
    ]
    if args.resume:
        cmd.append("--resume")
    if args.force_stage:
        cmd.append("--force")
    if args.dry_run:
        print("[DRY-RUN] " + " ".join(map(str, cmd)), flush=True)
        state["steps"]["150"] = {
            "name": "graph_context", "status": "DRY_RUN",
            "runner": str(runner), "updated_utc": now_utc(),
        }
        save_state(state, state_file)
        return
    run_command(
        cmd, cwd=root, log_path=command_log, dry_run=False
    )
    out = graph_context_dir(root, dataset)
    required = [
        out / "context_audited_edges.parquet",
        out / "method_edge_context.parquet",
        out / "method_context_summary.csv",
        out / "subtype_context_summary.csv",
        out / "method_availability.csv",
        out / "summary.md",
        out / "run_manifest.json",
    ]
    for p in required:
        if not p.is_file():
            raise FileNotFoundError(f"Step150 output missing: {p}")
    manifest = read_json(out / "run_manifest.json")
    if manifest.get("status") != "GRAPH_CONTEXT_AUDIT_PASS":
        raise RuntimeError(f"Step150 manifest status={manifest.get('status')}")
    if manifest.get("source_registry_sha256") != sha256(registry_edges):
        raise RuntimeError("Step150 source-registry SHA256 does not match current Step140 registry")
    context = pd.read_parquet(out / "context_audited_edges.parquet")
    method_edge = pd.read_parquet(out / "method_edge_context.parquet")
    if len(context) == 0 or len(method_edge) == 0:
        raise RuntimeError("Step150 produced empty formal Graph Context output")
    if len(method_edge) != int(rm.get("unified_edge_count", len(method_edge))):
        raise RuntimeError(
            f"Step150 method-edge rows={len(method_edge)} != Step140 unified_edge_count={rm.get('unified_edge_count')}"
        )
    state["steps"]["150"] = {
        "name": "graph_context", "status": "PASS",
        "graph_context_dir": str(out),
        "skeleton_context_rows": int(len(context)),
        "method_edge_context_rows": int(len(method_edge)),
        "matched_controls": int(args.graph_context_matched_controls),
        "updated_utc": now_utc(),
    }
    save_state(state, state_file)
    print(f"[PASS] Step150 graph context -> {out}", flush=True)



def external_validation_dir(root: Path, dataset: str) -> Path:
    return root / "runs" / f"{dataset}_results_expanded_v1" / "04_biological_validation"


def step_external_validation(args, contract, state, state_file, command_log):
    root = args.root.resolve()
    dataset = contract["dataset"]
    gc = graph_context_dir(root, dataset)
    gc_manifest_path = gc / "run_manifest.json"
    context_path = gc / "context_audited_edges.parquet"
    for p in [gc_manifest_path, context_path]:
        if not p.is_file():
            raise FileNotFoundError(f"Step160 requires completed Step150 output: {p}")
    gm = read_json(gc_manifest_path)
    if gm.get("status") != "GRAPH_CONTEXT_AUDIT_PASS":
        raise RuntimeError(f"Step160 blocked because Step150 status={gm.get('status')}")

    runner = (
        args.external_validation_runner.resolve()
        if args.external_validation_runner is not None
        else (root / "scripts" / "multicancer_external_validation.py")
    )
    if not runner.is_file():
        raise FileNotFoundError(
            f"External validation runner not found: {runner}. Copy "
            "multicancer_external_validation.py into scripts/."
        )
    cmd = [
        sys.executable, str(runner),
        "--root", str(root),
        "--dataset", dataset,
        "--string-physical-links", str(args.external_string_physical_links),
        "--string-protein-info", str(args.external_string_protein_info),
        "--reactome-gmt", str(args.external_reactome_gmt),
        "--string-chunksize", str(args.external_string_chunksize),
        "--string-min-score", str(args.external_string_min_score),
        "--reactome-min-pathway-size", str(args.external_reactome_min_pathway_size),
        "--reactome-max-pathway-size", str(args.external_reactome_max_pathway_size),
        "--max-shared-pathways", str(args.external_max_shared_pathways),
    ]
    if args.resume:
        cmd.append("--resume")
    if args.force_stage:
        cmd.append("--force")
    if args.external_allow_provenance_drift:
        cmd.append("--allow-provenance-drift")
    if args.dry_run:
        print("[DRY-RUN] " + " ".join(map(str, cmd)), flush=True)
        state["steps"]["160"] = {
            "name": "external_validation", "status": "DRY_RUN",
            "runner": str(runner), "updated_utc": now_utc(),
        }
        save_state(state, state_file)
        return
    run_command(cmd, cwd=root, log_path=command_log, dry_run=False)
    out = external_validation_dir(root, dataset)
    required = [
        out / "biological_evidence.parquet",
        out / "summary.md",
        out / "run_manifest.json",
        root / "runs" / f"{dataset}_results_expanded_v1" / "cache" /
        "04_biological_validation" / "biological_validation.json",
    ]
    for p in required:
        if not p.is_file():
            raise FileNotFoundError(f"Step160 output missing: {p}")
    manifest = read_json(out / "run_manifest.json")
    if manifest.get("status") != "EXTERNAL_BIOLOGICAL_VALIDATION_PASS":
        raise RuntimeError(f"Step160 manifest status={manifest.get('status')}")
    if manifest.get("source_graph_context_sha256") != sha256(context_path):
        raise RuntimeError("Step160 source Graph Context SHA256 does not match current Step150 context")
    bio = pd.read_parquet(out / "biological_evidence.parquet")
    context = pd.read_parquet(context_path)
    if len(bio) != len(context):
        raise RuntimeError(f"Step160 biological rows={len(bio)} != Step150 context rows={len(context)}")
    state["steps"]["160"] = {
        "name": "external_validation", "status": "PASS",
        "external_validation_dir": str(out),
        "biological_rows": int(len(bio)),
        "qualified_any_external_support_count": int(
            pd.Series(bio["qualified_any_external_support"]).fillna(False).astype(bool).sum()
        ) if "qualified_any_external_support" in bio.columns else None,
        "updated_utc": now_utc(),
    }
    save_state(state, state_file)
    print(f"[PASS] Step160 external biological validation -> {out}", flush=True)


def final_integration_dir(root: Path, dataset: str) -> Path:
    return root / "runs" / f"{dataset}_results_expanded_v1" / "05_final_integration"


def step_final_integration(args, contract, state, state_file, command_log):
    root = args.root.resolve()
    dataset = contract["dataset"]
    bio = external_validation_dir(root, dataset)
    bio_manifest_path = bio / "run_manifest.json"
    bio_edges = bio / "biological_evidence.parquet"
    for p in [bio_manifest_path, bio_edges]:
        if not p.is_file():
            raise FileNotFoundError(f"Step170 requires completed Step160 output: {p}")
    bm = read_json(bio_manifest_path)
    if bm.get("status") != "EXTERNAL_BIOLOGICAL_VALIDATION_PASS":
        raise RuntimeError(f"Step170 blocked because Step160 status={bm.get('status')}")

    runner = (
        args.final_integration_runner.resolve()
        if args.final_integration_runner is not None
        else (root / "scripts" / "multicancer_final_integration.py")
    )
    if not runner.is_file():
        raise FileNotFoundError(
            f"Final integration runner not found: {runner}. Copy "
            "multicancer_final_integration.py into scripts/."
        )
    cmd = [
        sys.executable, str(runner),
        "--root", str(root),
        "--dataset", dataset,
        "--stage19", str(args.final_stage19_runner),
        "--top-edges-per-subtype", str(args.final_top_edges_per_subtype),
    ]
    if args.resume:
        cmd.append("--resume")
    if args.force_stage:
        cmd.append("--force")
    if args.final_allow_provenance_drift:
        cmd.append("--allow-provenance-drift")
    if args.dry_run:
        print("[DRY-RUN] " + " ".join(map(str, cmd)), flush=True)
        state["steps"]["170"] = {
            "name": "final_integration", "status": "DRY_RUN",
            "runner": str(runner), "updated_utc": now_utc(),
        }
        save_state(state, state_file)
        return
    run_command(cmd, cwd=root, log_path=command_log, dry_run=False)
    out = final_integration_dir(root, dataset)
    required = [
        out / "final_audited_edges.parquet",
        out / "final_report.md",
        out / "clean_baseline_edge_tiers.parquet",
        out / "run_manifest.json",
        root / "runs" / f"{dataset}_results_expanded_v1" / "cache" /
        "05_final_integration" / "integration_validation.json",
    ]
    for p in required:
        if not p.is_file():
            raise FileNotFoundError(f"Step170 output missing: {p}")
    manifest = read_json(out / "run_manifest.json")
    if manifest.get("status") != "FINAL_EVIDENCE_INTEGRATION_PASS":
        raise RuntimeError(f"Step170 manifest status={manifest.get('status')}")
    if manifest.get("source_biological_evidence_sha256") != sha256(bio_edges):
        raise RuntimeError("Step170 source biological-evidence SHA256 does not match current Step160 output")
    final = pd.read_parquet(out / "final_audited_edges.parquet")
    biological = pd.read_parquet(bio_edges)
    if len(final) != len(biological):
        raise RuntimeError(f"Step170 final rows={len(final)} != Step160 biological rows={len(biological)}")
    state["steps"]["170"] = {
        "name": "final_integration", "status": "PASS",
        "final_integration_dir": str(out),
        "final_rows": int(len(final)),
        "tier_distribution": manifest.get("tier_distribution", {}),
        "clean_baseline_edge_tiers_sha256": manifest.get("clean_baseline_edge_tiers_sha256"),
        "updated_utc": now_utc(),
    }
    save_state(state, state_file)
    print(f"[PASS] Step170 final multi-layer evidence integration -> {out}", flush=True)



def evidence_aware_benchmark_dir(root: Path, dataset: str) -> Path:
    return root / "runs" / f"{dataset}_results_expanded_v1" / "06_evidence_aware_benchmark"


def step_evidence_aware_benchmark(args, contract, state, state_file, command_log):
    root = args.root.resolve()
    dataset = contract["dataset"]

    # Workflow gate only: Benchmark itself does not read Step160/170 evidence.
    final_dir = final_integration_dir(root, dataset)
    final_manifest_path = final_dir / "run_manifest.json"
    if not final_manifest_path.is_file():
        raise FileNotFoundError(
            f"Step180 workflow gate requires completed Step170 manifest: {final_manifest_path}"
        )
    fm = read_json(final_manifest_path)
    if fm.get("status") != "FINAL_EVIDENCE_INTEGRATION_PASS":
        raise RuntimeError(
            f"Step180 workflow gate blocked because Step170 status={fm.get('status')}"
        )

    runner = (
        args.benchmark_runner.resolve()
        if args.benchmark_runner is not None
        else (root / "scripts" / "multicancer_evidence_aware_benchmark.py")
    )
    if not runner.is_file():
        raise FileNotFoundError(
            f"Evidence-Aware Benchmark runner not found: {runner}. Copy "
            "multicancer_evidence_aware_benchmark.py into scripts/."
        )

    cmd = [
        sys.executable, str(runner),
        "--root", str(root),
        "--step126f-root", str(args.step126f_root.resolve()),
        "--dataset", dataset,
        "--biogrid", str(args.benchmark_biogrid.resolve()),
        "--reactome-gmt", str(args.benchmark_reactome_gmt.resolve()),
        "--requested-k", "30",
        "--degree-bins", "5",
        "--n-random", str(args.benchmark_n_random),
        "--base-seed", str(args.benchmark_base_seed),
        "--biogrid-chunksize", str(args.benchmark_biogrid_chunksize),
    ]
    if args.resume:
        cmd.append("--resume")
    if args.force_stage:
        cmd.append("--force")
    if args.benchmark_allow_provenance_drift:
        cmd.append("--allow-provenance-drift")

    if args.dry_run:
        print("[DRY-RUN] " + " ".join(map(str, cmd)), flush=True)
        state["steps"]["180"] = {
            "name": "evidence_aware_benchmark",
            "status": "DRY_RUN",
            "runner": str(runner),
            "updated_utc": now_utc(),
        }
        save_state(state, state_file)
        return

    run_command(cmd, cwd=root, log_path=command_log, dry_run=False)
    out = evidence_aware_benchmark_dir(root, dataset)
    required = [
        out / "01_reference_map" / "reference_evidence_map_v0_2.parquet",
        out / "01_reference_map" / "reference_evidence_manifest.json",
        out / "02_topk" / "topk_occurrences.parquet",
        out / "02_topk" / "topk_unit_qc.csv",
        out / "03_known_recovery" / "known_recovery_by_unit.csv",
        out / "04_degree_control" / "model_level_degree_matched_control.csv",
        out / "05_robust_novel" / "edge_evidence_profile.parquet",
        out / "05_robust_novel" / "primary_n1_context.parquet",
        out / "model_evidence_profile.csv",
        out / "reference_threshold_sensitivity.csv",
        out / "summary.md",
        out / "run_manifest.json",
    ]
    for p in required:
        if not p.is_file():
            raise FileNotFoundError(f"Step180 output missing: {p}")

    manifest = read_json(out / "run_manifest.json")
    if manifest.get("status") != "EVIDENCE_AWARE_BENCHMARK_PASS":
        raise RuntimeError(f"Step180 manifest status={manifest.get('status')}")

    registry_path = (
        root / "runs" / f"{dataset}_results_expanded_v1" /
        "02_unified_registry" / "unified_audited_edges.parquet"
    )
    method_context_path = (
        root / "runs" / f"{dataset}_results_expanded_v1" /
        "03_graph_context" / "method_edge_context.parquet"
    )
    inputs = manifest.get("inputs", {})
    if inputs.get("unified_registry_sha256") != sha256(registry_path):
        raise RuntimeError("Step180 source registry SHA256 does not match current Step140 output")
    if inputs.get("method_edge_context_sha256") != sha256(method_context_path):
        raise RuntimeError("Step180 source method-edge context SHA256 does not match current Step150 output")

    model_profile = pd.read_csv(out / "model_evidence_profile.csv")
    if set(model_profile["method"].astype(str).str.lower()) != set(FORMAL_METHODS):
        raise RuntimeError("Step180 model evidence profile does not contain exactly the formal 10-method roster")

    state["steps"]["180"] = {
        "name": "evidence_aware_benchmark",
        "status": "PASS",
        "benchmark_dir": str(out),
        "topk_occurrences": manifest.get("counts", {}).get("topk_occurrences"),
        "primary_n1_occurrences": manifest.get("counts", {}).get("primary_n1_occurrences"),
        "n1_cf_occurrences": manifest.get("counts", {}).get("n1_cf_occurrences"),
        "common_k_sensitivity": manifest.get("protocol", {}).get("common_k_sensitivity"),
        "updated_utc": now_utc(),
    }
    save_state(state, state_file)
    print(f"[PASS] Step180 dataset-specific Evidence-Aware Benchmark -> {out}", flush=True)


def build_parser():

    ap = argparse.ArgumentParser(

        description="Step127B generic multi-cancer audit orchestrator v1.17.3"

    )

    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)

    ap.add_argument(

        "--step126f-root", type=Path, default=None

    )

    ap.add_argument(

        "--dataset",

        choices=["LGG", "OV", "GBM", "lgg", "ov", "gbm"],

        default="LGG",

    )

    ap.add_argument(

        "--from-step",

        type=parse_step_selector,

        default=10,

        help="Inclusive step number or name, e.g. 20 or wgcna_power",

    )

    ap.add_argument(

        "--to-step",

        type=parse_step_selector,

        default=160,

        help="Inclusive step number or name, e.g. 160 or external_validation",

    )

    ap.add_argument("--list-steps", action="store_true")

    ap.add_argument(

        "--resume",

        action=argparse.BooleanOptionalAction,

        default=True,

        help="Reuse completed formal/intermediate outputs when possible.",

    )

    ap.add_argument(

        "--force-stage",

        action="store_true",

        help="Archive an existing formal method directory before rerunning it.",

    )

    ap.add_argument("--dry-run", action="store_true")

    ap.add_argument("--base-seed", type=int, default=BASE_SEED)



    # WGCNA formal/frozen protocol controls.

    ap.add_argument("--wgcna-candidate-powers", default="4,5,6,7,8")

    ap.add_argument("--wgcna-power-bootstrap", type=int, default=30)

    ap.add_argument("--wgcna-power-delete", type=int, default=20)

    ap.add_argument(
        "--dagma-frozen-config",
        type=Path,
        default=None,
        help=(
            "Frozen Step75 DAGMA formal protocol JSON. Defaults to the verified "
            "BRCA Step75 config under runs/BRCA_results_expanded_v1."
        ),
    )



    # GRNFormer frozen pretrained-resource routing (Step126B1 provenance).
    ap.add_argument("--grnformer-repo", type=Path, default=DEFAULT_GRNFORMER_REPO)
    ap.add_argument("--grnformer-tf-file", type=Path, default=DEFAULT_GRNFORMER_TF)
    ap.add_argument(
        "--grnformer-checkpoint",
        type=Path,
        default=DEFAULT_GRNFORMER_CHECKPOINT,
    )
    ap.add_argument(
        "--grnformer-python",
        default=None,
        help=(
            "Python interpreter used by the GRNFormer bridge subprocess. "
            "Defaults to the current orchestrator interpreter."
        ),
    )
    ap.add_argument(
        "--grnformer-cuda-index",
        default="0",
        help="CUDA_VISIBLE_DEVICES value passed to the GRNFormer bridge.",
    )


    # RegDiffusion frozen Step96/97 protocol routing.
    ap.add_argument(
        "--regdiffusion-repo",
        type=Path,
        default=DEFAULT_REGDIFFUSION_REPO,
    )
    ap.add_argument(
        "--regdiffusion-python",
        default=None,
        help="Python interpreter used for RegDiffusion full-fit/rebuild subprocesses; defaults to current Python.",
    )
    ap.add_argument(
        "--regdiffusion-device",
        default="cuda:0",
        help="Torch device passed to the frozen RegDiffusion trainer, e.g. cuda:0 or cpu.",
    )


    # GIRAFFE frozen Step103/104 protocol routing; priors come from Step126F.
    ap.add_argument(
        "--giraffe-repo",
        type=Path,
        default=DEFAULT_GIRAFFE_REPO,
    )
    ap.add_argument(
        "--giraffe-python",
        default=None,
        help="Python interpreter for GIRAFFE; defaults to current Python.",
    )
    ap.add_argument(
        "--giraffe-motif-prior",
        type=Path,
        default=None,
        help="Optional explicit Step126F expression-supported motif-prior subset CSV.",
    )
    ap.add_argument(
        "--giraffe-ppi-prior",
        type=Path,
        default=None,
        help="Optional explicit Step126F expression-supported PPI-prior subset CSV.",
    )


    # GeSuBNet saved-asset structural Native Audit routing.
    ap.add_argument(
        "--gesubnet-project-root",
        type=Path,
        default=DEFAULT_GESUBNET_PROJECT_ROOT,
    )
    ap.add_argument(
        "--gesubnet-asset-dir",
        type=Path,
        default=None,
        help=(
            "Optional dataset-specific GeSuBNet asset dir. Defaults to "
            "/data/WJR/gesubnet_agent/explain_assets/<DATASET>/GCN."
        ),
    )
    ap.add_argument(
        "--gesubnet-candidate-root",
        type=Path,
        default=None,
        help=(
            "Optional existing method-native candidate root containing gesubnet/. "
            "Defaults to /data/WJR/gesubnet_agent/1_explainer/<DATASET>/candidate_edges. "
            "Step120 never regenerates candidate scores from edge_scores."
        ),
    )
    ap.add_argument(
        "--gesubnet-legacy-engine",
        type=Path,
        default=DEFAULT_GESUBNET_LEGACY_ENGINE,
    )
    ap.add_argument(
        "--gesubnet-reproduction-result",
        type=Path,
        default=DEFAULT_GESUBNET_REPRODUCTION,
    )
    ap.add_argument(
        "--gesubnet-python",
        default=None,
        help="Python interpreter for GeSuBNet structural audit; defaults to current Python.",
    )
    ap.add_argument(
        "--gesubnet-device",
        default="cuda:0",
        help="Device passed to the frozen GeSuBNet structural perturbation engine.",
    )


    # Graph Context Audit routing (Step150).
    ap.add_argument(
        "--graph-context-runner",
        type=Path,
        default=None,
        help=(
            "Generic Step150 runner. Defaults to "
            "<root>/scripts/150_run_multicancer_graph_context_v1_0.py."
        ),
    )
    ap.add_argument(
        "--graph-context-matched-controls",
        type=int,
        default=100,
        help="Degree-matched non-edge controls per skeleton edge.",
    )


    # External biological validation routing (Step160).
    ap.add_argument(
        "--external-validation-runner",
        type=Path,
        default=None,
        help=(
            "Generic Step160 wrapper. Defaults to "
            "<root>/scripts/160_run_multicancer_external_validation_v1_0.py."
        ),
    )
    ap.add_argument(
        "--external-string-physical-links", type=Path,
        default=resolve_release_path('/data/WJR/gesubnet_agent/1_native_gen_network_explainer/04_biological_validation/external_databases/raw/9606.protein.physical.links.v12.0.txt.gz'),
    )
    ap.add_argument(
        "--external-string-protein-info", type=Path,
        default=resolve_release_path('/data/WJR/gesubnet_agent/1_native_gen_network_explainer/04_biological_validation/external_databases/raw/9606.protein.info.v12.0.txt.gz'),
    )
    ap.add_argument(
        "--external-reactome-gmt", type=Path,
        default=resolve_release_path('/data/WJR/gesubnet_agent/1_native_gen_network_explainer/04_biological_validation/external_databases/reatcome/ReactomePathways.gmt'),
    )
    ap.add_argument("--external-string-chunksize", type=int, default=2000000)
    ap.add_argument("--external-string-min-score", type=float, default=400.0)
    ap.add_argument("--external-reactome-min-pathway-size", type=int, default=5)
    ap.add_argument("--external-reactome-max-pathway-size", type=int, default=200)
    ap.add_argument("--external-max-shared-pathways", type=int, default=25)
    ap.add_argument(
        "--external-allow-provenance-drift", action="store_true",
        help="Exploratory only; permit external resource/legacy runner hashes to differ from frozen BRCA provenance.",
    )


    # Final multi-layer evidence integration routing (Step170).
    ap.add_argument(
        "--final-integration-runner",
        type=Path,
        default=None,
        help=(
            "Generic Step170 wrapper. Defaults to "
            "<root>/scripts/170_run_multicancer_final_integration_v1_0.py."
        ),
    )
    ap.add_argument(
        "--final-stage19-runner",
        type=Path,
        default=resolve_release_path('/data/WJR/gesubnet_agent/1_audit_framework_v2/scripts/frozen/final_evidence_integration.py'),
    )
    ap.add_argument("--final-top-edges-per-subtype", type=int, default=15)
    ap.add_argument(
        "--final-allow-provenance-drift", action="store_true",
        help="Exploratory only; permit frozen Stage19 hash drift.",
    )


    # Dataset-specific Evidence-Aware Benchmark routing (Step180).
    ap.add_argument(
        "--benchmark-runner",
        type=Path,
        default=None,
        help=(
            "Generic Step180 runner. Defaults to "
            "<root>/scripts/180_run_multicancer_evidence_aware_benchmark_v1_0_3.py."
        ),
    )
    ap.add_argument(
        "--benchmark-biogrid", type=Path,
        default=resolve_release_path('/data/WJR/gesubnet_agent/1_audit_framework_v2/resources/benchmark_reference/evidence_aware_pilot_v0_1/raw/biogrid_5.0.261/BIOGRID-ORGANISM-Homo_sapiens-5.0.261.tab3.txt'),
    )
    ap.add_argument(
        "--benchmark-reactome-gmt", type=Path,
        default=resolve_release_path('/data/WJR/gesubnet_agent/1_audit_framework_v2/resources/benchmark_reference/evidence_aware_pilot_v0_1/raw/reactome_v97/ReactomePathways.gmt'),
    )
    ap.add_argument("--benchmark-n-random", type=int, default=1000)
    ap.add_argument("--benchmark-base-seed", type=int, default=2024)
    ap.add_argument("--benchmark-biogrid-chunksize", type=int, default=200000)
    ap.add_argument(
        "--benchmark-allow-provenance-drift", action="store_true",
        help=(
            "Exploratory only; permit frozen BioGRID/Reactome benchmark resource hashes "
            "to differ. Do not use for formal cross-dataset comparison without documenting it."
        ),
    )

    # Tree-GRN alternate environment routing.

    ap.add_argument(

        "--tree-grn-python",

        default=None,

        help=(

            "Preferred: absolute python interpreter in the GENIE3/GRNBoost2 env, "

            "e.g. /home/user/.conda/envs/tree_grn/bin/python"

        ),

    )

    ap.add_argument(

        "--tree-grn-conda-env",

        default=None,

        help=(

            "Alternative to --tree-grn-python. Executes with "

            "`conda run --no-capture-output -n ENV python ...`."

        ),

    )

    ap.add_argument("--conda-exe", default="conda")

    ap.add_argument("--tree-n-workers", type=int, default=4)

    ap.add_argument("--tree-threads-per-worker", type=int, default=1)

    ap.add_argument("--tree-memory-limit", default="4GB")

    ap.add_argument("--tree-n-jobs", type=int, default=4)

    ap.add_argument(

        "--tree-env-check-only",

        action="store_true",

        help="Only validate the GENIE3/GRNBoost2 environment and exit.",

    )

    return ap





def main():

    ap = build_parser()

    args = ap.parse_args()



    if args.list_steps:

        list_steps()

        return



    root = select_project_root(args.root)
    step126f_relative = DEFAULT_STEP126F.relative_to(DEFAULT_ROOT)
    args.step126f_root = resolve_release_path(args.step126f_root or step126f_relative, root)
    dataset = args.dataset.upper()

    if args.from_step > args.to_step:

        raise ValueError("--from-step must be <= --to-step")



    selected = [

        (n, name, desc)

        for n, name, desc in IMPLEMENTED_STEPS + RESERVED_STEPS

        if args.from_step <= n <= args.to_step

    ]

    unsupported = [

        (n, name)

        for n, name, _ in selected

        if n not in IMPLEMENTED_NUMS

    ]

    if unsupported:

        raise RuntimeError(

            "Requested range includes reserved stages not executable in Step127B v1.14: "

            + ", ".join(f"{n}:{name}" for n, name in unsupported)

            + ". Stop at the highest implemented step for this version."

        )



    contract = load_dataset_contract(

        args.step126f_root.resolve(), dataset, root=root

    )

    asset_dir = prepare_legacy_asset_contract(root, contract)



    work_root = (

        root / "runs" / f"{dataset}_results_expanded_v1"

        / "_orchestrator" / "step127b_v1_17_1"

    )

    work_root.mkdir(parents=True, exist_ok=True)

    state_file, command_log = state_paths(work_root)

    state = load_state(state_file, dataset)



    tree_prefix = command_prefix_for_tree(args)

    if args.tree_env_check_only:

        validate_tree_environment(

            tree_prefix, cwd=root, dry_run=args.dry_run

        )

        return



    if any(n in {55, 60, 70} for n, _, _ in selected):

        validate_tree_environment(

            tree_prefix, cwd=root, dry_run=args.dry_run

        )



    plan = {

        "dataset": dataset,

        "from_step": args.from_step,

        "to_step": args.to_step,

        "selected_steps": [

            {"number": n, "name": name, "description": desc}

            for n, name, desc in selected

        ],

        "current_python": sys.executable,

        "tree_grn_prefix": tree_prefix,

        "analysis_universe": "expression_supported_v1",

        "gene_count": contract["gene_count"],

        "subtypes": contract["subtypes"],

        "dry_run": args.dry_run,

        "resume": args.resume,

        "force_stage": args.force_stage,

    }

    write_json(plan, work_root / "last_plan.json")



    print("=" * 100)

    print("Step127B Generic Multi-cancer Native Orchestrator")

    print("Dataset:", dataset)

    print("Analysis universe genes:", contract["gene_count"])

    print("Subtypes:", contract["subtypes"])

    print("Current Python:", sys.executable)

    print("Tree-GRN execution prefix:", " ".join(tree_prefix))

    print("Selected:", " -> ".join(f"{n}:{name}" for n, name, _ in selected))

    print("=" * 100)



    dispatch = {

        10: lambda: step_correlation(

            args, contract, asset_dir, state, state_file, command_log

        ),

        20: lambda: step_wgcna_power(

            args, contract, asset_dir, state, state_file, command_log

        ),

        30: lambda: step_wgcna_network(

            args, contract, asset_dir, state, state_file, command_log

        ),

        40: lambda: step_wgcna_candidates(

            args, contract, asset_dir, state, state_file, command_log

        ),

        50: lambda: step_wgcna_native(

            args, contract, asset_dir, state, state_file, command_log

        ),

        55: lambda: step_tree_baseline(

            args, contract, asset_dir, state, state_file, command_log, tree_prefix

        ),

        60: lambda: step_tree_method(

            args, contract, "genie3", 60,

            state, state_file, command_log, tree_prefix

        ),

        70: lambda: step_tree_method(

            args, contract, "grnboost2", 70,

            state, state_file, command_log, tree_prefix

        ),

        80: lambda: step_dagma(

            args, contract, asset_dir, state, state_file, command_log

        ),

        90: lambda: step_grnformer(

            args, contract, asset_dir, state, state_file, command_log

        ),

        100: lambda: step_regdiffusion(

            args, contract, asset_dir, state, state_file, command_log

        ),

        110: lambda: step_giraffe(

            args, contract, asset_dir, state, state_file, command_log

        ),

        120: lambda: step_gesubnet(

            args, contract, asset_dir, state, state_file, command_log

        ),

        130: lambda: step_validate_native(

            args, contract, state, state_file

        ),

        140: lambda: step_unified_registry(

            args, contract, state, state_file

        ),

        150: lambda: step_graph_context(

            args, contract, state, state_file, command_log

        ),

        160: lambda: step_external_validation(

            args, contract, state, state_file, command_log

        ),

        170: lambda: step_final_integration(

            args, contract, state, state_file, command_log

        ),

        180: lambda: step_evidence_aware_benchmark(

            args, contract, state, state_file, command_log

        ),

    }



    for n, name, _ in selected:

        print("\n" + "=" * 100)

        print(f"[STEP {n}] {name}")

        print("=" * 100)

        t0 = time.time()

        try:

            dispatch[n]()

        except Exception as exc:

            state["steps"][str(n)] = {

                "name": name,

                "status": "FAIL",

                "error_type": type(exc).__name__,

                "error": str(exc),

                "updated_utc": now_utc(),

            }

            save_state(state, state_file)

            raise

        else:

            rec = state["steps"].setdefault(str(n), {})

            rec.setdefault("name", name)

            rec.setdefault("status", "DRY_RUN" if args.dry_run else "PASS")

            rec["elapsed_sec_or_less"] = time.time() - t0

            rec["updated_utc"] = now_utc()

            save_state(state, state_file)



    summary = {

        "step": "127B_GENERIC_MULTICANCER_NATIVE_ORCHESTRATOR_V1_17_2",

        "created_utc": now_utc(),

        "dataset": dataset,

        "analysis_universe": "expression_supported_v1",

        "gene_count": contract["gene_count"],

        "subtypes": contract["subtypes"],

        "from_step": args.from_step,

        "to_step": args.to_step,

        "selected_steps": [n for n, _, _ in selected],

        "current_python": sys.executable,

        "tree_grn_execution_prefix": tree_prefix,

        "state_file": str(state_file),

        "command_log": str(command_log),

        "reference_map_used": 180 in [n for n, _, _ in selected],

        "benchmark_performed": 180 in [n for n, _, _ in selected],

        "graph_context_performed": 150 in [n for n, _, _ in selected],

        "external_validation_performed": 160 in [n for n, _, _ in selected],

        "final_integration_performed": 170 in [n for n, _, _ in selected],

        "fei_performed": False,

        "canonical_inputs_modified": False,

    }

    write_json(summary, work_root / "last_run_manifest.json")

    print("\n[DONE] requested stage range completed.")

    print("[STATE]", state_file)

    print("[LOG]", command_log)





if __name__ == "__main__":

    main()
