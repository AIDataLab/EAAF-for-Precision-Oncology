#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from eaaf_release_paths import project_root
from typing import Dict, List

import numpy as np
import pandas as pd


ROOT = project_root()
DATASET = "SGT_DREAM4_FULL_seed20260811"
RUN = (
    ROOT
    / "runs/BRCA_results/validation/synthetic_ground_truth/runs"
    / DATASET
)

SEEDS = [20260729, 20260730, 20260731, 20260801, 20260802]
BASE6_METHODS = [
    "pearson", "spearman", "wgcna",
    "genie3", "grnboost2", "gesubnet",
]
NEW3_METHODS = ["dagma", "grnformer", "regdiffusion"]

BASE6_NATIVE = RUN / "01_native_audit"
# 112B/112C prepared DREAM4 inputs live beside the SGT runs tree,
# not inside the individual SGT_DREAM4_FULL_seed20260811 run directory.
PREPARED = (
    ROOT
    / "runs/BRCA_results/validation/synthetic_ground_truth"
    / "_expanded10_qc/02_new4_scientific_eligibility_v1_1/prepared_inputs"
)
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

MULTISEED_ROOT = RUN / "multiseed_expanded9_v1_1"
SUMMARY_DIR = MULTISEED_ROOT / "_summary"

S112D = ROOT / "scripts/expanded10_sgt_new3_formal_native.py"
S112E = ROOT / "scripts/build_expanded10_sgt_native_registry.py"
S112F = ROOT / "scripts/expanded10_sgt_graph_context.py"
S112G = ROOT / "scripts/bridge_expanded10_sgt_external_all_conditions.py"
S112H = ROOT / "scripts/apply_expanded10_sgt_frozen_policy_v2_all_conditions.py"
S112I = ROOT / "scripts/evaluate_expanded10_sgt_policy_v2_holdout.py"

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
        json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def run_cmd(cmd: List[str], log_path: Path, env=None):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("[CMD]", " ".join(cmd), flush=True)
    t0 = time.time()
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n\n" + "=" * 100 + "\n")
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


def seed_root(seed: int):
    return MULTISEED_ROOT / f"seed_{seed}"


def stage_paths(seed: int):
    r = seed_root(seed)
    return {
        "root": r,
        "protocol": r / "_protocol_sources",
        "logs": r / "_logs",
        "new3": r / "01_new3_native",
        "registry": r / "02_native_registry",
        "context": r / "03_graph_context",
        "context_cache": r / "cache/03_graph_context",
        "context_protocol": r / "_protocol_sources/112F",
        "external": r / "04_synthetic_external_validation",
        "policy": r / "05_final_integration_v2_frozen",
        "truth_eval": r / "91_ground_truth_evaluation/policy_v2_holdout",
    }


def assert_seed(seed: int):
    if seed not in SEEDS:
        raise ValueError(f"Seed must be one of {SEEDS}; got {seed}")


def ensure_base_assets():
    missing = []
    for p in [
        PREPARED / "expression_sample_by_gene.csv",
        PREPARED / "labels.csv",
        PREPARED / "all_genes_regulators.txt",
        GENES_NPY,
        EXTERNAL,
        TRUTH,
        FROZEN_POLICY,
        S112D, S112E, S112F, S112G, S112H, S112I,
    ]:
        if not p.exists():
            missing.append(str(p))

    for method in BASE6_METHODS:
        p = BASE6_NATIVE / method / "audited_edges.parquet"
        if not p.exists():
            missing.append(str(p))

    if missing:
        raise FileNotFoundError(
            "Missing required multi-seed assets:\n- " + "\n- ".join(missing)
        )

    if sha256_file(FROZEN_POLICY) != EXPECTED_POLICY_SHA:
        raise RuntimeError(
            "Frozen Policy-v2 SHA mismatch: " + sha256_file(FROZEN_POLICY)
        )
    if sha256_file(EXTERNAL) != EXPECTED_EXTERNAL_SHA:
        raise RuntimeError(
            "Synthetic external evidence SHA mismatch: " + sha256_file(EXTERNAL)
        )

    step58 = ROOT / "scripts/frozen/evaluate_sgt_policy_v2_holdout.py"
    if not step58.exists():
        raise FileNotFoundError(step58)
    if sha256_file(step58) != EXPECTED_STEP58_SHA:
        raise RuntimeError(
            "Historical Step58 SHA mismatch: " + sha256_file(step58)
        )


def patch_112d_for_seed(seed: int, target: Path):
    """
    Make a seed-specific engineering copy of 112D.

    Scientific settings are unchanged; only the outer experiment seed is
    substituted into DAGMA, GRNFormer and RegDiffusion seed entry points.
    """
    text = S112D.read_text(encoding="utf-8")

    anchor = 'DATASET = "SGT_DREAM4_FULL_seed20260811"'
    if anchor not in text:
        raise RuntimeError("112D DATASET anchor not found.")
    text = text.replace(
        anchor,
        anchor + f"\nEXPERIMENT_SEED = {int(seed)}",
        1,
    )

    dagma_old = '"--seed", str(a["random_seed"]),'
    dagma_new = (
        '"--seed", str(int(EXPERIMENT_SEED) + int(subtype) * 100000),'
    )
    if dagma_old not in text:
        raise RuntimeError(
            "112D DAGMA seed anchor not found. Refuse to guess."
        )
    text = text.replace(dagma_old, dagma_new, 1)

    grn_old = '"--base_seed", "2024",'
    grn_new = '"--base_seed", str(int(EXPERIMENT_SEED)),'
    if grn_old not in text:
        raise RuntimeError(
            "112D GRNFormer seed anchor not found. Refuse to guess."
        )
    text = text.replace(grn_old, grn_new, 1)

    # RegDiffusion is controlled through --regdiffusion-base-seed on CLI.
    if '--regdiffusion-base-seed", type=int, default=2024' not in text:
        raise RuntimeError(
            "112D RegDiffusion seed CLI anchor not found. Refuse to guess."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    compile(text, str(target), "exec")


def replace_dict_assignment(
    source: Path,
    target: Path,
    name: str,
    values: Dict[int, int],
):
    # Safely replace one top-level assignment using AST line boundaries.
    import ast as _ast

    text = source.read_text(encoding="utf-8")
    tree = _ast.parse(text, filename=str(source))

    matches = []
    for node in tree.body:
        target_name = None

        if isinstance(node, _ast.Assign):
            if len(node.targets) == 1 and isinstance(
                node.targets[0], _ast.Name
            ):
                target_name = node.targets[0].id

        elif isinstance(node, _ast.AnnAssign):
            if isinstance(node.target, _ast.Name):
                target_name = node.target.id

        if target_name == name:
            matches.append(node)

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one top-level assignment for {name} in "
            f"{source}; found {len(matches)}."
        )

    node = matches[0]
    if getattr(node, "end_lineno", None) is None:
        raise RuntimeError(
            f"AST end_lineno unavailable for {name} in {source}."
        )

    lines = text.splitlines(keepends=True)
    start = int(node.lineno) - 1
    end = int(node.end_lineno)

    replacement = (
        name
        + " = {\n"
        + "".join(
            f"    {int(k)}: {int(v)},\n"
            for k, v in sorted(values.items())
        )
        + "}\n"
    )

    patched = "".join(lines[:start]) + replacement + "".join(lines[end:])

    patched_tree = _ast.parse(patched, filename=str(target))
    compile(patched, str(target), "exec")

    found_after = 0
    for item in patched_tree.body:
        names = []
        if isinstance(item, _ast.Assign):
            names = [
                t.id for t in item.targets if isinstance(t, _ast.Name)
            ]
        elif isinstance(item, _ast.AnnAssign) and isinstance(
            item.target, _ast.Name
        ):
            names = [item.target.id]

        if name in names:
            found_after += 1

    if found_after != 1:
        raise RuntimeError(
            f"Post-patch validation failed for {name}: "
            f"found {found_after} assignments."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(patched, encoding="utf-8")



def read_context_counts(validation_path: Path):
    obj = json.loads(validation_path.read_text(encoding="utf-8"))
    if obj.get("status") != "PASS":
        raise RuntimeError(
            f"112F validation is not PASS: {validation_path}"
        )
    raw = obj.get("candidate_union_counts_by_condition")
    if not isinstance(raw, dict):
        raise RuntimeError(
            "112F validation lacks candidate_union_counts_by_condition"
        )
    counts = {int(k): int(v) for k, v in raw.items()}
    if sorted(counts) != [0, 1, 2, 3, 4]:
        raise RuntimeError(f"Bad condition counts: {counts}")
    return counts


def completed(seed: int):
    p = stage_paths(seed)["truth_eval"] / "validation.json"
    if not p.exists():
        return False
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("status") == "PASS"
    except Exception:
        return False


def preflight(args):
    ensure_base_assets()

    # Validate seed-specific 112D patching for every requested seed without
    # training anything.
    tmp = MULTISEED_ROOT / "_preflight"
    tmp.mkdir(parents=True, exist_ok=True)
    rows = []

    for seed in args.seeds:
        assert_seed(seed)
        patched = tmp / f"112D_seed_{seed}.py"
        patch_112d_for_seed(seed, patched)
        rows.append(
            {
                "seed": seed,
                "patched_112d": str(patched),
                "patched_112d_sha256": sha256_file(patched),
                "status": "READY",
            }
        )

    report = pd.DataFrame(rows)
    report.to_csv(tmp / "seed_patch_preflight.csv", index=False)

    manifest = {
        "protocol": "EXPANDED9_SGT_MULTI_SEED_V1_1",
        "status": "PASS",
        "created_at_utc": utcnow(),
        "seeds": args.seeds,
        "seed_count": len(args.seeds),
        "dream4_assets_fixed": True,
        "private_truth_fixed": True,
        "synthetic_external_fixed": True,
        "frozen_policy_fixed": True,
        "base6_native_reused": True,
        "base6_methods": BASE6_METHODS,
        "seed_varied_methods": NEW3_METHODS,
        "outer_seed_policy": {
            "dagma": "experiment_seed + condition*100000",
            "grnformer": "experiment_seed as formal base_seed",
            "regdiffusion": (
                "experiment_seed as formal base_seed; existing subtype/"
                "bootstrap/deletion offsets preserved"
            ),
        },
        "interpretation": (
            "9-method framework multi-seed robustness with frozen historical "
            "Base6 Native evidence and seed-varying DAGMA/GRNFormer/RegDiffusion."
        ),
        "not_claimed": (
            "Independent outer-seed retraining of every historical Base6 method."
        ),
    }
    write_json(manifest, tmp / "preflight_manifest.json")

    print("[PASS] Multi-seed preflight")
    print("[PREPARED INPUTS]", PREPARED)
    print(report.to_string(index=False))
    print(
        "[INTERPRETATION] 9-method framework robustness; "
        "Base6 frozen, New3 outer seeds varied."
    )


def run_seed(args, seed: int):
    assert_seed(seed)
    ensure_base_assets()
    paths = stage_paths(seed)
    paths["root"].mkdir(parents=True, exist_ok=True)

    if completed(seed) and args.resume:
        print(f"[SKIP] seed={seed} already PASS")
        return

    driver_manifest = paths["root"] / "seed_run_manifest.json"
    write_json(
        {
            "protocol": "EXPANDED9_SGT_MULTI_SEED_V1_1",
            "seed": seed,
            "status": "RUNNING",
            "started_at_utc": utcnow(),
            "base6_native_reused": True,
            "seed_varied_methods": NEW3_METHODS,
            "truth_access_before_112I": False,
        },
        driver_manifest,
    )

    # 1) New3 formal Native Audit, seed-specific.
    patched_112d = paths["protocol"] / f"112D_seed_{seed}.py"
    patch_112d_for_seed(seed, patched_112d)

    common_112d = [
        "--prepared-dir", str(PREPARED),
        "--out-dir", str(paths["new3"]),
    ]

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(args.dagma_threads)
    env["MKL_NUM_THREADS"] = str(args.dagma_threads)
    env["OPENBLAS_NUM_THREADS"] = str(args.dagma_threads)
    env["NUMEXPR_NUM_THREADS"] = str(args.dagma_threads)
    env["VECLIB_MAXIMUM_THREADS"] = str(args.dagma_threads)

    run_cmd(
        [sys.executable, str(patched_112d), "preflight", *common_112d],
        paths["logs"] / "01_112D_preflight.log",
        env=env,
    )
    run_cmd(
        [
            sys.executable, str(patched_112d), "dagma",
            *common_112d,
            "--resume",
            "--dagma-threads", str(args.dagma_threads),
        ],
        paths["logs"] / "02_112D_dagma.log",
        env=env,
    )
    run_cmd(
        [
            sys.executable, str(patched_112d), "grnformer",
            *common_112d,
            "--resume",
            "--cuda-visible-devices", str(args.cuda_visible_devices),
        ],
        paths["logs"] / "03_112D_grnformer.log",
        env=env,
    )
    run_cmd(
        [
            sys.executable, str(patched_112d), "regdiffusion",
            *common_112d,
            "--resume",
            "--regdiffusion-device", str(args.regdiffusion_device),
            "--regdiffusion-base-seed", str(seed),
        ],
        paths["logs"] / "04_112D_regdiffusion.log",
        env=env,
    )
    run_cmd(
        [sys.executable, str(patched_112d), "validate", *common_112d],
        paths["logs"] / "05_112D_validate.log",
        env=env,
    )

    # 2) 9-method Native Registry.
    e_common = [
        "--base6-native-dir", str(BASE6_NATIVE),
        "--new3-native-dir", str(paths["new3"]),
        "--genes-npy", str(GENES_NPY),
        "--out-dir", str(paths["registry"]),
    ]
    for idx, command in enumerate(["preflight", "build", "validate"], start=1):
        run_cmd(
            [sys.executable, str(S112E), command, *e_common],
            paths["logs"] / f"1{idx}_112E_{command}.log",
            env=env,
        )

    registry_file = (
        paths["registry"] / "unified_native_edges_expanded9_v1_0.parquet"
    )
    registry_manifest = paths["registry"] / "run_manifest.json"

    # 3) Graph Context, seed-specific output paths.
    f_common = [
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
    for idx, command in enumerate(["preflight", "run", "validate"], start=1):
        run_cmd(
            [sys.executable, str(S112F), command, *f_common],
            paths["logs"] / f"2{idx}_112F_{command}.log",
            env=env,
        )

    context_validation = (
        paths["context_cache"] / "expanded10_context_validation.json"
    )
    counts = read_context_counts(context_validation)

    # 4) Synthetic external evidence.
    # Patch only the dynamic per-seed row-count contract.
    patched_112g = paths["protocol"] / f"112G_seed_{seed}.py"
    replace_dict_assignment(
        S112G,
        patched_112g,
        "EXPECTED_CONTEXT_COUNTS",
        counts,
    )

    g_common = [
        "--context",
        str(paths["context"] / "context_audited_edges.parquet"),
        "--context-validation", str(context_validation),
        "--external", str(EXTERNAL),
        "--out-dir", str(paths["external"]),
    ]
    for idx, command in enumerate(["preflight", "run", "validate"], start=1):
        run_cmd(
            [sys.executable, str(patched_112g), command, *g_common],
            paths["logs"] / f"3{idx}_112G_{command}.log",
            env=env,
        )

    # 5) Exact Frozen Policy-v2.
    patched_112h = paths["protocol"] / f"112H_seed_{seed}.py"
    replace_dict_assignment(
        S112H,
        patched_112h,
        "EXPECTED_COUNTS",
        counts,
    )

    h_common = [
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
    for idx, command in enumerate(["preflight", "run", "validate"], start=1):
        run_cmd(
            [sys.executable, str(patched_112h), command, *h_common],
            paths["logs"] / f"4{idx}_112H_{command}.log",
            env=env,
        )

    # 6) Strict holdout truth evaluation.
    # Truth first opens here for each seed.
    patched_112i = paths["protocol"] / f"112I_seed_{seed}.py"
    replace_dict_assignment(
        S112I,
        patched_112i,
        "EXPECTED_FINAL_COUNTS",
        counts,
    )

    i_common = [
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
    for idx, command in enumerate(["preflight", "run", "validate"], start=1):
        run_cmd(
            [sys.executable, str(patched_112i), command, *i_common],
            paths["logs"] / f"5{idx}_112I_{command}.log",
            env=env,
        )

    validation = json.loads(
        (paths["truth_eval"] / "validation.json").read_text(encoding="utf-8")
    )
    if validation.get("status") != "PASS":
        raise RuntimeError(
            f"Seed {seed}: final 112I validation did not PASS."
        )

    write_json(
        {
            "protocol": "EXPANDED9_SGT_MULTI_SEED_V1_1",
            "seed": seed,
            "status": "PASS",
            "completed_at_utc": utcnow(),
            "base6_native_reused": True,
            "seed_varied_methods": NEW3_METHODS,
            "candidate_counts_by_condition": counts,
            "truth_evaluation": str(paths["truth_eval"]),
        },
        driver_manifest,
    )
    print(f"[PASS] seed={seed} complete")


def validate_all(args):
    rows = []
    for seed in args.seeds:
        assert_seed(seed)
        p = stage_paths(seed)["truth_eval"] / "validation.json"
        status = "MISSING"
        if p.exists():
            try:
                status = json.loads(
                    p.read_text(encoding="utf-8")
                ).get("status", "UNKNOWN")
            except Exception:
                status = "UNREADABLE"
        rows.append({"seed": seed, "status": status})

    df = pd.DataFrame(rows)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(SUMMARY_DIR / "seed_validation_matrix.csv", index=False)
    print(df.to_string(index=False))

    if not df["status"].eq("PASS").all():
        raise RuntimeError("Not all requested multi-seed runs are PASS.")
    print(f"[PASS] all {len(args.seeds)} seeds validated")


def aggregate(args):
    validate_all(args)

    seed_rows = []
    per_condition_rows = []

    for seed in args.seeds:
        out = stage_paths(seed)["truth_eval"]
        macro = pd.read_csv(out / "holdout_macro_mean_sd.csv")
        per = pd.read_csv(out / "holdout_metrics_by_condition.csv")

        m = macro.set_index("metric")
        row = {"seed": seed}
        for metric in KEY_METRICS:
            if metric not in m.index:
                raise RuntimeError(
                    f"Seed {seed}: missing macro metric {metric}"
                )
            row[metric] = float(m.loc[metric, "macro_mean"])
        seed_rows.append(row)

        per.insert(0, "seed", seed)
        per_condition_rows.append(per)

    seed_df = pd.DataFrame(seed_rows)
    per_all = pd.concat(per_condition_rows, ignore_index=True)

    summary_rows = []
    table_row = {}
    for metric in KEY_METRICS:
        vals = pd.to_numeric(seed_df[metric], errors="raise")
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
            table_row[DISPLAY[metric]] = f"{mean:.2f} ± {sd:.2f}×"
        else:
            table_row[DISPLAY[metric]] = (
                f"{100.0 * mean:.2f} ± {100.0 * sd:.2f}%"
            )

    summary_df = pd.DataFrame(summary_rows)
    display_df = pd.DataFrame([table_row])

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    seed_df.to_csv(
        SUMMARY_DIR / "seed_level_macro_metrics.csv",
        index=False,
    )
    per_all.to_csv(
        SUMMARY_DIR / "all_seed_condition_metrics.csv",
        index=False,
    )
    summary_df.to_csv(
        SUMMARY_DIR / "multiseed_mean_sd.csv",
        index=False,
    )
    display_df.to_csv(
        SUMMARY_DIR / "multiseed_table.csv",
        index=False,
    )

    lines = [
        "# Expanded9 DREAM4 SGT — Five-Seed Robustness",
        "",
        f"- Seeds: `{', '.join(map(str, args.seeds))}`",
        f"- Seed count: **{len(args.seeds)}**",
        "- DREAM4 data/truth: **fixed across seeds**",
        "- Historical Base6 Native evidence: **fixed/reused across seeds**",
        "- Seed-varying methods: **DAGMA, GRNFormer, RegDiffusion**",
        "- Graph Context / synthetic external evidence / Frozen Policy-v2 / "
        "holdout evaluator: **identical protocol across seeds**",
        "",
        "## Seed-level macro metrics",
        "",
        seed_df.to_markdown(index=False),
        "",
        "## Cross-seed mean ± sample SD",
        "",
        display_df.to_markdown(index=False),
        "",
        "## Reporting boundary",
        "",
        (
            "This is a 9-method framework multi-seed robustness experiment "
            "with the historical Base6 Native evidence frozen and New3 outer "
            "seeds varied. It should not be described as independent five-seed "
            "retraining of every historical Base6 model."
        ),
        "",
        (
            "For every seed, each metric is first macro-averaged over formal "
            "holdout conditions 1–4 using the frozen historical Step-58 "
            "definition. The values above are then mean ± sample SD across the "
            "five outer experiment seeds."
        ),
        "",
    ]
    (SUMMARY_DIR / "summary.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    write_json(
        {
            "protocol": "EXPANDED9_SGT_MULTI_SEED_V1_1",
            "status": "PASS",
            "created_at_utc": utcnow(),
            "seeds": args.seeds,
            "seed_count": len(args.seeds),
            "base6_native_reused": True,
            "seed_varied_methods": NEW3_METHODS,
            "key_metrics": KEY_METRICS,
            "summary_dir": str(SUMMARY_DIR),
        },
        SUMMARY_DIR / "run_manifest.json",
    )

    print("[PASS] multi-seed aggregation")
    print(display_df.to_string(index=False))
    print("[SUMMARY]", SUMMARY_DIR / "summary.md")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "command",
        choices=[
            "preflight",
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
        help="Required for run-seed.",
    )
    ap.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=SEEDS,
    )
    ap.add_argument(
        "--resume",
        action="store_true",
    )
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
    return ap.parse_args()


def main():
    args = parse_args()

    if args.command == "preflight":
        preflight(args)

    elif args.command == "run-seed":
        if args.seed is None:
            raise ValueError("--seed is required for run-seed")
        run_seed(args, args.seed)

    elif args.command == "run-all":
        for seed in args.seeds:
            run_seed(args, seed)

    elif args.command == "validate":
        validate_all(args)

    elif args.command == "aggregate":
        aggregate(args)

    elif args.command == "all":
        preflight(args)
        for seed in args.seeds:
            run_seed(args, seed)
        validate_all(args)
        aggregate(args)


if __name__ == "__main__":
    main()
