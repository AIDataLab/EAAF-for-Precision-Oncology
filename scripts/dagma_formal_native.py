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

import pandas as pd

ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
EXPANDED = ROOT / "runs/BRCA_results_expanded_v1"

DEFAULT_RUNNER = ROOT / "scripts/dagma_native_audit.py"
DEFAULT_EXPRESSION = ROOT / "network_inputs/BRCA/tree_grn/BRCA_expression_102_sample_by_gene.csv"
DEFAULT_LABELS = ROOT / "network_inputs/BRCA/tree_grn/BRCA_sample_labels.csv"
DEFAULT_STEP75_CONFIG = EXPANDED / "01_dagma_registration_preflight_v1_0/dagma_formal_config_v1_0.json"
DEFAULT_OUTPUT_DIR = EXPANDED / "02_dagma_formal_native_v1_0"

SUBTYPES = [0, 1, 2, 3, 4]
EXPECTED_FILES = ["summary.md", "audited_edges.parquet", "run_manifest.json"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--runner", type=Path, default=DEFAULT_RUNNER)
    p.add_argument("--expression", type=Path, default=DEFAULT_EXPRESSION)
    p.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    p.add_argument("--step75-config", type=Path, default=DEFAULT_STEP75_CONFIG)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_gene(x):
    return str(x).strip().upper()


def skeleton_key(a, b):
    a, b = norm_gene(a), norm_gene(b)
    return f"{a}--{b}" if a <= b else f"{b}--{a}"


def load_gene_universe(expression_csv):
    x = pd.read_csv(expression_csv, nrows=2)
    cols = list(x.columns)
    if "sample_id" in cols:
        genes = [c for c in cols if c != "sample_id"]
    elif len(cols) == 103:
        genes = cols[1:]
    elif len(cols) == 102:
        genes = cols
    else:
        raise RuntimeError(f"无法解析 102 个基因列，当前列数={len(cols)}")
    genes = [norm_gene(g) for g in genes]
    if len(genes) != 102 or len(set(genes)) != 102:
        raise RuntimeError("表达矩阵基因集合不是唯一的 102 个基因。")
    return set(genes)


def resolve_gene_cols(df):
    for a, b in [
        ("gene_a", "gene_b"),
        ("source_gene", "target_gene"),
        ("regulator", "target"),
    ]:
        if a in df.columns and b in df.columns:
            return a, b
    raise KeyError("audited_edges.parquet 中找不到基因端点列。")


def three_files_complete(subdir):
    return all((subdir / f).exists() for f in EXPECTED_FILES)


def build_command(args, cfg, subtype, publish_dir):
    m = cfg["model"]
    a = cfg["formal_native_audit"]
    return [
        sys.executable, str(args.runner),
        "--root", str(args.root),
        "--dataset", str(cfg["dataset"]),
        "--expression_csv", str(args.expression),
        "--labels_csv", str(args.labels),
        "--subtype", str(subtype),
        "--publish_dir", str(publish_dir),
        "--lambda1", str(m["lambda1"]),
        "--w_threshold", str(m["w_threshold"]),
        "--T", str(m["T"]),
        "--mu_init", str(m["mu_init"]),
        "--mu_factor", str(m["mu_factor"]),
        "--warm_iter", str(m["warm_iter"]),
        "--max_iter", str(m["max_iter"]),
        "--lr", str(m["lr"]),
        "--checkpoint", str(m["checkpoint"]),
        "--num_bootstrap", str(a["bootstrap_repeats"]),
        "--num_delete_repeats", str(a["delete_repeats"]),
        "--delete_fraction", str(a["delete_fraction"]),
        "--variance_tol", str(m["variance_tol"]),
        "--min_success_rate", str(a["min_success_rate"]),
        "--small_subtype_threshold", str(a["small_subtype_threshold"]),
        "--seed", str(a["random_seed"]),
        "--preview_rows", "30",
    ]


def inspect_subtype(subtype, subdir, genes):
    result = {
        "subtype": subtype,
        "three_file_complete": three_files_complete(subdir),
    }
    if not result["three_file_complete"]:
        result.update({
            "audited_rows": 0,
            "unique_directed_edges": 0,
            "unique_in_universe_skeletons": 0,
            "out_of_universe_rows": None,
            "capacity_pass": False,
            "status_counts_json": "{}",
        })
        return result

    df = pd.read_parquet(subdir / "audited_edges.parquet").copy()
    a_col, b_col = resolve_gene_cols(df)
    df["_a"] = df[a_col].map(norm_gene)
    df["_b"] = df[b_col].map(norm_gene)
    df["_skeleton"] = [skeleton_key(a, b) for a, b in zip(df["_a"], df["_b"])]
    in_u = df["_a"].isin(genes) & df["_b"].isin(genes)

    status_counts = {}
    if "native_status" in df.columns:
        status_counts = {
            str(k): int(v)
            for k, v in df["native_status"].fillna("MISSING").astype(str).value_counts().to_dict().items()
        }

    result.update({
        "audited_rows": int(len(df)),
        "unique_directed_edges": int(df[["_a", "_b"]].drop_duplicates().shape[0]),
        "unique_in_universe_skeletons": int(df.loc[in_u, "_skeleton"].nunique()),
        "out_of_universe_rows": int((~in_u).sum()),
        "capacity_pass": bool(df.loc[in_u, "_skeleton"].nunique() >= 30),
        "status_counts_json": json.dumps(status_counts, ensure_ascii=False, sort_keys=True),
    })
    return result


def main():
    args = parse_args()
    for p in [args.runner, args.expression, args.labels, args.step75_config]:
        if not p.exists():
            raise FileNotFoundError(p)

    cfg = json.loads(args.step75_config.read_text(encoding="utf-8"))
    if cfg.get("config_version") != "DAGMA_FORMAL_BRCA_V1_0":
        raise RuntimeError("Step75 DAGMA 正式配置版本不符合预期。")

    genes = load_gene_universe(args.expression)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "NUMEXPR_NUM_THREADS": "4",
        "VECLIB_MAXIMUM_THREADS": "4",
    })

    execution_rows = []

    for subtype in SUBTYPES:
        subdir = out_dir / f"subtype_{subtype}"
        logs_dir = out_dir / "_logs"
        logs_dir.mkdir(parents=True, exist_ok=True)

        if args.resume and three_files_complete(subdir):
            execution_rows.append({
                "subtype": subtype,
                "executed": False,
                "returncode": 0,
                "log_path": str(subdir / "step76_runner.log"),
            })
            continue

        # publish_dir must be empty/non-existent because the DAGMA runner
        # explicitly refuses to overwrite an existing non-empty directory.
        if subdir.exists() and any(subdir.iterdir()):
            raise RuntimeError(
                f"发现未完成但非空的发布目录：{subdir}\n"
                "请先检查其中内容。若仅为上一次包装脚本产生的 step76_runner.log，"
                "删除该失败目录后重新运行。"
            )

        cmd = build_command(args, cfg, subtype, subdir)
        log_path = logs_dir / f"subtype_{subtype}.log"

        print(f"[RUN] subtype {subtype}")
        with log_path.open("w", encoding="utf-8") as log:
            log.write("COMMAND:\n" + " ".join(cmd) + "\n\n")
            log.flush()
            proc = subprocess.run(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=str(args.root),
                env=env,
                check=False,
            )

        execution_rows.append({
            "subtype": subtype,
            "executed": True,
            "returncode": int(proc.returncode),
            "log_path": str(log_path),
        })

    execution_df = pd.DataFrame(execution_rows)
    execution_df.to_csv(out_dir / "dagma_formal_execution_status_v1_0.csv", index=False)

    qc_rows = [
        inspect_subtype(s, out_dir / f"subtype_{s}", genes)
        for s in SUBTYPES
    ]
    qc_df = pd.DataFrame(qc_rows)
    qc_df.to_csv(out_dir / "dagma_formal_candidate_capacity_qc_v1_0.csv", index=False)

    all_returncodes_ok = bool((execution_df["returncode"] == 0).all())
    all_three_files = bool(qc_df["three_file_complete"].all())
    all_capacity = bool(qc_df["capacity_pass"].all())
    all_in_universe = bool(
        (pd.to_numeric(qc_df["out_of_universe_rows"], errors="coerce").fillna(1) == 0).all()
    )
    formal_pass = all_returncodes_ok and all_three_files and all_capacity and all_in_universe

    summary_table = qc_df[
        [
            "subtype",
            "three_file_complete",
            "audited_rows",
            "unique_directed_edges",
            "unique_in_universe_skeletons",
            "out_of_universe_rows",
            "capacity_pass",
            "status_counts_json",
        ]
    ]

    summary = f"""# Step 76 — DAGMA 五亚型正式原生审计与候选容量检查

## 正式配置

- DagmaLinear
- L2
- lambda1 = {cfg['model']['lambda1']}
- 边权阈值 = {cfg['model']['w_threshold']}
- Bootstrap = {cfg['formal_native_audit']['bootstrap_repeats']} 次
- 样本删除重建 = {cfg['formal_native_audit']['delete_repeats']} 次
- 删除比例 = {cfg['formal_native_audit']['delete_fraction']}
- seed = {cfg['formal_native_audit']['random_seed']}
- 基因范围 = 102
- 每亚型至少需要 30 个唯一无向骨架关系

## 五亚型结果

{summary_table.to_markdown(index=False)}

## 汇总判断

- 五个亚型运行成功：**{'是' if all_returncodes_ok else '否'}**
- 三文件全部完整：**{'是' if all_three_files else '否'}**
- 所有边均在 102 基因范围：**{'是' if all_in_universe else '否'}**
- 五个亚型均满足 Top-30 候选容量：**{'是' if all_capacity else '否'}**

## 最终结论

**STEP76_FORMAL_NATIVE_PASS = {'YES' if formal_pass else 'NO'}**

若为 YES，下一步进入：
DAGMA Top-30 冻结 → 接入 Reference Evidence Map → 已有知识恢复 / 度匹配随机对照 / N1。
"""
    (out_dir / "dagma_formal_native_summary_v1_0.md").write_text(summary, encoding="utf-8")

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "step": 76,
        "version": "DAGMA_FORMAL_NATIVE_V1_0",
        "formal_native_pass": formal_pass,
        "all_returncodes_ok": all_returncodes_ok,
        "all_three_files_complete": all_three_files,
        "all_in_universe": all_in_universe,
        "all_candidate_capacity_pass": all_capacity,
        "step75_config_sha256": sha256_file(args.step75_config),
        "runner_sha256": sha256_file(args.runner),
    }
    (out_dir / "step76_manifest_v1_0.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print()
    if formal_pass:
        print("[PASS] STEP 76 — DAGMA 五亚型正式原生审计完成")
    else:
        print("[NOT PASS] STEP 76 — 请检查失败亚型或候选容量")
    print("摘要：", out_dir / "dagma_formal_native_summary_v1_0.md")


if __name__ == "__main__":
    main()
