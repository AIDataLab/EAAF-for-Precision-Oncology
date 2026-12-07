#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from fei_common_v1 import (
    ROOT, FEI_ROOT, METHODS4, RATIOS, SEEDS, SUBTYPES,
    read_json, run_dir, write_json,
)

HERE = Path(__file__).resolve().parent
PLAN_VALIDATOR = HERE / "validate_frozen_expanded4_fei_plan.py"
NATIVE = HERE / "expanded4_fei_native.py"
REGISTRY = HERE / "build_expanded10_fei_native_registry.py"
FULL = HERE / "pure_expanded10_full_audit_and_fei_eval.py"
FORMAL_AGGREGATE = HERE / "aggregate_expanded10_fei_formal.py"


def run(cmd: list[str], label: str):
    print(f"\n[RUN] {label}\n  {' '.join(cmd)}", flush=True)
    t0 = time.time()
    cp = subprocess.run(cmd)
    if cp.returncode != 0:
        raise RuntimeError(f"{label} failed returncode={cp.returncode}")
    print(f"[PASS] {label} elapsed={time.time()-t0:.1f}s", flush=True)


def formal_native_complete(rd: Path, method: str) -> bool:
    val = rd / "01_native_audit" / method / "validation_report.json"
    man = rd / "01_native_audit" / method / "run_manifest.json"
    aud = rd / "01_native_audit" / method / "audited_edges.parquet"
    if not (val.is_file() and man.is_file() and aud.is_file()):
        return False
    try:
        return (
            read_json(val).get("status") == "PASSED"
            and read_json(man).get("mode") == "formal"
            and read_json(man).get("protocol_id") == "EXPANDED4_FEI_NATIVE_REWRITE_V1_1"
        )
    except Exception:
        return False


def registry_complete(rd: Path) -> bool:
    p = rd / "02_native_registry_expanded10/registry_validation.json"
    return p.is_file() and read_json(p).get("status") == "PASSED"


def framework_complete(rd: Path) -> bool:
    p = rd / "evaluation/expanded10_full_framework/full_framework_stability_metrics.json"
    return p.is_file() and read_json(p).get("status") == "PASSED"


def cmd_validate_plan(args):
    selectors = []
    for field in ("ratios", "seeds", "subtypes"):
        values = getattr(args, field, None)
        if values:
            selectors.extend(["--" + field, *map(str, values)])
    run(
        [
            sys.executable, str(PLAN_VALIDATOR),
            "--fei-root", str(args.fei_root),
            "--out-dir", str(args.fei_root / "_framework_validity_qc/10_expanded4_frozen_plan_revalidation_v1"),
            *selectors,
        ],
        "validate frozen Expanded4 plan",
    )


def cmd_baseline(args):
    run(
        [sys.executable, str(FULL), "baseline", "--resume"],
        "pure Expanded10 clean audit baseline",
    )


def cmd_smoke(args):
    rd = run_dir(args.fei_root, args.ratio, args.seed, args.subtype)
    print(f"[SMOKE RUN DIR] {rd}")
    for method in args.methods:
        env = None
        cmd = [
            sys.executable, str(NATIVE),
            "--method", method,
            "--ratio", str(args.ratio),
            "--seed", str(args.seed),
            "--subtype", str(args.subtype),
            "--mode", "smoke",
            "--device", args.device,
            "--cuda-index", str(args.cuda_index),
        ]
        run(cmd, f"smoke {method}")


def cmd_native(args):
    # Method -> seed -> subtype -> ratio maximizes ratio-invariant rebuild reuse.
    failures = []
    for method in args.methods:
        for seed in args.seeds:
            for subtype in args.subtypes:
                for ratio in args.ratios:
                    rd = run_dir(args.fei_root, ratio, seed, subtype)
                    if args.resume and formal_native_complete(rd, method):
                        print(
                            f"[SKIP] formal native {method} "
                            f"ratio={ratio} seed={seed} subtype={subtype}",
                            flush=True,
                        )
                        continue
                    cmd = [
                        sys.executable, str(NATIVE),
                        "--method", method,
                        "--ratio", str(ratio),
                        "--seed", str(seed),
                        "--subtype", str(subtype),
                        "--mode", "formal",
                        "--device", args.device,
                        "--cuda-index", str(args.cuda_index),
                    ]
                    try:
                        run(
                            cmd,
                            f"formal native {method} ratio={ratio} "
                            f"seed={seed} subtype={subtype}",
                        )
                    except Exception as exc:
                        failures.append({
                            "method": method, "ratio": ratio,
                            "seed": seed, "subtype": subtype,
                            "error": str(exc),
                        })
                        if not args.continue_on_error:
                            raise
    if failures:
        out = args.fei_root / "_framework_validity_qc/11_rewrite_native_failures_v1.json"
        write_json({"failures": failures}, out)
        raise RuntimeError(f"Native batch had {len(failures)} failures; {out}")


def cmd_complete(args):
    failures = []
    for ratio in args.ratios:
        for seed in args.seeds:
            for subtype in args.subtypes:
                rd = run_dir(args.fei_root, ratio, seed, subtype)
                if not all(formal_native_complete(rd, m) for m in METHODS4):
                    msg = f"New4 formal Native incomplete: {rd}"
                    if args.continue_on_error:
                        failures.append({"run": str(rd), "stage": "native", "error": msg})
                        continue
                    raise RuntimeError(msg)

                try:
                    if not (args.resume and registry_complete(rd)):
                        run(
                            [
                                sys.executable, str(REGISTRY),
                                "--ratio", str(ratio),
                                "--seed", str(seed),
                                "--subtype", str(subtype),
                                "--fei-root", str(args.fei_root),
                            ],
                            f"10-method registry ratio={ratio} seed={seed} subtype={subtype}",
                        )
                    else:
                        print(f"[SKIP] registry {rd.name}")

                    if not (args.resume and framework_complete(rd)):
                        run(
                            [
                                sys.executable, str(FULL), "fei",
                                "--ratio", str(ratio),
                                "--seed", str(seed),
                                "--subtype", str(subtype),
                                "--fei-root", str(args.fei_root),
                                "--resume",
                            ],
                            f"full audit+eval ratio={ratio} seed={seed} subtype={subtype}",
                        )
                    else:
                        print(f"[SKIP] full framework {rd.name}")
                except Exception as exc:
                    failures.append({
                        "run": str(rd), "ratio": ratio, "seed": seed,
                        "subtype": subtype, "error": str(exc),
                    })
                    if not args.continue_on_error:
                        raise

    if failures:
        out = args.fei_root / "_framework_validity_qc/12_rewrite_completion_failures_v1.json"
        write_json({"failures": failures}, out)
        raise RuntimeError(f"Completion batch had {len(failures)} failures; {out}")


def cmd_aggregate(args):
    """Run the formal FEI aggregation.

    Statistical unit = random seed.  For each ratio x seed, all requested
    subtypes are aggregated first; ratio-level mean±SD is then computed over
    seed-level values.  Primary-mechanism promotion is included.
    """
    cmd = [
        sys.executable, str(FORMAL_AGGREGATE),
        "--fei-root", str(args.fei_root),
        "--ratios", *[str(x) for x in args.ratios],
        "--seeds", *[str(x) for x in args.seeds],
        "--subtypes", *[str(x) for x in args.subtypes],
    ]
    run(cmd, "formal Expanded10 FEI aggregate")

def add_matrix_args(p):
    p.add_argument("--fei-root", type=Path, default=FEI_ROOT)
    p.add_argument("--ratios", nargs="+", type=float, default=list(RATIOS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--subtypes", nargs="+", type=int, default=list(SUBTYPES))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--continue-on-error", action="store_true")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate-plan")
    p.add_argument("--fei-root", type=Path, default=FEI_ROOT)
    p.add_argument("--ratios", nargs="+", type=float)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--subtypes", nargs="+", type=int)

    sub.add_parser("baseline")

    p = sub.add_parser("smoke")
    p.add_argument("--fei-root", type=Path, default=FEI_ROOT)
    p.add_argument("--ratio", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=20260729)
    p.add_argument("--subtype", type=int, default=0)
    p.add_argument("--methods", nargs="+", choices=METHODS4, default=list(METHODS4))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cuda-index", default="0")

    p = sub.add_parser("native")
    add_matrix_args(p)
    p.add_argument("--methods", nargs="+", choices=METHODS4, default=list(METHODS4))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cuda-index", default="0")

    p = sub.add_parser("complete")
    add_matrix_args(p)

    p = sub.add_parser(
        "aggregate",
        help="formal FEI aggregation: aggregate subtypes within seed, then mean±SD across seeds"
    )
    add_matrix_args(p)

    p = sub.add_parser("all")
    add_matrix_args(p)
    p.add_argument("--methods", nargs="+", choices=METHODS4, default=list(METHODS4))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cuda-index", default="0")

    args = ap.parse_args()

    if args.command == "validate-plan":
        cmd_validate_plan(args)
    elif args.command == "baseline":
        cmd_baseline(args)
    elif args.command == "smoke":
        cmd_smoke(args)
    elif args.command == "native":
        cmd_native(args)
    elif args.command == "complete":
        cmd_complete(args)
    elif args.command == "aggregate":
        cmd_aggregate(args)
    else:
        cmd_validate_plan(args)
        cmd_baseline(args)
        cmd_native(args)
        cmd_complete(args)
        cmd_aggregate(args)


if __name__ == "__main__":
    main()
