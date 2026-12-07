#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate the already-frozen Expanded4 FEI plan without regenerating it.\n\nThe expected injected count intentionally reproduces the exact 109L frozen\nplanning rule, including Python round-half-to-even behavior.\n"""
from __future__ import annotations
import argparse, math
from pathlib import Path
import pandas as pd

from fei_common_v1 import (
    FEI_ROOT, METHODS4, RATIOS, SEEDS, SUBTYPES,
    identity_series, run_dir, write_json,
)

def expected_n(k: int, ratio: float) -> int:
    """
    Reproduce the EXACT frozen Expanded4 planning rule from 109L:

        n_injected = int(round(k * ratio / 100.0))
        n_injected = max(1, n_injected)

    Important:
    Python round() uses round-half-to-even. Therefore for GRNFormer
    subtype-0, k=305 and ratio=10%:

        round(30.5) == 30

    This validator must validate the already-frozen plan; it must not silently
    impose a different half-up rounding convention.
    """
    return max(1, int(round(k * float(ratio) / 100.0)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fei-root", type=Path, default=FEI_ROOT)
    ap.add_argument("--ratios", nargs="+", type=float, choices=RATIOS, default=RATIOS)
    ap.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    ap.add_argument("--subtypes", nargs="+", type=int, choices=SUBTYPES, default=SUBTYPES)
    ap.add_argument(
        "--out-dir", type=Path,
        default=None,
    )
    args = ap.parse_args()
    rows, errors = [], []

    for ratio in args.ratios:
        for seed in args.seeds:
            for subtype in args.subtypes:
                rd = run_dir(args.fei_root, ratio, seed, subtype)
                if not rd.is_dir():
                    errors.append(f"Missing run dir: {rd}")
                    continue
                for method in METHODS4:
                    bp = rd / "candidate_tables_blind" / f"{method}.parquet"
                    lp = rd / "candidate_tables_labeled" / f"{method}.parquet"
                    if not bp.is_file() or not lp.is_file():
                        errors.append(f"Missing plan table: {method} {rd}")
                        continue
                    blind = pd.read_parquet(bp)
                    lab = pd.read_parquet(lp)
                    local = []
                    if len(blind) != len(lab):
                        local.append("blind/labeled row mismatch")
                    if "is_injected" not in lab.columns:
                        local.append("labeled table missing is_injected")
                    else:
                        obs = int(lab["is_injected"].astype(bool).sum())
                        exp = expected_n(len(lab), ratio)
                        if obs != exp:
                            local.append(f"injected={obs}, expected={exp}")
                    leak = sorted(
                        set(blind.columns)
                        & {
                            "is_injected", "injection_id", "injection_type",
                            "replaced_baseline_identity", "replaced_edge_key",
                            "replaced_skeleton_edge_key",
                        }
                    )
                    if leak:
                        local.append("labels leaked into blind: " + ",".join(leak))
                    try:
                        bi = identity_series(blind, method)
                        li = identity_series(lab, method)
                        if bi.duplicated().any() or li.duplicated().any():
                            local.append("duplicate candidate identities")
                        if set(bi) != set(li):
                            local.append("blind/labeled identity mismatch")
                    except Exception as exc:
                        local.append(f"identity error: {type(exc).__name__}: {exc}")

                    rows.append({
                        "ratio": ratio, "seed": seed, "subtype": subtype,
                        "method": method, "candidate_count": len(lab),
                        "injected_count": (
                            int(lab["is_injected"].astype(bool).sum())
                            if "is_injected" in lab.columns else None
                        ),
                        "status": "PASS" if not local else "FAIL",
                        "errors": "; ".join(local),
                        "blind": str(bp), "labeled": str(lp),
                    })
                    errors.extend(f"{rd.name}/{method}: {e}" for e in local)

    out = (
        args.out_dir
        or args.fei_root / "_framework_validity_qc/10_expanded4_frozen_plan_revalidation_v1"
    ).resolve()
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "frozen_plan_revalidation.csv", index=False)
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "injection_count_rule": "max(1, int(round(candidate_count * ratio_pct / 100.0)))",
        "rounding_semantics": "Python round-half-to-even; frozen 109L semantics",
        "expected_units": len(METHODS4) * len(args.ratios) * len(args.seeds) * len(args.subtypes),
        "checked_units": int(len(df)),
        "passed_units": int((df["status"] == "PASS").sum()) if not df.empty else 0,
        "errors": errors,
    }
    write_json(payload, out / "validation.json")
    (out / "summary.md").write_text(
        "# Expanded4 Frozen FEI Plan Revalidation\n\n"
        f"- Status: **{payload['status']}**\n"
        f"- Checked: **{payload['checked_units']}**\n"
        f"- Passed: **{payload['passed_units']}**\n"
        "- Plan regenerated: **No**\n- Injection-count rule: `max(1, int(round(k * ratio_pct / 100.0)))`\n- Rounding: Python round-half-to-even, matching frozen 109L\n"
        "- Base6 files modified: **No**\n",
        encoding="utf-8",
    )
    print(payload)
    print("[OUTPUT]", out)
    if errors:
        raise RuntimeError(f"Frozen plan revalidation failed with {len(errors)} errors.")

if __name__ == "__main__":
    main()
