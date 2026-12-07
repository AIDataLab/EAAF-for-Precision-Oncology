#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROTOCOL = "MULTICANCER_RULE_BASED_MECHANISM_CLASSIFICATION_V1_0"

ROOT0 = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")

STEP300_DIR0 = (
    ROOT0
    / "runs"
    / "multicancer_mechanism"
    / "300_audit_core_module_discovery_v1_1"
)
STEP320_DIR0 = (
    ROOT0
    / "runs"
    / "multicancer_mechanism"
    / "320_same_size_random_controls_v1_1"
)
STEP330_DIR0 = (
    ROOT0
    / "runs"
    / "multicancer_mechanism"
    / "330_reactome_enrichment_v1_0"
)
OUT0 = (
    ROOT0
    / "runs"
    / "multicancer_mechanism"
    / "340_rule_based_mechanism_classification_v1_0"
)

DATASETS = ["GBM", "LGG", "OV"]
EXPECTED_SUBTYPES = {
    "GBM": [0, 1, 2, 3, 4],
    "LGG": [0, 1, 2],
    "OV": [0, 1, 2, 3],
}
EXPECTED_MODULE_COUNT = 58
RANDOM_P_THRESHOLD = 0.05
REACTOME_FDR_THRESHOLD = 0.05

BOTH = "BOTH_RANDOM_CONTROLS_SUPPORTED"
ONE = "ONE_RANDOM_CONTROL_SUPPORTED"
NONE = "RANDOM_CONTROLS_NOT_SUPPORTED"

PRIORITY = "PRIORITY_SUBTYPE_MECHANISM_CANDIDATE"
UNRESOLVED = "SUBTYPE_SPECIFIC_SIGNAL_PATHWAY_UNRESOLVED"
EXPLORATORY_MECH = "EXPLORATORY_SUBTYPE_MECHANISM_CANDIDATE"
EXPLORATORY_SIGNAL = "EXPLORATORY_SUBTYPE_SIGNAL"
PATHWAY_CONTEXT = "PATHWAY_CONTEXT_ONLY"

MECHANISM_CANDIDATE_CLASSES = {
    PRIORITY,
    UNRESOLVED,
    EXPLORATORY_MECH,
    EXPLORATORY_SIGNAL,
}

CLASS_RANK = {
    PRIORITY: 1,
    EXPLORATORY_MECH: 2,
    UNRESOLVED: 3,
    EXPLORATORY_SIGNAL: 4,
    PATHWAY_CONTEXT: 5,
    "": 6,
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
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


def load_manifest(path: Path, expected_protocol: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    m = json.loads(path.read_text(encoding="utf-8"))
    if m.get("status") != "PASS":
        raise RuntimeError(
            f"{path}: upstream status is not PASS: {m.get('status')}"
        )
    if m.get("protocol") != expected_protocol:
        raise RuntimeError(
            f"{path}: protocol mismatch; "
            f"expected={expected_protocol}, observed={m.get('protocol')}"
        )
    return m


def as_bool_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False).astype(bool)
    return (
        s.fillna(False)
        .map(
            lambda x: str(x).strip().lower()
            in {"1", "true", "t", "yes", "y"}
        )
        .astype(bool)
    )


def archive_existing(outdir: Path) -> Path | None:
    if not outdir.exists() or not any(outdir.iterdir()):
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dst = (
        outdir.parent
        / "_340_previous_outputs"
        / f"{outdir.name}_{stamp}"
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(outdir), str(dst))
    return dst


def classify(random_class: str, pathway_supported: bool) -> str:
    rc = str(random_class)
    ps = bool(pathway_supported)

    if rc == BOTH and ps:
        return PRIORITY
    if rc == BOTH and not ps:
        return UNRESOLVED
    if rc == ONE and ps:
        return EXPLORATORY_MECH
    if rc == ONE and not ps:
        return EXPLORATORY_SIGNAL
    if rc == NONE and ps:
        return PATHWAY_CONTEXT
    if rc == NONE and not ps:
        # Deliberately no invented biological class.
        return ""

    raise RuntimeError(
        f"Unknown random-control support class: {random_class!r}"
    )


def evidence_state(random_class: str, pathway_supported: bool) -> str:
    rc = str(random_class)
    ps = bool(pathway_supported)

    if rc == BOTH:
        r = "BOTH_RANDOM"
    elif rc == ONE:
        r = "ONE_RANDOM"
    elif rc == NONE:
        r = "NO_RANDOM"
    else:
        raise RuntimeError(f"Unknown random class: {rc}")

    return f"{r}__{'PATHWAY' if ps else 'NO_PATHWAY'}"


def rule_contract_self_test() -> pd.DataFrame:
    cases = [
        (BOTH, True, PRIORITY, True),
        (BOTH, False, UNRESOLVED, True),
        (ONE, True, EXPLORATORY_MECH, True),
        (ONE, False, EXPLORATORY_SIGNAL, True),
        (NONE, True, PATHWAY_CONTEXT, False),
        (NONE, False, "", False),
    ]

    rows = []
    for random_class, pathway_supported, expected_class, expected_candidate in cases:
        observed = classify(
            random_class,
            pathway_supported,
        )
        observed_candidate = observed in MECHANISM_CANDIDATE_CLASSES
        passed = (
            observed == expected_class
            and observed_candidate == expected_candidate
        )
        rows.append({
            "random_control_support_class": random_class,
            "pathway_supported": pathway_supported,
            "expected_interpretation_class": expected_class,
            "observed_interpretation_class": observed,
            "expected_mechanism_candidate": expected_candidate,
            "observed_mechanism_candidate": observed_candidate,
            "passed": passed,
        })

    out = pd.DataFrame(rows)
    if not out["passed"].all():
        raise RuntimeError("Frozen rule-contract self-test failed")
    return out


def brca_rule_anchor_regression() -> dict[str, Any]:
    """
    Regression anchors from the frozen BRCA five-subtype mechanism report.

    These anchors test the classification contract only; they do not rerun
    BRCA module discovery, random controls or Reactome enrichment.
    """
    anchors = [
        {
            "module_instance_id": "S0:A-M05",
            "p_d": 0.033966,
            "p_auc": 0.044955,
            "pathway_supported": True,
            "expected": PRIORITY,
        },
        {
            "module_instance_id": "S0:A-M04",
            "p_d": 0.023976,
            "p_auc": 0.023976,
            "pathway_supported": True,
            "expected": PRIORITY,
        },
        {
            "module_instance_id": "S3:A-M02",
            "p_d": 0.043956,
            "p_auc": 0.0679321,
            "pathway_supported": True,
            "expected": EXPLORATORY_MECH,
        },
        {
            "module_instance_id": "S4:A-M06",
            "p_d": 0.012987,
            "p_auc": 0.011988,
            "pathway_supported": False,
            "expected": UNRESOLVED,
        },
        {
            "module_instance_id": "S4:A-M07",
            "p_d": 0.032967,
            "p_auc": 0.192807,
            "pathway_supported": False,
            "expected": EXPLORATORY_SIGNAL,
        },
    ]

    rows = []
    all_pass = True

    for a in anchors:
        d_ok = a["p_d"] <= RANDOM_P_THRESHOLD
        auc_ok = a["p_auc"] <= RANDOM_P_THRESHOLD

        if d_ok and auc_ok:
            rc = BOTH
        elif d_ok or auc_ok:
            rc = ONE
        else:
            rc = NONE

        observed = classify(
            rc,
            a["pathway_supported"],
        )
        passed = observed == a["expected"]
        all_pass = all_pass and passed

        rows.append({
            **a,
            "derived_random_control_support_class": rc,
            "observed": observed,
            "passed": passed,
        })

    result = {
        "status": "PASS" if all_pass else "FAIL",
        "passed": bool(all_pass),
        "random_p_threshold": RANDOM_P_THRESHOLD,
        "reactome_fdr_threshold": REACTOME_FDR_THRESHOLD,
        "anchors": rows,
        "scope": (
            "Classification-rule regression against the five frozen BRCA "
            "mechanism-candidate anchor examples."
        ),
    }

    if not all_pass:
        raise RuntimeError(
            "BRCA frozen mechanism classification anchor regression failed"
        )

    return result


def verify_join_identity(
    merged: pd.DataFrame,
) -> None:
    checks = [
        ("dataset_320", "dataset_330"),
        ("subtype_320", "subtype_330"),
        ("module_id_320", "module_id_330"),
        ("gene_count_320", "gene_count_330"),
    ]

    for a, b in checks:
        if a not in merged.columns or b not in merged.columns:
            continue

        if "subtype" in a or "gene_count" in a:
            x = pd.to_numeric(merged[a], errors="coerce")
            y = pd.to_numeric(merged[b], errors="coerce")
            ok = (
                (x == y)
                | (x.isna() & y.isna())
            )
        else:
            x = merged[a].fillna("").astype(str)
            y = merged[b].fillna("").astype(str)
            ok = x.eq(y)

        if not bool(ok.all()):
            bad = merged.loc[
                ~ok,
                ["module_instance_id", a, b],
            ].head(20)
            raise RuntimeError(
                f"Step320/Step330 join identity mismatch: {a} vs {b}\n"
                + bad.to_string(index=False)
            )


def make_dataset_summary(
    ds: str,
    all_rows: pd.DataFrame,
) -> str:
    counts = (
        all_rows["interpretation_class_display"]
        .value_counts(dropna=False)
        .rename_axis("interpretation_class")
        .reset_index(name="module_count")
    )

    candidates = all_rows[
        all_rows["mechanism_candidate"]
    ].copy()

    show = [
        "module_instance_id",
        "module_id",
        "gene_count",
        "cohen_d",
        "auc_separability",
        "empirical_p_abs_cohen_d",
        "empirical_p_auc_separability",
        "effect_direction",
        "best_significant_pathway",
        "best_significant_fdr_bh",
        "interpretation_class",
        "module_size_flag",
    ]
    show = [c for c in show if c in candidates.columns]

    lines = [
        f"# {ds} rule-based mechanism classification",
        "",
        f"- Protocol: `{PROTOCOL}`",
        f"- Modules evaluated: **{len(all_rows)}**",
        f"- Mechanism candidates: **{len(candidates)}**",
        f"- Pathway-context-only modules: **{int((all_rows['interpretation_class'] == PATHWAY_CONTEXT).sum())}**",
        "",
        "## Class distribution",
        "",
        counts.to_markdown(index=False),
        "",
        "## Mechanism candidates",
        "",
    ]

    if candidates.empty:
        lines.append(
            "No module met a frozen BRCA mechanism-candidate rule."
        )
    else:
        lines.append(
            candidates[show].to_markdown(index=False)
        )

    lines += [
        "",
        "## Claim boundary",
        "",
        (
            "These are rule-based subtype-associated mechanism candidates, "
            "not experimentally established causal mechanisms. "
            "`PATHWAY_CONTEXT_ONLY` is not a subtype-mechanism candidate. "
            "Modules with no random-control support and no significant "
            "Reactome pathway are retained without an interpretation class."
        ),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--root",
        type=Path,
        default=ROOT0,
    )
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=DATASETS,
        choices=DATASETS,
    )
    ap.add_argument(
        "--step300-dir",
        type=Path,
        default=STEP300_DIR0,
    )
    ap.add_argument(
        "--step320-dir",
        type=Path,
        default=STEP320_DIR0,
    )
    ap.add_argument(
        "--step330-dir",
        type=Path,
        default=STEP330_DIR0,
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=OUT0,
    )
    ap.add_argument(
        "--archive-incompatible",
        action="store_true",
    )

    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    step300_dir = args.step300_dir.expanduser().resolve()
    step320_dir = args.step320_dir.expanduser().resolve()
    step330_dir = args.step330_dir.expanduser().resolve()
    outdir = args.output_dir.expanduser().resolve()

    if outdir.exists() and any(outdir.iterdir()):
        if not args.archive_incompatible:
            raise RuntimeError(
                f"Output directory is non-empty: {outdir}. "
                "Use --archive-incompatible."
            )
        print("[ARCHIVE]", archive_existing(outdir))

    outdir.mkdir(parents=True, exist_ok=True)

    step300 = load_manifest(
        step300_dir / "run_manifest.json",
        "MULTICANCER_AUDIT_CORE_MODULE_DISCOVERY_V1_1",
    )
    step320 = load_manifest(
        step320_dir / "run_manifest.json",
        "MULTICANCER_SAME_SIZE_RANDOM_CONTROLS_V1_1",
    )
    step330 = load_manifest(
        step330_dir / "run_manifest.json",
        "MULTICANCER_REACTOME_ENRICHMENT_V1_0",
    )

    for name, manifest in [
        ("Step300", step300),
        ("Step320", step320),
        ("Step330", step330),
    ]:
        # Defensive generic status check already happened in load_manifest.
        if manifest.get("status") != "PASS":
            raise RuntimeError(f"{name} not PASS")

    if int(step300.get("module_count_total", -1)) != EXPECTED_MODULE_COUNT:
        raise RuntimeError("Step300 module count drift")
    if int(step320.get("counts", {}).get("modules", -1)) != EXPECTED_MODULE_COUNT:
        raise RuntimeError("Step320 module count drift")
    if int(step330.get("counts", {}).get("modules", -1)) != EXPECTED_MODULE_COUNT:
        raise RuntimeError("Step330 module count drift")

    if step320.get(
        "scientific_firewall", {}
    ).get("step300_module_boundaries_modified") is not False:
        raise RuntimeError("Step320 module boundary firewall failed")

    if step330.get(
        "scientific_firewall", {}
    ).get("step300_module_boundaries_modified") is not False:
        raise RuntimeError("Step330 module boundary firewall failed")

    if step330.get(
        "scientific_firewall", {}
    ).get("step320_used_to_select_modules") is not False:
        raise RuntimeError(
            "Step330 used Step320 to select pathway-tested modules"
        )

    rule_test = rule_contract_self_test()
    rule_test.to_csv(
        outdir / "06_rule_contract_self_test.csv",
        index=False,
    )

    brca_anchor = brca_rule_anchor_regression()
    write_json(
        brca_anchor,
        outdir / "07_brca_rule_anchor_regression.json",
    )

    random_path = (
        step320_dir
        / "01_module_random_control_results_all.csv"
    )
    reactome_path = (
        step330_dir
        / "02_module_reactome_summary.csv"
    )

    if not random_path.is_file():
        raise FileNotFoundError(random_path)
    if not reactome_path.is_file():
        raise FileNotFoundError(reactome_path)

    random_df = pd.read_csv(random_path)
    pathway_df = pd.read_csv(reactome_path)

    if len(random_df) != EXPECTED_MODULE_COUNT:
        raise RuntimeError(
            f"Step320 module rows={len(random_df)}"
        )
    if len(pathway_df) != EXPECTED_MODULE_COUNT:
        raise RuntimeError(
            f"Step330 module rows={len(pathway_df)}"
        )

    for label, df in [
        ("Step320", random_df),
        ("Step330", pathway_df),
    ]:
        if "module_instance_id" not in df.columns:
            raise RuntimeError(
                f"{label} missing module_instance_id"
            )
        if df["module_instance_id"].duplicated().any():
            raise RuntimeError(
                f"{label} duplicate module_instance_id"
            )

    if set(random_df["module_instance_id"]) != set(
        pathway_df["module_instance_id"]
    ):
        only_random = sorted(
            set(random_df["module_instance_id"])
            - set(pathway_df["module_instance_id"])
        )
        only_pathway = sorted(
            set(pathway_df["module_instance_id"])
            - set(random_df["module_instance_id"])
        )
        raise RuntimeError(
            "Step320/Step330 module identity sets differ.\n"
            f"Only Step320={only_random[:20]}\n"
            f"Only Step330={only_pathway[:20]}"
        )

    merged = random_df.merge(
        pathway_df,
        on="module_instance_id",
        how="inner",
        validate="one_to_one",
        suffixes=("_320", "_330"),
    )

    verify_join_identity(merged)

    # Canonical identity/context is inherited from Step320; Step330 contributes
    # pathway evidence only.
    rename_320 = {}
    for c in [
        "dataset",
        "subtype",
        "module_id",
        "module_priority_rank",
        "gene_count",
        "genes",
    ]:
        c320 = f"{c}_320"
        if c320 in merged.columns:
            rename_320[c320] = c

    merged = merged.rename(columns=rename_320)

    # Drop duplicated Step330 context copies after identity validation.
    for c in [
        "dataset_330",
        "subtype_330",
        "module_id_330",
        "module_priority_rank_330",
        "gene_count_330",
        "genes_330",
    ]:
        if c in merged.columns:
            merged = merged.drop(columns=[c])

    required_random = [
        "random_control_support_class",
        "empirical_p_abs_cohen_d",
        "empirical_p_auc_separability",
        "cohen_d",
        "auc_separability",
    ]
    missing_random = [
        c for c in required_random if c not in merged.columns
    ]
    if missing_random:
        raise RuntimeError(
            f"Joined table missing Step320 evidence: {missing_random}"
        )

    if "pathway_supported" not in merged.columns:
        raise RuntimeError(
            "Joined table missing Step330 pathway_supported"
        )

    merged["pathway_supported"] = as_bool_series(
        merged["pathway_supported"]
    )

    # Recompute random support from empirical p-values as an integrity check.
    p_d = pd.to_numeric(
        merged["empirical_p_abs_cohen_d"],
        errors="coerce",
    )
    p_auc = pd.to_numeric(
        merged["empirical_p_auc_separability"],
        errors="coerce",
    )

    d_ok = p_d <= RANDOM_P_THRESHOLD
    auc_ok = p_auc <= RANDOM_P_THRESHOLD

    derived_random = np.select(
        [
            d_ok & auc_ok,
            d_ok ^ auc_ok,
            (~d_ok) & (~auc_ok),
        ],
        [BOTH, ONE, NONE],
        default="INVALID",
    )

    if not (
        pd.Series(derived_random, index=merged.index)
        .astype(str)
        .eq(
            merged[
                "random_control_support_class"
            ].astype(str)
        )
        .all()
    ):
        bad = merged.loc[
            ~pd.Series(
                derived_random,
                index=merged.index,
            )
            .astype(str)
            .eq(
                merged[
                    "random_control_support_class"
                ].astype(str)
            ),
            [
                "module_instance_id",
                "empirical_p_abs_cohen_d",
                "empirical_p_auc_separability",
                "random_control_support_class",
            ],
        ].head(20)
        raise RuntimeError(
            "Step320 support class does not match empirical p-values:\n"
            + bad.to_string(index=False)
        )

    # Recompute pathway support from significant FDR as an integrity check.
    if "best_significant_fdr_bh" in merged.columns:
        best_sig = pd.to_numeric(
            merged["best_significant_fdr_bh"],
            errors="coerce",
        )
        derived_pathway = (
            best_sig.notna()
            & (best_sig <= REACTOME_FDR_THRESHOLD)
        )
        if not derived_pathway.eq(
            merged["pathway_supported"]
        ).all():
            bad = merged.loc[
                ~derived_pathway.eq(
                    merged["pathway_supported"]
                ),
                [
                    "module_instance_id",
                    "best_significant_fdr_bh",
                    "pathway_supported",
                ],
            ].head(20)
            raise RuntimeError(
                "Step330 pathway_supported does not match significant FDR:\n"
                + bad.to_string(index=False)
            )

    merged["evidence_state"] = [
        evidence_state(rc, ps)
        for rc, ps in zip(
            merged[
                "random_control_support_class"
            ].astype(str),
            merged[
                "pathway_supported"
            ].astype(bool),
        )
    ]

    merged["interpretation_class"] = [
        classify(rc, ps)
        for rc, ps in zip(
            merged[
                "random_control_support_class"
            ].astype(str),
            merged[
                "pathway_supported"
            ].astype(bool),
        )
    ]

    merged["mechanism_candidate"] = merged[
        "interpretation_class"
    ].isin(
        MECHANISM_CANDIDATE_CLASSES
    )

    merged["pathway_context_only"] = merged[
        "interpretation_class"
    ].eq(
        PATHWAY_CONTEXT
    )

    merged["module_size_flag"] = np.where(
        pd.to_numeric(
            merged["gene_count"],
            errors="raise",
        ) < 5,
        "SMALL_MODULE_LT5_GENES",
        "STANDARD_SIZE",
    )

    merged["interpretation_class_display"] = (
        merged["interpretation_class"]
        .replace("", "NO_PROMOTED_INTERPRETATION_CLASS")
    )

    merged["class_rank"] = merged[
        "interpretation_class"
    ].map(CLASS_RANK).astype(int)

    # A mechanism pathway label is only assigned from significant pathways.
    if "best_significant_pathway" not in merged.columns:
        merged["best_significant_pathway"] = ""
    merged["mechanism_pathway_label"] = np.where(
        merged["pathway_supported"],
        merged["best_significant_pathway"]
        .fillna("")
        .astype(str),
        "NO_SIGNIFICANT_PATHWAY",
    )

    # Candidate ordering is presentation-only, not a scalar evidence score.
    merged = merged.sort_values(
        [
            "dataset",
            "subtype",
            "class_rank",
            "module_priority_rank",
            "module_instance_id",
        ],
        ascending=[
            True,
            True,
            True,
            True,
            True,
        ],
        kind="mergesort",
    ).reset_index(drop=True)

    candidates = merged[
        merged["mechanism_candidate"]
    ].copy()

    pathway_context = merged[
        merged["pathway_context_only"]
    ].copy()

    unpromoted = merged[
        merged["interpretation_class"].eq("")
    ].copy()

    # QC: every module must belong to exactly one of:
    # mechanism candidate / pathway context / no promoted class.
    partition_count = (
        merged["mechanism_candidate"].astype(int)
        + merged["pathway_context_only"].astype(int)
        + merged["interpretation_class"].eq("").astype(int)
    )

    if not partition_count.eq(1).all():
        raise RuntimeError(
            "Step340 interpretation partition is not mutually exclusive/exhaustive"
        )

    join_qc_rows = []
    for ds in args.datasets:
        for subtype in EXPECTED_SUBTYPES[ds]:
            q = merged[
                merged["dataset"].astype(str).eq(ds)
                & pd.to_numeric(
                    merged["subtype"],
                    errors="raise",
                )
                .astype(int)
                .eq(subtype)
            ]
            join_qc_rows.append({
                "dataset": ds,
                "subtype": subtype,
                "module_count": int(len(q)),
                "mechanism_candidate_count": int(
                    q["mechanism_candidate"].sum()
                ),
                "pathway_context_only_count": int(
                    q["pathway_context_only"].sum()
                ),
                "unpromoted_count": int(
                    q["interpretation_class"].eq("").sum()
                ),
                "small_module_lt5_count": int(
                    q["module_size_flag"]
                    .eq("SMALL_MODULE_LT5_GENES")
                    .sum()
                ),
                "status": "PASS",
            })

    join_qc = pd.DataFrame(join_qc_rows)

    if len(merged) != EXPECTED_MODULE_COUNT:
        raise RuntimeError(
            f"Step340 module count drift: {len(merged)}"
        )

    if merged["module_instance_id"].duplicated().any():
        raise RuntimeError(
            "Step340 duplicate module_instance_id"
        )

    # Dataset/subtype summary.
    subtype_rows = []
    for ds in args.datasets:
        for subtype in EXPECTED_SUBTYPES[ds]:
            q = merged[
                merged["dataset"].astype(str).eq(ds)
                & pd.to_numeric(
                    merged["subtype"],
                    errors="raise",
                )
                .astype(int)
                .eq(subtype)
            ]
            subtype_rows.append({
                "dataset": ds,
                "subtype": subtype,
                "module_count": int(len(q)),
                "priority_count": int(
                    q["interpretation_class"].eq(PRIORITY).sum()
                ),
                "exploratory_mechanism_count": int(
                    q["interpretation_class"].eq(EXPLORATORY_MECH).sum()
                ),
                "subtype_signal_pathway_unresolved_count": int(
                    q["interpretation_class"].eq(UNRESOLVED).sum()
                ),
                "exploratory_signal_count": int(
                    q["interpretation_class"].eq(EXPLORATORY_SIGNAL).sum()
                ),
                "mechanism_candidate_count": int(
                    q["mechanism_candidate"].sum()
                ),
                "pathway_context_only_count": int(
                    q["interpretation_class"].eq(PATHWAY_CONTEXT).sum()
                ),
                "no_promoted_class_count": int(
                    q["interpretation_class"].eq("").sum()
                ),
                "small_module_candidate_count": int(
                    (
                        q["mechanism_candidate"]
                        & q["module_size_flag"].eq(
                            "SMALL_MODULE_LT5_GENES"
                        )
                    ).sum()
                ),
            })

    subtype_summary = pd.DataFrame(subtype_rows)

    # Write global outputs.
    join_qc.to_csv(
        outdir / "00_join_qc.csv",
        index=False,
    )
    merged.to_csv(
        outdir / "01_module_evidence_integration_all.csv",
        index=False,
    )
    candidates.to_csv(
        outdir / "02_mechanism_candidates.csv",
        index=False,
    )
    pathway_context.to_csv(
        outdir / "03_pathway_context_only.csv",
        index=False,
    )
    unpromoted.to_csv(
        outdir / "04_unpromoted_modules.csv",
        index=False,
    )
    subtype_summary.to_csv(
        outdir / "05_subtype_mechanism_summary.csv",
        index=False,
    )

    # Dataset-specific outputs.
    for ds in args.datasets:
        dsdir = outdir / ds
        dsdir.mkdir(parents=True, exist_ok=True)

        q = merged[
            merged["dataset"].astype(str).eq(ds)
        ].copy()
        q_candidates = q[
            q["mechanism_candidate"]
        ].copy()
        q_context = q[
            q["pathway_context_only"]
        ].copy()

        q.to_csv(
            dsdir / "all_module_evidence_states.csv",
            index=False,
        )
        q_candidates.to_csv(
            dsdir / "mechanism_candidates.csv",
            index=False,
        )
        q_context.to_csv(
            dsdir / "pathway_context_only.csv",
            index=False,
        )
        (dsdir / "summary.md").write_text(
            make_dataset_summary(
                ds,
                q,
            ),
            encoding="utf-8",
        )

    class_counts = (
        merged[
            "interpretation_class_display"
        ]
        .value_counts()
        .to_dict()
    )

    candidate_count = int(
        merged["mechanism_candidate"].sum()
    )
    context_count = int(
        merged["pathway_context_only"].sum()
    )
    unpromoted_count = int(
        merged["interpretation_class"].eq("").sum()
    )

    summary_lines = [
        "# Step340 Multi-Cancer Rule-Based Mechanism Candidate Classification v1.0",
        "",
        "- Status: **PASS**",
        f"- Datasets: **{', '.join(args.datasets)}**",
        f"- Frozen modules integrated: **{len(merged)}**",
        f"- Mechanism candidates: **{candidate_count}**",
        f"- Pathway-context-only modules: **{context_count}**",
        f"- Modules with no promoted interpretation class: **{unpromoted_count}**",
        "- Module boundaries modified: **False**",
        "- New scalar evidence score created: **False**",
        "- N1/N1-CF read: **False**",
        "",
        "## Frozen rule contract",
        "",
        "| Random-control evidence | Significant Reactome pathway | Interpretation |",
        "|---|---|---|",
        f"| BOTH | yes | `{PRIORITY}` |",
        f"| BOTH | no | `{UNRESOLVED}` |",
        f"| ONE | yes | `{EXPLORATORY_MECH}` |",
        f"| ONE | no | `{EXPLORATORY_SIGNAL}` |",
        f"| NONE | yes | `{PATHWAY_CONTEXT}` |",
        "| NONE | no | no promoted interpretation class |",
        "",
        "## Global class counts",
        "",
    ]

    for k in [
        PRIORITY,
        EXPLORATORY_MECH,
        UNRESOLVED,
        EXPLORATORY_SIGNAL,
        PATHWAY_CONTEXT,
        "NO_PROMOTED_INTERPRETATION_CLASS",
    ]:
        summary_lines.append(
            f"- {k}: **{int(class_counts.get(k, 0))}**"
        )

    summary_lines += [
        "",
        "## Subtype-level summary",
        "",
        subtype_summary.to_markdown(index=False),
        "",
        "## Interpretation boundary",
        "",
        (
            "`PRIORITY_SUBTYPE_MECHANISM_CANDIDATE` is an evidence-supported "
            "subtype-associated mechanism candidate, not a proven causal mechanism. "
            "`EXPLORATORY_SUBTYPE_MECHANISM_CANDIDATE` remains exploratory. "
            "`SUBTYPE_SPECIFIC_SIGNAL_PATHWAY_UNRESOLVED` must not be assigned a "
            "pathway mechanism without further evidence. `PATHWAY_CONTEXT_ONLY` "
            "is pathway coherence without sufficient random-control support for "
            "subtype specificity."
        ),
        "",
        "## Next step",
        "",
        (
            "Use the frozen Step340 mechanism candidates for cross-subtype/pathway "
            "atlas construction and representative-candidate selection. N1/N1-CF "
            "may only be added later as post-hoc computational annotation."
        ),
        "",
    ]

    (outdir / "summary.md").write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    global_manifest = {
        "protocol": PROTOCOL,
        "created_at_utc": utc_now(),
        "status": "PASS",
        "datasets": list(args.datasets),
        "thresholds": {
            "random_empirical_p": RANDOM_P_THRESHOLD,
            "reactome_fdr_bh": REACTOME_FDR_THRESHOLD,
            "small_module_gene_count_lt": 5,
        },
        "upstream": {
            "step300_path": str(step300_dir),
            "step300_manifest_sha256": sha256(
                step300_dir / "run_manifest.json"
            ),
            "step320_path": str(step320_dir),
            "step320_manifest_sha256": sha256(
                step320_dir / "run_manifest.json"
            ),
            "step330_path": str(step330_dir),
            "step330_manifest_sha256": sha256(
                step330_dir / "run_manifest.json"
            ),
        },
        "rule_contract": {
            "BOTH+PATHWAY": PRIORITY,
            "BOTH+NO_PATHWAY": UNRESOLVED,
            "ONE+PATHWAY": EXPLORATORY_MECH,
            "ONE+NO_PATHWAY": EXPLORATORY_SIGNAL,
            "NONE+PATHWAY": PATHWAY_CONTEXT,
            "NONE+NO_PATHWAY": None,
        },
        "brca_rule_anchor_regression": brca_anchor,
        "counts": {
            "modules": int(len(merged)),
            "mechanism_candidates": candidate_count,
            "pathway_context_only": context_count,
            "no_promoted_class": unpromoted_count,
            "class_counts": {
                str(k): int(v)
                for k, v in class_counts.items()
            },
        },
        "scientific_firewall": {
            "step300_module_boundaries_modified": False,
            "step320_values_modified": False,
            "step330_values_modified": False,
            "new_scalar_evidence_score_created": False,
            "n1_n1cf_read": False,
            "benchmark_reference_map_read": False,
            "fei_read": False,
            "synthetic_truth_read": False,
            "literature_read": False,
        },
        "interpretation_boundary": (
            "Mechanism classes are rule-based combinations of frozen expression "
            "random-control support and frozen Reactome context. They support "
            "subtype-associated hypotheses, not experimental or causal truth."
        ),
        "next_step": (
            "STEP350_CROSS_SUBTYPE_PATHWAY_ATLAS_AND_REPRESENTATIVE_SELECTION"
        ),
    }

    write_json(
        global_manifest,
        outdir / "run_manifest.json",
    )

    print("=" * 110)
    print("[STEP340] PASS")
    print(f"[MODULES] {len(merged)}")
    print(f"[MECHANISM CANDIDATES] {candidate_count}")
    print(f"[PATHWAY CONTEXT ONLY] {context_count}")
    print(f"[NO PROMOTED CLASS] {unpromoted_count}")
    print(
        f"[BRCA RULE ANCHOR REGRESSION] {brca_anchor['status']}"
    )
    print(f"[OUTPUT] {outdir}")
    print("=" * 110)


if __name__ == "__main__":
    main()
