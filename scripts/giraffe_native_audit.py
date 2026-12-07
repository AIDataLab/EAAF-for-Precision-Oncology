from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import numpy as np
import pandas as pd


PROTOCOL_ID = "BRCA_GIRAFFE_NATIVE_AUDIT_V1_1"
METHOD = "giraffe"
FAMILY = "biologically_informed_matrix_factorization"

SUBTYPES = [0, 1, 2, 3, 4]
BASE_SEED = 2024

# Frozen formal GIRAFFE parameters from Step103.
MAX_ITER = 2000
MIN_ITER = 200
LR = 1e-5
L1 = 0.0

# Native audit perturbation protocol.
BOOTSTRAP_REPEATS = 30
DELETE_REPEATS = 20
DELETE_FRACTION = 0.20
TOP_K = 300
MIN_SUCCESS_RATE = 0.80
SMALL_SUBTYPE_THRESHOLD = 30

# Method-specific native reliability thresholds.
HIGH_BOOT = 0.70
HIGH_DELETE = 0.80
HIGH_SIGN = 0.70
HIGH_DIRECTION = 0.70

INTERMEDIATE_BOOT = 0.50
INTERMEDIATE_DELETE = 0.60
INTERMEDIATE_SIGN = 0.50
INTERMEDIATE_DIRECTION = 0.50


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pkgver(name: str):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def read_expression(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if str(df.columns[0]).strip().lower() in {
        "sample", "sample_id", "sampleid", "id", "index", "unnamed: 0"
    }:
        df = df.iloc[:, 1:]
    df = df.apply(pd.to_numeric, errors="raise")
    df.columns = [str(c).strip().upper() for c in df.columns]
    if df.shape != (638, 102):
        raise AssertionError(f"Frozen expression shape mismatch: {df.shape}")
    return df


def read_labels(path: Path) -> np.ndarray:
    df = pd.read_csv(path)
    preferred = [
        c for c in df.columns
        if str(c).strip().lower() in {"label", "labels", "subtype", "class", "y"}
    ]
    c = preferred[0] if preferred else df.columns[-1]
    y = pd.to_numeric(df[c], errors="raise").astype(int).to_numpy()
    expected = {0: 119, 1: 54, 2: 320, 3: 124, 4: 21}
    got = {int(s): int(np.sum(y == s)) for s in sorted(np.unique(y))}
    if got != expected:
        raise AssertionError(f"Frozen subtype counts mismatch: {got}")
    return y


def read_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = [str(x).strip().upper() for x in df.index]
    df.columns = [str(x).strip().upper() for x in df.columns]
    return df.apply(pd.to_numeric, errors="raise")


def fit_giraffe(Giraffe, X, motif, ppi, seed):
    model = Giraffe(
        expression=X,
        prior=motif,
        ppi=ppi,
        l1=L1,
        max_iter=MAX_ITER,
        min_iter=MIN_ITER,
        lr=LR,
        lam=None,
        balance_fn=None,
        save_computation=False,
        seed=seed,
    )
    R = np.asarray(model.get_regulation(), dtype=float)
    TFA = np.asarray(model.get_tfa(), dtype=float)
    if not np.isfinite(R).all() or not np.isfinite(TFA).all():
        raise FloatingPointError("Non-finite GIRAFFE output.")
    return R, TFA


def skeleton_table(R, genes, tfs, motif):
    rows = []
    for gi, target in enumerate(genes):
        for ti, source in enumerate(tfs):
            if source == target:
                continue
            w = float(R[gi, ti])
            lo, hi = sorted((source, target))
            rows.append(
                {
                    "source": source,
                    "target": target,
                    "gene_a": lo,
                    "gene_b": hi,
                    "skeleton_key": f"{lo}--{hi}",
                    "weight": w,
                    "abs_weight": abs(w),
                    "sign": int(np.sign(w)),
                    "direct_motif_prior_support": bool(motif[gi, ti] != 0),
                }
            )
    d = pd.DataFrame(rows)
    d = d.sort_values(
        ["skeleton_key", "abs_weight", "source", "target"],
        ascending=[True, False, True, True],
    )
    s = d.drop_duplicates("skeleton_key", keep="first").copy()
    s = s.sort_values(
        ["abs_weight", "skeleton_key"],
        ascending=[False, True],
    ).reset_index(drop=True)
    s["candidate_rank"] = np.arange(1, len(s) + 1)
    s["in_topk"] = s["candidate_rank"] <= TOP_K
    return s


def rebuild_record(table: pd.DataFrame):
    return {
        r.skeleton_key: {
            "in_topk": bool(r.in_topk),
            "source": str(r.source),
            "target": str(r.target),
            "sign": int(r.sign),
            "weight": float(r.weight),
            "abs_weight": float(r.abs_weight),
            "rank": int(r.candidate_rank),
        }
        for r in table.itertuples(index=False)
    }


def normalize_formal_topk_schema(base: pd.DataFrame, subtype: int) -> pd.DataFrame:
    """
    Normalize Step103 candidate column names to the Step104 registry schema.

    Step103 v1.0 writes unordered endpoints as:
        gene_low, gene_high

    Step104 originally expected:
        gene_a, gene_b

    This function makes the mapping explicit before any expensive rebuilds.
    Scientific values/ranking are unchanged.
    """
    base = base.copy()

    if "gene_a" not in base.columns or "gene_b" not in base.columns:
        if "gene_low" in base.columns and "gene_high" in base.columns:
            base["gene_a"] = base["gene_low"].astype(str)
            base["gene_b"] = base["gene_high"].astype(str)
        elif "skeleton_key" in base.columns:
            split = base["skeleton_key"].astype(str).str.split("--", n=1, expand=True)
            if split.shape[1] != 2:
                raise ValueError(
                    f"subtype {subtype}: cannot derive gene_a/gene_b from skeleton_key"
                )
            base["gene_a"] = split[0]
            base["gene_b"] = split[1]
        else:
            raise ValueError(
                f"subtype {subtype}: formal Top-K has neither "
                "gene_a/gene_b nor gene_low/gene_high nor usable skeleton_key"
            )

    required = [
        "gene_a", "gene_b", "source", "target", "skeleton_key",
        "candidate_rank", "weight", "sign", "direct_motif_prior_support",
    ]
    missing = [c for c in required if c not in base.columns]
    if missing:
        raise ValueError(
            f"subtype {subtype}: formal Top-K missing required columns: {missing}; "
            f"available={list(base.columns)}"
        )

    # Canonical unordered endpoint consistency check.
    expected = base.apply(
        lambda r: "--".join(sorted((str(r["gene_a"]), str(r["gene_b"])))),
        axis=1,
    )
    bad = expected != base["skeleton_key"].astype(str)
    if bad.any():
        examples = base.loc[bad, ["gene_a", "gene_b", "skeleton_key"]].head(5)
        raise ValueError(
            f"subtype {subtype}: inconsistent endpoint/skeleton schema. "
            f"Examples: {examples.to_dict(orient='records')}"
        )

    return base


def safe_mean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else np.nan


def safe_median(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.median(xs)) if xs else np.nan


def classify_native(boot, dele, signc, dirc, subtype_ok):
    if not subtype_ok:
        return "AUDIT_FAILED"

    vals = [boot, dele, signc, dirc]
    if any(not np.isfinite(x) for x in vals):
        return "INSUFFICIENT_EVIDENCE"

    if (
        boot >= HIGH_BOOT
        and dele >= HIGH_DELETE
        and signc >= HIGH_SIGN
        and dirc >= HIGH_DIRECTION
    ):
        return "HIGH_NATIVE_RELIABILITY"

    if (
        boot >= INTERMEDIATE_BOOT
        and dele >= INTERMEDIATE_DELETE
        and signc >= INTERMEDIATE_SIGN
        and dirc >= INTERMEDIATE_DIRECTION
    ):
        return "INTERMEDIATE_NATIVE_RELIABILITY"

    return "LOW_NATIVE_RELIABILITY"


def warning_flags(boot, signc, direct_prior):
    flags = []
    if np.isfinite(boot) and boot < 0.50:
        flags.append("NATIVE_UNSTABLE")
    if np.isfinite(signc) and signc < 0.70:
        flags.append("SIGN_UNSTABLE")
    if direct_prior:
        flags.append("DIRECT_EXTERNAL_MOTIF_PRIOR")
    return ";".join(flags)


def main():
    ap = argparse.ArgumentParser(description="Formal GIRAFFE Native Audit v1.0")
    ap.add_argument(
        "--giraffe_repo",
        type=Path,
        default=Path("/data/WJR/gesubnet_agent/external/giraffe"),
    )
    ap.add_argument(
        "--expression_csv",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/network_inputs/"
            "BRCA/tree_grn/BRCA_expression_102_sample_by_gene.csv"
        ),
    )
    ap.add_argument(
        "--labels_csv",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/network_inputs/"
            "BRCA/tree_grn/BRCA_sample_labels.csv"
        ),
    )
    ap.add_argument(
        "--prior_dir",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/24b_giraffe_prior_firewall_gate_v1_3"
        ),
    )
    ap.add_argument(
        "--formal_dir",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/26_giraffe_formal_fullfit_v1_0"
        ),
    )
    ap.add_argument(
        "--out_dir",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/27_giraffe_native_audit_v1_1"
        ),
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Enforce formal three-file publication output.
    for p in args.out_dir.iterdir():
        if p.is_file():
            p.unlink()
        elif p.is_dir():
            import shutil
            shutil.rmtree(p)

    sys.path.insert(0, str(args.giraffe_repo.resolve()))
    from giraffe import Giraffe

    expr = read_expression(args.expression_csv)
    labels = read_labels(args.labels_csv)
    motif_df = read_matrix(args.prior_dir / "giraffe_brca102_motif_prior.csv")
    ppi_df = read_matrix(args.prior_dir / "giraffe_brca102_ppi_prior.csv")

    genes = list(expr.columns)
    motif_df = motif_df.loc[genes]
    tfs = list(motif_df.columns)
    ppi_df = ppi_df.loc[tfs, tfs]
    motif = motif_df.to_numpy(float)
    ppi = ppi_df.to_numpy(float)

    # Preflight all five Step103 candidate files before any expensive rebuild.
    formal_topk = {}
    print("[PREFLIGHT] validating Step103 Top-300 schemas for all subtypes ...", flush=True)
    for subtype in SUBTYPES:
        base_path = args.formal_dir / f"subtype_{subtype}" / "top300_candidates.csv"
        if not base_path.exists():
            raise FileNotFoundError(base_path)
        base = pd.read_csv(base_path)
        if len(base) != TOP_K:
            raise AssertionError(
                f"subtype {subtype}: expected Top{TOP_K}, got {len(base)}"
            )
        base = normalize_formal_topk_schema(base, subtype)
        formal_topk[subtype] = base
        print(
            f"[PREFLIGHT OK] subtype={subtype} rows={len(base)} "
            f"endpoint_schema=gene_a/gene_b",
            flush=True,
        )

    audited_parts = []
    subtype_qc = []
    total_rebuilds = 0
    total_failures = 0
    t_all = time.perf_counter()

    for subtype in SUBTYPES:
        X = expr.loc[labels == subtype, genes].to_numpy(float).T
        n = X.shape[1]
        small = n < SMALL_SUBTYPE_THRESHOLD

        base = formal_topk[subtype].copy()

        print(
            f"[NATIVE] subtype={subtype} n={n} small={small} "
            f"bootstrap={BOOTSTRAP_REPEATS} delete={DELETE_REPEATS}",
            flush=True,
        )

        boot_records = []
        boot_fail = 0
        for b in range(BOOTSTRAP_REPEATS):
            rng = np.random.default_rng(BASE_SEED + subtype * 100000 + b)
            idx = rng.integers(0, n, size=n)
            seed = BASE_SEED + 1000000 + subtype * 10000 + b
            try:
                R, _ = fit_giraffe(
                    Giraffe, X[:, idx], motif.copy(), ppi.copy(), seed
                )
                boot_records.append(
                    rebuild_record(skeleton_table(R, genes, tfs, motif))
                )
            except Exception as e:
                boot_fail += 1
                print(
                    f"[WARN] subtype={subtype} bootstrap={b} "
                    f"{type(e).__name__}: {e}",
                    flush=True,
                )
            if (b + 1) % 10 == 0:
                print(
                    f"[BOOT] subtype={subtype} {b+1}/{BOOTSTRAP_REPEATS} "
                    f"success={len(boot_records)}",
                    flush=True,
                )

        delete_records = []
        delete_fail = 0
        keep_n = max(2, int(round(n * (1.0 - DELETE_FRACTION))))
        for d in range(DELETE_REPEATS):
            rng = np.random.default_rng(
                BASE_SEED + 200000 + subtype * 100000 + d
            )
            idx = np.sort(rng.choice(n, size=keep_n, replace=False))
            seed = BASE_SEED + 2000000 + subtype * 10000 + d
            try:
                R, _ = fit_giraffe(
                    Giraffe, X[:, idx], motif.copy(), ppi.copy(), seed
                )
                delete_records.append(
                    rebuild_record(skeleton_table(R, genes, tfs, motif))
                )
            except Exception as e:
                delete_fail += 1
                print(
                    f"[WARN] subtype={subtype} delete={d} "
                    f"{type(e).__name__}: {e}",
                    flush=True,
                )
            if (d + 1) % 10 == 0:
                print(
                    f"[DELETE] subtype={subtype} {d+1}/{DELETE_REPEATS} "
                    f"success={len(delete_records)}",
                    flush=True,
                )

        boot_success_rate = len(boot_records) / BOOTSTRAP_REPEATS
        delete_success_rate = len(delete_records) / DELETE_REPEATS
        subtype_ok = (
            boot_success_rate >= MIN_SUCCESS_RATE
            and delete_success_rate >= MIN_SUCCESS_RATE
        )

        total_rebuilds += BOOTSTRAP_REPEATS + DELETE_REPEATS
        total_failures += boot_fail + delete_fail

        edge_rows = []
        for r in base.itertuples(index=False):
            key = str(r.skeleton_key)
            base_source = str(r.source)
            base_target = str(r.target)
            base_sign = int(r.sign)
            base_weight = float(r.weight)
            base_abs = abs(base_weight)
            direct_prior = bool(r.direct_motif_prior_support)

            boot_top = []
            del_top = []
            dir_same = []
            sign_same = []
            abs_ratios = []
            rank_values = []

            for rec in boot_records + delete_records:
                rr = rec.get(key)
                if rr is None:
                    continue
                dir_same.append(
                    int(
                        rr["source"] == base_source
                        and rr["target"] == base_target
                    )
                )
                sign_same.append(int(rr["sign"] == base_sign))
                if base_abs > 1e-12:
                    abs_ratios.append(rr["abs_weight"] / base_abs)
                rank_values.append(rr["rank"])

            for rec in boot_records:
                rr = rec.get(key)
                boot_top.append(int(rr is not None and rr["in_topk"]))

            for rec in delete_records:
                rr = rec.get(key)
                del_top.append(int(rr is not None and rr["in_topk"]))

            boot_support = safe_mean(boot_top)
            delete_support = safe_mean(del_top)
            direction_consistency = safe_mean(dir_same)
            sign_consistency = safe_mean(sign_same)

            status = classify_native(
                boot_support,
                delete_support,
                sign_consistency,
                direction_consistency,
                subtype_ok,
            )

            edge_rows.append(
                {
                    "method": METHOD,
                    "method_family": FAMILY,
                    "subtype": subtype,
                    "n_samples": n,
                    "small_subtype": small,
                    "gene_a": str(r.gene_a),
                    "gene_b": str(r.gene_b),
                    "source": base_source,
                    "target": base_target,
                    "skeleton_key": key,
                    "candidate_rank": int(r.candidate_rank),
                    "base_edge_score": base_abs,
                    "base_weight": base_weight,
                    "base_sign": base_sign,
                    "direct_motif_prior_support": direct_prior,
                    "bootstrap_support": boot_support,
                    "sample_deletion_support": delete_support,
                    "direction_consistency": direction_consistency,
                    "sign_consistency": sign_consistency,
                    "rebuild_abs_weight_ratio_median": safe_median(abs_ratios),
                    "rebuild_rank_median": safe_median(rank_values),
                    "bootstrap_success_rate": boot_success_rate,
                    "deletion_success_rate": delete_success_rate,
                    # Schema-compatibility placeholders: these metrics are
                    # intentionally not fabricated for GIRAFFE. A per-edge motif
                    # deletion would quantify external-prior dependence, not the
                    # same semantic object as expression-data necessity.
                    "necessity_score": np.nan,
                    "edge_sufficiency_score": np.nan,
                    "necessity_evidence_status": "NOT_APPLICABLE_METHOD_SPECIFIC",
                    "native_evidence_mode": "EXTERNAL_PRIOR_CONDITIONED_SAMPLE_STABILITY",
                    "native_status": status,
                    "warning_flags": warning_flags(
                        boot_support, sign_consistency, direct_prior
                    ),
                    "information_condition":
                        "target_expression_plus_cisbp_motif_plus_string_physical_ppi",
                    "independent_evidence_eligibility":
                        "CONDITIONAL_EXTERNAL_PRIOR",
                    "graph_context_family_vote_eligibility":
                        "NOT_ELIGIBLE_AS_INDEPENDENT_CF",
                    "prior_context":
                        "DIRECT_MOTIF_SEEDED" if direct_prior else "NOT_DIRECT_MOTIF_SEEDED",
                }
            )

        part = pd.DataFrame(edge_rows)
        audited_parts.append(part)

        counts = part["native_status"].value_counts().to_dict()
        subtype_qc.append(
            {
                "subtype": subtype,
                "n_samples": n,
                "small_subtype": small,
                "bootstrap_success_rate": boot_success_rate,
                "deletion_success_rate": delete_success_rate,
                "subtype_audit_usable": subtype_ok,
                "HIGH_NATIVE_RELIABILITY": int(
                    counts.get("HIGH_NATIVE_RELIABILITY", 0)
                ),
                "INTERMEDIATE_NATIVE_RELIABILITY": int(
                    counts.get("INTERMEDIATE_NATIVE_RELIABILITY", 0)
                ),
                "LOW_NATIVE_RELIABILITY": int(
                    counts.get("LOW_NATIVE_RELIABILITY", 0)
                ),
                "INSUFFICIENT_EVIDENCE": int(
                    counts.get("INSUFFICIENT_EVIDENCE", 0)
                ),
                "AUDIT_FAILED": int(counts.get("AUDIT_FAILED", 0)),
                "direct_motif_prior_fraction": float(
                    part["direct_motif_prior_support"].mean()
                ),
            }
        )

        print(
            f"[DONE subtype] {subtype} statuses={counts} "
            f"boot_success={boot_success_rate:.3f} "
            f"delete_success={delete_success_rate:.3f}",
            flush=True,
        )

    audited = pd.concat(audited_parts, ignore_index=True)

    # Formal output 1/3.
    parquet_path = args.out_dir / "audited_edges.parquet"
    audited.to_parquet(parquet_path, index=False)

    runtime = time.perf_counter() - t_all
    status_counts = audited["native_status"].value_counts().to_dict()

    # Formal output 2/3.
    summary_lines = [
        "# GIRAFFE Native Audit v1.0",
        "",
        f"- Protocol: `{PROTOCOL_ID}`",
        f"- Total audited edges: **{len(audited)}**",
        f"- Subtypes: `{SUBTYPES}`",
        f"- Candidate edges per subtype: **{TOP_K}**",
        f"- Bootstrap rebuilds/subtype: **{BOOTSTRAP_REPEATS}**",
        f"- 20% sample-deletion rebuilds/subtype: **{DELETE_REPEATS}**",
        f"- Total rebuild attempts: **{total_rebuilds}**",
        f"- Total rebuild failures: **{total_failures}**",
        f"- Runtime seconds: **{runtime:.3f}**",
        "",
        "## Status counts",
        "",
    ]
    for k in [
        "HIGH_NATIVE_RELIABILITY",
        "INTERMEDIATE_NATIVE_RELIABILITY",
        "LOW_NATIVE_RELIABILITY",
        "INSUFFICIENT_EVIDENCE",
        "AUDIT_FAILED",
    ]:
        summary_lines.append(f"- {k}: **{int(status_counts.get(k, 0))}**")

    summary_lines += [
        "",
        "## Subtype QC",
        "",
        pd.DataFrame(subtype_qc).to_markdown(index=False),
        "",
        "## Interpretation boundary",
        "",
        (
            "This audit measures method-internal stability under sample "
            "bootstrap and 20% sample deletion while keeping the frozen "
            "CIS-BP motif and STRING PPI priors fixed."
        ),
        "",
        (
            "`HIGH_NATIVE_RELIABILITY` means stable under this GIRAFFE-native "
            "perturbation protocol. It is not a biological-truth label."
        ),
        "",
        (
            "Because the formal Step103 Top-300 edges were strongly aligned "
            "with the external motif prior, direct prior support is carried "
            "through as context and does not count as independent "
            "cross-family evidence."
        ),
        "",
        (
            "Reference BioGRID/Reactome evidence is not read or used in this "
            "Native Audit."
        ),
    ]
    (args.out_dir / "summary.md").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )

    # Formal output 3/3.
    manifest = {
        "protocol_id": PROTOCOL_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": METHOD,
        "method_family": FAMILY,
        "reference_blind": True,
        "reference_evidence_map_read": False,
        "information_condition":
            "target_expression_plus_cisbp_motif_plus_string_physical_ppi",
        "independent_evidence_eligibility": "CONDITIONAL_EXTERNAL_PRIOR",
        "graph_context_family_vote_eligibility":
            "NOT_ELIGIBLE_AS_INDEPENDENT_CF",
        "formal_fit_parameters": {
            "max_iter": MAX_ITER,
            "min_iter": MIN_ITER,
            "lr": LR,
            "l1": L1,
            "lam": None,
            "balance_fn": None,
            "save_computation": False,
        },
        "implementation_revision": {
            "revision": "V1_1",
            "reason": (
                "Schema-only bugfix: Step103 writes gene_low/gene_high while "
                "Step104 v1.0 expected gene_a/gene_b. Scientific thresholds, "
                "rebuild design, frozen inputs, and candidate rankings are unchanged."
            ),
        },
        "native_audit": {
            "top_k": TOP_K,
            "bootstrap_repeats": BOOTSTRAP_REPEATS,
            "delete_repeats": DELETE_REPEATS,
            "delete_fraction": DELETE_FRACTION,
            "min_success_rate": MIN_SUCCESS_RATE,
            "small_subtype_threshold": SMALL_SUBTYPE_THRESHOLD,
            "thresholds": {
                "high": {
                    "bootstrap_support": HIGH_BOOT,
                    "sample_deletion_support": HIGH_DELETE,
                    "sign_consistency": HIGH_SIGN,
                    "direction_consistency": HIGH_DIRECTION,
                },
                "intermediate": {
                    "bootstrap_support": INTERMEDIATE_BOOT,
                    "sample_deletion_support": INTERMEDIATE_DELETE,
                    "sign_consistency": INTERMEDIATE_SIGN,
                    "direction_consistency": INTERMEDIATE_DIRECTION,
                },
            },
            "important_semantics": {
                "bootstrap_support":
                    "fraction of successful bootstrap rebuilds retaining base skeleton in Top-K",
                "sample_deletion_support":
                    "fraction of successful 20%-deletion rebuilds retaining base skeleton in Top-K",
                "direction_consistency":
                    "fraction of successful rebuilds with same representative directed edge",
                "sign_consistency":
                    "fraction of successful rebuilds with same model-native R sign",
                "necessity_not_used":
                    "per-edge motif deletion would primarily quantify external-prior dependence, "
                    "so it is not silently relabeled as biological/data necessity",
            },
        },
        "subtype_qc": subtype_qc,
        "status_counts": {k: int(v) for k, v in status_counts.items()},
        "runtime_sec": runtime,
        "inputs": {
            "expression": {
                "path": str(args.expression_csv),
                "sha256": sha256_file(args.expression_csv),
            },
            "labels": {
                "path": str(args.labels_csv),
                "sha256": sha256_file(args.labels_csv),
            },
            "motif_prior": {
                "path": str(args.prior_dir / "giraffe_brca102_motif_prior.csv"),
                "sha256": sha256_file(
                    args.prior_dir / "giraffe_brca102_motif_prior.csv"
                ),
            },
            "ppi_prior": {
                "path": str(args.prior_dir / "giraffe_brca102_ppi_prior.csv"),
                "sha256": sha256_file(
                    args.prior_dir / "giraffe_brca102_ppi_prior.csv"
                ),
            },
            "formal_fullfit_report": {
                "path": str(
                    args.formal_dir / "giraffe_formal_fullfit_report_v1_0.json"
                ),
                "sha256": sha256_file(
                    args.formal_dir / "giraffe_formal_fullfit_report_v1_0.json"
                ),
            },
        },
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "torch": pkgver("torch"),
            "netzoopy": pkgver("netzoopy"),
            "plotly": pkgver("plotly"),
            "setuptools": pkgver("setuptools"),
        },
        "outputs": {
            "summary": "summary.md",
            "audited_edges": "audited_edges.parquet",
            "run_manifest": "run_manifest.json",
        },
    }
    (args.out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("")
    print("[DONE] GIRAFFE Native Audit v1.0")
    print("Rows:", len(audited))
    print("Status counts:", status_counts)
    print("Output:", args.out_dir)
    print("Files: summary.md, audited_edges.parquet, run_manifest.json")


if __name__ == "__main__":
    main()
