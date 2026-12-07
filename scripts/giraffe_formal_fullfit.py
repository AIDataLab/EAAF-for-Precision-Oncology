from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PROTOCOL_ID = "BRCA_GIRAFFE_FORMAL_FULLFIT_V1_0"
SUBTYPES = [0, 1, 2, 3, 4]

# Official GIRAFFE defaults from public implementation.
MAX_ITER = 2000
MIN_ITER = 200
LR = 1e-5
L1 = 0.0
BASE_SEED = 2024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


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
    if pd.Index(df.columns).duplicated().any():
        raise ValueError("Duplicate frozen gene symbols.")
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


class LogCapture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def run_giraffe(Giraffe, X, motif, ppi, seed):
    capture = LogCapture()
    root_logger = logging.getLogger()
    root_logger.addHandler(capture)
    try:
        t0 = time.perf_counter()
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
        runtime = time.perf_counter() - t0
    finally:
        root_logger.removeHandler(capture)

    did_not_converge = any(
        "did not converge" in m.lower() for m in capture.messages
    )
    return model, runtime, (not did_not_converge), capture.messages


def edges_from_R(R, genes, tfs, motif_binary):
    rows = []
    for gi, target in enumerate(genes):
        for ti, source in enumerate(tfs):
            if source == target:
                continue
            w = float(R[gi, ti])
            lo, hi = sorted((source, target))
            rows.append({
                "source": source,
                "target": target,
                "weight": w,
                "abs_weight": abs(w),
                "sign": int(np.sign(w)),
                "model_effect_direction": (
                    "positive" if w > 0 else "negative" if w < 0 else "zero"
                ),
                "direct_motif_prior_support": bool(motif_binary[gi, ti] != 0),
                "gene_low": lo,
                "gene_high": hi,
                "skeleton_key": f"{lo}--{hi}",
            })

    directed = pd.DataFrame(rows)
    directed = directed.sort_values(
        ["skeleton_key", "abs_weight", "source", "target"],
        ascending=[True, False, True, True],
    )
    skeleton = directed.drop_duplicates("skeleton_key", keep="first").copy()
    skeleton = skeleton.sort_values(
        ["abs_weight", "skeleton_key"],
        ascending=[False, True],
    ).reset_index(drop=True)
    skeleton["candidate_rank"] = np.arange(1, len(skeleton) + 1)
    return directed, skeleton


def pearson_flat(a, b):
    x = np.asarray(a, float).ravel()
    y = np.asarray(b, float).ravel()
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


def main():
    ap = argparse.ArgumentParser(
        description="Formal preregistered GIRAFFE full fit on frozen BRCA subtypes."
    )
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
        "--out_dir",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/26_giraffe_formal_fullfit_v1_0"
        ),
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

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

    motif_raw = motif_df.to_numpy(float)
    ppi = ppi_df.to_numpy(float)

    if motif_raw.shape != (102, 18):
        raise AssertionError(f"Expected motif (102,18), got {motif_raw.shape}")
    if ppi.shape != (18, 18):
        raise AssertionError(f"Expected PPI (18,18), got {ppi.shape}")
    if not np.allclose(ppi, ppi.T, atol=1e-8, rtol=0):
        raise AssertionError("PPI is not symmetric.")
    if not np.allclose(np.diag(ppi), 1.0, atol=1e-8, rtol=0):
        raise AssertionError("PPI diagonal is not all ones.")

    # This exactly mirrors GIRAFFE's internal motif normalization.
    denom = np.sqrt(np.trace(motif_raw.T @ motif_raw))
    if not np.isfinite(denom) or denom <= 0:
        raise ValueError("Invalid motif normalization denominator.")
    motif_norm = motif_raw / denom

    summaries = []
    top_sets = {}

    for subtype in SUBTYPES:
        X = expr.loc[labels == subtype, genes].to_numpy(float).T
        seed = BASE_SEED + subtype * 10007
        print(
            f"[FORMAL] subtype={subtype} X={X.shape} "
            f"seed={seed} max_iter={MAX_ITER} min_iter={MIN_ITER} lr={LR}",
            flush=True,
        )

        model, runtime, converged, log_messages = run_giraffe(
            Giraffe=Giraffe,
            X=X,
            motif=motif_raw.copy(),
            ppi=ppi.copy(),
            seed=seed,
        )

        R = np.asarray(model.get_regulation(), dtype=float)
        TFA = np.asarray(model.get_tfa(), dtype=float)

        if R.shape != motif_raw.shape:
            raise AssertionError(f"R shape mismatch: {R.shape}")
        if TFA.shape != (len(tfs), X.shape[1]):
            raise AssertionError(f"TFA shape mismatch: {TFA.shape}")

        directed, skeleton = edges_from_R(
            R=R,
            genes=genes,
            tfs=tfs,
            motif_binary=motif_raw,
        )
        top300 = skeleton.head(300).copy()
        top_sets[subtype] = set(top300["skeleton_key"])

        delta = R - motif_norm
        rel_delta = float(
            np.linalg.norm(delta) / max(np.linalg.norm(motif_norm), 1e-12)
        )
        corr_prior = pearson_flat(R, motif_norm)

        subdir = args.out_dir / f"subtype_{subtype}"
        subdir.mkdir(parents=True, exist_ok=True)
        np.save(subdir / "R.npy", R)
        np.save(subdir / "TFA.npy", TFA)
        directed.to_csv(subdir / "directed_edges.csv", index=False)
        skeleton.to_csv(subdir / "skeleton_candidates.csv", index=False)
        top300.to_csv(subdir / "top300_candidates.csv", index=False)

        summary = {
            "subtype": subtype,
            "n_samples": int(X.shape[1]),
            "seed": seed,
            "runtime_sec": float(runtime),
            "converged_by_giraffe_criterion": bool(converged),
            "giraffe_log_messages": log_messages,
            "R_finite": bool(np.isfinite(R).all()),
            "TFA_finite": bool(np.isfinite(TFA).all()),
            "R_min": float(np.min(R)),
            "R_max": float(np.max(R)),
            "R_abs_mean": float(np.mean(np.abs(R))),
            "R_negative_fraction": float(np.mean(R < 0)),
            "R_vs_internal_normalized_prior_pearson": corr_prior,
            "R_vs_internal_normalized_prior_relative_l2_delta": rel_delta,
            "R_vs_internal_normalized_prior_mean_abs_delta": float(
                np.mean(np.abs(delta))
            ),
            "directed_candidate_count": int(len(directed)),
            "unique_skeleton_count": int(len(skeleton)),
            "top300_count": int(len(top300)),
            "top300_direct_motif_support_fraction": float(
                top300["direct_motif_prior_support"].mean()
            ),
        }
        summaries.append(summary)

        print(
            f"[OK] subtype={subtype} runtime={runtime:.3f}s "
            f"converged={converged} skeletons={len(skeleton)} "
            f"prior_corr={corr_prior:.6f} rel_delta={rel_delta:.6f}",
            flush=True,
        )

    pairwise = []
    for i, s1 in enumerate(SUBTYPES):
        for s2 in SUBTYPES[i + 1:]:
            pairwise.append({
                "subtype_a": s1,
                "subtype_b": s2,
                "top300_jaccard": float(jaccard(top_sets[s1], top_sets[s2])),
            })

    pd.DataFrame(summaries).to_csv(
        args.out_dir / "formal_fullfit_subtype_summary.csv",
        index=False,
    )
    pd.DataFrame(pairwise).to_csv(
        args.out_dir / "formal_fullfit_pairwise_top300_jaccard.csv",
        index=False,
    )

    all_pass = all(
        r["converged_by_giraffe_criterion"]
        and r["R_finite"]
        and r["TFA_finite"]
        and r["top300_count"] == 300
        for r in summaries
    )

    report = {
        "protocol_id": PROTOCOL_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "giraffe",
        "method_family": "biologically_informed_matrix_factorization",
        "reference_blind": True,
        "reference_evidence_map_read": False,
        "information_condition":
            "target_expression_plus_cisbp_motif_plus_string_physical_ppi",
        "independent_evidence_eligibility": "CONDITIONAL_EXTERNAL_PRIOR",
        "graph_context_family_vote_eligibility":
            "NOT_ELIGIBLE_AS_INDEPENDENT_CF",
        "formal_parameters": {
            "max_iter": MAX_ITER,
            "min_iter": MIN_ITER,
            "lr": LR,
            "l1": L1,
            "lam": None,
            "balance_fn": None,
            "save_computation": False,
            "base_seed": BASE_SEED,
            "subtype_seed_rule": "base_seed + subtype * 10007",
            "parameter_source": "GIRAFFE public implementation defaults",
        },
        "candidate_policy": {
            "ranking_score": "abs(R[source_tf -> target_gene])",
            "skeleton_direction_resolution":
                "for duplicate unordered skeleton, retain direction with larger abs(R)",
            "self_loops": "excluded",
            "native_candidate_K": 300,
            "sign_interpretation":
                "model-native signed regulatory effect; not asserted as experimentally "
                "validated activation/repression",
        },
        "prior_diagnostic_policy": {
            "purpose":
                "diagnostic only; does not alter candidate selection or reliability status",
            "comparison":
                "formal R versus GIRAFFE internal normalized motif initialization",
        },
        "results": summaries,
        "pairwise_top300_jaccard": pairwise,
        "gate": {
            "formal_fullfit_pass": bool(all_pass),
            "decision": (
                "READY_FOR_GIRAFFE_NATIVE_AUDIT_PREREGISTRATION"
                if all_pass
                else "BLOCKED_FORMAL_FULLFIT_CONVERGENCE_OR_NUMERICS"
            ),
        },
        "inputs": {
            "expression_sha256": sha256_file(args.expression_csv),
            "labels_sha256": sha256_file(args.labels_csv),
            "motif_prior_sha256": sha256_file(
                args.prior_dir / "giraffe_brca102_motif_prior.csv"
            ),
            "ppi_prior_sha256": sha256_file(
                args.prior_dir / "giraffe_brca102_ppi_prior.csv"
            ),
        },
    }

    out = args.out_dir / "giraffe_formal_fullfit_report_v1_0.json"
    out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("")
    print("[DONE] Step103 formal full fit")
    print("Decision:", report["gate"]["decision"])
    print("Report:", out)


if __name__ == "__main__":
    main()
