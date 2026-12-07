"""Run unified Pearson and/or Spearman native audits on a real dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_ROOT = Path("/data/WJR/gesubnet_agent/audit_framework_v2")


def load_gene_names(path: Path) -> list[str]:
    return [str(v).strip() for v in np.load(path, allow_pickle=True).tolist()]


def load_labels(path: Path) -> np.ndarray:
    return np.load(path, allow_pickle=True).astype(int)


def load_expression_matrix(path: Path, gene_names: list[str], labels: np.ndarray, orientation: str) -> pd.DataFrame:
    table = pd.read_csv(path, index_col=0)
    n_samples, n_genes = len(labels), len(gene_names)
    resolved = orientation
    if orientation == "auto":
        if table.shape == (n_samples, n_genes):
            resolved = "samples_by_genes"
        elif table.shape == (n_genes, n_samples):
            resolved = "genes_by_samples"
        else:
            raise ValueError(
                f"Cannot infer expression orientation: shape={table.shape}, "
                f"n_samples={n_samples}, n_genes={n_genes}."
            )
    expression = table.copy() if resolved == "samples_by_genes" else table.T.copy()
    if expression.shape != (n_samples, n_genes):
        raise ValueError(f"Expression shape mismatch after orientation handling: {expression.shape}")
    expression.columns = gene_names
    if expression.columns.duplicated().any():
        raise ValueError("Duplicate gene names detected.")
    return expression.apply(pd.to_numeric, errors="coerce")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run unified Pearson/Spearman native audits.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dataset", type=str, default="BRCA")
    parser.add_argument("--asset_dir", type=Path, required=True)
    parser.add_argument("--methods", type=str, default="pearson,spearman")
    parser.add_argument("--subtype", type=str, default="all")
    parser.add_argument("--orientation", choices=["auto", "samples_by_genes", "genes_by_samples"], default="auto")
    parser.add_argument("--top_k_candidates", type=int, default=300)
    parser.add_argument("--num_bootstrap", type=int, default=100)
    parser.add_argument("--num_delete_repeats", type=int, default=30)
    parser.add_argument("--delete_fraction", type=float, default=0.20)
    parser.add_argument("--num_random_controls", type=int, default=200)
    parser.add_argument("--influence_budget_fraction", type=float, default=0.10)
    parser.add_argument("--min_keep_fraction", type=float, default=0.40)
    parser.add_argument("--min_abs_correlation", type=float, default=0.30)
    parser.add_argument("--small_subtype_threshold", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--preview_rows", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from adapters.base import AuditContext
    from adapters.correlation import CorrelationAuditConfig, CorrelationNativeAuditAdapter
    from core.output_writer import NativeAuditOutputWriter
    from core.run_manager import RunManager

    global_dir = args.asset_dir.resolve() / "global"
    expression_path = global_dir / "expression_matrix.csv"
    labels_path = global_dir / "labels.npy"
    genes_path = global_dir / "gene_names.npy"
    missing = [p for p in [expression_path, labels_path, genes_path] if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required asset files: " + ", ".join(map(str, missing)))

    gene_names = load_gene_names(genes_path)
    labels = load_labels(labels_path)
    expression = load_expression_matrix(expression_path, gene_names, labels, args.orientation)
    subtypes = sorted(np.unique(labels).astype(int).tolist()) if args.subtype == "all" else [int(args.subtype)]
    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]
    invalid = sorted(set(methods).difference({"pearson", "spearman"}))
    if invalid:
        raise ValueError("Unsupported methods: " + ", ".join(invalid))

    config = CorrelationAuditConfig(
        top_k_candidates=args.top_k_candidates,
        bootstrap_repeats=args.num_bootstrap,
        delete_repeats=args.num_delete_repeats,
        delete_fraction=args.delete_fraction,
        random_control_repeats=args.num_random_controls,
        influence_budget_fraction=args.influence_budget_fraction,
        min_keep_fraction=args.min_keep_fraction,
        min_abs_correlation=args.min_abs_correlation,
        small_subtype_threshold=args.small_subtype_threshold,
    )
    config.validate()

    print("=" * 80)
    print("R2 Pearson/Spearman native audit")
    print("Dataset:", args.dataset)
    print("Methods:", methods)
    print("Subtypes:", subtypes)
    print("Expression shape:", expression.shape)
    print("Top-K:", config.top_k_candidates)
    print("Bootstrap:", config.bootstrap_repeats)
    print("Sample-delete repeats:", config.delete_repeats)
    print("Random controls per edge:", config.random_control_repeats)
    print("=" * 80)

    completed = []
    for method in methods:
        run = RunManager(
            framework_root=root,
            dataset=args.dataset,
            stage="native_audit",
            method=method,
            metadata={
                "adapter": "CorrelationNativeAuditAdapter",
                "asset_dir": str(args.asset_dir.resolve()),
                "expression_path": str(expression_path),
                "labels_path": str(labels_path),
                "gene_names_path": str(genes_path),
                "subtypes": subtypes,
                "config": config.to_dict(),
            },
        )
        try:
            adapter = CorrelationNativeAuditAdapter(method, config)
            tables, subtype_metadata = [], {}
            for subtype in subtypes:
                sample_indices = np.where(labels == int(subtype))[0]
                if len(sample_indices) == 0:
                    continue
                subtype_expression = expression.iloc[sample_indices].reset_index(drop=True)
                context = AuditContext(
                    run_id=run.run_id,
                    dataset=args.dataset,
                    subtype=subtype,
                    output_dir=run.paths.outputs_dir,
                    cache_dir=run.paths.cache_dir,
                    random_seed=args.seed + int(subtype) * 10007 + (0 if method == "pearson" else 500003),
                    bootstrap_repeats=config.bootstrap_repeats,
                    delete_repeats=config.delete_repeats,
                    delete_fraction=config.delete_fraction,
                    extra_config=config.to_dict(),
                )
                adapter.validate_inputs(subtype_expression, labels=None, context=context)
                artifact = adapter.build_network(subtype_expression, context)
                candidates = adapter.extract_candidates(artifact, context)
                audited = adapter.audit_candidates(subtype_expression, artifact, candidates, context)
                tables.append(audited)
                subtype_metadata[str(subtype)] = artifact.metadata
                print(f"[OK] method={method} subtype={subtype} samples={len(sample_indices)} candidates={len(audited)}")

            if not tables:
                raise RuntimeError(f"No subtype results generated for {method}.")
            full_table = pd.concat(tables, ignore_index=True)
            writer = NativeAuditOutputWriter(root, run, strict_validation=True, preview_rows=args.preview_rows)
            paths = writer.write(
                full_table,
                adapter_metadata={**adapter.method_metadata(), "subtype_network_metadata": subtype_metadata},
                summary_notes=[
                    "Every bootstrap and sample-deletion repeat rebuilds the complete correlation network and recomputes its own top-K threshold and ranks.",
                    "Leave-one-out influence, targeted deletion and subgroup amplification are auxiliary diagnostics and do not determine native_status before calibration.",
                    "The influence budget defaults to 10%; random keep controls use identical paired sample indices for both genes.",
                    "Random-mask empirical p-values are exploratory because the influential subset is selected and evaluated on the same edge.",
                    "Subgroup amplification is reported only as a possible exploratory pattern until held-out validation.",
                    "native_score is intentionally empty until synthetic truth and false-edge validation calibrate weights.",
                    "Current status thresholds are provisional and require later validation.",
                ],
            )
            completed.append({"method": method, "run_id": run.run_id, "outputs": {k: str(v) for k, v in paths.items()}})
            print(f"[DONE] method={method} run_id={run.run_id}")
        except Exception as exc:
            run.update(status="FAILED", metadata={"failure_type": type(exc).__name__, "failure_message": str(exc)})
            raise

    print("=" * 80)
    print("[OK] R2 correlation audits completed.")
    print(json.dumps(completed, ensure_ascii=False, indent=2))
    print("=" * 80)


if __name__ == "__main__":
    main()
