from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Iterable

import pandas as pd


_THIS = Path(__file__).resolve()
_BRIDGE_DIR = _THIS.parents[1] / "bridge"
if str(_BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(_BRIDGE_DIR))

from grnformer_bridge_v1_1 import GRNFormerBridge, GRNFormerConfig


@dataclass(frozen=True)
class GRNFormerNativeMetadata:
    method: str = "grnformer"
    method_full_name: str = "GRNFormer"
    method_family: str = "pretrained_gnn_grn"
    method_subfamily: str = "graph_transformer"
    information_condition: str = "external_supervised_pretraining_plus_target_expression"
    directed: bool = True
    signed: bool = False
    brca_reference_dependency: str = "NONE"
    independent_evidence_eligibility: str = "CONDITIONAL"


class GRNFormerAdapter:
    """
    Formal adapter used by BRCA Native Audit and designed to be reusable by FEI
    and DREAM/synthetic-truth experiments.

    Important semantics:
      * GRNFormer is a dense edge-SCORING model.
      * The admissible directed universe is TF -> target, source != target.
      * No probability > 0 edge-existence rule is used.
      * Unified audit candidates are selected at the SKELETON level by Top-N
        score with inclusive boundary ties.
      * The representative direction is retained as a method attribute.
    """

    def __init__(self, config: GRNFormerConfig):
        self.bridge = GRNFormerBridge(config)
        self.metadata = GRNFormerNativeMetadata()

    def validate_inputs(
        self,
        expression_sample_by_gene: pd.DataFrame,
        tf_universe: Iterable[str],
    ) -> dict:
        if expression_sample_by_gene.empty:
            raise ValueError("Expression matrix is empty.")
        genes = [str(x).strip().upper() for x in expression_sample_by_gene.columns]
        if len(set(genes)) != len(genes):
            raise ValueError("Duplicate genes in expression matrix.")
        tf_set = {str(x).strip().upper() for x in tf_universe}
        overlap = sorted(set(genes) & tf_set)
        if not overlap:
            raise ValueError("No TF overlaps the expression gene universe.")
        return {
            "n_samples": int(expression_sample_by_gene.shape[0]),
            "n_genes": int(expression_sample_by_gene.shape[1]),
            "n_tf_overlap": int(len(overlap)),
            "tf_overlap": overlap,
        }

    def build_network(
        self,
        expression_sample_by_gene: pd.DataFrame,
        tf_universe: Iterable[str],
        run_dir: Path,
    ) -> dict:
        self.validate_inputs(expression_sample_by_gene, tf_universe)
        return self.bridge.run_inference(
            expression_sample_by_gene=expression_sample_by_gene,
            tf_universe=tf_universe,
            run_dir=run_dir,
        )

    def extract_candidates(
        self,
        artifact: dict,
        top_n_skeletons: int,
    ) -> tuple[pd.DataFrame, float]:
        """
        Select Top-N skeletons with ALL ties at the Nth score included.
        Returns (candidate_table, boundary_score).
        """
        sk = artifact["skeletons"].copy()
        if len(sk) < top_n_skeletons:
            raise RuntimeError(
                f"Only {len(sk)} scored skeletons; cannot form Top-{top_n_skeletons}."
            )
        boundary = float(sk.iloc[top_n_skeletons - 1]["skeleton_score"])
        selected = sk[sk["skeleton_score"] >= boundary].copy()
        selected = selected.sort_values(
            ["skeleton_score", "skeleton_key"],
            ascending=[False, True],
            kind="mergesort",
        ).reset_index(drop=True)
        selected["audit_candidate_target_n"] = int(top_n_skeletons)
        selected["audit_boundary_score"] = boundary
        selected["boundary_ties_inclusive"] = True
        return selected, boundary

    def method_metadata(self) -> dict:
        return self.metadata.__dict__.copy()
