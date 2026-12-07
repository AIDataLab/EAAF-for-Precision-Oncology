"""Built-in replay adapters. Existing model runners still perform the model computations."""

from __future__ import annotations

import hashlib
import importlib
import sys
from pathlib import Path

import pandas as pd

from .protocol import Capabilities, NetworkScores, ReplayAdapter, ReplayMode


class DAGMAReplay:
    capabilities = Capabilities(
        method="dagma",
        version="1.0.0",
        modes=(ReplayMode.REFIT,),
        score_type="linear_l2_signed_weight",
        candidate_universe="directed_pairs_among_active_expression_genes",
        directed=True,
        signed=True,
    )

    def __init__(self, options: dict):
        from adapters.dagma import DAGMANativeAuditAdapter, DAGMANativeAuditConfig

        self.model = DAGMANativeAuditAdapter(DAGMANativeAuditConfig(**options))

    def evaluate(self, expression, context, mode):
        from adapters.dagma import _fit_dagma_matrix, _matrix_to_network

        if context.extra_config["native_audit_trial"] == "baseline":
            self.model.validate_inputs(expression, None, context)
        config = self.model.config
        weights, metadata = _fit_dagma_matrix(expression, config)
        genes = list(expression.columns)
        edges = _matrix_to_network(weights, genes).rename(columns={
            "regulator": "gene_a", "target": "gene_b", "weight": "score", "abs_weight": "priority",
        })
        active = frozenset(genes) - set(metadata["zero_variance_genes"])
        return NetworkScores(
            edges[["gene_a", "gene_b", "score", "priority"]],
            known_absence_genes=active,
            metadata={**metadata, "fit_config": config.to_dict(), "model_rng": "deterministic_fit"},
        )


class GRNFormerReplay:
    capabilities = Capabilities(
        method="grnformer",
        version="1.0.0",
        modes=(ReplayMode.FIXED_WEIGHTS,),
        score_type="maximum_available_grnformer_direction_score",
        candidate_universe="skeletons_of_scored_tf_to_target_pairs",
        uppercase_genes=True,
    )

    def __init__(self, options: dict):
        from adapters.grnformer_native import GRNFormerAdapter, GRNFormerConfig
        from grnformer_bridge_v1_1 import read_tf_list

        config = dict(options)
        missing = {"repo", "checkpoint", "tf_file"} - config.keys()
        if missing:
            raise ValueError(f"GRNFormer options require {', '.join(sorted(missing))}.")
        tf_path = Path(config.pop("tf_file")).expanduser().resolve()
        self.tf_universe = read_tf_list(tf_path)
        config.update(
            repo=Path(config["repo"]).expanduser().resolve(),
            checkpoint=Path(config["checkpoint"]).expanduser().resolve(),
        )
        config.setdefault("python_executable", sys.executable)
        self.model = GRNFormerAdapter(GRNFormerConfig(**config))
        self.asset_info = {
            "checkpoint_sha256": _sha256(config["checkpoint"]),
            "tf_file_sha256": _sha256(tf_path),
            "inference_script_sha256": _sha256(config["repo"] / "infer_grn.py"),
            "coexpression_threshold": self.model.bridge.config.coexpression_threshold,
            "max_subgraph_size": self.model.bridge.config.max_subgraph_size,
            "model_rng": "backend_fixed_seed_in_upstream_inference",
        }

    def evaluate(self, expression, context, mode):
        artifact = self.model.build_network(expression, self.tf_universe, context.cache_dir)
        directed = artifact["edges"]
        skeletons = artifact["skeletons"].copy()
        maxima = directed["base_edge_score"].eq(directed.groupby("skeleton_key")["base_edge_score"].transform("max"))
        equal_winners = directed.loc[maxima, "skeleton_key"].value_counts()
        tied = skeletons["skeleton_key"].map(equal_winners).fillna(0).gt(1)
        skeletons["direction_source"] = skeletons["gene_a"].where(~tied)
        skeletons["direction_target"] = skeletons["gene_b"].where(~tied)
        skeletons["metrics"] = [{"top_direction_tied": bool(flag)} for flag in tied]
        skeletons["score"] = skeletons["skeleton_score"]
        skeletons["priority"] = skeletons["skeleton_score"]
        return NetworkScores(skeletons, metadata={
            **self.asset_info,
            "n_scored_directed_edges": len(directed),
            "n_tf_overlap": artifact["n_tf_overlap"],
        })


class StaticEdges:
    """Accept a saved ranked edge list and report that no replays are available."""

    def __init__(self, options: dict):
        self.capabilities = Capabilities(
            **{
                "method": "static",
                "version": "1.0.0",
                "score_type": "provided_native_score",
                "candidate_universe": "provided_ranked_edges",
                **options.get("capabilities", {}),
                "modes": (ReplayMode.STATIC,),
            }
        )
        self.edges = pd.read_csv(options["edges"], dtype={"gene_a": str, "gene_b": str}, keep_default_na=False)

    def evaluate(self, expression, context, mode):
        return NetworkScores(self.edges)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


BUILTINS = {"dagma": DAGMAReplay, "grnformer": GRNFormerReplay, "static": StaticEdges}


def load_adapter(name: str, options: dict) -> ReplayAdapter:
    if name in BUILTINS:
        factory = BUILTINS[name]
    else:
        module, separator, attribute = name.partition(":")
        if not separator or not module or not attribute:
            raise ValueError("Use a built-in adapter or a trusted package.module:factory entry.")
        factory = getattr(importlib.import_module(module), attribute)
    adapter = factory(options)
    if not isinstance(getattr(adapter, "capabilities", None), Capabilities) or not callable(
        getattr(adapter, "evaluate", None)
    ):
        raise TypeError("The adapter factory must return an object with Capabilities and evaluate().")
    return adapter
