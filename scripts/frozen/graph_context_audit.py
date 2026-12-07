# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# """Build graph-context evidence from the unified native registry.

# Formal outputs:
#     <run_dir>/03_graph_context/
#         summary.md
#         context_audited_edges.parquet

# Diagnostics:
#     <run_dir>/cache/03_graph_context/
#         context_validation.json
#         method_gene_universe.json
#         subtype_topology_diagnostics.json
#         skeleton_method_evidence.parquet

# This stage preserves native evidence and adds:
# - skeleton-level cross-method support;
# - evidence-family breadth;
# - directed-orientation agreement;
# - local common-neighbor/Jaccard topology;
# - degree-matched non-edge controls.

# It does not use external biological knowledge and does not produce a final
# reliability score.
# """

# from __future__ import annotations

# import argparse
# import hashlib
# import json
# from collections import Counter, defaultdict
# from datetime import datetime
# from itertools import combinations
# from pathlib import Path
# from typing import Any

# import numpy as np
# import pandas as pd


# METHOD_FAMILY = {
#     "pearson": "association",
#     "spearman": "association",
#     "wgcna": "module_topology",
#     "genie3": "predictive_grn",
#     "grnboost2": "predictive_grn",
#     "gesubnet": "model_structural",
# }

# POSITIVE_NATIVE_STATUSES = {
#     "HIGH_NATIVE_RELIABILITY",
#     "INTERMEDIATE_NATIVE_RELIABILITY",
# }

# ALLOWED_NATIVE_STATUSES = {
#     "HIGH_NATIVE_RELIABILITY",
#     "INTERMEDIATE_NATIVE_RELIABILITY",
#     "LOW_NATIVE_RELIABILITY",
#     "INSUFFICIENT_EVIDENCE",
#     "OUT_OF_AUDIT_UNIVERSE",
#     "AUDIT_FAILED",
# }


# def sha256_file(path: Path) -> str:
#     digest = hashlib.sha256()
#     with path.open("rb") as handle:
#         for block in iter(lambda: handle.read(1024 * 1024), b""):
#             digest.update(block)
#     return digest.hexdigest()


# def write_json(payload: Any, path: Path) -> None:
#     path.write_text(
#         json.dumps(
#             payload,
#             ensure_ascii=False,
#             indent=2,
#             default=str,
#         ),
#         encoding="utf-8",
#     )


# def split_tokens(value: Any) -> list[str]:
#     if value is None:
#         return []
#     if isinstance(value, str):
#         stripped = value.strip()
#         if not stripped:
#             return []
#         try:
#             parsed = json.loads(stripped)
#         except Exception:
#             parsed = None
#         if isinstance(parsed, list):
#             values = parsed
#         elif isinstance(parsed, str):
#             values = [parsed]
#         else:
#             values = stripped.split(";")
#     elif isinstance(value, (list, tuple, set, np.ndarray)):
#         values = list(value)
#     else:
#         try:
#             if pd.isna(value):
#                 return []
#         except Exception:
#             pass
#         values = [value]

#     result: list[str] = []
#     for item in values:
#         token = str(item).strip()
#         if token and token not in result:
#             result.append(token)
#     return result


# def skeleton_pair(gene_a: str, gene_b: str) -> tuple[str, str, str]:
#     left, right = sorted([str(gene_a), str(gene_b)])
#     return left, right, left + "__PAIR__" + right


# def load_explicit_gene_universe(
#     path: Path | None,
# ) -> dict[tuple[str, int], set[str]]:
#     if path is None:
#         return {}
#     payload = json.loads(path.read_text(encoding="utf-8"))
#     result: dict[tuple[str, int], set[str]] = {}

#     for method, method_payload in payload.items():
#         method = str(method).lower()
#         if method not in METHOD_FAMILY:
#             raise ValueError(
#                 f"Unknown method in gene-universe JSON: {method}"
#             )

#         if isinstance(method_payload, list):
#             genes = {str(value) for value in method_payload}
#             for subtype in range(5):
#                 result[(method, subtype)] = set(genes)
#             continue

#         if not isinstance(method_payload, dict):
#             raise ValueError(
#                 f"Gene universe for {method} must be list or dict."
#             )
#         for subtype, genes in method_payload.items():
#             result[(method, int(subtype))] = {
#                 str(value) for value in genes
#             }

#     return result


# def derive_gene_universes(
#     registry: pd.DataFrame,
#     explicit: dict[tuple[str, int], set[str]],
# ) -> tuple[
#     dict[tuple[str, int], set[str]],
#     dict[tuple[str, int], str],
# ]:
#     universes: dict[tuple[str, int], set[str]] = {}
#     sources: dict[tuple[str, int], str] = {}

#     for (method, subtype), group in registry.groupby(
#         ["method", "subtype"],
#         sort=True,
#     ):
#         key = (str(method), int(subtype))
#         if key in explicit:
#             universes[key] = set(explicit[key])
#             sources[key] = "EXPLICIT_GENE_UNIVERSE_JSON"
#         else:
#             universes[key] = (
#                 set(group["gene_a"].astype(str))
#                 | set(group["gene_b"].astype(str))
#             )
#             sources[key] = (
#                 "APPROXIMATED_FROM_SELECTED_EDGE_ENDPOINTS"
#             )

#     return universes, sources


# def build_neighbors(
#     edges: set[tuple[str, str]],
#     nodes: set[str],
# ) -> tuple[dict[str, set[str]], dict[str, int]]:
#     neighbors = {node: set() for node in nodes}
#     for left, right in edges:
#         neighbors.setdefault(left, set()).add(right)
#         neighbors.setdefault(right, set()).add(left)
#     degrees = {
#         node: len(adjacency)
#         for node, adjacency in neighbors.items()
#     }
#     return neighbors, degrees


# def common_neighbor_metrics(
#     left: str,
#     right: str,
#     neighbors: dict[str, set[str]],
# ) -> tuple[int, float, float]:
#     left_neighbors = neighbors.get(left, set()) - {right}
#     right_neighbors = neighbors.get(right, set()) - {left}
#     common = left_neighbors & right_neighbors
#     union = left_neighbors | right_neighbors

#     common_count = len(common)
#     jaccard = (
#         common_count / len(union)
#         if union
#         else 0.0
#     )
#     denominator = min(
#         len(left_neighbors),
#         len(right_neighbors),
#     )
#     embeddedness = (
#         common_count / denominator
#         if denominator > 0
#         else 0.0
#     )
#     return common_count, float(jaccard), float(embeddedness)


# def build_non_edges(
#     nodes: set[str],
#     edges: set[tuple[str, str]],
# ) -> list[tuple[str, str]]:
#     result = []
#     for left, right in combinations(sorted(nodes), 2):
#         pair = tuple(sorted((left, right)))
#         if pair not in edges:
#             result.append(pair)
#     return result


# def matched_control_metrics(
#     *,
#     edge: tuple[str, str],
#     edge_common_neighbors: int,
#     edge_jaccard: float,
#     non_edges: list[tuple[str, str]],
#     degrees: dict[str, int],
#     neighbors: dict[str, set[str]],
#     max_controls: int,
# ) -> dict[str, Any]:
#     if not non_edges:
#         return {
#             "matched_control_count": 0,
#             "degree_match_distance_mean": np.nan,
#             "common_neighbor_percentile": np.nan,
#             "common_neighbor_empirical_p": np.nan,
#             "jaccard_percentile": np.nan,
#             "jaccard_empirical_p": np.nan,
#         }

#     left, right = edge
#     target_degrees = sorted(
#         [degrees.get(left, 0), degrees.get(right, 0)]
#     )

#     candidates = []
#     for control_left, control_right in non_edges:
#         control_degrees = sorted([
#             degrees.get(control_left, 0),
#             degrees.get(control_right, 0),
#         ])
#         distance = (
#             abs(target_degrees[0] - control_degrees[0])
#             + abs(target_degrees[1] - control_degrees[1])
#         )
#         control_common, control_jaccard, _ = (
#             common_neighbor_metrics(
#                 control_left,
#                 control_right,
#                 neighbors,
#             )
#         )
#         candidates.append((
#             int(distance),
#             str(control_left),
#             str(control_right),
#             int(control_common),
#             float(control_jaccard),
#         ))

#     candidates.sort(
#         key=lambda item: (
#             item[0],
#             item[1],
#             item[2],
#         )
#     )
#     selected = candidates[:max_controls]

#     control_common = np.asarray(
#         [item[3] for item in selected],
#         dtype=float,
#     )
#     control_jaccard = np.asarray(
#         [item[4] for item in selected],
#         dtype=float,
#     )
#     distances = np.asarray(
#         [item[0] for item in selected],
#         dtype=float,
#     )
#     n_controls = len(selected)

#     return {
#         "matched_control_count": int(n_controls),
#         "degree_match_distance_mean": float(
#             np.mean(distances)
#         ),
#         "common_neighbor_percentile": float(
#             (
#                 1
#                 + np.sum(control_common <= edge_common_neighbors)
#             )
#             / (1 + n_controls)
#         ),
#         "common_neighbor_empirical_p": float(
#             (
#                 1
#                 + np.sum(control_common >= edge_common_neighbors)
#             )
#             / (1 + n_controls)
#         ),
#         "jaccard_percentile": float(
#             (
#                 1
#                 + np.sum(control_jaccard <= edge_jaccard)
#             )
#             / (1 + n_controls)
#         ),
#         "jaccard_empirical_p": float(
#             (
#                 1
#                 + np.sum(control_jaccard >= edge_jaccard)
#             )
#             / (1 + n_controls)
#         ),
#     }


# def method_status_records(
#     group: pd.DataFrame,
# ) -> dict[str, list[dict[str, Any]]]:
#     result: dict[str, list[dict[str, Any]]] = defaultdict(list)
#     for row in group.itertuples(index=False):
#         result[str(row.method)].append({
#             "gene_a": str(row.gene_a),
#             "gene_b": str(row.gene_b),
#             "directed": bool(row.directed),
#             "native_status": str(row.native_status),
#             "base_edge_score": (
#                 None
#                 if pd.isna(row.base_edge_score)
#                 else float(row.base_edge_score)
#             ),
#             "selection_rate": (
#                 None
#                 if pd.isna(row.selection_rate)
#                 else float(row.selection_rate)
#             ),
#             "rank_stability": (
#                 None
#                 if pd.isna(row.rank_stability)
#                 else float(row.rank_stability)
#             ),
#             "warning_codes": split_tokens(
#                 row.warning_codes
#             ),
#             "source_run_id": str(row.source_run_id),
#             "source_file": str(row.source_file),
#         })
#     return dict(result)


# def direction_summary(
#     group: pd.DataFrame,
#     left: str,
#     right: str,
# ) -> dict[str, Any]:
#     directed = group[group["directed"].astype(bool)].copy()
#     if directed.empty:
#         return {
#             "directed_record_count": 0,
#             "left_to_right_count": 0,
#             "right_to_left_count": 0,
#             "left_to_right_methods": [],
#             "right_to_left_methods": [],
#             "bidirectional_methods": [],
#             "left_to_right_only_methods": [],
#             "right_to_left_only_methods": [],
#             "direction_agreement_ratio": np.nan,
#             "direction_status": "NO_DIRECTED_SUPPORT",
#             "direction_conflict": False,
#         }

#     left_to_right = directed[
#         directed["gene_a"].eq(left)
#         & directed["gene_b"].eq(right)
#     ]
#     right_to_left = directed[
#         directed["gene_a"].eq(right)
#         & directed["gene_b"].eq(left)
#     ]

#     forward_methods = set(
#         left_to_right["method"].astype(str).unique().tolist()
#     )
#     reverse_methods = set(
#         right_to_left["method"].astype(str).unique().tolist()
#     )
#     bidirectional_methods = sorted(
#         forward_methods & reverse_methods
#     )
#     forward_only_methods = sorted(
#         forward_methods - reverse_methods
#     )
#     reverse_only_methods = sorted(
#         reverse_methods - forward_methods
#     )

#     forward_count = int(len(left_to_right))
#     reverse_count = int(len(right_to_left))
#     total = forward_count + reverse_count
#     agreement = (
#         max(forward_count, reverse_count) / total
#         if total
#         else np.nan
#     )

#     if forward_count and reverse_count:
#         if (
#             bidirectional_methods
#             and (forward_only_methods or reverse_only_methods)
#         ):
#             status = (
#                 "MIXED_BIDIRECTIONAL_AND_CROSS_METHOD_CONFLICT"
#             )
#             conflict = True
#         elif bidirectional_methods:
#             status = "BIDIRECTIONAL_SUPPORT_WITHIN_METHOD"
#             conflict = False
#         else:
#             status = "CROSS_METHOD_DIRECTION_CONFLICT"
#             conflict = True
#     elif total == 1:
#         status = "SINGLE_DIRECTED_RECORD"
#         conflict = False
#     else:
#         status = "UNIDIRECTIONAL_AGREEMENT"
#         conflict = False

#     return {
#         "directed_record_count": int(total),
#         "left_to_right_count": forward_count,
#         "right_to_left_count": reverse_count,
#         "left_to_right_methods": sorted(forward_methods),
#         "right_to_left_methods": sorted(reverse_methods),
#         "bidirectional_methods": bidirectional_methods,
#         "left_to_right_only_methods": forward_only_methods,
#         "right_to_left_only_methods": reverse_only_methods,
#         "direction_agreement_ratio": float(agreement),
#         "direction_status": status,
#         "direction_conflict": bool(conflict),
#     }


# def classify_local_topology(
#     percentile: float,
# ) -> str:
#     if pd.isna(percentile):
#         return "UNAVAILABLE"
#     if percentile >= 0.90:
#         return "HIGH_LOCAL_TOPOLOGY_SUPPORT"
#     if percentile >= 0.70:
#         return "MODERATE_LOCAL_TOPOLOGY_SUPPORT"
#     return "LOW_LOCAL_TOPOLOGY_SUPPORT"


# def classify_context(
#     *,
#     positive_method_count: int,
#     positive_family_count: int,
#     local_topology_status: str,
# ) -> str:
#     if positive_family_count >= 2:
#         return "CROSS_FAMILY_SUPPORTED_CONTEXT"
#     if positive_method_count >= 2:
#         return "SAME_FAMILY_REPLICATED_CONTEXT"
#     if positive_method_count == 1:
#         if local_topology_status in {
#             "HIGH_LOCAL_TOPOLOGY_SUPPORT",
#             "MODERATE_LOCAL_TOPOLOGY_SUPPORT",
#         }:
#             return "SINGLE_METHOD_EMBEDDED_CONTEXT"
#         return "SINGLE_METHOD_LIMITED_CONTEXT"
#     return "NO_POSITIVE_NATIVE_CONTEXT"


# def normalize_registry(
#     registry: pd.DataFrame,
# ) -> pd.DataFrame:
#     required = {
#         "dataset",
#         "subtype",
#         "method",
#         "gene_a",
#         "gene_b",
#         "directed",
#         "native_status",
#         "warning_codes",
#         "source_run_id",
#         "source_file",
#     }
#     missing = sorted(required.difference(registry.columns))
#     if missing:
#         raise ValueError(
#             "Registry missing fields: " + ", ".join(missing)
#         )

#     registry = registry.copy()
#     registry["method"] = (
#         registry["method"].astype(str).str.lower()
#     )
#     invalid_methods = sorted(
#         set(registry["method"]).difference(METHOD_FAMILY)
#     )
#     if invalid_methods:
#         raise ValueError(
#             "Unsupported methods: " + ", ".join(invalid_methods)
#         )

#     invalid_statuses = sorted(
#         set(registry["native_status"].astype(str))
#         .difference(ALLOWED_NATIVE_STATUSES)
#     )
#     if invalid_statuses:
#         raise ValueError(
#             "Unsupported native statuses: "
#             + ", ".join(invalid_statuses)
#         )

#     skeleton = registry.apply(
#         lambda row: skeleton_pair(
#             str(row["gene_a"]),
#             str(row["gene_b"]),
#         ),
#         axis=1,
#         result_type="expand",
#     )
#     skeleton.columns = [
#         "skeleton_gene_a",
#         "skeleton_gene_b",
#         "skeleton_edge_key",
#     ]
#     registry = pd.concat(
#         [registry.reset_index(drop=True), skeleton],
#         axis=1,
#     )
#     registry["method_family"] = registry["method"].map(
#         METHOD_FAMILY
#     )
#     return registry


# def main() -> None:
#     parser = argparse.ArgumentParser()
#     parser.add_argument(
#         "--run_dir",
#         type=Path,
#         required=True,
#         help=(
#             "Overall run directory, for example "
#             ".../runs/BRCA_results."
#         ),
#     )
#     parser.add_argument(
#         "--registry_parquet",
#         type=Path,
#         default=None,
#     )
#     parser.add_argument(
#         "--gene_universe_json",
#         type=Path,
#         default=None,
#         help=(
#             "Optional exact gene universes by method/subtype. "
#             "Without it, universes are conservatively approximated "
#             "from selected-edge endpoints."
#         ),
#     )
#     parser.add_argument(
#         "--matched_controls",
#         type=int,
#         default=100,
#     )
#     args = parser.parse_args()

#     run_dir = args.run_dir.resolve()
#     if not run_dir.exists():
#         raise FileNotFoundError(run_dir)

#     registry_path = (
#         args.registry_parquet.resolve()
#         if args.registry_parquet is not None
#         else (
#             run_dir
#             / "02_native_registry"
#             / "unified_native_edges.parquet"
#         )
#     )
#     if not registry_path.exists():
#         raise FileNotFoundError(registry_path)

#     if args.matched_controls < 1:
#         raise ValueError(
#             "matched_controls must be positive."
#         )

#     formal_dir = run_dir / "03_graph_context"
#     cache_dir = run_dir / "cache" / "03_graph_context"
#     formal_dir.mkdir(parents=True, exist_ok=True)
#     cache_dir.mkdir(parents=True, exist_ok=True)

#     registry = normalize_registry(
#         pd.read_parquet(registry_path)
#     )
#     explicit_universe = load_explicit_gene_universe(
#         (
#             args.gene_universe_json.resolve()
#             if args.gene_universe_json is not None
#             else None
#         )
#     )
#     gene_universes, universe_sources = (
#         derive_gene_universes(
#             registry,
#             explicit_universe,
#         )
#     )

#     universe_payload = {}
#     for (method, subtype), genes in sorted(
#         gene_universes.items()
#     ):
#         universe_payload.setdefault(method, {})[
#             str(subtype)
#         ] = {
#             "source": universe_sources[(method, subtype)],
#             "gene_count": len(genes),
#             "genes": sorted(genes),
#         }
#     write_json(
#         universe_payload,
#         cache_dir / "method_gene_universe.json",
#     )

#     context_rows: list[dict[str, Any]] = []
#     evidence_rows: list[pd.DataFrame] = []
#     topology_diagnostics: dict[str, Any] = {}

#     for subtype, subtype_table in registry.groupby(
#         "subtype",
#         sort=True,
#     ):
#         subtype = int(subtype)
#         subtype_nodes = (
#             set(subtype_table["skeleton_gene_a"])
#             | set(subtype_table["skeleton_gene_b"])
#         )
#         subtype_edges = {
#             tuple(sorted((str(left), str(right))))
#             for left, right in zip(
#                 subtype_table["skeleton_gene_a"],
#                 subtype_table["skeleton_gene_b"],
#             )
#         }
#         neighbors, degrees = build_neighbors(
#             subtype_edges,
#             subtype_nodes,
#         )
#         non_edges = build_non_edges(
#             subtype_nodes,
#             subtype_edges,
#         )

#         topology_diagnostics[str(subtype)] = {
#             "node_count": len(subtype_nodes),
#             "skeleton_edge_count": len(subtype_edges),
#             "possible_edge_count": (
#                 len(subtype_nodes)
#                 * (len(subtype_nodes) - 1)
#                 // 2
#             ),
#             "non_edge_count": len(non_edges),
#             "density": (
#                 2 * len(subtype_edges)
#                 / (
#                     len(subtype_nodes)
#                     * (len(subtype_nodes) - 1)
#                 )
#                 if len(subtype_nodes) > 1
#                 else 0.0
#             ),
#         }

#         for (
#             skeleton_gene_a,
#             skeleton_gene_b,
#             skeleton_edge_key,
#         ), group in subtype_table.groupby(
#             [
#                 "skeleton_gene_a",
#                 "skeleton_gene_b",
#                 "skeleton_edge_key",
#             ],
#             sort=True,
#         ):
#             group = group.copy()
#             evidence_rows.append(group)

#             supporting_methods = sorted(
#                 group["method"].astype(str).unique().tolist()
#             )
#             supporting_families = sorted({
#                 METHOD_FAMILY[method]
#                 for method in supporting_methods
#             })

#             status_by_method: dict[str, list[str]] = {}
#             positive_methods: list[str] = []
#             high_methods: list[str] = []
#             intermediate_methods: list[str] = []
#             low_methods: list[str] = []
#             insufficient_methods: list[str] = []

#             for method, method_group in group.groupby(
#                 "method",
#                 sort=True,
#             ):
#                 statuses = sorted(
#                     method_group[
#                         "native_status"
#                     ].astype(str).unique().tolist()
#                 )
#                 status_by_method[str(method)] = statuses
#                 if any(
#                     status in POSITIVE_NATIVE_STATUSES
#                     for status in statuses
#                 ):
#                     positive_methods.append(str(method))
#                 if "HIGH_NATIVE_RELIABILITY" in statuses:
#                     high_methods.append(str(method))
#                 if (
#                     "INTERMEDIATE_NATIVE_RELIABILITY"
#                     in statuses
#                 ):
#                     intermediate_methods.append(str(method))
#                 if "LOW_NATIVE_RELIABILITY" in statuses:
#                     low_methods.append(str(method))
#                 if "INSUFFICIENT_EVIDENCE" in statuses:
#                     insufficient_methods.append(str(method))

#             positive_families = sorted({
#                 METHOD_FAMILY[method]
#                 for method in positive_methods
#             })

#             observed_auditable_methods = []
#             out_of_observed_universe_methods = []
#             universe_approximation_used = False

#             for method in METHOD_FAMILY:
#                 key = (method, subtype)
#                 genes = gene_universes.get(key, set())
#                 if (
#                     skeleton_gene_a in genes
#                     and skeleton_gene_b in genes
#                 ):
#                     observed_auditable_methods.append(method)
#                 else:
#                     out_of_observed_universe_methods.append(method)

#                 if universe_sources.get(key) == (
#                     "APPROXIMATED_FROM_SELECTED_EDGE_ENDPOINTS"
#                 ):
#                     universe_approximation_used = True

#             not_selected_observed_auditable_methods = sorted(
#                 set(observed_auditable_methods)
#                 .difference(supporting_methods)
#             )

#             common_neighbors, jaccard, embeddedness = (
#                 common_neighbor_metrics(
#                     skeleton_gene_a,
#                     skeleton_gene_b,
#                     neighbors,
#                 )
#             )
#             controls = matched_control_metrics(
#                 edge=(
#                     skeleton_gene_a,
#                     skeleton_gene_b,
#                 ),
#                 edge_common_neighbors=common_neighbors,
#                 edge_jaccard=jaccard,
#                 non_edges=non_edges,
#                 degrees=degrees,
#                 neighbors=neighbors,
#                 max_controls=args.matched_controls,
#             )
#             local_status = classify_local_topology(
#                 controls["common_neighbor_percentile"]
#             )
#             direction = direction_summary(
#                 group,
#                 skeleton_gene_a,
#                 skeleton_gene_b,
#             )
#             context_status = classify_context(
#                 positive_method_count=len(positive_methods),
#                 positive_family_count=len(positive_families),
#                 local_topology_status=local_status,
#             )

#             context_warnings: list[str] = []
#             if universe_approximation_used:
#                 context_warnings.append(
#                     "AUDIT_UNIVERSE_APPROXIMATED_FROM_SELECTED_EDGES"
#                 )
#             if len(supporting_methods) == 1:
#                 context_warnings.append(
#                     "SINGLE_METHOD_ONLY"
#                 )
#             if positive_methods and low_methods:
#                 context_warnings.append(
#                     "NATIVE_STATUS_CONFLICT"
#                 )
#             if direction["direction_conflict"]:
#                 context_warnings.append(
#                     "DIRECTION_CONFLICT"
#                 )
#             if local_status == "LOW_LOCAL_TOPOLOGY_SUPPORT":
#                 context_warnings.append(
#                     "LOW_LOCAL_TOPOLOGY_SUPPORT"
#                 )

#             propagated_warnings = sorted({
#                 token
#                 for value in group["warning_codes"]
#                 for token in split_tokens(value)
#             })
#             if "SMALL_SUBTYPE_WARNING" in propagated_warnings:
#                 context_warnings.append(
#                     "SMALL_SUBTYPE_WARNING_PROPAGATED"
#                 )

#             degree_a = int(
#                 degrees.get(skeleton_gene_a, 0)
#             )
#             degree_b = int(
#                 degrees.get(skeleton_gene_b, 0)
#             )
#             degree_values = np.asarray(
#                 list(degrees.values()),
#                 dtype=float,
#             )
#             max_degree = max(degree_a, degree_b)
#             max_degree_percentile = float(
#                 (
#                     1
#                     + np.sum(degree_values <= max_degree)
#                 )
#                 / (1 + len(degree_values))
#             )

#             context_rows.append({
#                 "run_id": run_dir.name,
#                 "source_registry_run_id": str(
#                     group["registry_run_id"].iloc[0]
#                 ),
#                 "dataset": str(
#                     group["dataset"].iloc[0]
#                 ),
#                 "subtype": subtype,
#                 "skeleton_gene_a": skeleton_gene_a,
#                 "skeleton_gene_b": skeleton_gene_b,
#                 "skeleton_edge_key": skeleton_edge_key,
#                 "supporting_methods": supporting_methods,
#                 "supporting_method_count": len(
#                     supporting_methods
#                 ),
#                 "supporting_families": supporting_families,
#                 "supporting_family_count": len(
#                     supporting_families
#                 ),
#                 "positive_native_methods": sorted(
#                     positive_methods
#                 ),
#                 "positive_native_method_count": len(
#                     positive_methods
#                 ),
#                 "positive_native_families": positive_families,
#                 "positive_native_family_count": len(
#                     positive_families
#                 ),
#                 "high_native_methods": sorted(high_methods),
#                 "intermediate_native_methods": sorted(
#                     intermediate_methods
#                 ),
#                 "low_native_methods": sorted(low_methods),
#                 "insufficient_methods": sorted(
#                     insufficient_methods
#                 ),
#                 "native_status_by_method_json": json.dumps(
#                     status_by_method,
#                     ensure_ascii=False,
#                     sort_keys=True,
#                 ),
#                 "observed_auditable_methods": sorted(
#                     observed_auditable_methods
#                 ),
#                 "observed_auditable_method_count": len(
#                     observed_auditable_methods
#                 ),
#                 "not_selected_observed_auditable_methods":
#                     not_selected_observed_auditable_methods,
#                 "out_of_observed_universe_methods": sorted(
#                     out_of_observed_universe_methods
#                 ),
#                 "selection_fraction_observed_auditable": (
#                     len(supporting_methods)
#                     / len(observed_auditable_methods)
#                     if observed_auditable_methods
#                     else np.nan
#                 ),
#                 "method_evidence_json": json.dumps(
#                     method_status_records(group),
#                     ensure_ascii=False,
#                     sort_keys=True,
#                 ),
#                 "directed_record_count":
#                     direction["directed_record_count"],
#                 "left_to_right_count":
#                     direction["left_to_right_count"],
#                 "right_to_left_count":
#                     direction["right_to_left_count"],
#                 "left_to_right_methods":
#                     direction["left_to_right_methods"],
#                 "right_to_left_methods":
#                     direction["right_to_left_methods"],
#                 "bidirectional_methods":
#                     direction["bidirectional_methods"],
#                 "left_to_right_only_methods":
#                     direction["left_to_right_only_methods"],
#                 "right_to_left_only_methods":
#                     direction["right_to_left_only_methods"],
#                 "direction_agreement_ratio":
#                     direction["direction_agreement_ratio"],
#                 "direction_status":
#                     direction["direction_status"],
#                 "degree_a": degree_a,
#                 "degree_b": degree_b,
#                 "max_endpoint_degree": max_degree,
#                 "max_endpoint_degree_percentile":
#                     max_degree_percentile,
#                 "common_neighbor_count": common_neighbors,
#                 "local_jaccard": jaccard,
#                 "edge_embeddedness": embeddedness,
#                 **controls,
#                 "local_topology_status": local_status,
#                 "context_status": context_status,
#                 "context_warning_codes": sorted(
#                     set(context_warnings)
#                 ),
#                 "propagated_native_warning_codes":
#                     propagated_warnings,
#                 "context_score": np.nan,
#                 "context_score_calibrated": False,
#                 "external_biology_included": False,
#                 "final_reliability_conclusion": False,
#             })

#     context = pd.DataFrame(context_rows).sort_values(
#         [
#             "subtype",
#             "positive_native_family_count",
#             "positive_native_method_count",
#             "common_neighbor_percentile",
#             "supporting_method_count",
#             "skeleton_gene_a",
#             "skeleton_gene_b",
#         ],
#         ascending=[
#             True,
#             False,
#             False,
#             False,
#             False,
#             True,
#             True,
#         ],
#         kind="mergesort",
#         na_position="last",
#     ).reset_index(drop=True)

#     formal_parquet = (
#         formal_dir / "context_audited_edges.parquet"
#     )
#     formal_summary = formal_dir / "summary.md"
#     context.to_parquet(
#         formal_parquet,
#         index=False,
#     )

#     registry.to_parquet(
#         cache_dir / "skeleton_method_evidence.parquet",
#         index=False,
#     )
#     write_json(
#         topology_diagnostics,
#         cache_dir / "subtype_topology_diagnostics.json",
#     )

#     context_counts = (
#         context["context_status"]
#         .value_counts()
#         .rename_axis("context_status")
#         .reset_index(name="edge_count")
#     )
#     context_by_subtype = (
#         context.groupby(["subtype", "context_status"])
#         .size()
#         .unstack(fill_value=0)
#         .reset_index()
#     )
#     support_counts = (
#         context["supporting_method_count"]
#         .value_counts()
#         .sort_index()
#         .rename_axis("supporting_method_count")
#         .reset_index(name="edge_count")
#     )
#     family_counts = (
#         context["positive_native_family_count"]
#         .value_counts()
#         .sort_index()
#         .rename_axis("positive_native_family_count")
#         .reset_index(name="edge_count")
#     )
#     direction_counts = (
#         context["direction_status"]
#         .value_counts()
#         .rename_axis("direction_status")
#         .reset_index(name="edge_count")
#     )
#     local_counts = (
#         context["local_topology_status"]
#         .value_counts()
#         .rename_axis("local_topology_status")
#         .reset_index(name="edge_count")
#     )

#     warning_counter = Counter()
#     for warnings in context["context_warning_codes"]:
#         for warning in split_tokens(warnings):
#             warning_counter[warning] += 1
#     warning_table = pd.DataFrame(
#         warning_counter.most_common(),
#         columns=["context_warning_code", "edge_count"],
#     )

#     top_context = context.sort_values(
#         [
#             "positive_native_family_count",
#             "positive_native_method_count",
#             "common_neighbor_percentile",
#             "supporting_method_count",
#         ],
#         ascending=[False, False, False, False],
#         kind="mergesort",
#     ).head(30)[
#         [
#             "subtype",
#             "skeleton_gene_a",
#             "skeleton_gene_b",
#             "supporting_methods",
#             "positive_native_families",
#             "positive_native_method_count",
#             "common_neighbor_count",
#             "common_neighbor_percentile",
#             "direction_status",
#             "context_status",
#         ]
#     ]

#     lines = [
#         "# Graph Context Audit",
#         "",
#         f"- Run directory: `{run_dir}`",
#         f"- Source registry: `{registry_path}`",
#         f"- Source registry SHA256: `{sha256_file(registry_path)}`",
#         f"- Source method-edge rows: `{len(registry)}`",
#         f"- Unique subtype skeleton edges: `{len(context)}`",
#         f"- Matched non-edge controls per edge: `{args.matched_controls}`",
#         "- Context score calibrated: `False`",
#         "- External biological evidence included: `False`",
#         "- Final reliability conclusion produced: `False`",
#         "",
#         "## Context status",
#         "",
#         context_counts.to_markdown(index=False),
#         "",
#         "## Context status by subtype",
#         "",
#         context_by_subtype.to_markdown(index=False),
#         "",
#         "## Supporting method counts",
#         "",
#         support_counts.to_markdown(index=False),
#         "",
#         "## Positive evidence-family counts",
#         "",
#         family_counts.to_markdown(index=False),
#         "",
#         "## Direction context",
#         "",
#         direction_counts.to_markdown(index=False),
#         "",
#         "## Local topology support",
#         "",
#         local_counts.to_markdown(index=False),
#         "",
#         "## Main context warnings",
#         "",
#         (
#             warning_table.to_markdown(index=False)
#             if not warning_table.empty
#             else "No context warnings."
#         ),
#         "",
#         "## Top context-supported skeleton edges",
#         "",
#         top_context.to_markdown(index=False),
#         "",
#         "## What this stage evaluates",
#         "",
#         (
#             "This stage evaluates whether a gene pair is supported by "
#             "multiple methods or evidence families, whether directed "
#             "methods agree on orientation, and whether the edge is "
#             "locally embedded relative to degree-matched non-edges."
#         ),
#         "",
#         "## Interpretation boundary",
#         "",
#         (
#             "Native statuses are preserved and are not overwritten. "
#             "Method absence is distinguished from the conservatively "
#             "observed gene universe. Without an explicit gene-universe "
#             "file, auditable-method fields are approximated from "
#             "selected-edge endpoints and must not be interpreted as "
#             "complete method rejection."
#         ),
#         "",
#         "## Not included",
#         "",
#         (
#             "No external biological database, pathway evidence, "
#             "false-edge injection, synthetic truth, calibrated context "
#             "score or final mechanism conclusion is included."
#         ),
#         "",
#     ]
#     formal_summary.write_text(
#         "\n".join(lines),
#         encoding="utf-8",
#     )

#     validation = {
#         "status": "PASSED",
#         "run_id": run_dir.name,
#         "source_registry": str(registry_path),
#         "source_registry_sha256": sha256_file(
#             registry_path
#         ),
#         "source_method_edge_rows": int(len(registry)),
#         "context_skeleton_edges": int(len(context)),
#         "subtypes": sorted(
#             context["subtype"].unique().astype(int).tolist()
#         ),
#         "formal_outputs": {
#             "summary": str(formal_summary),
#             "context_audited_edges": str(formal_parquet),
#         },
#         "cache_outputs": {
#             "method_gene_universe": str(
#                 cache_dir / "method_gene_universe.json"
#             ),
#             "subtype_topology_diagnostics": str(
#                 cache_dir
#                 / "subtype_topology_diagnostics.json"
#             ),
#             "skeleton_method_evidence": str(
#                 cache_dir
#                 / "skeleton_method_evidence.parquet"
#             ),
#         },
#         "gene_universe_mode": (
#             "EXPLICIT_WITH_FALLBACK"
#             if explicit_universe
#             else "APPROXIMATED_FROM_SELECTED_EDGE_ENDPOINTS"
#         ),
#         "context_score_calibrated": False,
#         "external_biology_included": False,
#         "created_at": datetime.now().isoformat(
#             timespec="seconds"
#         ),
#     }
#     write_json(
#         validation,
#         cache_dir / "context_validation.json",
#     )

#     manifest_path = run_dir / "manifest.json"
#     if manifest_path.exists():
#         manifest = json.loads(
#             manifest_path.read_text(encoding="utf-8")
#         )
#     else:
#         manifest = {
#             "run_id": run_dir.name,
#             "stages": {},
#         }
#     manifest.setdefault("stages", {})[
#         "03_graph_context"
#     ] = {
#         "status": "COMPLETED",
#         "summary": str(formal_summary),
#         "context_audited_edges": str(formal_parquet),
#         "context_skeleton_edges": int(len(context)),
#         "completed_at": datetime.now().isoformat(
#             timespec="seconds"
#         ),
#     }
#     manifest["updated_at"] = datetime.now().isoformat(
#         timespec="seconds"
#     )
#     write_json(manifest, manifest_path)

#     print("=" * 80)
#     print("[OK] Graph-context audit completed.")
#     print(f"[OUTPUT] {formal_summary}")
#     print(f"[OUTPUT] {formal_parquet}")
#     print(
#         "[CACHE] "
#         + str(cache_dir / "context_validation.json")
#     )
#     print("=" * 80)


# if __name__ == "__main__":
#     main()


#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Build graph-context evidence from the unified native registry.

Formal outputs:
    <run_dir>/03_graph_context/
        summary.md
        context_audited_edges.parquet

Diagnostics:
    <run_dir>/cache/03_graph_context/
        context_validation.json
        method_gene_universe.json
        subtype_topology_diagnostics.json
        skeleton_method_evidence.parquet

This stage preserves native evidence and adds:
- skeleton-level cross-method support;
- evidence-family breadth;
- directed-orientation agreement;
- local common-neighbor/Jaccard topology;
- degree-matched non-edge controls.

It does not use external biological knowledge and does not produce a final
reliability score.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_METHOD_FAMILY = {
    # Base-6 mappings are intentionally unchanged so frozen Base-6 semantics
    # remain reproducible.
    "pearson": "association",
    "spearman": "association",
    "wgcna": "module_topology",
    "genie3": "predictive_grn",
    "grnboost2": "predictive_grn",
    "gesubnet": "model_structural",

    # Expanded Track: DAGMA is a distinct DAG-learning family.
    "dagma": "causal_dag",
}

# Runtime mapping.  It can optionally be extended through
# --method_family_json for future registered methods without changing the
# graph-context core again.
METHOD_FAMILY = dict(DEFAULT_METHOD_FAMILY)

POSITIVE_NATIVE_STATUSES = {
    "HIGH_NATIVE_RELIABILITY",
    "INTERMEDIATE_NATIVE_RELIABILITY",
}

ALLOWED_NATIVE_STATUSES = {
    "HIGH_NATIVE_RELIABILITY",
    "INTERMEDIATE_NATIVE_RELIABILITY",
    "LOW_NATIVE_RELIABILITY",
    "INSUFFICIENT_EVIDENCE",
    "OUT_OF_AUDIT_UNIVERSE",
    "AUDIT_FAILED",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(payload: Any, path: Path) -> None:
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def load_method_family_map(
    path: Path | None,
) -> dict[str, str]:
    """Return the built-in mapping plus optional registered method families.

    The optional JSON must be a simple object such as:
        {
          "notears": "causal_dag",
          "goLEM": "causal_dag"
        }

    Existing mappings may only be repeated with the same family.  This avoids
    accidentally changing the frozen Base-6 family semantics.
    """
    mapping = dict(DEFAULT_METHOD_FAMILY)
    if path is None:
        return mapping

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(
            "method-family JSON must be an object: method -> family."
        )

    for raw_method, raw_family in payload.items():
        method = str(raw_method).strip().lower()
        family = str(raw_family).strip()
        if not method or not family:
            raise ValueError(
                "method-family JSON contains an empty method/family."
            )
        if method in mapping and mapping[method] != family:
            raise ValueError(
                "Refusing to change frozen family mapping for "
                f"{method}: {mapping[method]} -> {family}"
            )
        mapping[method] = family

    return mapping


def split_tokens(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        try:
            parsed = json.loads(stripped)
        except Exception:
            parsed = None
        if isinstance(parsed, list):
            values = parsed
        elif isinstance(parsed, str):
            values = [parsed]
        else:
            values = stripped.split(";")
    elif isinstance(value, (list, tuple, set, np.ndarray)):
        values = list(value)
    else:
        try:
            if pd.isna(value):
                return []
        except Exception:
            pass
        values = [value]

    result: list[str] = []
    for item in values:
        token = str(item).strip()
        if token and token not in result:
            result.append(token)
    return result


def skeleton_pair(gene_a: str, gene_b: str) -> tuple[str, str, str]:
    left, right = sorted([str(gene_a), str(gene_b)])
    return left, right, left + "__PAIR__" + right


def load_explicit_gene_universe(
    path: Path | None,
) -> dict[tuple[str, int], set[str]]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    result: dict[tuple[str, int], set[str]] = {}

    for method, method_payload in payload.items():
        method = str(method).lower()
        if method not in METHOD_FAMILY:
            raise ValueError(
                f"Unknown method in gene-universe JSON: {method}"
            )

        if isinstance(method_payload, list):
            genes = {str(value) for value in method_payload}
            for subtype in range(5):
                result[(method, subtype)] = set(genes)
            continue

        if not isinstance(method_payload, dict):
            raise ValueError(
                f"Gene universe for {method} must be list or dict."
            )
        for subtype, genes in method_payload.items():
            result[(method, int(subtype))] = {
                str(value) for value in genes
            }

    return result


def derive_gene_universes(
    registry: pd.DataFrame,
    explicit: dict[tuple[str, int], set[str]],
) -> tuple[
    dict[tuple[str, int], set[str]],
    dict[tuple[str, int], str],
]:
    universes: dict[tuple[str, int], set[str]] = {}
    sources: dict[tuple[str, int], str] = {}

    for (method, subtype), group in registry.groupby(
        ["method", "subtype"],
        sort=True,
    ):
        key = (str(method), int(subtype))
        if key in explicit:
            universes[key] = set(explicit[key])
            sources[key] = "EXPLICIT_GENE_UNIVERSE_JSON"
        else:
            universes[key] = (
                set(group["gene_a"].astype(str))
                | set(group["gene_b"].astype(str))
            )
            sources[key] = (
                "APPROXIMATED_FROM_SELECTED_EDGE_ENDPOINTS"
            )

    return universes, sources


def build_neighbors(
    edges: set[tuple[str, str]],
    nodes: set[str],
) -> tuple[dict[str, set[str]], dict[str, int]]:
    neighbors = {node: set() for node in nodes}
    for left, right in edges:
        neighbors.setdefault(left, set()).add(right)
        neighbors.setdefault(right, set()).add(left)
    degrees = {
        node: len(adjacency)
        for node, adjacency in neighbors.items()
    }
    return neighbors, degrees


def common_neighbor_metrics(
    left: str,
    right: str,
    neighbors: dict[str, set[str]],
) -> tuple[int, float, float]:
    left_neighbors = neighbors.get(left, set()) - {right}
    right_neighbors = neighbors.get(right, set()) - {left}
    common = left_neighbors & right_neighbors
    union = left_neighbors | right_neighbors

    common_count = len(common)
    jaccard = (
        common_count / len(union)
        if union
        else 0.0
    )
    denominator = min(
        len(left_neighbors),
        len(right_neighbors),
    )
    embeddedness = (
        common_count / denominator
        if denominator > 0
        else 0.0
    )
    return common_count, float(jaccard), float(embeddedness)


def build_non_edges(
    nodes: set[str],
    edges: set[tuple[str, str]],
) -> list[tuple[str, str]]:
    result = []
    for left, right in combinations(sorted(nodes), 2):
        pair = tuple(sorted((left, right)))
        if pair not in edges:
            result.append(pair)
    return result


def matched_control_metrics(
    *,
    edge: tuple[str, str],
    edge_common_neighbors: int,
    edge_jaccard: float,
    non_edges: list[tuple[str, str]],
    degrees: dict[str, int],
    neighbors: dict[str, set[str]],
    max_controls: int,
) -> dict[str, Any]:
    if not non_edges:
        return {
            "matched_control_count": 0,
            "degree_match_distance_mean": np.nan,
            "common_neighbor_percentile": np.nan,
            "common_neighbor_empirical_p": np.nan,
            "jaccard_percentile": np.nan,
            "jaccard_empirical_p": np.nan,
        }

    left, right = edge
    target_degrees = sorted(
        [degrees.get(left, 0), degrees.get(right, 0)]
    )

    candidates = []
    for control_left, control_right in non_edges:
        control_degrees = sorted([
            degrees.get(control_left, 0),
            degrees.get(control_right, 0),
        ])
        distance = (
            abs(target_degrees[0] - control_degrees[0])
            + abs(target_degrees[1] - control_degrees[1])
        )
        control_common, control_jaccard, _ = (
            common_neighbor_metrics(
                control_left,
                control_right,
                neighbors,
            )
        )
        candidates.append((
            int(distance),
            str(control_left),
            str(control_right),
            int(control_common),
            float(control_jaccard),
        ))

    candidates.sort(
        key=lambda item: (
            item[0],
            item[1],
            item[2],
        )
    )
    selected = candidates[:max_controls]

    control_common = np.asarray(
        [item[3] for item in selected],
        dtype=float,
    )
    control_jaccard = np.asarray(
        [item[4] for item in selected],
        dtype=float,
    )
    distances = np.asarray(
        [item[0] for item in selected],
        dtype=float,
    )
    n_controls = len(selected)

    return {
        "matched_control_count": int(n_controls),
        "degree_match_distance_mean": float(
            np.mean(distances)
        ),
        "common_neighbor_percentile": float(
            (
                1
                + np.sum(control_common <= edge_common_neighbors)
            )
            / (1 + n_controls)
        ),
        "common_neighbor_empirical_p": float(
            (
                1
                + np.sum(control_common >= edge_common_neighbors)
            )
            / (1 + n_controls)
        ),
        "jaccard_percentile": float(
            (
                1
                + np.sum(control_jaccard <= edge_jaccard)
            )
            / (1 + n_controls)
        ),
        "jaccard_empirical_p": float(
            (
                1
                + np.sum(control_jaccard >= edge_jaccard)
            )
            / (1 + n_controls)
        ),
    }


def method_status_records(
    group: pd.DataFrame,
) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in group.itertuples(index=False):
        result[str(row.method)].append({
            "gene_a": str(row.gene_a),
            "gene_b": str(row.gene_b),
            "directed": bool(row.directed),
            "native_status": str(row.native_status),
            "base_edge_score": (
                None
                if pd.isna(row.base_edge_score)
                else float(row.base_edge_score)
            ),
            "selection_rate": (
                None
                if pd.isna(row.selection_rate)
                else float(row.selection_rate)
            ),
            "rank_stability": (
                None
                if pd.isna(row.rank_stability)
                else float(row.rank_stability)
            ),
            "warning_codes": split_tokens(
                row.warning_codes
            ),
            "source_run_id": str(row.source_run_id),
            "source_file": str(row.source_file),
        })
    return dict(result)


def direction_summary(
    group: pd.DataFrame,
    left: str,
    right: str,
) -> dict[str, Any]:
    directed = group[group["directed"].astype(bool)].copy()
    if directed.empty:
        return {
            "directed_record_count": 0,
            "left_to_right_count": 0,
            "right_to_left_count": 0,
            "left_to_right_methods": [],
            "right_to_left_methods": [],
            "bidirectional_methods": [],
            "left_to_right_only_methods": [],
            "right_to_left_only_methods": [],
            "direction_agreement_ratio": np.nan,
            "direction_status": "NO_DIRECTED_SUPPORT",
            "direction_conflict": False,
        }

    left_to_right = directed[
        directed["gene_a"].eq(left)
        & directed["gene_b"].eq(right)
    ]
    right_to_left = directed[
        directed["gene_a"].eq(right)
        & directed["gene_b"].eq(left)
    ]

    forward_methods = set(
        left_to_right["method"].astype(str).unique().tolist()
    )
    reverse_methods = set(
        right_to_left["method"].astype(str).unique().tolist()
    )
    bidirectional_methods = sorted(
        forward_methods & reverse_methods
    )
    forward_only_methods = sorted(
        forward_methods - reverse_methods
    )
    reverse_only_methods = sorted(
        reverse_methods - forward_methods
    )

    forward_count = int(len(left_to_right))
    reverse_count = int(len(right_to_left))
    total = forward_count + reverse_count
    agreement = (
        max(forward_count, reverse_count) / total
        if total
        else np.nan
    )

    if forward_count and reverse_count:
        if (
            bidirectional_methods
            and (forward_only_methods or reverse_only_methods)
        ):
            status = (
                "MIXED_BIDIRECTIONAL_AND_CROSS_METHOD_CONFLICT"
            )
            conflict = True
        elif bidirectional_methods:
            status = "BIDIRECTIONAL_SUPPORT_WITHIN_METHOD"
            conflict = False
        else:
            status = "CROSS_METHOD_DIRECTION_CONFLICT"
            conflict = True
    elif total == 1:
        status = "SINGLE_DIRECTED_RECORD"
        conflict = False
    else:
        status = "UNIDIRECTIONAL_AGREEMENT"
        conflict = False

    return {
        "directed_record_count": int(total),
        "left_to_right_count": forward_count,
        "right_to_left_count": reverse_count,
        "left_to_right_methods": sorted(forward_methods),
        "right_to_left_methods": sorted(reverse_methods),
        "bidirectional_methods": bidirectional_methods,
        "left_to_right_only_methods": forward_only_methods,
        "right_to_left_only_methods": reverse_only_methods,
        "direction_agreement_ratio": float(agreement),
        "direction_status": status,
        "direction_conflict": bool(conflict),
    }


def classify_local_topology(
    percentile: float,
) -> str:
    if pd.isna(percentile):
        return "UNAVAILABLE"
    if percentile >= 0.90:
        return "HIGH_LOCAL_TOPOLOGY_SUPPORT"
    if percentile >= 0.70:
        return "MODERATE_LOCAL_TOPOLOGY_SUPPORT"
    return "LOW_LOCAL_TOPOLOGY_SUPPORT"


def classify_context(
    *,
    positive_method_count: int,
    positive_family_count: int,
    local_topology_status: str,
) -> str:
    if positive_family_count >= 2:
        return "CROSS_FAMILY_SUPPORTED_CONTEXT"
    if positive_method_count >= 2:
        return "SAME_FAMILY_REPLICATED_CONTEXT"
    if positive_method_count == 1:
        if local_topology_status in {
            "HIGH_LOCAL_TOPOLOGY_SUPPORT",
            "MODERATE_LOCAL_TOPOLOGY_SUPPORT",
        }:
            return "SINGLE_METHOD_EMBEDDED_CONTEXT"
        return "SINGLE_METHOD_LIMITED_CONTEXT"
    return "NO_POSITIVE_NATIVE_CONTEXT"


def normalize_registry(
    registry: pd.DataFrame,
) -> pd.DataFrame:
    # Expanded-track inputs may come from a previously normalized
    # graph-context registry (for example skeleton_method_evidence.parquet).
    # Those files already contain derived skeleton columns.  Re-appending
    # columns with the same names would create duplicate DataFrame column
    # labels and later make groupby("skeleton_gene_a", ...) fail with
    # "Grouper ... not 1-dimensional".
    #
    # These fields are deterministic derivatives, so it is safe and preferable
    # to remove them and recompute them from gene_a/gene_b below.
    derived_columns = {
        "skeleton_gene_a",
        "skeleton_gene_b",
        "skeleton_edge_key",
        "method_family",
    }
    registry = registry.loc[
        :,
        ~registry.columns.isin(derived_columns),
    ].copy()

    duplicated_columns = (
        registry.columns[registry.columns.duplicated()]
        .astype(str)
        .tolist()
    )
    if duplicated_columns:
        raise ValueError(
            "Registry contains duplicate raw column names after removing "
            "derived graph-context fields: "
            + ", ".join(sorted(set(duplicated_columns)))
        )

    required = {
        "dataset",
        "subtype",
        "method",
        "gene_a",
        "gene_b",
        "directed",
        "native_status",
        "warning_codes",
        "source_run_id",
        "source_file",
    }
    missing = sorted(required.difference(registry.columns))
    if missing:
        raise ValueError(
            "Registry missing fields: " + ", ".join(missing)
        )

    registry = registry.copy()
    registry["method"] = (
        registry["method"].astype(str).str.lower()
    )
    invalid_methods = sorted(
        set(registry["method"]).difference(METHOD_FAMILY)
    )
    if invalid_methods:
        raise ValueError(
            "Unsupported methods: " + ", ".join(invalid_methods)
        )

    invalid_statuses = sorted(
        set(registry["native_status"].astype(str))
        .difference(ALLOWED_NATIVE_STATUSES)
    )
    if invalid_statuses:
        raise ValueError(
            "Unsupported native statuses: "
            + ", ".join(invalid_statuses)
        )

    skeleton = registry.apply(
        lambda row: skeleton_pair(
            str(row["gene_a"]),
            str(row["gene_b"]),
        ),
        axis=1,
        result_type="expand",
    )
    skeleton.columns = [
        "skeleton_gene_a",
        "skeleton_gene_b",
        "skeleton_edge_key",
    ]
    registry = pd.concat(
        [registry.reset_index(drop=True), skeleton],
        axis=1,
    )
    registry["method_family"] = registry["method"].map(
        METHOD_FAMILY
    )
    return registry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run_dir",
        type=Path,
        required=True,
        help=(
            "Overall run directory, for example "
            ".../runs/BRCA_results."
        ),
    )
    parser.add_argument(
        "--registry_parquet",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--gene_universe_json",
        type=Path,
        default=None,
        help=(
            "Optional exact gene universes by method/subtype. "
            "Without it, universes are conservatively approximated "
            "from selected-edge endpoints."
        ),
    )
    parser.add_argument(
        "--matched_controls",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--method_family_json",
        type=Path,
        default=None,
        help=(
            "Optional method-to-family registration JSON. Built-in mappings "
            "already include Base-6 plus DAGMA. This option is for future "
            "methods and cannot change frozen Base-6 family assignments."
        ),
    )
    args = parser.parse_args()

    global METHOD_FAMILY
    METHOD_FAMILY = load_method_family_map(
        (
            args.method_family_json.resolve()
            if args.method_family_json is not None
            else None
        )
    )

    run_dir = args.run_dir.resolve()
    if not run_dir.exists():
        raise FileNotFoundError(run_dir)

    registry_path = (
        args.registry_parquet.resolve()
        if args.registry_parquet is not None
        else (
            run_dir
            / "02_native_registry"
            / "unified_native_edges.parquet"
        )
    )
    if not registry_path.exists():
        raise FileNotFoundError(registry_path)

    if args.matched_controls < 1:
        raise ValueError(
            "matched_controls must be positive."
        )

    formal_dir = run_dir / "03_graph_context"
    cache_dir = run_dir / "cache" / "03_graph_context"
    formal_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    registry = normalize_registry(
        pd.read_parquet(registry_path)
    )
    explicit_universe = load_explicit_gene_universe(
        (
            args.gene_universe_json.resolve()
            if args.gene_universe_json is not None
            else None
        )
    )
    gene_universes, universe_sources = (
        derive_gene_universes(
            registry,
            explicit_universe,
        )
    )

    universe_payload = {}
    for (method, subtype), genes in sorted(
        gene_universes.items()
    ):
        universe_payload.setdefault(method, {})[
            str(subtype)
        ] = {
            "source": universe_sources[(method, subtype)],
            "gene_count": len(genes),
            "genes": sorted(genes),
        }
    write_json(
        universe_payload,
        cache_dir / "method_gene_universe.json",
    )

    context_rows: list[dict[str, Any]] = []
    evidence_rows: list[pd.DataFrame] = []
    topology_diagnostics: dict[str, Any] = {}

    for subtype, subtype_table in registry.groupby(
        "subtype",
        sort=True,
    ):
        subtype = int(subtype)
        subtype_nodes = (
            set(subtype_table["skeleton_gene_a"])
            | set(subtype_table["skeleton_gene_b"])
        )
        subtype_edges = {
            tuple(sorted((str(left), str(right))))
            for left, right in zip(
                subtype_table["skeleton_gene_a"],
                subtype_table["skeleton_gene_b"],
            )
        }
        neighbors, degrees = build_neighbors(
            subtype_edges,
            subtype_nodes,
        )
        non_edges = build_non_edges(
            subtype_nodes,
            subtype_edges,
        )

        topology_diagnostics[str(subtype)] = {
            "node_count": len(subtype_nodes),
            "skeleton_edge_count": len(subtype_edges),
            "possible_edge_count": (
                len(subtype_nodes)
                * (len(subtype_nodes) - 1)
                // 2
            ),
            "non_edge_count": len(non_edges),
            "density": (
                2 * len(subtype_edges)
                / (
                    len(subtype_nodes)
                    * (len(subtype_nodes) - 1)
                )
                if len(subtype_nodes) > 1
                else 0.0
            ),
        }

        for (
            skeleton_gene_a,
            skeleton_gene_b,
            skeleton_edge_key,
        ), group in subtype_table.groupby(
            [
                "skeleton_gene_a",
                "skeleton_gene_b",
                "skeleton_edge_key",
            ],
            sort=True,
        ):
            group = group.copy()
            evidence_rows.append(group)

            supporting_methods = sorted(
                group["method"].astype(str).unique().tolist()
            )
            supporting_families = sorted({
                METHOD_FAMILY[method]
                for method in supporting_methods
            })

            status_by_method: dict[str, list[str]] = {}
            positive_methods: list[str] = []
            high_methods: list[str] = []
            intermediate_methods: list[str] = []
            low_methods: list[str] = []
            insufficient_methods: list[str] = []

            for method, method_group in group.groupby(
                "method",
                sort=True,
            ):
                statuses = sorted(
                    method_group[
                        "native_status"
                    ].astype(str).unique().tolist()
                )
                status_by_method[str(method)] = statuses
                if any(
                    status in POSITIVE_NATIVE_STATUSES
                    for status in statuses
                ):
                    positive_methods.append(str(method))
                if "HIGH_NATIVE_RELIABILITY" in statuses:
                    high_methods.append(str(method))
                if (
                    "INTERMEDIATE_NATIVE_RELIABILITY"
                    in statuses
                ):
                    intermediate_methods.append(str(method))
                if "LOW_NATIVE_RELIABILITY" in statuses:
                    low_methods.append(str(method))
                if "INSUFFICIENT_EVIDENCE" in statuses:
                    insufficient_methods.append(str(method))

            positive_families = sorted({
                METHOD_FAMILY[method]
                for method in positive_methods
            })

            observed_auditable_methods = []
            out_of_observed_universe_methods = []
            universe_approximation_used = False

            for method in METHOD_FAMILY:
                key = (method, subtype)
                genes = gene_universes.get(key, set())
                if (
                    skeleton_gene_a in genes
                    and skeleton_gene_b in genes
                ):
                    observed_auditable_methods.append(method)
                else:
                    out_of_observed_universe_methods.append(method)

                if universe_sources.get(key) == (
                    "APPROXIMATED_FROM_SELECTED_EDGE_ENDPOINTS"
                ):
                    universe_approximation_used = True

            not_selected_observed_auditable_methods = sorted(
                set(observed_auditable_methods)
                .difference(supporting_methods)
            )

            common_neighbors, jaccard, embeddedness = (
                common_neighbor_metrics(
                    skeleton_gene_a,
                    skeleton_gene_b,
                    neighbors,
                )
            )
            controls = matched_control_metrics(
                edge=(
                    skeleton_gene_a,
                    skeleton_gene_b,
                ),
                edge_common_neighbors=common_neighbors,
                edge_jaccard=jaccard,
                non_edges=non_edges,
                degrees=degrees,
                neighbors=neighbors,
                max_controls=args.matched_controls,
            )
            local_status = classify_local_topology(
                controls["common_neighbor_percentile"]
            )
            direction = direction_summary(
                group,
                skeleton_gene_a,
                skeleton_gene_b,
            )
            context_status = classify_context(
                positive_method_count=len(positive_methods),
                positive_family_count=len(positive_families),
                local_topology_status=local_status,
            )

            context_warnings: list[str] = []
            if universe_approximation_used:
                context_warnings.append(
                    "AUDIT_UNIVERSE_APPROXIMATED_FROM_SELECTED_EDGES"
                )
            if len(supporting_methods) == 1:
                context_warnings.append(
                    "SINGLE_METHOD_ONLY"
                )
            if positive_methods and low_methods:
                context_warnings.append(
                    "NATIVE_STATUS_CONFLICT"
                )
            if direction["direction_conflict"]:
                context_warnings.append(
                    "DIRECTION_CONFLICT"
                )
            if local_status == "LOW_LOCAL_TOPOLOGY_SUPPORT":
                context_warnings.append(
                    "LOW_LOCAL_TOPOLOGY_SUPPORT"
                )

            propagated_warnings = sorted({
                token
                for value in group["warning_codes"]
                for token in split_tokens(value)
            })
            if "SMALL_SUBTYPE_WARNING" in propagated_warnings:
                context_warnings.append(
                    "SMALL_SUBTYPE_WARNING_PROPAGATED"
                )

            degree_a = int(
                degrees.get(skeleton_gene_a, 0)
            )
            degree_b = int(
                degrees.get(skeleton_gene_b, 0)
            )
            degree_values = np.asarray(
                list(degrees.values()),
                dtype=float,
            )
            max_degree = max(degree_a, degree_b)
            max_degree_percentile = float(
                (
                    1
                    + np.sum(degree_values <= max_degree)
                )
                / (1 + len(degree_values))
            )

            context_rows.append({
                "run_id": run_dir.name,
                "source_registry_run_id": str(
                    group["registry_run_id"].iloc[0]
                ),
                "dataset": str(
                    group["dataset"].iloc[0]
                ),
                "subtype": subtype,
                "skeleton_gene_a": skeleton_gene_a,
                "skeleton_gene_b": skeleton_gene_b,
                "skeleton_edge_key": skeleton_edge_key,
                "supporting_methods": supporting_methods,
                "supporting_method_count": len(
                    supporting_methods
                ),
                "supporting_families": supporting_families,
                "supporting_family_count": len(
                    supporting_families
                ),
                "positive_native_methods": sorted(
                    positive_methods
                ),
                "positive_native_method_count": len(
                    positive_methods
                ),
                "positive_native_families": positive_families,
                "positive_native_family_count": len(
                    positive_families
                ),
                "high_native_methods": sorted(high_methods),
                "intermediate_native_methods": sorted(
                    intermediate_methods
                ),
                "low_native_methods": sorted(low_methods),
                "insufficient_methods": sorted(
                    insufficient_methods
                ),
                "native_status_by_method_json": json.dumps(
                    status_by_method,
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                "observed_auditable_methods": sorted(
                    observed_auditable_methods
                ),
                "observed_auditable_method_count": len(
                    observed_auditable_methods
                ),
                "not_selected_observed_auditable_methods":
                    not_selected_observed_auditable_methods,
                "out_of_observed_universe_methods": sorted(
                    out_of_observed_universe_methods
                ),
                "selection_fraction_observed_auditable": (
                    len(supporting_methods)
                    / len(observed_auditable_methods)
                    if observed_auditable_methods
                    else np.nan
                ),
                "method_evidence_json": json.dumps(
                    method_status_records(group),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                "directed_record_count":
                    direction["directed_record_count"],
                "left_to_right_count":
                    direction["left_to_right_count"],
                "right_to_left_count":
                    direction["right_to_left_count"],
                "left_to_right_methods":
                    direction["left_to_right_methods"],
                "right_to_left_methods":
                    direction["right_to_left_methods"],
                "bidirectional_methods":
                    direction["bidirectional_methods"],
                "left_to_right_only_methods":
                    direction["left_to_right_only_methods"],
                "right_to_left_only_methods":
                    direction["right_to_left_only_methods"],
                "direction_agreement_ratio":
                    direction["direction_agreement_ratio"],
                "direction_status":
                    direction["direction_status"],
                "degree_a": degree_a,
                "degree_b": degree_b,
                "max_endpoint_degree": max_degree,
                "max_endpoint_degree_percentile":
                    max_degree_percentile,
                "common_neighbor_count": common_neighbors,
                "local_jaccard": jaccard,
                "edge_embeddedness": embeddedness,
                **controls,
                "local_topology_status": local_status,
                "context_status": context_status,
                "context_warning_codes": sorted(
                    set(context_warnings)
                ),
                "propagated_native_warning_codes":
                    propagated_warnings,
                "context_score": np.nan,
                "context_score_calibrated": False,
                "external_biology_included": False,
                "final_reliability_conclusion": False,
            })

    context = pd.DataFrame(context_rows).sort_values(
        [
            "subtype",
            "positive_native_family_count",
            "positive_native_method_count",
            "common_neighbor_percentile",
            "supporting_method_count",
            "skeleton_gene_a",
            "skeleton_gene_b",
        ],
        ascending=[
            True,
            False,
            False,
            False,
            False,
            True,
            True,
        ],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)

    formal_parquet = (
        formal_dir / "context_audited_edges.parquet"
    )
    formal_summary = formal_dir / "summary.md"
    context.to_parquet(
        formal_parquet,
        index=False,
    )

    registry.to_parquet(
        cache_dir / "skeleton_method_evidence.parquet",
        index=False,
    )
    write_json(
        topology_diagnostics,
        cache_dir / "subtype_topology_diagnostics.json",
    )

    context_counts = (
        context["context_status"]
        .value_counts()
        .rename_axis("context_status")
        .reset_index(name="edge_count")
    )
    context_by_subtype = (
        context.groupby(["subtype", "context_status"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    support_counts = (
        context["supporting_method_count"]
        .value_counts()
        .sort_index()
        .rename_axis("supporting_method_count")
        .reset_index(name="edge_count")
    )
    family_counts = (
        context["positive_native_family_count"]
        .value_counts()
        .sort_index()
        .rename_axis("positive_native_family_count")
        .reset_index(name="edge_count")
    )
    direction_counts = (
        context["direction_status"]
        .value_counts()
        .rename_axis("direction_status")
        .reset_index(name="edge_count")
    )
    local_counts = (
        context["local_topology_status"]
        .value_counts()
        .rename_axis("local_topology_status")
        .reset_index(name="edge_count")
    )

    warning_counter = Counter()
    for warnings in context["context_warning_codes"]:
        for warning in split_tokens(warnings):
            warning_counter[warning] += 1
    warning_table = pd.DataFrame(
        warning_counter.most_common(),
        columns=["context_warning_code", "edge_count"],
    )

    top_context = context.sort_values(
        [
            "positive_native_family_count",
            "positive_native_method_count",
            "common_neighbor_percentile",
            "supporting_method_count",
        ],
        ascending=[False, False, False, False],
        kind="mergesort",
    ).head(30)[
        [
            "subtype",
            "skeleton_gene_a",
            "skeleton_gene_b",
            "supporting_methods",
            "positive_native_families",
            "positive_native_method_count",
            "common_neighbor_count",
            "common_neighbor_percentile",
            "direction_status",
            "context_status",
        ]
    ]

    lines = [
        "# Graph Context Audit",
        "",
        f"- Run directory: `{run_dir}`",
        f"- Source registry: `{registry_path}`",
        f"- Source registry SHA256: `{sha256_file(registry_path)}`",
        f"- Source method-edge rows: `{len(registry)}`",
        f"- Unique subtype skeleton edges: `{len(context)}`",
        f"- Matched non-edge controls per edge: `{args.matched_controls}`",
        f"- Registered methods: `{len(METHOD_FAMILY)}`",
        "- Method families: `" + json.dumps(
            METHOD_FAMILY,
            ensure_ascii=False,
            sort_keys=True,
        ) + "`",
        "- Context score calibrated: `False`",
        "- External biological evidence included: `False`",
        "- Final reliability conclusion produced: `False`",
        "",
        "## Context status",
        "",
        context_counts.to_markdown(index=False),
        "",
        "## Context status by subtype",
        "",
        context_by_subtype.to_markdown(index=False),
        "",
        "## Supporting method counts",
        "",
        support_counts.to_markdown(index=False),
        "",
        "## Positive evidence-family counts",
        "",
        family_counts.to_markdown(index=False),
        "",
        "## Direction context",
        "",
        direction_counts.to_markdown(index=False),
        "",
        "## Local topology support",
        "",
        local_counts.to_markdown(index=False),
        "",
        "## Main context warnings",
        "",
        (
            warning_table.to_markdown(index=False)
            if not warning_table.empty
            else "No context warnings."
        ),
        "",
        "## Top context-supported skeleton edges",
        "",
        top_context.to_markdown(index=False),
        "",
        "## What this stage evaluates",
        "",
        (
            "This stage evaluates whether a gene pair is supported by "
            "multiple methods or evidence families, whether directed "
            "methods agree on orientation, and whether the edge is "
            "locally embedded relative to degree-matched non-edges."
        ),
        "",
        "## Interpretation boundary",
        "",
        (
            "Native statuses are preserved and are not overwritten. "
            "Method absence is distinguished from the conservatively "
            "observed gene universe. Without an explicit gene-universe "
            "file, auditable-method fields are approximated from "
            "selected-edge endpoints and must not be interpreted as "
            "complete method rejection."
        ),
        "",
        "## Not included",
        "",
        (
            "No external biological database, pathway evidence, "
            "false-edge injection, synthetic truth, calibrated context "
            "score or final mechanism conclusion is included."
        ),
        "",
    ]
    formal_summary.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    validation = {
        "status": "PASSED",
        "run_id": run_dir.name,
        "source_registry": str(registry_path),
        "source_registry_sha256": sha256_file(
            registry_path
        ),
        "source_method_edge_rows": int(len(registry)),
        "context_skeleton_edges": int(len(context)),
        "method_family_map": dict(METHOD_FAMILY),
        "subtypes": sorted(
            context["subtype"].unique().astype(int).tolist()
        ),
        "formal_outputs": {
            "summary": str(formal_summary),
            "context_audited_edges": str(formal_parquet),
        },
        "cache_outputs": {
            "method_gene_universe": str(
                cache_dir / "method_gene_universe.json"
            ),
            "subtype_topology_diagnostics": str(
                cache_dir
                / "subtype_topology_diagnostics.json"
            ),
            "skeleton_method_evidence": str(
                cache_dir
                / "skeleton_method_evidence.parquet"
            ),
        },
        "gene_universe_mode": (
            "EXPLICIT_WITH_FALLBACK"
            if explicit_universe
            else "APPROXIMATED_FROM_SELECTED_EDGE_ENDPOINTS"
        ),
        "context_score_calibrated": False,
        "external_biology_included": False,
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
    }
    write_json(
        validation,
        cache_dir / "context_validation.json",
    )

    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
    else:
        manifest = {
            "run_id": run_dir.name,
            "stages": {},
        }
    manifest.setdefault("stages", {})[
        "03_graph_context"
    ] = {
        "status": "COMPLETED",
        "summary": str(formal_summary),
        "context_audited_edges": str(formal_parquet),
        "context_skeleton_edges": int(len(context)),
        "completed_at": datetime.now().isoformat(
            timespec="seconds"
        ),
    }
    manifest["updated_at"] = datetime.now().isoformat(
        timespec="seconds"
    )
    write_json(manifest, manifest_path)

    print("=" * 80)
    print("[OK] Graph-context audit completed.")
    print(f"[OUTPUT] {formal_summary}")
    print(f"[OUTPUT] {formal_parquet}")
    print(
        "[CACHE] "
        + str(cache_dir / "context_validation.json")
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
