"""One resampling and aggregation implementation for all replay adapters."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from adapters.base import AuditContext
from core.edge_utils import canonical_edge

from .protocol import AuditProtocol, Capabilities, NetworkScores, ReplayAdapter, ReplayMode, perturbations

AUDIT_VERSION = "shared-native-audit-1.0.0"


@dataclass(frozen=True)
class Score:
    rank: int
    raw: float
    selected: bool
    boundary_ambiguous: bool
    direction: str | None
    metrics: dict


@dataclass
class Observations:
    selected: int = 0
    absent: int = 0
    unavailable: int = 0
    boundary_tied: int = 0
    ranks: list[int] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    directions: list[str] = field(default_factory=list)
    model_metrics: list[dict] = field(default_factory=list)

    def record(self, score: Score | None, absence_known: bool, repeat: int) -> None:
        if score is None:
            if absence_known:
                self.absent += 1
            else:
                self.unavailable += 1
            return
        self.boundary_tied += int(score.boundary_ambiguous)
        self.selected += int(score.selected and not score.boundary_ambiguous)
        self.ranks.append(score.rank)
        self.scores.append(score.raw)
        if score.direction is not None:
            self.directions.append(score.direction)
        if score.metrics:
            self.model_metrics.append({"repeat": repeat, "metrics": score.metrics})

    def summarize(
        self, planned: int, failed: int, baseline: Score | None, signed: bool
    ) -> dict:
        valid = len(self.scores) + self.absent - self.boundary_tied
        signs = [int(np.sign(score)) for score in self.scores if score != 0] if signed else []
        reference_sign = int(np.sign(baseline.raw)) if baseline and signed else 0
        rank_shift = (
            float(np.median(np.abs(np.asarray(self.ranks) - baseline.rank)))
            if baseline and self.ranks else None
        )
        return {
            "planned": planned,
            "failed": failed,
            "unavailable": self.unavailable,
            "boundary_tied": self.boundary_tied,
            "known_absent": self.absent,
            "scored": len(self.scores),
            "valid": valid,
            "selected": self.selected,
            "valid_fraction": valid / planned if planned else None,
            "selection_rate": self.selected / valid if valid else None,
            "score_mean": float(np.mean(self.scores)) if self.scores else None,
            "score_std": float(np.std(self.scores, ddof=1)) if len(self.scores) > 1 else None,
            "median_absolute_rank_shift": rank_shift,
            "rank_stability": 1 / (1 + rank_shift) if rank_shift is not None else None,
            "sign_observations": len(signs),
            "sign_consistency": (
                sum(sign == reference_sign for sign in signs) / len(signs)
                if reference_sign and signs else None
            ),
            "direction_observations": len(self.directions),
            "representative_direction_consistency": (
                sum(direction == baseline.direction for direction in self.directions) / len(self.directions)
                if baseline and baseline.direction and self.directions else None
            ),
            "model_metrics_by_repeat": self.model_metrics,
        }


@dataclass(frozen=True)
class AuditResult:
    edges: pd.DataFrame
    manifest: dict


def _gene_name(value: Any, caps: Capabilities) -> str:
    if pd.isna(value) or not str(value).strip():
        raise ValueError("Gene identifiers cannot be empty.")
    gene = str(value).strip()
    return gene.upper() if caps.uppercase_genes else gene


def _expression_table(expression: pd.DataFrame, caps: Capabilities) -> pd.DataFrame:
    if expression.shape[0] < 1 or expression.shape[1] < 2:
        raise ValueError("Supply a samples-by-genes matrix with at least two genes.")
    if expression.index.has_duplicates or expression.index.isna().any():
        raise ValueError("Expression sample identifiers must be unique and present.")
    table = expression.apply(pd.to_numeric, errors="raise").astype(float)
    table.columns = [_gene_name(value, caps) for value in table.columns]
    if table.columns.has_duplicates:
        raise ValueError("Expression gene identifiers must be unique after normalization.")
    if not np.isfinite(table.to_numpy()).all():
        raise ValueError("Expression contains missing or non-finite values.")
    return table


def _candidate_keys(frame: pd.DataFrame, caps: Capabilities) -> dict[str, tuple[str, str]]:
    if not {"gene_a", "gene_b"}.issubset(frame.columns):
        raise ValueError("Edge tables require gene_a and gene_b columns.")
    pairs = {}
    for source, target in frame[["gene_a", "gene_b"]].itertuples(index=False, name=None):
        a, b, key = canonical_edge(_gene_name(source, caps), _gene_name(target, caps), caps.directed)
        if key in pairs:
            raise ValueError(f"Duplicate edge after canonicalization: {key}")
        pairs[key] = (a, b)
    return pairs


def _rank(
    result: NetworkScores,
    caps: Capabilities,
    protocol: AuditProtocol,
    genes: frozenset[str],
) -> tuple[dict[str, Score], dict[str, tuple[str, str]], frozenset[str]]:
    edges = result.edges.copy().reset_index(drop=True)
    endpoints = _candidate_keys(edges, caps)
    if any(a not in genes or b not in genes for a, b in endpoints.values()):
        raise ValueError("Adapter returned an edge outside the expression gene identifiers.")
    if not {"score", "priority"}.issubset(edges.columns):
        raise ValueError("Adapter network results require score and priority columns.")
    edges[["score", "priority"]] = edges[["score", "priority"]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(edges[["score", "priority"]].to_numpy(dtype=float)).all():
        raise ValueError("Adapter network scores and priorities must be finite.")

    absence_genes = frozenset(_gene_name(g, caps) for g in (result.known_absence_genes or ()))
    if not absence_genes <= genes:
        raise ValueError("Known-absence genes must be part of the expression gene identifiers.")

    direction_fields = {"direction_source", "direction_target"}
    has_direction = direction_fields.issubset(edges.columns)
    if not has_direction and direction_fields.intersection(edges.columns):
        raise ValueError("Specify both direction_source and direction_target.")
    if has_direction and caps.directed:
        raise ValueError("Direction columns describe skeletons. Use the edge endpoints for directed edges.")
    edges["_key"] = list(endpoints)
    edges = edges.sort_values(["priority", "_key"], ascending=[False, True], kind="stable")
    edges["_rank"] = edges["priority"].rank(method="min", ascending=False).astype(int)
    selected_count = min(protocol.top_k, len(edges))
    boundary = edges["priority"].iloc[selected_count - 1] if selected_count else None
    boundary_crosses_tie = (
        0 < selected_count < len(edges) and edges["priority"].iloc[selected_count] == boundary
    )
    ranked = {}
    for position, row in enumerate(edges.to_dict(orient="records"), 1):
        key = row["_key"]
        direction = None
        if has_direction:
            source, target = row["direction_source"], row["direction_target"]
            if not (pd.isna(source) and pd.isna(target)):
                source, target, direction = canonical_edge(_gene_name(source, caps), _gene_name(target, caps), True)
                if set((source, target)) != set(endpoints[key]):
                    raise ValueError(f"Representative direction does not match skeleton {key}.")
        selected = position <= selected_count or (
            protocol.include_boundary_ties and boundary is not None and row["priority"] == boundary
        )
        boundary_ambiguous = boundary_crosses_tie and row["priority"] == boundary
        metrics = row.get("metrics") or {}
        if not isinstance(metrics, dict):
            raise ValueError(f"Adapter metrics must be a dictionary for {key}.")
        json.dumps(metrics, allow_nan=False)
        ranked[key] = Score(int(row["_rank"]), float(row["score"]), bool(selected), bool(boundary_ambiguous), direction, metrics)
    return ranked, endpoints, absence_genes


def _trial_context(context: AuditContext, name: str, seed: int) -> AuditContext:
    work = context.cache_dir / name
    work.mkdir(parents=True, exist_ok=True)
    return replace(
        context, output_dir=work, cache_dir=work, random_seed=seed,
        extra_config={**context.extra_config, "native_audit_trial": name},
    )


def _status(tracks: dict, protocol: AuditProtocol) -> tuple[str, float | None, list[str]]:
    active = [stats for stats in tracks.values() if stats["planned"]]
    if active and all(stats["failed"] == stats["planned"] for stats in active):
        return "AUDIT_FAILED", None, ["ALL_PERTURBATIONS_FAILED"]
    if not active or any(stats["valid_fraction"] < protocol.min_valid_fraction for stats in active):
        reason = "INSUFFICIENT_VALID_REPEATS" if active else "STATIC_EDGE_SCORES"
        return "INSUFFICIENT_EVIDENCE", None, [reason]
    stability = min(stats["selection_rate"] for stats in active)
    if stability >= protocol.high_selection_rate:
        return "HIGH_NATIVE_RELIABILITY", stability, []
    if stability < protocol.low_selection_rate:
        return "LOW_NATIVE_RELIABILITY", stability, []
    return "INTERMEDIATE_NATIVE_RELIABILITY", stability, []


def audit(
    adapter: ReplayAdapter,
    expression: pd.DataFrame,
    context: AuditContext,
    protocol: AuditProtocol,
    candidates: pd.DataFrame | None = None,
) -> AuditResult:
    """Audit baseline Top-K or a locked set of candidate keys under a shared protocol."""
    caps = adapter.capabilities
    mode = caps.resolve(protocol.mode)
    matrix = _expression_table(expression, caps)
    protocol.validate(len(matrix), mode)
    genes = frozenset(matrix.columns)
    baseline_context = _trial_context(context, "baseline", protocol.seed)
    baseline_result = adapter.evaluate(matrix.copy(), baseline_context, mode)
    baseline, endpoints, _ = _rank(baseline_result, caps, protocol, genes)
    target = (
        _candidate_keys(candidates, caps)
        if candidates is not None
        else {key: endpoints[key] for key, score in baseline.items() if score.selected}
    )
    if not target:
        raise ValueError("No baseline candidates. Check the model output or supply --candidates.")
    planned = {
        "bootstrap": protocol.bootstrap_repeats if mode is not ReplayMode.STATIC else 0,
        "deletion": protocol.deletion_repeats if mode is not ReplayMode.STATIC else 0,
    }
    observations = {kind: {key: Observations() for key in target} for kind in planned}
    failures = dict.fromkeys(planned, 0)
    trial_entries = []
    if mode is not ReplayMode.STATIC:
        for trial in perturbations(protocol, len(matrix)):
            trial_context = _trial_context(context, f"{trial.kind}_{trial.number:04d}", trial.model_seed)
            # Retain order and multiplicity. Unique replay row IDs also work for model
            # APIs that use sample names as graph node identifiers.
            resampled = matrix.iloc[trial.positions].reset_index(drop=True)
            entry = trial.manifest_entry()
            trial_entries.append(entry)
            try:
                raw = adapter.evaluate(resampled, trial_context, mode)
            except Exception as error:
                failures[trial.kind] += 1
                entry.update(status="failed", error_type=type(error).__name__, error=str(error)[:500])
                continue
            scored, _, absence_genes = _rank(raw, caps, protocol, genes)
            entry.update(status="completed", scored_edges=len(scored), model=raw.metadata)
            for key, (a, b) in target.items():
                observations[trial.kind][key].record(
                    scored.get(key), a in absence_genes and b in absence_genes, trial.number
                )

    rows = []
    for key, (gene_a, gene_b) in target.items():
        original = baseline.get(key)
        tracks = {
            kind: per_edge[key].summarize(planned[kind], failures[kind], original, caps.signed)
            for kind, per_edge in observations.items()
        }
        status, native_score, warnings = _status(tracks, protocol)
        if any(failures.values()) and status != "AUDIT_FAILED":
            warnings.append("PARTIAL_PERTURBATION_FAILURE")
        if (original and original.boundary_ambiguous) or any(stats["boundary_tied"] for stats in tracks.values()):
            warnings.append("TOP_K_BOUNDARY_AMBIGUITY")
        primary = tracks["bootstrap"] if planned["bootstrap"] else tracks["deletion"]
        consistency = primary["sign_consistency"] if caps.signed else primary["representative_direction_consistency"]
        rows.append({
            "run_id": context.run_id,
            "dataset": context.dataset,
            "subtype": context.subtype,
            "method": caps.method,
            "gene_a": gene_a,
            "gene_b": gene_b,
            "edge_key": key,
            "directed": caps.directed,
            "candidate_rank": original.rank if original else None,
            "base_edge_score": original.raw if original else None,
            "base_edge_score_type": caps.score_type,
            "selection_rate": tracks["bootstrap"]["selection_rate"],
            "sample_removal_retention": tracks["deletion"]["selection_rate"],
            "rank_stability": primary["rank_stability"],
            "score_mean": primary["score_mean"],
            "score_std": primary["score_std"],
            "sign_direction_consistency": consistency,
            "native_score": native_score,
            "native_status": status,
            "warning_codes": warnings,
            "evidence_scope": {"replay_mode": mode.value, "candidate_universe": caps.candidate_universe},
            "method_specific_metrics": {
                "baseline_representative_direction": original.direction if original else None,
                "baseline_boundary_ambiguous": original.boundary_ambiguous if original else None,
                "baseline_model_metrics": original.metrics if original else {},
                "perturbations": tracks,
            },
            "n_samples": len(matrix),
            "n_bootstrap": planned["bootstrap"],
            "n_delete_repeats": planned["deletion"],
            "random_seed": protocol.seed,
            "audit_version": AUDIT_VERSION,
        })

    manifest = {
        "audit_version": AUDIT_VERSION,
        "capabilities": asdict(caps),
        "protocol": asdict(protocol),
        "replay_mode": mode.value,
        "sample_unit": "expression_row",
        "sample_order_sha256": hashlib.sha256(
            json.dumps(list(map(str, matrix.index)), ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "gene_count": len(genes),
        "candidate_source": "explicit" if candidates is not None else "baseline_top_k",
        "baseline_scored_edges": len(baseline),
        "baseline_selected_edges": sum(score.selected for score in baseline.values()),
        "baseline_model": baseline_result.metadata,
        "n_audited_edges": len(rows),
        "planned_repeats": planned,
        "failed_repeats": failures,
        "repeats": trial_entries,
    }
    return AuditResult(pd.DataFrame(rows), manifest)
