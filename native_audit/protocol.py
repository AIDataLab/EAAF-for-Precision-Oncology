"""Contracts between the audit engine and a model's one-run implementation."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from enum import Enum
from operator import index
from typing import TYPE_CHECKING, Protocol

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from adapters.base import AuditContext


class ReplayMode(str, Enum):
    REFIT = "refit"
    FIXED_WEIGHTS = "fixed_weights"
    STATIC = "static"


@dataclass(frozen=True)
class Capabilities:
    method: str
    version: str
    modes: tuple[ReplayMode, ...]
    score_type: str
    candidate_universe: str
    directed: bool = False
    signed: bool = False
    uppercase_genes: bool = False

    def resolve(self, requested: ReplayMode | None) -> ReplayMode:
        if not all(value.strip() for value in (self.method, self.version, self.score_type, self.candidate_universe)):
            raise ValueError("Method, version, score type and candidate universe are required.")
        if not self.modes or any(not isinstance(mode, ReplayMode) for mode in self.modes):
            raise ValueError("An adapter must declare at least one supported ReplayMode.")
        if requested is not None:
            if requested not in self.modes:
                raise ValueError(f"{self.method} does not support replay mode {requested.value}.")
            return requested
        for mode in (ReplayMode.REFIT, ReplayMode.FIXED_WEIGHTS, ReplayMode.STATIC):
            if mode in self.modes:
                return mode
        raise AssertionError("No usable replay mode.")


@dataclass(frozen=True)
class NetworkScores:
    """One full ranking in the declared candidate universe.

    Required columns: gene_a, gene_b, score, priority. Higher priority ranks first.
    For a skeleton, direction_source and direction_target may describe the
    representative orientation. Optional metrics cells contain JSON objects.
    For a complete thresholded graph, known_absence_genes identifies the genes
    for which an omitted pair is known unselected. Leave it unset for sparse
    exports with unknown coverage or for a restricted admissible pair universe.
    """

    edges: pd.DataFrame
    known_absence_genes: frozenset[str] | None = None
    metadata: dict = field(default_factory=dict)


class ReplayAdapter(Protocol):
    capabilities: Capabilities

    def evaluate(
        self,
        expression: pd.DataFrame,
        context: AuditContext,
        mode: ReplayMode,
    ) -> NetworkScores:
        """Build one network from the supplied rows. Use context.random_seed if supported."""


@dataclass(frozen=True)
class AuditProtocol:
    top_k: int
    seed: int = 2024
    bootstrap_repeats: int = 100
    deletion_repeats: int = 30
    deletion_fraction: float = 0.20
    min_valid_fraction: float = 0.80
    high_selection_rate: float = 0.80
    low_selection_rate: float = 0.50
    include_boundary_ties: bool = False
    mode: ReplayMode | None = None

    def validate(self, sample_count: int, resolved_mode: ReplayMode) -> None:
        if index(self.top_k) < 1:
            raise ValueError("top_k must be positive.")
        if not 0 <= index(self.seed) <= np.iinfo(np.uint32).max:
            raise ValueError("seed must be an unsigned 32-bit integer.")
        if min(index(self.bootstrap_repeats), index(self.deletion_repeats)) < 0:
            raise ValueError("Repeat counts must be non-negative.")
        if not 0 < self.deletion_fraction < 1:
            raise ValueError("deletion_fraction must be in (0, 1).")
        if not 0 < self.min_valid_fraction <= 1:
            raise ValueError("min_valid_fraction must be in (0, 1].")
        if not 0 <= self.low_selection_rate < self.high_selection_rate <= 1:
            raise ValueError("Require 0 <= low_selection_rate < high_selection_rate <= 1.")
        if resolved_mode is ReplayMode.STATIC:
            return
        if self.bootstrap_repeats + self.deletion_repeats == 0:
            raise ValueError("At least one perturbation repeat is required.")
        if sample_count < 2 or (self.deletion_repeats and self.deletion_sample_count(sample_count) < 2):
            raise ValueError("The selected perturbations must retain at least two samples.")

    def deletion_sample_count(self, sample_count: int) -> int:
        return sample_count - max(1, math.ceil(sample_count * self.deletion_fraction))


@dataclass(frozen=True)
class Perturbation:
    kind: str
    number: int
    positions: np.ndarray
    model_seed: int

    def manifest_entry(self) -> dict:
        positions = self.positions.astype("<i8", copy=False)
        return {
            "kind": self.kind,
            "repeat": self.number,
            "n_samples": len(positions),
            "unique_samples": int(np.unique(positions).size),
            "positions_sha256": hashlib.sha256(positions.tobytes()).hexdigest(),
            "model_seed": self.model_seed,
        }


def perturbations(protocol: AuditProtocol, sample_count: int):
    """Model-independent sample schedules. Changing one track preserves the other."""
    for kind, track, count in (
        ("bootstrap", 0, protocol.bootstrap_repeats),
        ("deletion", 1, protocol.deletion_repeats),
    ):
        for number in range(1, count + 1):
            sampling_seed, model_seed = np.random.SeedSequence([protocol.seed, track, number]).spawn(2)
            random = np.random.default_rng(sampling_seed)
            if kind == "bootstrap":
                positions = np.sort(random.integers(0, sample_count, size=sample_count))
            else:
                positions = np.sort(random.choice(
                    sample_count, size=protocol.deletion_sample_count(sample_count), replace=False
                ))
            yield Perturbation(kind, number, positions, int(model_seed.generate_state(1)[0]))
