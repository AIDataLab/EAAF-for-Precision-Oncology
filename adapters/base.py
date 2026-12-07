"""
Base interfaces for network-specific native audit adapters.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class AuditContext:
    run_id: str
    dataset: str
    subtype: int | str
    output_dir: Path
    cache_dir: Path
    random_seed: int = 2024
    bootstrap_repeats: int = 100
    delete_repeats: int = 30
    delete_fraction: float = 0.20
    extra_config: dict[str, Any] = field(default_factory=dict)


@dataclass
class NetworkArtifact:
    method: str
    subtype: int | str
    candidate_edges: pd.DataFrame
    network_object: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseNetworkAuditAdapter(ABC):
    """
    Every network method must implement this interface.

    The common framework controls:
    - input/output conventions
    - run identifiers
    - bootstrap scheduling
    - status and warning formatting
    - manifests and reports

    The adapter controls:
    - how the network is constructed
    - how candidate edges are selected
    - what native metrics mean
    - how the method is rebuilt under perturbation
    """

    method_name: str
    adapter_version: str = "0.1.0"
    directed: bool = False

    @abstractmethod
    def validate_inputs(
        self,
        expression: pd.DataFrame,
        labels: pd.Series | None,
        context: AuditContext,
    ) -> None:
        """Validate method-specific inputs."""

    @abstractmethod
    def build_network(
        self,
        expression: pd.DataFrame,
        context: AuditContext,
    ) -> NetworkArtifact:
        """Construct the original method-specific network."""

    @abstractmethod
    def extract_candidates(
        self,
        artifact: NetworkArtifact,
        context: AuditContext,
    ) -> pd.DataFrame:
        """Return the original candidate edge table."""

    @abstractmethod
    def audit_candidates(
        self,
        expression: pd.DataFrame,
        artifact: NetworkArtifact,
        candidates: pd.DataFrame,
        context: AuditContext,
    ) -> pd.DataFrame:
        """
        Audit all candidates and return the unified edge schema.

        Method-specific evidence must be stored in:
            method_specific_metrics
        """

    def method_metadata(self) -> dict[str, Any]:
        return {
            "method": self.method_name,
            "adapter_version": self.adapter_version,
            "directed": self.directed,
        }
