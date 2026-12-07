"""Unified edge-table normalization and validation."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.edge_utils import canonical_edge
from core.exceptions import SchemaValidationError
from core.status_utils import (
    load_status_levels,
    normalize_evidence_scope,
    normalize_method_specific_metrics,
    normalize_warning_codes,
)


@dataclass
class ValidationIssue:
    level: str
    code: str
    message: str
    rows: list[int] = field(default_factory=list)


@dataclass
class ValidationReport:
    passed: bool
    n_rows: int
    n_columns: int
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)
    normalization_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "errors": [asdict(item) for item in self.errors],
            "warnings": [asdict(item) for item in self.warnings],
            "normalization_notes": list(self.normalization_notes),
        }


class UnifiedEdgeSchemaValidator:
    """
    Validate and normalize method-level native audit outputs.

    The validator enforces:
    - common column names
    - canonical edge identifiers
    - valid native statuses
    - numeric ranges
    - deterministic warning/evidence representations
    - duplicate-edge detection
    """

    DEFAULT_REQUIRED_COLUMNS = [
        "run_id",
        "dataset",
        "subtype",
        "method",
        "gene_a",
        "gene_b",
        "edge_key",
        "directed",
        "candidate_rank",
        "base_edge_score",
        "native_status",
        "warning_codes",
        "audit_version",
    ]

    OPTIONAL_DEFAULTS: dict[str, object] = {
        "network_variant": None,
        "base_edge_score_type": None,
        "selection_rate": np.nan,
        "score_mean": np.nan,
        "score_std": np.nan,
        "score_stability": np.nan,
        "rank_stability": np.nan,
        "sign_direction_consistency": np.nan,
        "sample_removal_retention": np.nan,
        "sample_dependency_score": np.nan,
        "native_score": np.nan,
        "evidence_scope": None,
        "method_specific_metrics": None,
        "n_samples": np.nan,
        "n_bootstrap": np.nan,
        "n_delete_repeats": np.nan,
        "random_seed": np.nan,
    }

    RANGE_COLUMNS = {
        "selection_rate": (0.0, 1.0),
        "score_stability": (0.0, 1.0),
        "rank_stability": (0.0, 1.0),
        "sign_direction_consistency": (0.0, 1.0),
        "sample_dependency_score": (0.0, 1.0),
        "native_score": (0.0, 1.0),
    }

    NUMERIC_COLUMNS = [
        "candidate_rank",
        "base_edge_score",
        "selection_rate",
        "score_mean",
        "score_std",
        "score_stability",
        "rank_stability",
        "sign_direction_consistency",
        "sample_removal_retention",
        "sample_dependency_score",
        "native_score",
        "n_samples",
        "n_bootstrap",
        "n_delete_repeats",
        "random_seed",
    ]

    def __init__(self, framework_root: Path, strict: bool = True) -> None:
        self.framework_root = Path(framework_root)
        self.strict = bool(strict)

        schema_path = self.framework_root / "schemas" / "unified_native_edge_schema.json"
        status_path = self.framework_root / "schemas" / "native_statuses.json"

        if not schema_path.exists():
            raise FileNotFoundError(f"Unified schema file not found: {schema_path}")

        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.required_columns = list(
            schema.get("required_fields", self.DEFAULT_REQUIRED_COLUMNS)
        )
        self.status_levels = load_status_levels(status_path)

    @staticmethod
    def _is_missing(value: object) -> bool:
        if value is None:
            return True
        try:
            result = pd.isna(value)
            return bool(result) if not isinstance(result, (list, tuple, np.ndarray)) else False
        except Exception:
            return False

    @staticmethod
    def _coerce_bool(value: object) -> bool:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
            return bool(value)
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"true", "1", "yes", "y"}:
                return True
            if text in {"false", "0", "no", "n"}:
                return False
        raise ValueError(f"Cannot convert to boolean: {value!r}")

    @staticmethod
    def _add_error(report: ValidationReport, code: str, message: str, rows: list[int] | None = None) -> None:
        report.errors.append(ValidationIssue("ERROR", code, message, rows or []))

    @staticmethod
    def _add_warning(report: ValidationReport, code: str, message: str, rows: list[int] | None = None) -> None:
        report.warnings.append(ValidationIssue("WARNING", code, message, rows or []))

    def validate_and_normalize(self, table: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]:
        if not isinstance(table, pd.DataFrame):
            raise TypeError("Native audit output must be a pandas DataFrame.")

        df = table.copy().reset_index(drop=True)
        report = ValidationReport(False, len(df), len(df.columns))

        if df.empty:
            self._add_error(report, "EMPTY_AUDIT_TABLE", "The native audit table contains no rows.")
            return self._finish(df, report)

        missing_required = [column for column in self.required_columns if column not in df.columns]
        if missing_required:
            self._add_error(
                report,
                "MISSING_REQUIRED_COLUMNS",
                "Missing required columns: " + ", ".join(missing_required),
            )
            return self._finish(df, report)

        for column, default in self.OPTIONAL_DEFAULTS.items():
            if column not in df.columns:
                df[column] = default
                report.normalization_notes.append(
                    f"Added optional column '{column}' with default values."
                )

        for column in ["run_id", "dataset", "method", "gene_a", "gene_b", "edge_key", "native_status", "audit_version"]:
            missing_rows = [
                int(index)
                for index, value in df[column].items()
                if self._is_missing(value) or not str(value).strip()
            ]
            if missing_rows:
                self._add_error(
                    report,
                    "MISSING_REQUIRED_VALUE",
                    f"Column '{column}' contains empty values.",
                    missing_rows[:50],
                )

        normalized_a, normalized_b, normalized_keys, normalized_directed = [], [], [], []
        invalid_edge_rows = []
        key_changed_count = 0

        for index, row in df.iterrows():
            try:
                directed = self._coerce_bool(row["directed"])
                gene_a, gene_b, edge_key = canonical_edge(
                    row["gene_a"], row["gene_b"], directed=directed
                )
                if str(row["edge_key"]).strip() != edge_key:
                    key_changed_count += 1
                normalized_a.append(gene_a)
                normalized_b.append(gene_b)
                normalized_keys.append(edge_key)
                normalized_directed.append(directed)
            except Exception:
                invalid_edge_rows.append(int(index))
                normalized_a.append(str(row["gene_a"]).strip())
                normalized_b.append(str(row["gene_b"]).strip())
                normalized_keys.append(str(row["edge_key"]).strip())
                normalized_directed.append(False)

        df["gene_a"] = normalized_a
        df["gene_b"] = normalized_b
        df["edge_key"] = normalized_keys
        df["directed"] = normalized_directed

        if key_changed_count:
            report.normalization_notes.append(
                f"Canonicalized {key_changed_count} edge identifiers."
            )
        if invalid_edge_rows:
            self._add_error(
                report,
                "INVALID_EDGE",
                "One or more rows contain invalid edge endpoints or directed values.",
                invalid_edge_rows[:50],
            )

        df["warning_codes"] = df["warning_codes"].map(normalize_warning_codes)
        df["evidence_scope"] = df["evidence_scope"].map(normalize_evidence_scope)

        normalized_metrics = []
        metric_error_rows = []
        for index, value in df["method_specific_metrics"].items():
            try:
                normalized_metrics.append(normalize_method_specific_metrics(value))
            except Exception:
                normalized_metrics.append({})
                metric_error_rows.append(int(index))
        df["method_specific_metrics"] = normalized_metrics
        if metric_error_rows:
            self._add_error(
                report,
                "INVALID_METHOD_SPECIFIC_METRICS",
                "method_specific_metrics must contain dictionaries or valid JSON objects.",
                metric_error_rows[:50],
            )

        invalid_status_rows = [
            int(index)
            for index, value in df["native_status"].items()
            if str(value) not in self.status_levels
        ]
        if invalid_status_rows:
            values = sorted({str(df.loc[index, "native_status"]) for index in invalid_status_rows})
            self._add_error(
                report,
                "INVALID_NATIVE_STATUS",
                "Unknown native statuses: " + ", ".join(values),
                invalid_status_rows[:50],
            )

        for column in self.NUMERIC_COLUMNS:
            original = df[column].copy()
            df[column] = pd.to_numeric(df[column], errors="coerce")
            conversion_failures = [
                int(index)
                for index in df.index
                if not self._is_missing(original.loc[index]) and pd.isna(df.loc[index, column])
            ]
            if conversion_failures:
                self._add_error(
                    report,
                    "NUMERIC_CONVERSION_FAILED",
                    f"Column '{column}' contains non-numeric values.",
                    conversion_failures[:50],
                )
            nonfinite_rows = [
                int(index)
                for index, value in df[column].items()
                if not pd.isna(value) and not math.isfinite(float(value))
            ]
            if nonfinite_rows:
                self._add_error(
                    report,
                    "NONFINITE_NUMERIC_VALUE",
                    f"Column '{column}' contains infinite values.",
                    nonfinite_rows[:50],
                )

        for column, (minimum, maximum) in self.RANGE_COLUMNS.items():
            invalid_rows = [
                int(index)
                for index, value in df[column].items()
                if not pd.isna(value) and not (minimum <= float(value) <= maximum)
            ]
            if invalid_rows:
                self._add_error(
                    report,
                    "OUT_OF_RANGE_VALUE",
                    f"Column '{column}' must be between {minimum} and {maximum}.",
                    invalid_rows[:50],
                )

        negative_std_rows = [
            int(index)
            for index, value in df["score_std"].items()
            if not pd.isna(value) and float(value) < 0
        ]
        if negative_std_rows:
            self._add_error(
                report,
                "NEGATIVE_STANDARD_DEVIATION",
                "score_std cannot be negative.",
                negative_std_rows[:50],
            )

        invalid_rank_rows = [
            int(index)
            for index, value in df["candidate_rank"].items()
            if not pd.isna(value) and float(value) < 1
        ]
        if invalid_rank_rows:
            self._add_error(
                report,
                "INVALID_CANDIDATE_RANK",
                "candidate_rank must be at least 1 when present.",
                invalid_rank_rows[:50],
            )

        duplicate_mask = df.duplicated(
            subset=["run_id", "dataset", "subtype", "method", "edge_key"],
            keep=False,
        )
        duplicate_rows = [int(index) for index in df.index[duplicate_mask].tolist()]
        if duplicate_rows:
            self._add_error(
                report,
                "DUPLICATE_EDGE_RECORD",
                "Duplicate edge records exist within the same run, dataset, subtype and method.",
                duplicate_rows[:50],
            )

        run_count = df["run_id"].astype(str).nunique(dropna=False)
        if run_count != 1:
            self._add_error(
                report,
                "MULTIPLE_RUN_IDS",
                f"One output table must contain exactly one run_id; found {run_count}.",
            )

        method_count = df["method"].astype(str).nunique(dropna=False)
        if method_count != 1:
            self._add_warning(
                report,
                "MULTIPLE_METHODS_IN_TABLE",
                "The table contains multiple methods. This is allowed for harmonized outputs but not recommended for one adapter-level output.",
            )

        df = self._order_columns(df)
        return self._finish(df, report)

    @staticmethod
    def _order_columns(df: pd.DataFrame) -> pd.DataFrame:
        preferred = [
            "run_id", "dataset", "subtype", "method", "network_variant",
            "gene_a", "gene_b", "edge_key", "directed", "candidate_rank",
            "base_edge_score", "base_edge_score_type", "selection_rate",
            "score_mean", "score_std", "score_stability", "rank_stability",
            "sign_direction_consistency", "sample_removal_retention",
            "sample_dependency_score", "native_score", "native_status",
            "warning_codes", "evidence_scope", "method_specific_metrics",
            "n_samples", "n_bootstrap", "n_delete_repeats", "random_seed",
            "audit_version",
        ]
        existing = [column for column in preferred if column in df.columns]
        extras = [column for column in df.columns if column not in existing]
        return df[existing + extras]

    def _finish(self, df: pd.DataFrame, report: ValidationReport) -> tuple[pd.DataFrame, ValidationReport]:
        report.n_rows = len(df)
        report.n_columns = len(df.columns)
        report.passed = len(report.errors) == 0
        if self.strict and not report.passed:
            details = "; ".join(f"{item.code}: {item.message}" for item in report.errors)
            raise SchemaValidationError(details)
        return df, report
