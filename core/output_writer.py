"""Standardized native-audit output generation."""

from __future__ import annotations

import importlib.util
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from core.exceptions import OutputWriteError
from core.run_manager import RunManager
from core.schema_validator import UnifiedEdgeSchemaValidator, ValidationReport
from core.status_utils import normalize_warning_codes


class NativeAuditOutputWriter:
    """Validate one adapter output and write essential deliverables only."""

    def __init__(
        self,
        framework_root: Path,
        run_manager: RunManager,
        strict_validation: bool = True,
        preview_rows: int = 200,
    ) -> None:
        self.framework_root = Path(framework_root)
        self.run_manager = run_manager
        self.preview_rows = int(preview_rows)
        self.validator = UnifiedEdgeSchemaValidator(
            framework_root=self.framework_root,
            strict=strict_validation,
        )

    def write(
        self,
        table: pd.DataFrame,
        *,
        adapter_metadata: dict[str, Any] | None = None,
        summary_notes: list[str] | None = None,
    ) -> dict[str, Path]:
        try:
            normalized, report = self.validator.validate_and_normalize(table)
            output_dir = self.run_manager.paths.outputs_dir
            output_dir.mkdir(parents=True, exist_ok=True)

            validation_path = output_dir / "validation_report.json"
            validation_path.write_text(
                json.dumps(report.to_dict(), ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )

            parquet_path = output_dir / "audited_edges.parquet"
            self._write_parquet(normalized, parquet_path)

            preview_path = output_dir / "audited_edges_preview.csv"
            self._build_preview(normalized).to_csv(
                preview_path,
                index=False,
                encoding="utf-8-sig",
            )

            summary_path = output_dir / "summary.md"
            summary_path.write_text(
                self._build_summary(
                    normalized,
                    report,
                    adapter_metadata=adapter_metadata or {},
                    summary_notes=summary_notes or [],
                ),
                encoding="utf-8",
            )

            outputs = {
                "audited_edges_parquet": str(parquet_path),
                "audited_edges_preview_csv": str(preview_path),
                "summary_markdown": str(summary_path),
                "validation_report_json": str(validation_path),
            }
            self.run_manager.update(
                status="COMPLETED",
                metadata={
                    "adapter_metadata": adapter_metadata or {},
                    "n_edges": int(len(normalized)),
                },
                outputs=outputs,
                validation=report.to_dict(),
            )

            return {
                "parquet": parquet_path,
                "preview_csv": preview_path,
                "summary": summary_path,
                "validation_report": validation_path,
                "manifest": self.run_manager.paths.manifest_path,
            }
        except Exception as exc:
            self.run_manager.update(
                status="FAILED",
                metadata={
                    "failure_type": type(exc).__name__,
                    "failure_message": str(exc),
                },
            )
            if isinstance(exc, OutputWriteError):
                raise
            raise OutputWriteError(
                f"Failed to write standardized audit outputs: {exc}"
            ) from exc

    @staticmethod
    def _write_parquet(table: pd.DataFrame, path: Path) -> None:
        has_pyarrow = importlib.util.find_spec("pyarrow") is not None
        has_fastparquet = importlib.util.find_spec("fastparquet") is not None
        if not (has_pyarrow or has_fastparquet):
            raise OutputWriteError(
                "Parquet output requires pyarrow or fastparquet. Install pyarrow with: pip install pyarrow"
            )

        serializable = table.copy()
        for column in ["warning_codes", "evidence_scope", "method_specific_metrics"]:
            if column in serializable.columns:
                serializable[column] = serializable[column].map(
                    lambda value: json.dumps(
                        value,
                        ensure_ascii=False,
                        sort_keys=True,
                        default=str,
                    )
                )
        serializable.to_parquet(
            path,
            index=False,
            engine="pyarrow" if has_pyarrow else "fastparquet",
        )

    def _build_preview(self, table: pd.DataFrame) -> pd.DataFrame:
        preview = table.copy()
        sort_columns, ascending = [], []
        if "subtype" in preview.columns:
            sort_columns.append("subtype")
            ascending.append(True)
        if "candidate_rank" in preview.columns and preview["candidate_rank"].notna().any():
            sort_columns.append("candidate_rank")
            ascending.append(True)
        elif "native_score" in preview.columns and preview["native_score"].notna().any():
            sort_columns.append("native_score")
            ascending.append(False)
        if sort_columns:
            preview = preview.sort_values(sort_columns, ascending=ascending, kind="stable")
        for column in ["warning_codes", "evidence_scope", "method_specific_metrics"]:
            if column in preview.columns:
                preview[column] = preview[column].map(
                    lambda value: json.dumps(
                        value,
                        ensure_ascii=False,
                        sort_keys=True,
                        default=str,
                    )
                )
        return preview.head(self.preview_rows)

    def _build_summary(
        self,
        table: pd.DataFrame,
        report: ValidationReport,
        *,
        adapter_metadata: dict[str, Any],
        summary_notes: list[str],
    ) -> str:
        dataset = str(table["dataset"].iloc[0])
        methods = sorted(table["method"].astype(str).unique())
        subtypes = sorted(table["subtype"].astype(str).unique().tolist())
        lines = [
            "# Native Audit Summary",
            "",
            "## Run overview",
            "",
            f"- Run ID: `{self.run_manager.run_id}`",
            f"- Dataset: `{dataset}`",
            f"- Method: `{', '.join(methods)}`",
            f"- Subtypes: `{', '.join(subtypes)}`",
            f"- Audited edges: `{len(table)}`",
            f"- Generated at: `{datetime.now().isoformat(timespec='seconds')}`",
            f"- Schema validation: `{'PASSED' if report.passed else 'FAILED'}`",
            "",
            "## Native status distribution",
            "",
            "| Status | Edge count | Fraction |",
            "|---|---:|---:|",
        ]

        status_counts = table["native_status"].astype(str).value_counts(dropna=False)
        for status, count in status_counts.items():
            lines.append(f"| {status} | {int(count)} | {count / len(table):.3f} |")

        lines.extend(["", "## Status distribution by subtype", ""])
        crosstab = pd.crosstab(
            table["subtype"].astype(str),
            table["native_status"].astype(str),
        )
        lines.append(
            self._dataframe_to_markdown(crosstab.reset_index())
            if not crosstab.empty
            else "No subtype-level status table is available."
        )

        warning_counter = Counter()
        for value in table["warning_codes"]:
            warning_counter.update(normalize_warning_codes(value))

        lines.extend(["", "## Most frequent warnings", ""])
        if warning_counter:
            lines.extend(["| Warning code | Edge count |", "|---|---:|"])
            for warning, count in warning_counter.most_common(15):
                lines.append(f"| {warning} | {count} |")
        else:
            lines.append("No warning codes were recorded.")

        lines.extend(["", "## Compact edge preview", ""])
        compact_columns = [
            column
            for column in [
                "subtype", "gene_a", "gene_b", "candidate_rank",
                "base_edge_score", "native_score", "native_status",
            ]
            if column in table.columns
        ]
        compact = table.copy()
        if "native_score" in compact.columns and compact["native_score"].notna().any():
            compact = compact.sort_values(
                ["subtype", "native_score"], ascending=[True, False], kind="stable"
            )
        elif "candidate_rank" in compact.columns and compact["candidate_rank"].notna().any():
            compact = compact.sort_values(
                ["subtype", "candidate_rank"], ascending=[True, True], kind="stable"
            )
        compact = compact.groupby("subtype", group_keys=False).head(5)[compact_columns]
        lines.append(self._dataframe_to_markdown(compact))

        lines.extend([
            "",
            "## Validation information",
            "",
            f"- Errors: `{len(report.errors)}`",
            f"- Warnings: `{len(report.warnings)}`",
            f"- Normalization operations: `{len(report.normalization_notes)}`",
        ])
        if report.normalization_notes:
            lines.extend(["", "Normalization notes:"])
            lines.extend(f"- {note}" for note in report.normalization_notes[:20])

        if adapter_metadata:
            lines.extend([
                "",
                "## Adapter metadata",
                "",
                "```json",
                json.dumps(adapter_metadata, ensure_ascii=False, indent=2, default=str),
                "```",
            ])
        if summary_notes:
            lines.extend(["", "## Audit notes", ""])
            lines.extend(f"- {note}" for note in summary_notes)

        lines.extend([
            "",
            "## Interpretation boundary",
            "",
            "This report evaluates whether the source network method can stably support each edge under its own construction logic. A high native reliability status is not equivalent to external biological truth. Graph-context auditing and external biological validation are performed in later stages.",
            "",
        ])
        return "\n".join(lines)

    @staticmethod
    def _dataframe_to_markdown(table: pd.DataFrame) -> str:
        if table.empty:
            return "No rows are available."
        display = table.copy()
        display.columns = [str(column) for column in display.columns]
        headers = [str(column) for column in display.columns]
        lines = [
            "| " + " | ".join(headers) + " |",
            "|" + "|".join("---" for _ in headers) + "|",
        ]
        for _, row in display.iterrows():
            values = []
            for value in row.tolist():
                if pd.isna(value):
                    text = ""
                elif isinstance(value, float):
                    text = f"{value:.4f}"
                else:
                    text = str(value)
                values.append(text.replace("|", "\\|").replace("\n", " "))
            lines.append("| " + " | ".join(values) + " |")
        return "\n".join(lines)
