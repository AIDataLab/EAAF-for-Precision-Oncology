"""Command line entry point for a single dataset, subtype and native-audit method."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path
from uuid import uuid4

import pandas as pd

import core
from adapters.base import AuditContext
from core.output_writer import NativeAuditOutputWriter
from core.run_manager import RunManager

from .adapters import BUILTINS, _sha256, load_adapter
from .engine import audit
from .protocol import AuditProtocol, ReplayMode


def _separator(path: Path) -> str:
    if path.suffix.lower() == ".tsv":
        return "\t"
    if path.suffix.lower() == ".csv":
        return ","
    raise ValueError(f"Expected a CSV or TSV input: {path}")


def _read_expression(path: Path, sample_id: str) -> pd.DataFrame:
    sep = _separator(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream, delimiter=sep), [])
    if len(set(header)) != len(header):
        raise ValueError("Expression contains duplicate column names.")
    id_column = sample_id or ("sample_id" if "sample_id" in header else None)
    if id_column and id_column not in header:
        raise ValueError(f"Sample ID column is missing: {id_column}")
    expression = pd.read_csv(path, sep=sep, dtype={id_column: str} if id_column else None, keep_default_na=False)
    if id_column:
        if expression[id_column].str.strip().eq("").any():
            raise ValueError("Sample identifiers cannot be empty.")
        expression = expression.set_index(id_column)
    return expression


def _read_candidates(path: Path | None) -> pd.DataFrame | None:
    if path is None:
        return None
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(
        path, sep=_separator(path), dtype={"gene_a": str, "gene_b": str}, keep_default_na=False,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, help=f"{', '.join(BUILTINS)} or trusted module:factory")
    parser.add_argument("--options", type=Path, help="JSON options passed to the adapter factory")
    parser.add_argument("--expression", type=Path, required=True, help="Samples-by-genes CSV or TSV for one subtype")
    parser.add_argument("--sample-id-column", default="", help="Defaults to sample_id if that column is present")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--subtype", required=True)
    parser.add_argument("--candidates", type=Path, help="Optional locked candidate data with gene_a and gene_b")
    parser.add_argument("--output-root", type=Path, required=True, help="Directory for the new runs/ and cache/ folders")
    parser.add_argument("--mode", choices=[mode.value for mode in ReplayMode])
    parser.add_argument("--top-k", type=int, required=True)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--bootstrap", type=int, default=100)
    parser.add_argument("--deletion-repeats", type=int, default=30)
    parser.add_argument("--deletion-fraction", type=float, default=0.20)
    parser.add_argument("--min-valid-fraction", type=float, default=0.80)
    parser.add_argument("--high-selection-rate", type=float, default=0.80)
    parser.add_argument("--low-selection-rate", type=float, default=0.50)
    parser.add_argument("--include-boundary-ties", action="store_true")
    args = parser.parse_args(argv)
    manager = None
    try:
        if not args.dataset.strip() or not args.subtype.strip():
            raise ValueError("Dataset and subtype must be non-empty.")
        if not any(importlib.util.find_spec(module) for module in ("pyarrow", "fastparquet")):
            raise RuntimeError("Install pyarrow to write the shared native audit Parquet file.")
        options = json.loads(args.options.read_text(encoding="utf-8-sig")) if args.options else {}
        if not isinstance(options, dict):
            raise ValueError("Adapter options must be a JSON object.")
        adapter = load_adapter(args.adapter, options)
        expression = _read_expression(args.expression, args.sample_id_column)
        candidates = _read_candidates(args.candidates)
        protocol = AuditProtocol(
            top_k=args.top_k, seed=args.seed, bootstrap_repeats=args.bootstrap,
            deletion_repeats=args.deletion_repeats, deletion_fraction=args.deletion_fraction,
            min_valid_fraction=args.min_valid_fraction, high_selection_rate=args.high_selection_rate,
            low_selection_rate=args.low_selection_rate, include_boundary_ties=args.include_boundary_ties,
            mode=ReplayMode(args.mode) if args.mode else None,
        )
        protocol.validate(len(expression), adapter.capabilities.resolve(protocol.mode))
        manager = RunManager(
            args.output_root, args.dataset, "native_audit", method=adapter.capabilities.method,
            run_id=f"shared_native_{uuid4().hex}",
            metadata={
                "subtype": args.subtype,
                "adapter_entry": args.adapter,
                "expression_sha256": _sha256(args.expression),
                "candidates_sha256": _sha256(args.candidates) if args.candidates else None,
                "adapter_options_sha256": _sha256(args.options) if args.options else None,
            },
        )
        context = AuditContext(
            run_id=manager.run_id,
            dataset=args.dataset,
            subtype=args.subtype,
            output_dir=manager.paths.outputs_dir,
            cache_dir=manager.paths.cache_dir,
            random_seed=protocol.seed,
            bootstrap_repeats=protocol.bootstrap_repeats,
            delete_repeats=protocol.deletion_repeats,
            delete_fraction=protocol.deletion_fraction,
        )
        result = audit(adapter, expression, context, protocol, candidates)
        manager.update(metadata={"shared_native_audit": result.manifest})
        writer = NativeAuditOutputWriter(Path(core.__file__).resolve().parent.parent, manager)
        outputs = writer.write(result.edges, adapter_metadata=result.manifest["capabilities"])
        all_failed = result.edges["native_status"].eq("AUDIT_FAILED").all()
        if all_failed:
            manager.update(status="FAILED", metadata={"failure_message": "All perturbations failed."})
        elif any(result.manifest["failed_repeats"].values()):
            manager.update(status="COMPLETED_WITH_PERTURBATION_FAILURES")
        print(outputs["parquet"])
        print(outputs["manifest"])
        return 1 if all_failed else 0
    except Exception as error:
        if manager:
            manager.update(status="FAILED", metadata={"failure_type": type(error).__name__, "failure_message": str(error)})
        parser.exit(1, f"{type(error).__name__}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
