from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import os
import subprocess
import time

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GRNFormerConfig:
    repo: Path
    checkpoint: Path
    python_executable: str
    coexpression_threshold: float = 0.1
    max_subgraph_size: int = 100
    cuda_visible_devices: str = "1"
    omp_threads: int = 1

    def validate(self) -> None:
        repo = Path(self.repo)
        ckpt = Path(self.checkpoint)
        if not repo.exists():
            raise FileNotFoundError(f"GRNFormer repository not found: {repo}")
        if not (repo / "infer_grn.py").exists():
            raise FileNotFoundError(f"infer_grn.py not found under {repo}")
        if not ckpt.exists():
            raise FileNotFoundError(f"GRNFormer checkpoint not found: {ckpt}")
        if self.coexpression_threshold < 0:
            raise ValueError("coexpression_threshold must be >= 0.")
        if self.max_subgraph_size < 2:
            raise ValueError("max_subgraph_size must be >= 2.")
        if self.omp_threads < 1:
            raise ValueError("omp_threads must be >= 1.")


def read_tf_list(path: Path) -> list[str]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    text = path.read_text(encoding="utf-8", errors="ignore")
    tokens: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        for chunk in line.replace(",", " ").split():
            x = chunk.strip().strip('"').strip("'")
            if x:
                tokens.append(x.upper())
    return sorted(set(tokens))


def normalize_sample_by_gene(expression: pd.DataFrame) -> pd.DataFrame:
    x = expression.copy()
    if x.shape[1] > 1:
        first = str(x.columns[0]).strip().lower()
        if first in {"sample", "sample_id", "sampleid", "id", "index", "unnamed: 0"}:
            x = x.drop(columns=[x.columns[0]])

    x.columns = [str(c).strip().upper() for c in x.columns]
    if len(set(x.columns)) != len(x.columns):
        raise ValueError("Duplicate gene names after uppercasing.")

    x = x.apply(pd.to_numeric, errors="coerce")
    if x.isna().any().any():
        raise ValueError("Expression contains NaN/non-numeric values.")
    return x


def skeleton_key(a: str, b: str) -> str:
    a, b = str(a), str(b)
    return "__".join(sorted((a, b)))


def build_skeleton_ranking(edges: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse reciprocal directed TF->target scores to one benchmark skeleton.

    The skeleton score is the maximum GRNFormer score among available directions.
    The representative direction is the direction attaining that maximum.
    Deterministic lexical tie-breaking is used only for exact score ties.

    IMPORTANT: this is a ranking/capacity representation, not biological truth.
    """
    if edges.empty:
        return pd.DataFrame(
            columns=[
                "skeleton_key", "gene_a", "gene_b", "skeleton_score",
                "representative_direction", "skeleton_rank"
            ]
        )

    tmp = edges.copy()
    tmp = tmp.sort_values(
        ["skeleton_key", "base_edge_score", "gene_a", "gene_b"],
        ascending=[True, False, True, True],
        kind="mergesort",
    )
    best = tmp.drop_duplicates("skeleton_key", keep="first").copy()
    best = best.rename(columns={"base_edge_score": "skeleton_score"})
    best["representative_direction"] = best["gene_a"] + "__TO__" + best["gene_b"]
    best = best.sort_values(
        ["skeleton_score", "skeleton_key"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    best["skeleton_rank"] = np.arange(1, len(best) + 1, dtype=int)
    return best[
        [
            "skeleton_key", "gene_a", "gene_b", "skeleton_score",
            "representative_direction", "skeleton_rank"
        ]
    ]


class GRNFormerBridge:
    """
    Reusable wrapper around official GRNFormer inference.

    v1.1 semantic correction:
      GRNFormer is treated as a dense edge-SCORING model over its admissible
      TF->target universe. `probability > 0` is NOT an edge-selection rule.

    Formal candidate semantics:
      source ∈ frozen TF annotation
      target ∈ frozen BRCA gene universe
      source != target
      finite GRNFormer score

    Candidate ranking:
      descending GRNFormer probability, then deterministic lexical tie-break.

    For benchmark skeleton ranking, reciprocal directions are collapsed using
    the maximum score. Native Audit remains direction-aware.
    """

    def __init__(self, config: GRNFormerConfig):
        config.validate()
        self.config = config

    def prepare_run_inputs(
        self,
        expression_sample_by_gene: pd.DataFrame,
        tf_universe: Iterable[str],
        run_dir: Path,
    ) -> tuple[Path, Path, list[str]]:
        x = normalize_sample_by_gene(expression_sample_by_gene)
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)

        genes = [str(c).upper() for c in x.columns]
        gene_set = set(genes)
        tf_overlap = sorted(gene_set.intersection({str(t).upper() for t in tf_universe}))
        if not tf_overlap:
            raise RuntimeError("No transcription factors overlap the expression gene universe.")

        gx = x.T.copy()
        gx.index.name = "Gene"
        gx.columns = [f"S{i:04d}" for i in range(gx.shape[1])]

        exp_path = run_dir / "ExpressionData.csv"
        tf_path = run_dir / "TFs.csv"
        gx.to_csv(exp_path)
        pd.Series(tf_overlap).to_csv(tf_path, index=False, header=False)
        return exp_path, tf_path, tf_overlap

    def run_inference(
        self,
        expression_sample_by_gene: pd.DataFrame,
        tf_universe: Iterable[str],
        run_dir: Path,
    ) -> dict:
        run_dir = Path(run_dir)
        exp_path, tf_path, tf_overlap = self.prepare_run_inputs(
            expression_sample_by_gene, tf_universe, run_dir
        )

        raw_path = run_dir / "predicted_edges_raw.csv"
        scored_path = run_dir / "scored_directed_candidates.csv"
        skeleton_path = run_dir / "scored_skeleton_ranking.csv"
        log_path = run_dir / "grnformer_inference.log"

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(self.config.cuda_visible_devices)
        env["OMP_NUM_THREADS"] = str(self.config.omp_threads)
        env["MKL_NUM_THREADS"] = str(self.config.omp_threads)
        env["OPENBLAS_NUM_THREADS"] = str(self.config.omp_threads)
        env["NUMEXPR_NUM_THREADS"] = str(self.config.omp_threads)
        env.setdefault("WANDB_MODE", "disabled")

        cmd = [
            str(self.config.python_executable),
            str(Path(self.config.repo) / "infer_grn.py"),
            "--exp_file", str(exp_path),
            "--tf_file", str(tf_path),
            "--output_file", str(raw_path),
            "--ckpt_path", str(Path(self.config.checkpoint).resolve()),
            "--coexpression_threshold", str(self.config.coexpression_threshold),
            "--max_subgraph_size", str(self.config.max_subgraph_size),
        ]

        start = time.time()
        with log_path.open("w", encoding="utf-8") as log:
            log.write("COMMAND:\n" + " ".join(cmd) + "\n\n")
            log.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=str(Path(self.config.repo).resolve()),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
            returncode = proc.wait()

        runtime_sec = time.time() - start
        if returncode != 0:
            raise RuntimeError(
                f"GRNFormer inference failed with return code {returncode}. See {log_path}"
            )
        if not raw_path.exists():
            raise RuntimeError(f"GRNFormer completed but did not create {raw_path}")

        raw = pd.read_csv(raw_path)
        required = {"gene1", "gene2", "probability"}
        if not required.issubset(raw.columns):
            raise RuntimeError(
                f"Unexpected GRNFormer output columns: {list(raw.columns)}; "
                f"expected at least {sorted(required)}"
            )

        raw["gene1"] = raw["gene1"].astype(str).str.strip().str.upper()
        raw["gene2"] = raw["gene2"].astype(str).str.strip().str.upper()
        raw["probability"] = pd.to_numeric(raw["probability"], errors="coerce")

        x = normalize_sample_by_gene(expression_sample_by_gene)
        gene_set = set(x.columns)
        tf_set = set(tf_overlap)

        # v1.1: no probability > 0 filter.
        edges = raw[
            raw["gene1"].isin(tf_set)
            & raw["gene1"].isin(gene_set)
            & raw["gene2"].isin(gene_set)
            & (raw["gene1"] != raw["gene2"])
            & raw["probability"].notna()
            & np.isfinite(raw["probability"])
        ].copy()

        edges = edges.rename(
            columns={
                "gene1": "gene_a",
                "gene2": "gene_b",
                "probability": "base_edge_score",
            }
        )
        edges["directed"] = True
        edges["base_edge_score_type"] = "grnformer_probability"
        edges["candidate_semantics"] = "dense_scored_tf_to_target_universe"
        edges["edge_key"] = edges["gene_a"] + "__TO__" + edges["gene_b"]
        edges["skeleton_key"] = [
            skeleton_key(a, b) for a, b in zip(edges["gene_a"], edges["gene_b"])
        ]

        edges = (
            edges.sort_values(
                ["base_edge_score", "gene_a", "gene_b"],
                ascending=[False, True, True],
                kind="mergesort",
            )
            .drop_duplicates("edge_key", keep="first")
            .reset_index(drop=True)
        )
        edges["candidate_rank"] = np.arange(1, len(edges) + 1, dtype=int)
        edges.to_csv(scored_path, index=False)

        skeletons = build_skeleton_ranking(edges)
        skeletons.to_csv(skeleton_path, index=False)

        scores = edges["base_edge_score"].to_numpy(dtype=float)
        diagnostics = {
            "n_scored_directed_candidates": int(len(edges)),
            "n_scored_unique_skeletons": int(len(skeletons)),
            "n_positive_score_directed_candidates": int(np.sum(scores > 0)),
            "n_zero_score_directed_candidates": int(np.sum(scores == 0)),
            "n_negative_score_directed_candidates": int(np.sum(scores < 0)),
            "n_unique_score_values": int(pd.Series(scores).nunique(dropna=True)),
            "score_min": float(np.min(scores)) if len(scores) else None,
            "score_median": float(np.median(scores)) if len(scores) else None,
            "score_max": float(np.max(scores)) if len(scores) else None,
        }

        return {
            "edges": edges,
            "skeletons": skeletons,
            "raw_output": raw,
            "tf_overlap": tf_overlap,
            "n_tf_overlap": len(tf_overlap),
            "runtime_sec": runtime_sec,
            "raw_output_path": str(raw_path),
            "scored_candidates_path": str(scored_path),
            "skeleton_ranking_path": str(skeleton_path),
            "log_path": str(log_path),
            "score_diagnostics": diagnostics,
        }
