#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROTOCOL = "EXTERNAL_COHORT_ACQUISITION_HARMONIZATION_V1_0"

ROOT0 = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
STEP355_DIR0 = (
    ROOT0
    / "runs/fourcancer_mechanism/355_reactome_hallmark_corroboration_v1_1"
)
STEP370_DIR0 = (
    ROOT0
    / "runs/fourcancer_mechanism/370_independent_cohort_transfer_preflight_v1_0"
)
OUT0 = (
    ROOT0
    / "runs/fourcancer_mechanism/371_external_cohort_acquisition_harmonization_v1_0"
)

DATASETS = ["GBM", "LGG", "OV"]

COHORTS = {
    "GBM": {
        "gse": "GSE108474",
        "cohort": "REMBRANDT",
        "platform": "GPL570",
        "formal_gene_count": 71,
        "expected_discovery_candidate_count": 5,
        "supplementary": {
            "clinical": "GSE108474_REMBRANDT_clinical.data.txt.gz",
            "biospecimen": "GSE108474_REMBRANDT_biospecimen_mapping_GEO.txt.gz",
        },
    },
    "LGG": {
        "gse": "GSE16011",
        "cohort": "Gravendeel",
        "platform": "GPL8542",
        "formal_gene_count": 66,
        "expected_discovery_candidate_count": 4,
        "supplementary": {},
    },
    "OV": {
        "gse": "GSE9891",
        "cohort": "AOCS_Tothill",
        "platform": "GPL570",
        "formal_gene_count": 50,
        "expected_discovery_candidate_count": 3,
        "supplementary": {
            "clinical": "GSE9891_clinical_anns.csv",
        },
    },
}

EXPECTED_SERIES_SAMPLE_COUNTS = {
    "GSE108474": None,   # REMBRANDT series is larger/mixed brain-cancer; filter later.
    "GSE16011": 284,     # 276 glioma + 8 controls.
    "GSE9891": 285,
}

NCBI_GENE_INFO_URL = (
    "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/"
    "Homo_sapiens.gene_info.gz"
)

USER_AGENT = "gesubnet-step371/1.0"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def archive_existing(outdir: Path) -> Path | None:
    if not outdir.exists() or not any(outdir.iterdir()):
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dst = (
        outdir.parent
        / "_371_previous_outputs"
        / f"{outdir.name}_{stamp}"
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(outdir), str(dst))
    return dst


def gse_prefix(gse: str) -> str:
    m = re.fullmatch(r"(GSE)(\d+)", gse)
    if not m:
        raise ValueError(gse)
    n = m.group(2)
    if len(n) <= 3:
        return "GSEnnn"
    return "GSE" + n[:-3] + "nnn"


def series_matrix_url(gse: str) -> str:
    return (
        f"https://ftp.ncbi.nlm.nih.gov/geo/series/"
        f"{gse_prefix(gse)}/{gse}/matrix/{gse}_series_matrix.txt.gz"
    )


def supplementary_url(gse: str, filename: str) -> str:
    return (
        f"https://ftp.ncbi.nlm.nih.gov/geo/series/"
        f"{gse_prefix(gse)}/{gse}/suppl/{filename}"
    )


def platform_data_url(gpl: str) -> str:
    return (
        "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?"
        + f"acc={gpl}&targ=self&view=data&form=text"
    )


def download(
    url: str,
    path: Path,
    retries: int = 4,
) -> tuple[str, str]:
    """
    Returns (status, error).
    Existing nonempty files are reused and re-hashed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.is_file() and path.stat().st_size > 0:
        return "REUSED_EXISTING", ""

    tmp = path.with_suffix(path.suffix + ".part")
    if tmp.exists():
        tmp.unlink()

    last_error = ""

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": USER_AGENT},
            )
            with urllib.request.urlopen(req, timeout=120) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)

            if tmp.stat().st_size <= 0:
                raise RuntimeError("downloaded zero bytes")

            tmp.replace(path)
            return "DOWNLOADED", ""

        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if tmp.exists():
                tmp.unlink()
            if attempt < retries:
                time.sleep(2 ** attempt)

    return "FAIL", last_error


def read_gzip_or_text_lines(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            yield line.rstrip("\n")


def parse_series_matrix(
    path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Return:
      expression probe x sample
      sample metadata
      diagnostics
    """
    sample_meta: dict[str, list[str]] = {}
    table_lines: list[str] = []
    in_table = False

    for line in read_gzip_or_text_lines(path):
        if line.startswith("!series_matrix_table_begin"):
            in_table = True
            continue
        if line.startswith("!series_matrix_table_end"):
            in_table = False
            break

        if in_table:
            table_lines.append(line)
            continue

        if line.startswith("!Sample_"):
            parts = next(csv.reader([line], delimiter="\t", quotechar='"'))
            base_key = parts[0].lstrip("!")
            vals = [x.strip() for x in parts[1:]]

            # GEO can repeat fields such as !Sample_characteristics_ch1 many
            # times, once for each characteristic. Preserve each row as a
            # separate aligned metadata field instead of concatenating them.
            key = base_key
            if key in sample_meta:
                suffix = 2
                while f"{base_key}_{suffix}" in sample_meta:
                    suffix += 1
                key = f"{base_key}_{suffix}"

            sample_meta[key] = vals

    if not table_lines:
        raise RuntimeError(
            f"No expression table found in GEO series matrix: {path}"
        )

    expression = pd.read_csv(
        io.StringIO("\n".join(table_lines)),
        sep="\t",
        quotechar='"',
        dtype={0: str},
    )

    if expression.shape[1] < 2:
        raise RuntimeError(
            f"Invalid series-matrix expression table: {path}"
        )

    id_col = expression.columns[0]
    expression = expression.rename(columns={id_col: "probe_id"})
    expression["probe_id"] = expression["probe_id"].astype(str)

    for c in expression.columns[1:]:
        expression[c] = pd.to_numeric(
            expression[c],
            errors="coerce",
        )

    sample_ids = [str(c) for c in expression.columns[1:]]
    meta_rows = {
        "geo_accession": sample_ids,
    }

    # GEO metadata arrays should align to sample columns. Keep all aligned rows.
    for key, vals in sample_meta.items():
        if len(vals) == len(sample_ids):
            out_key = key
            if out_key in meta_rows:
                out_key = "geo_" + out_key
            meta_rows[out_key] = vals

    metadata = pd.DataFrame(meta_rows)

    diag = {
        "probe_rows": int(len(expression)),
        "sample_columns": int(len(sample_ids)),
        "aligned_sample_metadata_fields": int(len(metadata.columns) - 1),
    }

    return expression, metadata, diag


def parse_platform_table(
    path: Path,
) -> pd.DataFrame:
    """
    GEO view=data&form=text usually returns a tabular platform table.
    Ignore comment/control lines and find the first plausible header.
    """
    lines = path.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines()

    data_lines = [
        line for line in lines
        if line.strip()
        and not line.startswith("!")
        and not line.startswith("^")
        and not line.startswith("#")
    ]

    if not data_lines:
        raise RuntimeError(
            f"No platform data lines: {path}"
        )

    # Find header beginning with ID.
    start = None
    for i, line in enumerate(data_lines):
        first = line.split("\t", 1)[0].strip().strip('"')
        if first.upper() in {"ID", "ID_REF"}:
            start = i
            break

    if start is None:
        raise RuntimeError(
            f"Cannot find platform header in {path}"
        )

    return pd.read_csv(
        io.StringIO("\n".join(data_lines[start:])),
        sep="\t",
        dtype=str,
        low_memory=False,
    )


def read_gene_info(path: Path) -> dict[str, str]:
    df = pd.read_csv(
        path,
        sep="\t",
        compression="gzip",
        dtype=str,
        low_memory=False,
    )

    geneid_col = None
    symbol_col = None

    for c in df.columns:
        norm = str(c).lstrip("#").strip().lower()
        if norm == "geneid":
            geneid_col = c
        if norm == "symbol":
            symbol_col = c

    if geneid_col is None or symbol_col is None:
        raise RuntimeError(
            "NCBI gene_info missing GeneID/Symbol"
        )

    sub = df[
        [geneid_col, symbol_col]
    ].dropna()

    return dict(
        zip(
            sub[geneid_col].astype(str),
            sub[symbol_col].astype(str).str.upper(),
        )
    )


def choose_column(
    columns: list[str],
    candidates: list[str],
) -> str | None:
    norm_map = {
        re.sub(r"[^a-z0-9]+", "", str(c).lower()): c
        for c in columns
    }
    for x in candidates:
        k = re.sub(r"[^a-z0-9]+", "", x.lower())
        if k in norm_map:
            return norm_map[k]
    return None


def build_probe_to_symbols(
    platform: pd.DataFrame,
    gpl: str,
    entrez_to_symbol: dict[str, str],
) -> dict[str, set[str]]:
    cols = list(platform.columns)
    id_col = choose_column(
        cols,
        ["ID", "ID_REF"],
    )
    if id_col is None:
        raise RuntimeError(
            f"{gpl}: no platform probe ID column"
        )

    symbol_col = choose_column(
        cols,
        [
            "Gene Symbol",
            "GENE_SYMBOL",
            "SYMBOL",
            "Symbol",
        ],
    )
    entrez_col = choose_column(
        cols,
        [
            "ENTREZ_GENE_ID",
            "Entrez Gene",
            "Entrez_Gene_ID",
            "GeneID",
        ],
    )

    mapping: dict[str, set[str]] = {}

    for _, r in platform.iterrows():
        probe = str(r[id_col]).strip()
        if not probe or probe.lower() == "nan":
            continue

        symbols: set[str] = set()

        if symbol_col is not None:
            val = str(r.get(symbol_col, ""))
            for token in re.split(
                r"\s*///\s*|\s*//\s*|[;,|]",
                val,
            ):
                token = token.strip().upper()
                if (
                    token
                    and token not in {"---", "NA", "NAN", "NULL"}
                    and re.fullmatch(r"[A-Z0-9_.-]+", token)
                ):
                    symbols.add(token)

        if not symbols and entrez_col is not None:
            val = str(r.get(entrez_col, ""))
            for token in re.findall(r"\b\d+\b", val):
                sym = entrez_to_symbol.get(token)
                if sym:
                    symbols.add(sym)

        # GPL8542 custom CDF: probe ID itself often starts with Entrez GeneID.
        if not symbols and gpl == "GPL8542":
            m = re.match(r"^(\d+)(?:_at)?$", probe)
            if m:
                sym = entrez_to_symbol.get(m.group(1))
                if sym:
                    symbols.add(sym)

        if symbols:
            mapping[probe] = symbols

    if not mapping:
        raise RuntimeError(
            f"{gpl}: zero probe-to-symbol mappings"
        )

    return mapping


def harmonize_expression(
    probe_expression: pd.DataFrame,
    probe_to_symbols: dict[str, set[str]],
    formal_genes: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    formal_set = set(formal_genes)

    rows = []
    coverage_rows = []

    probe_ids = probe_expression["probe_id"].astype(str)
    probe_index = {
        p: i for i, p in enumerate(probe_ids)
    }

    symbol_to_probe_idx: dict[str, list[int]] = {
        g: [] for g in formal_genes
    }

    for probe, symbols in probe_to_symbols.items():
        if probe not in probe_index:
            continue
        idx = probe_index[probe]
        for sym in symbols & formal_set:
            symbol_to_probe_idx[sym].append(idx)

    sample_cols = list(
        probe_expression.columns[1:]
    )

    out = pd.DataFrame(
        index=sample_cols
    )

    for g in formal_genes:
        idxs = sorted(
            set(symbol_to_probe_idx[g])
        )
        if not idxs:
            coverage_rows.append({
                "gene": g,
                "mapped_probe_count": 0,
                "measured": False,
            })
            continue

        vals = probe_expression.iloc[
            idxs,
            1:,
        ].to_numpy(
            dtype=float
        )

        # Median across probes, preserving NaN where all probes are missing.
        with np.errstate(all="ignore"):
            agg = np.nanmedian(
                vals,
                axis=0,
            )

        out[g] = agg
        coverage_rows.append({
            "gene": g,
            "mapped_probe_count": int(len(idxs)),
            "measured": True,
        })

    out.index.name = "geo_accession"
    out = out.reset_index()

    coverage = pd.DataFrame(
        coverage_rows
    )

    return out, coverage


def flatten_metadata_text(row: pd.Series) -> str:
    vals = []
    for k, v in row.items():
        if k == "geo_accession":
            continue
        if pd.isna(v):
            continue
        vals.append(str(v))
    return " | ".join(vals).lower()


def auto_sample_eligibility(
    dataset: str,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """
    Conservative, text-only eligibility pre-screen.
    Ambiguous samples are NEEDS_REVIEW, never silently included.
    """
    rows = []

    for _, r in metadata.iterrows():
        text = flatten_metadata_text(r)

        if dataset == "OV":
            # GSE9891 overall design is explicitly ovarian tumor samples.
            status = "ELIGIBLE_BY_SERIES_DESIGN"
            reason = (
                "GSE9891 series design is ovarian tumour expression profiling; "
                "clinical metadata still retained for audit."
            )

        elif dataset == "LGG":
            exclude = any(
                x in text
                for x in [
                    "control",
                    "normal brain",
                    "non-tumor",
                    "nontumor",
                    "glioblastoma",
                    "grade iv",
                    "grade 4",
                ]
            )
            lower_grade = any(
                x in text
                for x in [
                    "grade ii",
                    "grade 2",
                    "grade iii",
                    "grade 3",
                    "oligodendroglioma",
                    "oligoastrocytoma",
                    "astrocytoma",
                ]
            )

            if exclude:
                status = "EXCLUDE"
                reason = "control/normal/GBM/grade-IV metadata pattern"
            elif lower_grade:
                status = "ELIGIBLE_METADATA_SUPPORTED"
                reason = "lower-grade glioma metadata pattern"
            else:
                status = "NEEDS_REVIEW"
                reason = "grade/histology not safely resolved from series-matrix metadata"

        elif dataset == "GBM":
            if any(
                x in text
                for x in [
                    "glioblastoma",
                    "gbm",
                ]
            ):
                status = "ELIGIBLE_METADATA_SUPPORTED"
                reason = "GBM/glioblastoma metadata pattern"
            elif any(
                x in text
                for x in [
                    "normal",
                    "control",
                    "oligodendro",
                    "astrocytoma",
                ]
            ):
                status = "EXCLUDE"
                reason = "non-GBM brain/control metadata pattern"
            else:
                status = "NEEDS_REVIEW"
                reason = "REMBRANDT disease state not safely resolved from series-matrix metadata"

        else:
            raise ValueError(dataset)

        rows.append({
            "dataset": dataset,
            "geo_accession": str(r["geo_accession"]),
            "auto_eligibility_status": status,
            "auto_eligibility_reason": reason,
        })

    return pd.DataFrame(rows)


def read_formal_genes(
    root: Path,
    dataset: str,
    expected: int,
) -> list[str]:
    path = (
        root
        / "network_inputs"
        / dataset
        / "expression_supported_v1"
        / f"{dataset}_gene_universe.txt"
    )
    if not path.is_file():
        raise FileNotFoundError(path)
    genes = [
        x.strip().upper()
        for x in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if x.strip()
    ]
    if len(genes) != expected:
        raise RuntimeError(
            f"{dataset}: formal gene count {len(genes)} != {expected}"
        )
    return genes


def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--root",
        type=Path,
        default=ROOT0,
    )
    ap.add_argument(
        "--step355-dir",
        type=Path,
        default=STEP355_DIR0,
    )
    ap.add_argument(
        "--step370-dir",
        type=Path,
        default=STEP370_DIR0,
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=OUT0,
    )
    ap.add_argument(
        "--archive-incompatible",
        action="store_true",
    )
    ap.add_argument(
        "--reuse-downloads",
        action="store_true",
        help="Allow reuse of files already present in output raw/ tree.",
    )

    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    step355_dir = args.step355_dir.expanduser().resolve()
    step370_dir = args.step370_dir.expanduser().resolve()
    outdir = args.output_dir.expanduser().resolve()

    if outdir.exists() and any(outdir.iterdir()):
        if not args.reuse_downloads:
            if not args.archive_incompatible:
                raise RuntimeError(
                    f"Output directory is non-empty: {outdir}. "
                    "Use --reuse-downloads to resume, or "
                    "--archive-incompatible to archive and restart."
                )
            print(
                "[ARCHIVE]",
                archive_existing(outdir),
            )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )
    rawdir = outdir / "raw"
    rawdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    step355_manifest_path = step355_dir / "run_manifest.json"
    step355_profile_path = (
        step355_dir
        / "04_fourcancer_reactome_hallmark_profile.csv"
    )
    step370_manifest_path = step370_dir / "run_manifest.json"
    step370_exclusion_path = (
        step370_dir
        / "01_candidate_gene_exclusion.csv"
    )

    for p in [
        step355_manifest_path,
        step355_profile_path,
        step370_manifest_path,
        step370_exclusion_path,
    ]:
        if not p.is_file():
            raise FileNotFoundError(p)

    step370_manifest = json.loads(
        step370_manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if step370_manifest.get("status") != (
        "PASS_READY_FOR_EXTERNAL_COHORT_ACQUISITION"
    ):
        raise RuntimeError(
            "Step370 is not ready for external cohort acquisition"
        )

    candidates_all = pd.read_csv(
        step355_profile_path
    )
    candidates = candidates_all[
        candidates_all["dataset"].astype(str).isin(DATASETS)
    ].copy()

    if len(candidates) != 12:
        raise RuntimeError(
            f"Expected 12 new-cancer candidates, observed={len(candidates)}"
        )

    exclusion = pd.read_csv(
        step370_exclusion_path
    )

    # ---- Downloads ----
    download_rows = []

    gene_info_path = rawdir / "reference" / "Homo_sapiens.gene_info.gz"
    status, error = download(
        NCBI_GENE_INFO_URL,
        gene_info_path,
    )
    download_rows.append({
        "dataset": "REFERENCE",
        "asset": "Homo_sapiens.gene_info.gz",
        "url": NCBI_GENE_INFO_URL,
        "path": str(gene_info_path),
        "status": status,
        "error": error,
    })
    if status == "FAIL":
        raise RuntimeError(
            f"Failed to download NCBI gene_info: {error}"
        )

    platform_paths = {}

    for gpl in sorted(
        {COHORTS[d]["platform"] for d in DATASETS}
    ):
        p = rawdir / "reference" / f"{gpl}_data.txt"
        u = platform_data_url(gpl)
        status, error = download(u, p)
        download_rows.append({
            "dataset": "REFERENCE",
            "asset": f"{gpl}_data",
            "url": u,
            "path": str(p),
            "status": status,
            "error": error,
        })
        if status == "FAIL":
            raise RuntimeError(
                f"Failed to download {gpl}: {error}"
            )
        platform_paths[gpl] = p

    series_paths = {}
    supplementary_paths: dict[str, dict[str, Path]] = {}

    for ds in DATASETS:
        cfg = COHORTS[ds]
        gse = cfg["gse"]
        dsraw = rawdir / ds
        dsraw.mkdir(
            parents=True,
            exist_ok=True,
        )

        matrix_path = (
            dsraw
            / f"{gse}_series_matrix.txt.gz"
        )
        u = series_matrix_url(gse)
        status, error = download(
            u,
            matrix_path,
        )
        download_rows.append({
            "dataset": ds,
            "asset": "series_matrix",
            "url": u,
            "path": str(matrix_path),
            "status": status,
            "error": error,
        })
        if status == "FAIL":
            raise RuntimeError(
                f"{ds}: failed series matrix download: {error}"
            )
        series_paths[ds] = matrix_path

        supplementary_paths[ds] = {}
        for label, filename in cfg[
            "supplementary"
        ].items():
            p = dsraw / filename
            u = supplementary_url(
                gse,
                filename,
            )
            status, error = download(
                u,
                p,
            )
            download_rows.append({
                "dataset": ds,
                "asset": label,
                "url": u,
                "path": str(p),
                "status": status,
                "error": error,
            })

            # Supplementary clinical/biospecimen is useful but series matrix remains
            # the mandatory expression source. Failure is surfaced, not hidden.
            if status != "FAIL":
                supplementary_paths[ds][label] = p

    downloads = pd.DataFrame(
        download_rows
    )

    # Attach hashes/sizes.
    hash_list = []
    for _, r in downloads.iterrows():
        p = Path(r["path"])
        if p.is_file():
            hash_list.append(
                sha256(p)
            )
        else:
            hash_list.append("")
    downloads["sha256"] = hash_list
    downloads["bytes"] = [
        Path(p).stat().st_size
        if Path(p).is_file()
        else 0
        for p in downloads["path"]
    ]

    # ---- Reference mapping ----
    entrez_to_symbol = read_gene_info(
        gene_info_path
    )
    probe_maps = {}

    for gpl, p in platform_paths.items():
        platform = parse_platform_table(
            p
        )
        probe_maps[gpl] = build_probe_to_symbols(
            platform,
            gpl,
            entrez_to_symbol,
        )

    # ---- Harmonization + coverage ----
    dataset_qc_rows = []
    gene_coverage_frames = []
    candidate_coverage_rows = []
    metadata_frames = []
    eligibility_frames = []
    expression_frames = []

    for ds in DATASETS:
        cfg = COHORTS[ds]
        formal_genes = read_formal_genes(
            root,
            ds,
            cfg["formal_gene_count"],
        )

        probe_expr, metadata, matrix_diag = parse_series_matrix(
            series_paths[ds]
        )

        expected_series_n = EXPECTED_SERIES_SAMPLE_COUNTS[
            cfg["gse"]
        ]
        if (
            expected_series_n is not None
            and matrix_diag["sample_columns"] != expected_series_n
        ):
            raise RuntimeError(
                f"{ds}: GEO series sample count drift: "
                f"{matrix_diag['sample_columns']} != {expected_series_n}"
            )

        harmonized, coverage = harmonize_expression(
            probe_expr,
            probe_maps[cfg["platform"]],
            formal_genes,
        )

        coverage.insert(
            0,
            "dataset",
            ds,
        )
        gene_coverage_frames.append(
            coverage
        )

        metadata.insert(
            0,
            "dataset",
            ds,
        )
        metadata_frames.append(
            metadata
        )

        eligibility = auto_sample_eligibility(
            ds,
            metadata,
        )
        eligibility_frames.append(
            eligibility
        )

        harmonized.insert(
            0,
            "cohort",
            cfg["cohort"],
        )
        harmonized.insert(
            0,
            "dataset",
            ds,
        )
        expression_frames.append(
            harmonized
        )

        measured = set(
            coverage.loc[
                coverage["measured"],
                "gene",
            ].astype(str)
        )

        exclusion_row = exclusion[
            exclusion["dataset"].astype(str).eq(ds)
        ]
        if len(exclusion_row) != 1:
            raise RuntimeError(
                f"{ds}: expected one Step370 exclusion row"
            )

        predictor_genes = {
            x
            for x in str(
                exclusion_row.iloc[0]["predictor_genes"]
            ).split("|")
            if x
        }

        predictor_measured = (
            predictor_genes
            & measured
        )

        ds_candidates = candidates[
            candidates["dataset"].astype(str).eq(ds)
        ].copy()

        if len(ds_candidates) != cfg[
            "expected_discovery_candidate_count"
        ]:
            raise RuntimeError(
                f"{ds}: candidate count drift"
            )

        for r in ds_candidates.itertuples(
            index=False
        ):
            genes = {
                x for x in str(r.genes).split("|")
                if x
            }
            covered = sorted(
                genes & measured
            )
            missing = sorted(
                genes - measured
            )

            candidate_coverage_rows.append({
                "dataset": ds,
                "cohort": cfg["cohort"],
                "module_instance_id": str(
                    r.module_instance_id
                ),
                "frozen_mechanism_class": str(
                    r.frozen_mechanism_class
                ),
                "gene_count": int(
                    len(genes)
                ),
                "measured_gene_count": int(
                    len(covered)
                ),
                "coverage_fraction": float(
                    len(covered) / len(genes)
                )
                if genes
                else np.nan,
                "measured_genes": "|".join(
                    covered
                ),
                "missing_genes": "|".join(
                    missing
                ),
                "candidate_dropped": False,
            })

        elig_counts = (
            eligibility[
                "auto_eligibility_status"
            ].value_counts().to_dict()
        )

        dataset_qc_rows.append({
            "dataset": ds,
            "cohort": cfg["cohort"],
            "accession": cfg["gse"],
            "platform": cfg["platform"],
            "series_sample_count": int(
                matrix_diag[
                    "sample_columns"
                ]
            ),
            "series_probe_count": int(
                matrix_diag[
                    "probe_rows"
                ]
            ),
            "formal_gene_count": int(
                len(
                    formal_genes
                )
            ),
            "measured_formal_gene_count": int(
                len(
                    measured
                )
            ),
            "formal_gene_coverage_fraction": float(
                len(measured)
                / len(formal_genes)
            ),
            "step370_predictor_gene_count": int(
                len(
                    predictor_genes
                )
            ),
            "measured_predictor_gene_count": int(
                len(
                    predictor_measured
                )
            ),
            "predictor_gene_coverage_fraction": float(
                len(predictor_measured)
                / len(predictor_genes)
            )
            if predictor_genes
            else np.nan,
            "eligible_auto_count": int(
                elig_counts.get(
                    "ELIGIBLE_METADATA_SUPPORTED",
                    0,
                )
                + elig_counts.get(
                    "ELIGIBLE_BY_SERIES_DESIGN",
                    0,
                )
            ),
            "exclude_auto_count": int(
                elig_counts.get(
                    "EXCLUDE",
                    0,
                )
            ),
            "needs_review_count": int(
                elig_counts.get(
                    "NEEDS_REVIEW",
                    0,
                )
            ),
            "candidate_gene_imputation_used": False,
            "named_subtype_mapping_performed": False,
            "status": (
                "HARMONIZED_SAMPLE_REVIEW_REQUIRED"
                if elig_counts.get(
                    "NEEDS_REVIEW",
                    0,
                ) > 0
                else "HARMONIZED_SAMPLE_ELIGIBILITY_READY"
            ),
        })

        print(
            f"[HARMONIZED] {ds} "
            f"samples={matrix_diag['sample_columns']} "
            f"formal={len(measured)}/{len(formal_genes)} "
            f"predictors={len(predictor_measured)}/{len(predictor_genes)} "
            f"review={elig_counts.get('NEEDS_REVIEW', 0)}"
        )

    dataset_qc = pd.DataFrame(
        dataset_qc_rows
    )
    gene_coverage = pd.concat(
        gene_coverage_frames,
        ignore_index=True,
    )
    candidate_coverage = pd.DataFrame(
        candidate_coverage_rows
    )
    metadata_all = pd.concat(
        metadata_frames,
        ignore_index=True,
        sort=False,
    )
    eligibility_all = pd.concat(
        eligibility_frames,
        ignore_index=True,
    )
    expression_all = pd.concat(
        expression_frames,
        ignore_index=True,
        sort=False,
    )

    # Manual review table includes original metadata and the auto decision.
    manual_review = eligibility_all.merge(
        metadata_all,
        on=[
            "dataset",
            "geo_accession",
        ],
        how="left",
        validate="one_to_one",
    )
    manual_review["manual_eligibility"] = ""
    manual_review["manual_eligibility_reason"] = ""

    # ---- Outputs ----
    downloads.to_csv(
        outdir
        / "00_download_manifest.csv",
        index=False,
    )
    dataset_qc.to_csv(
        outdir
        / "01_dataset_qc.csv",
        index=False,
    )
    gene_coverage.to_csv(
        outdir
        / "02_gene_coverage.csv",
        index=False,
    )
    candidate_coverage.to_csv(
        outdir
        / "03_candidate_coverage.csv",
        index=False,
    )
    eligibility_all.to_csv(
        outdir
        / "04_sample_eligibility.csv",
        index=False,
    )
    metadata_all.to_csv(
        outdir
        / "05_sample_metadata_all.csv",
        index=False,
    )
    expression_all.to_parquet(
        outdir
        / "06_external_expression_harmonized.parquet",
        index=False,
    )
    expression_all.to_csv(
        outdir
        / "07_external_expression_harmonized.csv.gz",
        index=False,
        compression="gzip",
    )
    manual_review.to_csv(
        outdir
        / "08_manual_sample_review.csv",
        index=False,
    )

    all_required_downloads_pass = bool(
        (
            downloads.loc[
                downloads["asset"].isin(
                    [
                        "series_matrix",
                        "GPL570_data",
                        "GPL8542_data",
                        "Homo_sapiens.gene_info.gz",
                    ]
                ),
                "status",
            ]
            != "FAIL"
        ).all()
    )

    min_candidate_coverage = float(
        candidate_coverage[
            "coverage_fraction"
        ].min()
    )
    min_predictor_coverage = float(
        dataset_qc[
            "predictor_gene_coverage_fraction"
        ].min()
    )

    any_review = bool(
        (
            dataset_qc[
                "needs_review_count"
            ] > 0
        ).any()
    )

    overall_status = (
        "PASS_HARMONIZED_SAMPLE_REVIEW_REQUIRED"
        if any_review
        else "PASS_READY_FOR_SUBTYPE_TRANSFER"
    )

    summary_lines = [
        "# Step371 External Cohort Acquisition + Harmonization v1.0",
        "",
        f"- Status: **{overall_status}**",
        "- External cohorts: **GSE108474 / GSE16011 / GSE9891**",
        "- Non-TCGA cohort policy retained: **True**",
        "- Candidate genes imputed: **False**",
        "- Named subtype mapping performed: **False**",
        f"- Minimum predictor-gene coverage across datasets: **{min_predictor_coverage:.3f}**",
        f"- Minimum candidate-module coverage across 12 candidates: **{min_candidate_coverage:.3f}**",
        "",
        "## Dataset QC",
        "",
        dataset_qc.to_markdown(
            index=False
        ),
        "",
        "## Scientific boundary",
        "",
        (
            "Step371 only acquires, maps and audits the external cohorts. "
            "Samples with unresolved disease/grade metadata are not silently "
            "included. No external numeric subtype is assigned in this step, "
            "and no module replication statistic is computed."
        ),
        "",
        "## Next step",
        "",
        (
            "Resolve `08_manual_sample_review.csv` where required, freeze the "
            "eligible external sample set, then run candidate-gene-excluded "
            "subtype transfer followed by frozen-module replication."
        ),
        "",
    ]

    (
        outdir
        / "summary.md"
    ).write_text(
        "\n".join(
            summary_lines
        ),
        encoding="utf-8",
    )

    manifest = {
        "protocol": PROTOCOL,
        "created_at_utc": utc_now(),
        "status": overall_status,
        "upstream": {
            "step355_manifest": {
                "path": str(
                    step355_manifest_path
                ),
                "sha256": sha256(
                    step355_manifest_path
                ),
            },
            "step370_manifest": {
                "path": str(
                    step370_manifest_path
                ),
                "sha256": sha256(
                    step370_manifest_path
                ),
            },
            "step370_gene_exclusion": {
                "path": str(
                    step370_exclusion_path
                ),
                "sha256": sha256(
                    step370_exclusion_path
                ),
            },
        },
        "external_cohorts": COHORTS,
        "download_manifest_sha256": sha256(
            outdir
            / "00_download_manifest.csv"
        ),
        "harmonization_policy": {
            "gene_identifier_target": "HGNC_SYMBOL",
            "GPL570_mapping": (
                "GEO_PLATFORM_SYMBOL_FIRST_THEN_ENTREZ_TO_NCBI_GENE_INFO"
            ),
            "GPL8542_mapping": (
                "CUSTOM_ENTREZ_GENE_CDF_THEN_NCBI_GENE_INFO"
            ),
            "multiple_probe_aggregation": "MEDIAN_PER_SAMPLE",
            "missing_gene_imputation": False,
        },
        "sample_policy": {
            "ambiguous_metadata": "NEEDS_REVIEW",
            "silent_inclusion_of_ambiguous_samples": False,
            "named_subtype_mapping": False,
        },
        "coverage": {
            "minimum_predictor_gene_coverage_fraction": min_predictor_coverage,
            "minimum_candidate_module_coverage_fraction": min_candidate_coverage,
        },
        "scientific_firewall": {
            "frozen_mechanism_class_modified": False,
            "candidate_genes_imputed": False,
            "candidate_used_to_define_sample_eligibility": False,
            "named_subtype_mapping_invented": False,
            "external_subtype_transfer_executed": False,
            "external_replication_test_executed": False,
            "causal_claim_allowed": False,
        },
        "next_step": (
            "STEP372_FREEZE_EXTERNAL_SAMPLE_ELIGIBILITY_AND_RUN_SUBTYPE_TRANSFER"
        ),
    }

    write_json(
        manifest,
        outdir
        / "run_manifest.json",
    )

    print("=" * 110)
    print(
        f"[STEP371] {overall_status}"
    )
    print(
        f"[MIN PREDICTOR COVERAGE] {min_predictor_coverage:.3f}"
    )
    print(
        f"[MIN CANDIDATE COVERAGE] {min_candidate_coverage:.3f}"
    )
    print(
        f"[OUTPUT] {outdir}"
    )
    print("=" * 110)


if __name__ == "__main__":
    main()
