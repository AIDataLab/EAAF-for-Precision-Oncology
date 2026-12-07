#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROTOCOL = "FOURCANCER_CANDIDATE_FROZEN_LITERATURE_RETRIEVAL_V1_0"

ROOT0 = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
STEP355_DIR0 = (
    ROOT0
    / "runs"
    / "fourcancer_mechanism"
    / "355_reactome_hallmark_corroboration_v1_1"
)
OUT0 = (
    ROOT0
    / "runs"
    / "fourcancer_mechanism"
    / "360_candidate_frozen_literature_retrieval_v1_0"
)

BRCA_FINAL_REPORT0 = (
    ROOT0
    / "runs"
    / "BRCA_results_expanded_v1"
    / "49_final_brca_mechanism_synthesis_v1_0"
    / "final_brca_mechanism_report.md"
)

EXPECTED_TOTAL_CANDIDATES = 17
EXPECTED_NEW3_CANDIDATES = 12

DATASET_TERMS = {
    "GBM": [
        '"glioblastoma"[Title/Abstract]',
        '"glioblastoma multiforme"[Title/Abstract]',
        'GBM[Title/Abstract]',
    ],
    "LGG": [
        '"lower grade glioma"[Title/Abstract]',
        '"low-grade glioma"[Title/Abstract]',
        '"diffuse glioma"[Title/Abstract]',
        'LGG[Title/Abstract]',
    ],
    "OV": [
        '"ovarian cancer"[Title/Abstract]',
        '"ovarian carcinoma"[Title/Abstract]',
    ],
}

BRCA_FROZEN_LITERATURE = {
    "C01": {
        "literature_evidence_status": "PARTIALLY_CORROBORATED",
        "anchor_pmids": "",
        "historical_scope": (
            "DNA-repair/BRCA1/TP53 mechanism-context corroboration; "
            "not full direct subtype-mechanism validation."
        ),
    },
    "C02": {
        "literature_evidence_status": "INDEPENDENTLY_CORROBORATED",
        "anchor_pmids": "18451135",
        "historical_scope": (
            "Independent directional literature corroboration for Basal-like WNT."
        ),
    },
    "C03": {
        "literature_evidence_status": (
            "INDEPENDENTLY_CORROBORATED_WITH_CONTEXT_DEPENDENCE"
        ),
        "anchor_pmids": "18451135",
        "historical_scope": (
            "Independent literature corroboration with context dependence "
            "for Luminal-B WNT."
        ),
    },
    "C04": {
        "literature_evidence_status": (
            "NO_DIRECT_SUBTYPE_LITERATURE_CORROBORATION_RETRIEVED"
        ),
        "anchor_pmids": "",
        "historical_scope": (
            "No direct Normal-like-specific literature corroboration retrieved."
        ),
    },
    "C05": {
        "literature_evidence_status": (
            "NO_DIRECT_SUBTYPE_LITERATURE_CORROBORATION_RETRIEVED"
        ),
        "anchor_pmids": "",
        "historical_scope": (
            "No direct Normal-like-specific literature corroboration retrieved."
        ),
    },
}

NOTICE_TERMS = [
    "retraction of",
    "retracted publication",
    "correction:",
    "corrigendum",
    "erratum",
    "expression of concern",
]

SUBTYPE_TERMS = [
    "molecular subtype",
    "transcriptional subtype",
    "subtype",
    "subtypes",
    "classification",
]

DIRECTION_HIGH_TERMS = [
    "increased",
    "higher",
    "upregulated",
    "up-regulated",
    "activated",
    "activation",
    "overexpressed",
    "overexpression",
    "enriched",
]

DIRECTION_LOW_TERMS = [
    "decreased",
    "lower",
    "downregulated",
    "down-regulated",
    "suppressed",
    "reduced",
    "loss",
    "inhibited",
    "inhibition",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(obj: Any, path: Path) -> None:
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
        / "_360_previous_outputs"
        / f"{outdir.name}_{stamp}"
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(outdir), str(dst))
    return dst


def normalize_phrase(x: Any) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    s = str(x).strip()
    if not s:
        return ""
    if s.startswith("HALLMARK_"):
        s = s[len("HALLMARK_"):].replace("_", " ")
    s = re.sub(r"\bDiseases of\b", "", s, flags=re.I).strip()
    s = re.sub(r"\bSignaling by\b", "", s, flags=re.I).strip()
    s = s.replace("'", "")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def parse_genes(x: Any) -> list[str]:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    return [g.strip().upper() for g in str(x).split("|") if g.strip()]


def pubmed_quote_phrase(s: str) -> str:
    s = s.replace('"', "").strip()
    return f'"{s}"[Title/Abstract]'


def build_query_plan(candidates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    qid = 1

    for r in candidates.itertuples(index=False):
        ds = str(r.dataset)
        if ds == "BRCA":
            continue

        disease_clause = "(" + " OR ".join(DATASET_TERMS[ds]) + ")"

        reactome = normalize_phrase(
            getattr(r, "reactome_best_significant_pathway", "")
        )
        hallmark = normalize_phrase(
            getattr(r, "hallmark_best_significant_program", "")
        )
        genes = parse_genes(r.genes)

        program_terms = []
        for s in [reactome, hallmark]:
            if s and s.lower() not in {x.lower() for x in program_terms}:
                program_terms.append(s)

        if program_terms:
            program_clause = "(" + " OR ".join(
                pubmed_quote_phrase(s)
                for s in program_terms
            ) + ")"
            q = f"{disease_clause} AND {program_clause}"
            rows.append({
                "query_id": f"Q{qid:03d}",
                "dataset": ds,
                "subtype": int(r.subtype),
                "module_instance_id": str(r.module_instance_id),
                "query_type": "CANCER_PROGRAM_CONTEXT",
                "query": q,
                "subtype_mapping_required_for_direct_claim": False,
            })
            qid += 1

        if genes:
            gene_clause = "(" + " OR ".join(
                f"{g}[Title/Abstract]"
                for g in genes
            ) + ")"
            q = f"{disease_clause} AND {gene_clause}"
            rows.append({
                "query_id": f"Q{qid:03d}",
                "dataset": ds,
                "subtype": int(r.subtype),
                "module_instance_id": str(r.module_instance_id),
                "query_type": "CANCER_MODULE_GENE_CONTEXT",
                "query": q,
                "subtype_mapping_required_for_direct_claim": False,
            })
            qid += 1

        # Search for molecular-subtype context without asserting that the internal
        # numeric subtype is equivalent to any named public subtype.
        context_clause = (
            '("molecular subtype"[Title/Abstract] OR '
            '"transcriptional subtype"[Title/Abstract] OR '
            'subtype[Title/Abstract])'
        )
        if program_terms:
            signal_clause = "(" + " OR ".join(
                pubmed_quote_phrase(s)
                for s in program_terms
            ) + ")"
        elif genes:
            signal_clause = "(" + " OR ".join(
                f"{g}[Title/Abstract]"
                for g in genes
            ) + ")"
        else:
            continue

        q = f"{disease_clause} AND {context_clause} AND {signal_clause}"
        rows.append({
            "query_id": f"Q{qid:03d}",
            "dataset": ds,
            "subtype": int(r.subtype),
            "module_instance_id": str(r.module_instance_id),
            "query_type": "MOLECULAR_SUBTYPE_CONTEXT_UNMAPPED",
            "query": q,
            "subtype_mapping_required_for_direct_claim": True,
        })
        qid += 1

    return pd.DataFrame(rows)


class NCBIClient:
    def __init__(
        self,
        email: str,
        api_key: str | None = None,
        tool_name: str = "gesubnet_fourcancer_literature_v1",
    ):
        self.email = email
        self.api_key = api_key or ""
        self.tool_name = tool_name
        self.base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
        self.sleep_s = 0.12 if self.api_key else 0.36

    def _get(self, endpoint: str, params: dict[str, Any]) -> bytes:
        p = {
            **params,
            "tool": self.tool_name,
            "email": self.email,
        }
        if self.api_key:
            p["api_key"] = self.api_key

        url = (
            f"{self.base}/{endpoint}?"
            + urllib.parse.urlencode(p)
        )
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": (
                    f"{self.tool_name}/1.0 "
                    f"({self.email})"
                )
            },
        )
        with urllib.request.urlopen(
            req,
            timeout=60,
        ) as resp:
            data = resp.read()

        time.sleep(self.sleep_s)
        return data

    def esearch(
        self,
        term: str,
        retmax: int,
    ) -> dict[str, Any]:
        raw = self._get(
            "esearch.fcgi",
            {
                "db": "pubmed",
                "term": term,
                "retmax": retmax,
                "retmode": "json",
                "sort": "relevance",
            },
        )
        obj = json.loads(
            raw.decode("utf-8")
        )
        result = obj["esearchresult"]
        return {
            "count": int(result.get("count", 0)),
            "idlist": list(result.get("idlist", [])),
        }

    def efetch(
        self,
        pmids: list[str],
    ) -> bytes:
        return self._get(
            "efetch.fcgi",
            {
                "db": "pubmed",
                "id": ",".join(pmids),
                "retmode": "xml",
            },
        )


def all_text(node: ET.Element | None) -> str:
    if node is None:
        return ""
    return "".join(node.itertext()).strip()


def parse_pubmed_xml(xml_bytes: bytes) -> pd.DataFrame:
    root = ET.fromstring(xml_bytes)
    rows = []

    for article in root.findall(".//PubmedArticle"):
        medline = article.find("MedlineCitation")
        art = article.find("MedlineCitation/Article")
        if medline is None or art is None:
            continue

        pmid = all_text(
            medline.find("PMID")
        )
        title = all_text(
            art.find("ArticleTitle")
        )

        abstract_parts = []
        for ab in art.findall("Abstract/AbstractText"):
            label = ab.attrib.get("Label", "").strip()
            txt = all_text(ab)
            if txt:
                abstract_parts.append(
                    f"{label}: {txt}" if label else txt
                )
        abstract = " ".join(
            abstract_parts
        ).strip()

        journal = all_text(
            art.find("Journal/Title")
        )

        pubdate = art.find("Journal/JournalIssue/PubDate")
        year = ""
        if pubdate is not None:
            year = all_text(
                pubdate.find("Year")
            )
            if not year:
                medline_date = all_text(
                    pubdate.find("MedlineDate")
                )
                m = re.search(
                    r"\b(19|20)\d{2}\b",
                    medline_date,
                )
                year = m.group(0) if m else ""

        publication_types = "|".join(
            sorted(
                {
                    all_text(x)
                    for x in art.findall(
                        "PublicationTypeList/PublicationType"
                    )
                    if all_text(x)
                }
            )
        )

        doi = ""
        for aid in article.findall(
            "PubmedData/ArticleIdList/ArticleId"
        ):
            if aid.attrib.get("IdType", "") == "doi":
                doi = all_text(aid)
                break

        rows.append({
            "pmid": pmid,
            "title": title,
            "abstract": abstract,
            "journal": journal,
            "year": year,
            "publication_types": publication_types,
            "doi": doi,
        })

    return pd.DataFrame(rows)


def fetch_articles(
    client: NCBIClient,
    pmids: list[str],
    batch_size: int = 100,
) -> pd.DataFrame:
    frames = []
    unique_pmids = sorted(
        set(str(x) for x in pmids if str(x).strip()),
        key=lambda x: int(x),
    )
    for i in range(0, len(unique_pmids), batch_size):
        batch = unique_pmids[i:i + batch_size]
        xml = client.efetch(batch)
        frames.append(
            parse_pubmed_xml(xml)
        )

    if not frames:
        return pd.DataFrame(
            columns=[
                "pmid",
                "title",
                "abstract",
                "journal",
                "year",
                "publication_types",
                "doi",
            ]
        )
    return pd.concat(
        frames,
        ignore_index=True,
    ).drop_duplicates(
        "pmid"
    )


def keyword_hits(text: str, terms: list[str]) -> int:
    t = text.lower()
    return sum(
        1 for x in terms
        if x.lower() in t
    )


def gene_hits(text: str, genes: list[str]) -> list[str]:
    hits = []
    for g in genes:
        if re.search(
            rf"(?<![A-Z0-9]){re.escape(g)}(?![A-Z0-9])",
            text,
            flags=re.I,
        ):
            hits.append(g)
    return sorted(set(hits))


def publication_notice_flag(
    title: str,
    publication_types: str,
) -> bool:
    t = (
        f"{title} {publication_types}"
    ).lower()
    return any(x in t for x in NOTICE_TERMS)


def automated_screen(
    candidate: pd.Series,
    record: pd.Series,
) -> dict[str, Any]:
    text = (
        str(record.get("title", ""))
        + " "
        + str(record.get("abstract", ""))
    )
    lower = text.lower()

    genes = parse_genes(
        candidate.get("genes", "")
    )
    hits = gene_hits(
        text,
        genes,
    )

    reactome = normalize_phrase(
        candidate.get(
            "reactome_best_significant_pathway",
            "",
        )
    )
    hallmark = normalize_phrase(
        candidate.get(
            "hallmark_best_significant_program",
            "",
        )
    )
    program_terms = [
        x for x in [reactome, hallmark]
        if x
    ]
    program_hit_count = keyword_hits(
        text,
        program_terms,
    )

    subtype_hit = any(
        x in lower
        for x in SUBTYPE_TERMS
    )

    effect = str(
        candidate.get(
            "effect_direction",
            "",
        )
    )
    expected_direction_hits = 0
    opposite_direction_hits = 0

    if effect == "HIGHER_IN_TARGET_SUBTYPE":
        expected_direction_hits = keyword_hits(
            text,
            DIRECTION_HIGH_TERMS,
        )
        opposite_direction_hits = keyword_hits(
            text,
            DIRECTION_LOW_TERMS,
        )
    elif effect == "LOWER_IN_TARGET_SUBTYPE":
        expected_direction_hits = keyword_hits(
            text,
            DIRECTION_LOW_TERMS,
        )
        opposite_direction_hits = keyword_hits(
            text,
            DIRECTION_HIGH_TERMS,
        )

    notice = publication_notice_flag(
        str(record.get("title", "")),
        str(record.get("publication_types", "")),
    )

    missing_abstract = (
        not str(record.get("abstract", "")).strip()
    )

    # Review-order score only.  It is deliberately NOT an evidence score.
    review_order_score = (
        3 * int(program_hit_count > 0)
        + min(len(hits), 3)
        + 2 * int(subtype_hit)
        + int(expected_direction_hits > 0)
        - 5 * int(notice)
        - int(missing_abstract)
    )

    return {
        "automated_program_hit_count":
            int(program_hit_count),
        "automated_module_gene_hit_count":
            int(len(hits)),
        "automated_module_gene_hits":
            "|".join(hits),
        "automated_subtype_context_hit":
            bool(subtype_hit),
        "automated_expected_direction_term_hit_count":
            int(expected_direction_hits),
        "automated_opposite_direction_term_hit_count":
            int(opposite_direction_hits),
        "publication_notice_flag":
            bool(notice),
        "missing_abstract_flag":
            bool(missing_abstract),
        "manual_review_order_score":
            int(review_order_score),
    }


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
        "--output-dir",
        type=Path,
        default=OUT0,
    )
    ap.add_argument(
        "--ncbi-email",
        default=os.environ.get(
            "NCBI_EMAIL",
            "",
        ),
    )
    ap.add_argument(
        "--ncbi-api-key",
        default=os.environ.get(
            "NCBI_API_KEY",
            "",
        ),
    )
    ap.add_argument(
        "--retmax-per-query",
        type=int,
        default=30,
    )
    ap.add_argument(
        "--manual-first-pass-per-candidate",
        type=int,
        default=20,
    )
    ap.add_argument(
        "--archive-incompatible",
        action="store_true",
    )

    args = ap.parse_args()

    if not args.ncbi_email.strip():
        raise RuntimeError(
            "Provide --ncbi-email or set NCBI_EMAIL. "
            "Do not embed private credentials in the script."
        )

    root = args.root.expanduser().resolve()
    step355_dir = args.step355_dir.expanduser().resolve()
    outdir = args.output_dir.expanduser().resolve()

    if outdir.exists() and any(outdir.iterdir()):
        if not args.archive_incompatible:
            raise RuntimeError(
                f"Output directory is non-empty: {outdir}. "
                "Use --archive-incompatible."
            )
        print(
            "[ARCHIVE]",
            archive_existing(outdir),
        )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path = (
        step355_dir
        / "run_manifest.json"
    )
    candidate_path = (
        step355_dir
        / "04_fourcancer_reactome_hallmark_profile.csv"
    )

    if not manifest_path.is_file():
        raise FileNotFoundError(
            manifest_path
        )
    if not candidate_path.is_file():
        raise FileNotFoundError(
            candidate_path
        )

    step355_manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if step355_manifest.get("status") != "PASS":
        raise RuntimeError(
            "Step355 is not PASS"
        )

    if step355_manifest.get("protocol") not in {
        "FOURCANCER_REACTOME_HALLMARK_CORROBORATION_V1_1",
        "FOURCANCER_REACTOME_HALLMARK_CORROBORATION_V1_0",
    }:
        raise RuntimeError(
            "Unexpected Step355 protocol: "
            f"{step355_manifest.get('protocol')}"
        )

    candidates = pd.read_csv(
        candidate_path
    )

    if len(candidates) != EXPECTED_TOTAL_CANDIDATES:
        raise RuntimeError(
            "Frozen candidate count drift: "
            f"{len(candidates)} != {EXPECTED_TOTAL_CANDIDATES}"
        )

    if candidates[
        "module_instance_id"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate module_instance_id in Step355 profile"
        )

    brca = candidates[
        candidates[
            "dataset"
        ].astype(str).eq(
            "BRCA"
        )
    ].copy()

    new3 = candidates[
        candidates[
            "dataset"
        ].astype(str).isin(
            ["GBM", "LGG", "OV"]
        )
    ].copy()

    if len(brca) != 5:
        raise RuntimeError(
            f"Expected 5 BRCA candidates, observed={len(brca)}"
        )
    if len(new3) != EXPECTED_NEW3_CANDIDATES:
        raise RuntimeError(
            f"Expected 12 new-cancer candidates, observed={len(new3)}"
        )

    # Literature use status.  The numeric labels of new cancers remain internal.
    candidates["literature_subtype_mapping_status"] = np.where(
        candidates["dataset"].astype(str).eq("BRCA"),
        "BRCA_HISTORICAL_BIOLOGICAL_SUBTYPE_MAPPING_FROZEN",
        "UNMAPPED_INTERNAL_NUMERIC_SUBTYPE",
    )

    candidates["direct_named_subtype_literature_claim_allowed"] = (
        candidates["dataset"].astype(str).eq("BRCA")
    )

    query_plan = build_query_plan(
        candidates
    )

    client = NCBIClient(
        email=args.ncbi_email.strip(),
        api_key=args.ncbi_api_key.strip() or None,
    )

    query_status_rows = []
    link_rows = []

    for q in query_plan.itertuples(index=False):
        try:
            result = client.esearch(
                q.query,
                retmax=args.retmax_per_query,
            )
            status = "OK"
            error = ""
            ids = result["idlist"]
            count = result["count"]

            for rank, pmid in enumerate(
                ids,
                start=1,
            ):
                link_rows.append({
                    "query_id":
                        q.query_id,
                    "dataset":
                        q.dataset,
                    "subtype":
                        q.subtype,
                    "module_instance_id":
                        q.module_instance_id,
                    "query_type":
                        q.query_type,
                    "pmid":
                        str(pmid),
                    "query_rank":
                        rank,
                })
        except Exception as exc:
            status = "FAIL"
            error = (
                f"{type(exc).__name__}: {exc}"
            )
            ids = []
            count = 0

        query_status_rows.append({
            "query_id":
                q.query_id,
            "dataset":
                q.dataset,
            "subtype":
                q.subtype,
            "module_instance_id":
                q.module_instance_id,
            "query_type":
                q.query_type,
            "status":
                status,
            "pubmed_total_count":
                int(count),
            "retrieved_count":
                int(len(ids)),
            "error":
                error,
        })

        print(
            f"[{status}] {q.query_id} "
            f"{q.module_instance_id} "
            f"{q.query_type} "
            f"total={count} retrieved={len(ids)}"
        )

    query_status = pd.DataFrame(
        query_status_rows
    )
    links = pd.DataFrame(
        link_rows
    )

    successful_queries = int(
        query_status[
            "status"
        ].eq("OK").sum()
    )
    failed_queries = int(
        query_status[
            "status"
        ].eq("FAIL").sum()
    )

    if failed_queries > 0:
        print(
            f"[WARNING] failed queries={failed_queries}; "
            "outputs will remain RETRIEVAL_INCOMPLETE."
        )

    all_pmids = (
        links["pmid"].astype(str).tolist()
        if not links.empty
        else []
    )

    articles = fetch_articles(
        client,
        all_pmids,
    )

    # Build candidate-PMID records, deduplicated within candidate.
    candidate_records = []

    if not links.empty:
        grouped_links = (
            links.groupby(
                [
                    "dataset",
                    "subtype",
                    "module_instance_id",
                    "pmid",
                ],
                as_index=False,
            )
            .agg(
                retrieval_query_count=(
                    "query_id",
                    "nunique",
                ),
                retrieval_query_ids=(
                    "query_id",
                    lambda x: "|".join(
                        sorted(
                            set(
                                str(v)
                                for v in x
                            )
                        )
                    ),
                ),
                retrieval_query_types=(
                    "query_type",
                    lambda x: "|".join(
                        sorted(
                            set(
                                str(v)
                                for v in x
                            )
                        )
                    ),
                ),
                best_query_rank=(
                    "query_rank",
                    "min",
                ),
            )
        )

        merged = grouped_links.merge(
            articles,
            on="pmid",
            how="left",
            validate="many_to_one",
        )

        candidate_lookup = (
            candidates.set_index(
                "module_instance_id"
            )
        )

        for _, rec in merged.iterrows():
            mid = str(
                rec[
                    "module_instance_id"
                ]
            )
            cand = candidate_lookup.loc[
                mid
            ]
            screen = automated_screen(
                cand,
                rec,
            )

            candidate_records.append({
                **rec.to_dict(),
                "frozen_mechanism_class":
                    cand[
                        "frozen_mechanism_class"
                    ],
                "effect_direction":
                    cand[
                        "effect_direction"
                    ],
                "genes":
                    cand[
                        "genes"
                    ],
                "reactome_supported":
                    cand[
                        "reactome_supported"
                    ],
                "reactome_best_significant_pathway":
                    cand[
                        "reactome_best_significant_pathway"
                    ],
                "hallmark_supported":
                    cand[
                        "hallmark_supported"
                    ],
                "hallmark_best_significant_program":
                    cand[
                        "hallmark_best_significant_program"
                    ],
                "literature_subtype_mapping_status":
                    cand[
                        "literature_subtype_mapping_status"
                    ],
                **screen,
            })

    records = pd.DataFrame(
        candidate_records
    )

    if not records.empty:
        records = records.sort_values(
            [
                "dataset",
                "subtype",
                "module_instance_id",
                "publication_notice_flag",
                "manual_review_order_score",
                "retrieval_query_count",
                "best_query_rank",
                "pmid",
            ],
            ascending=[
                True,
                True,
                True,
                True,
                False,
                False,
                True,
                True,
            ],
            kind="mergesort",
        ).reset_index(drop=True)

    # Build manual-review first-pass table.
    review_frames = []

    if not records.empty:
        eligible = records[
            ~records[
                "publication_notice_flag"
            ].astype(bool)
        ].copy()

        for mid, g in eligible.groupby(
            "module_instance_id",
            sort=False,
        ):
            g = g.head(
                args.manual_first_pass_per_candidate
            ).copy()
            review_frames.append(
                g
            )

    review = (
        pd.concat(
            review_frames,
            ignore_index=True,
        )
        if review_frames
        else pd.DataFrame()
    )

    if not review.empty:
        review["manual_relevance"] = ""
        review["manual_support_type"] = ""
        review["manual_direction_match"] = ""
        review["manual_independence"] = ""
        review["manual_claim_supported"] = ""
        review["manual_contradiction_flag"] = ""
        review["reviewer_notes"] = ""

    # Candidate-level evidence matrix:
    # BRCA inherits frozen literature status; new3 remain pending review.
    matrix_rows = []

    for _, r in candidates.iterrows():
        ds = str(
            r[
                "dataset"
            ]
        )
        cid = str(
            r.get(
                "candidate_id",
                "",
            )
        )
        if cid.lower() == "nan":
            cid = ""

        if ds == "BRCA":
            frozen = BRCA_FROZEN_LITERATURE[
                cid
            ]
            literature_status = (
                frozen[
                    "literature_evidence_status"
                ]
            )
            evidence_source = (
                "FROZEN_HISTORICAL_STEP123B_STEP124"
            )
            anchor_pmids = frozen[
                "anchor_pmids"
            ]
            scope = frozen[
                "historical_scope"
            ]
            review_status = (
                "FROZEN_INHERITED"
            )
        else:
            literature_status = (
                "PENDING_MANUAL_REVIEW"
            )
            evidence_source = (
                "STEP360_PUBMED_RETRIEVAL"
            )
            anchor_pmids = ""
            scope = (
                "Cancer-level mechanism literature can be reviewed. "
                "Direct named-subtype corroboration is not assignable "
                "until the internal numeric subtype is independently mapped."
            )
            review_status = (
                "PENDING_MANUAL_REVIEW"
            )

        qrec = (
            records[
                records[
                    "module_instance_id"
                ].astype(str).eq(
                    str(
                        r[
                            "module_instance_id"
                        ]
                    )
                )
            ]
            if not records.empty
            else pd.DataFrame()
        )

        matrix_rows.append({
            "dataset":
                ds,
            "candidate_id":
                cid,
            "subtype":
                int(
                    r[
                        "subtype"
                    ]
                ),
            "module_instance_id":
                str(
                    r[
                        "module_instance_id"
                    ]
                ),
            "frozen_mechanism_class":
                r[
                    "frozen_mechanism_class"
                ],
            "effect_direction":
                r[
                    "effect_direction"
                ],
            "reactome_supported":
                r[
                    "reactome_supported"
                ],
            "reactome_best_significant_pathway":
                r[
                    "reactome_best_significant_pathway"
                ],
            "hallmark_supported":
                r[
                    "hallmark_supported"
                ],
            "hallmark_best_significant_program":
                r[
                    "hallmark_best_significant_program"
                ],
            "literature_subtype_mapping_status":
                r[
                    "literature_subtype_mapping_status"
                ],
            "literature_review_status":
                review_status,
            "literature_evidence_status":
                literature_status,
            "literature_evidence_source":
                evidence_source,
            "literature_anchor_pmids":
                anchor_pmids,
            "literature_scope":
                scope,
            "retrieved_unique_candidate_pmids":
                int(
                    qrec[
                        "pmid"
                    ].nunique()
                )
                if not qrec.empty
                else 0,
        })

    matrix = pd.DataFrame(
        matrix_rows
    )

    # Preflight.
    brca_report_exists = (
        BRCA_FINAL_REPORT0.is_file()
    )

    preflight = pd.DataFrame([
        {
            "item":
                "step355_manifest",
            "path":
                str(
                    manifest_path
                ),
            "sha256":
                sha256(
                    manifest_path
                ),
            "status":
                "PASS",
        },
        {
            "item":
                "step355_candidate_profile",
            "path":
                str(
                    candidate_path
                ),
            "sha256":
                sha256(
                    candidate_path
                ),
            "observed_candidates":
                int(
                    len(
                        candidates
                    )
                ),
            "expected_candidates":
                EXPECTED_TOTAL_CANDIDATES,
            "status":
                "PASS",
        },
        {
            "item":
                "historical_brca_final_report",
            "path":
                str(
                    BRCA_FINAL_REPORT0
                ),
            "exists":
                brca_report_exists,
            "sha256":
                (
                    sha256(
                        BRCA_FINAL_REPORT0
                    )
                    if brca_report_exists
                    else ""
                ),
            "status":
                (
                    "PASS"
                    if brca_report_exists
                    else "PROVENANCE_FILE_NOT_FOUND_USING_FROZEN_ANCHORS"
                ),
        },
        {
            "item":
                "new3_subtype_mapping",
            "status":
                "UNMAPPED_INTERNAL_NUMERIC_LABELS",
            "direct_named_subtype_literature_claim_allowed":
                False,
        },
    ])

    query_plan.to_csv(
        outdir
        / "02_literature_query_plan.csv",
        index=False,
    )
    query_status.to_csv(
        outdir
        / "03_query_status.csv",
        index=False,
    )
    records.to_csv(
        outdir
        / "04_candidate_pubmed_records.csv",
        index=False,
    )
    links.to_csv(
        outdir
        / "05_candidate_pmid_query_links.csv",
        index=False,
    )
    review.to_csv(
        outdir
        / "06_manual_review_first_pass.csv",
        index=False,
    )
    matrix.to_csv(
        outdir
        / "07_candidate_literature_evidence_matrix.csv",
        index=False,
    )
    candidates.to_csv(
        outdir
        / "01_frozen_candidate_registry.csv",
        index=False,
    )
    preflight.to_csv(
        outdir
        / "00_preflight.csv",
        index=False,
    )

    rubric = """# Step360 manual literature review rubric

## Core rule

Retrieval is not evidence.  Automated screening is not adjudication.
Do not promote a candidate because many papers were retrieved.

## Manual fields

### manual_relevance
- YES
- NO
- UNCERTAIN

### manual_support_type
- DIRECT_CANCER_MECHANISM
- MOLECULAR_SUBTYPE_CONTEXT_UNMAPPED
- CANCER_GENE_OR_PATHWAY_CONTEXT
- GENERAL_CANCER_BACKGROUND
- CONTRADICTORY
- OTHER

`MOLECULAR_SUBTYPE_CONTEXT_UNMAPPED` means the paper discusses a named/public
molecular subtype but Step360 has not established that it equals the internal
numeric subtype used in GBM/LGG/OV.  It therefore cannot be counted as direct
numeric-subtype corroboration.

### manual_direction_match
- MATCH
- OPPOSITE
- UNRESOLVED
- NOT_APPLICABLE

A pathway/gene mention alone is not enough to call MATCH.

### manual_independence
- INDEPENDENT
- NOT_INDEPENDENT
- UNKNOWN

Use NOT_INDEPENDENT if the paper is simply a source already embedded in the
same database evidence being interpreted, or if it is not an independent
biological study relevant to the claim.

### manual_claim_supported
- YES
- NO
- UNCERTAIN

### manual_contradiction_flag
- YES
- NO

## Publication notices

Retractions, corrections, corrigenda, errata, and expressions of concern do not
count as supporting studies.

## Final aggregation boundary

Candidate-level literature status must be assigned only after manual review.
Literature remains separate from independent-cohort validation.
"""
    (
        outdir
        / "08_manual_review_rubric.md"
    ).write_text(
        rubric,
        encoding="utf-8",
    )

    retrieval_complete = (
        failed_queries == 0
    )

    summary_lines = [
        "# Step360 Four-Cancer Candidate-Frozen Literature Retrieval v1.0",
        "",
        f"- Retrieval status: **{'PASS' if retrieval_complete else 'PARTIAL'}**",
        f"- Frozen candidates: **{len(candidates)}**",
        "- BRCA literature conclusions inherited from frozen Step123B/Step124: **5**",
        f"- New-cancer candidates queried: **{len(new3)}**",
        f"- PubMed queries planned: **{len(query_plan)}**",
        f"- Successful queries: **{successful_queries}**",
        f"- Failed queries: **{failed_queries}**",
        f"- Unique retrieved PMIDs: **{articles['pmid'].nunique() if not articles.empty else 0}**",
        f"- Candidate-PMID records: **{len(records)}**",
        f"- First-pass manual-review rows: **{len(review)}**",
        "- Numeric subtype labels for GBM/LGG/OV mapped to named subtypes: **False**",
        "- Automated screening used as evidence strength: **False**",
        "- Literature changes frozen mechanism classes: **False**",
        "",
        "## Scientific boundary",
        "",
        (
            "For GBM/LGG/OV, Step360 can establish cancer-level mechanism "
            "corroboration and can retrieve literature discussing molecular "
            "subtypes, but it cannot call direct named-subtype corroboration "
            "until the internal numeric subtype labels are independently mapped. "
            "Manual review is required before assigning candidate-level "
            "literature support or conflict."
        ),
        "",
        "## Next action",
        "",
        (
            "Manually adjudicate `06_manual_review_first_pass.csv`. "
            "Then run a separate aggregation step to assign candidate-level "
            "literature evidence classes. Independent-cohort replication remains "
            "a later, separate evidence dimension."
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

    run_manifest = {
        "protocol":
            PROTOCOL,
        "created_at_utc":
            utc_now(),
        "status":
            (
                "PASS_RETRIEVAL_COMPLETE"
                if retrieval_complete
                else "PARTIAL_RETRIEVAL_WITH_FAILED_QUERIES"
            ),
        "step355": {
            "path":
                str(
                    step355_dir
                ),
            "manifest_sha256":
                sha256(
                    manifest_path
                ),
            "candidate_profile_sha256":
                sha256(
                    candidate_path
                ),
        },
        "candidate_counts": {
            "BRCA":
                int(
                    len(
                        brca
                    )
                ),
            "GBM_LGG_OV":
                int(
                    len(
                        new3
                    )
                ),
            "total":
                int(
                    len(
                        candidates
                    )
                ),
        },
        "retrieval": {
            "database":
                "PubMed",
            "client":
                "NCBI_EUTILS",
            "retmax_per_query":
                int(
                    args.retmax_per_query
                ),
            "query_count":
                int(
                    len(
                        query_plan
                    )
                ),
            "successful_queries":
                successful_queries,
            "failed_queries":
                failed_queries,
            "unique_pmids":
                int(
                    articles[
                        "pmid"
                    ].nunique()
                )
                if not articles.empty
                else 0,
        },
        "brca_policy": {
            "literature":
                "INHERIT_FROZEN_STEP123B_STEP124",
            "requery_brca":
                False,
        },
        "new3_subtype_policy": {
            "mapping_status":
                "UNMAPPED_INTERNAL_NUMERIC_SUBTYPE",
            "direct_named_subtype_literature_claim_allowed":
                False,
            "cancer_level_mechanism_corroboration_allowed_after_manual_review":
                True,
        },
        "scientific_firewall": {
            "audit_core_modified":
                False,
            "random_control_values_modified":
                False,
            "reactome_values_modified":
                False,
            "hallmark_values_modified":
                False,
            "frozen_mechanism_class_modified":
                False,
            "literature_used_for_candidate_selection":
                False,
            "automated_text_screening_is_evidence":
                False,
            "independent_cohort_read":
                False,
            "n1_n1cf_read":
                False,
            "scalar_evidence_score_created":
                False,
        },
        "next_step":
            "STEP361_MANUAL_REVIEW_AGGREGATION",
    }

    write_json(
        run_manifest,
        outdir
        / "run_manifest.json",
    )

    print("=" * 110)
    print(
        "[STEP360] "
        + (
            "PASS_RETRIEVAL_COMPLETE"
            if retrieval_complete
            else "PARTIAL_RETRIEVAL"
        )
    )
    print(
        f"[CANDIDATES] {len(candidates)} "
        f"(BRCA frozen={len(brca)}, new3 queried={len(new3)})"
    )
    print(
        f"[QUERIES] planned={len(query_plan)} "
        f"success={successful_queries} failed={failed_queries}"
    )
    print(
        f"[UNIQUE PMIDS] "
        f"{articles['pmid'].nunique() if not articles.empty else 0}"
    )
    print(
        f"[CANDIDATE-PMID RECORDS] {len(records)}"
    )
    print(
        f"[MANUAL FIRST PASS] {len(review)}"
    )
    print(
        "[SUBTYPE MAPPING NEW3] UNMAPPED_INTERNAL_NUMERIC_SUBTYPE"
    )
    print(
        f"[OUTPUT] {outdir}"
    )
    print("=" * 110)


if __name__ == "__main__":
    main()
