"""Small workflow checks using deterministic, generated inputs."""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path.cwd()
GENES = ("TP53", "MYC", "STAT3", "EGFR", "AKT1", "BRCA1", "MAPK1", "PTEN")
SEED = 20260729


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def expression():
    rng = np.random.default_rng(SEED)
    values = rng.normal(size=(36, len(GENES)))
    values[:, 1] = values[:, 0] + 0.2 * values[:, 1]
    values[:, 3] = values[:, 2] + 0.2 * values[:, 3]
    return pd.DataFrame(values, columns=GENES, index=pd.Index([f"s{i}" for i in range(36)], name="sample_id"))


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def native(dataset, output, adapter):
    csv = output / "expression.csv"
    expression().to_csv(csv)
    run("-m", "native_audit", "--expression", csv, "--dataset", dataset, "--adapter", adapter,
        "--subtype", 0, "--top-k", 3, "--bootstrap", 1, "--deletion-repeats", 1,
        "--output-root", output / "native")
    results = list((output / "native").rglob("audited_edges.parquet"))
    if len(results) != 1 or len(pd.read_parquet(results[0])) != 3:
        raise RuntimeError("Expected three audited native candidates.")


def audit(dataset, output):
    cohort = f"{dataset}_SMOKE"
    assets = output / "assets/global"
    assets.mkdir(parents=True)
    expr = expression()
    expr.to_csv(assets / "expression_matrix.csv")
    np.save(assets / "gene_names.npy", np.asarray(GENES))
    np.save(assets / "labels.npy", np.zeros(len(expr), dtype=int))
    run("scripts/correlation_native_audit.py", "--root", ROOT, "--asset_dir", assets.parent,
        "--dataset", cohort, "--methods", "pearson,spearman", "--subtype", 0, "--orientation",
        "samples_by_genes", "--top_k_candidates", 3, "--num_bootstrap", 1, "--num_delete_repeats", 1,
        "--num_random_controls", 1)
    tables = []
    for path in sorted((ROOT / "runs").glob(f"{cohort}_native_audit_*/**/audited_edges.parquet")):
        frame = pd.read_parquet(path)
        frame["source_run_id"] = frame["run_id"]
        frame["source_file"] = str(path)
        frame["registry_run_id"] = "smoke-registry"
        tables.append(frame)
    registry = output / "registry.parquet"
    combined = pd.concat(tables, ignore_index=True)
    if len(combined) != 6 or set(combined["method"]) != {"pearson", "spearman"}:
        raise RuntimeError("Expected three candidates from each correlation method.")
    combined.to_parquet(registry, index=False)
    gene_universe = output / "gene_universe.json"
    write_json(gene_universe, {m: {"0": GENES} for m in ("pearson", "spearman")})
    run("scripts/frozen/graph_context_audit.py", "--run_dir", output, "--registry_parquet", registry,
        "--gene_universe_json", gene_universe, "--matched_controls", 1)
    info, links, gmt = (output / name for name in ("protein.info.tsv", "physical.links.txt", "pathways.gmt"))
    info.write_text("#string_protein_id\tpreferred_name\n" +
                    "".join(f"9606.smoke{i}\t{gene}\n" for i, gene in enumerate(GENES)), encoding="utf-8")
    links.write_text("protein1 protein2 combined_score\n9606.smoke0 9606.smoke1 900\n", encoding="utf-8")
    gmt.write_text("SMOKE_PATHWAY\tgenerated\t" + "\t".join(GENES[:4]) + "\n", encoding="utf-8")
    run("scripts/frozen/biological_validation.py", "--run_dir", output, "--string_physical_links", links,
        "--string_protein_info", info, "--reactome_gmt", gmt)
    run("scripts/frozen/refine_biological_specificity.py", "--run_dir", output, "--reactome_gmt", gmt,
        "--reactome_min_pathway_size", 2)
    run("scripts/frozen/final_evidence_integration.py", "--run_dir", output)
    if pd.read_parquet(output / "05_final_integration/final_audited_edges.parquet").empty:
        raise RuntimeError("Integration produced no audited edges.")


def fei(dataset, output):
    expr = expression()
    csv, labels = output / "expression.csv", output / "labels.csv"
    expr.to_csv(csv)
    pd.DataFrame({"sample_id": expr.index, "subtype": 0}).to_csv(labels, index=False)
    clean, unit = output / "clean", output / "unit"
    step200, step210 = output / "step200", output / "step210"
    config = {"top_k_candidates": 3, "bootstrap_repeats": 1, "delete_repeats": 1, "random_control_repeats": 1}
    write_json(clean / "01_native_audit/pearson/run_manifest.json", {"metadata": {"config": config}})
    write_json(step200 / "fei_resolved_contract.json", {"status": "PASS", "datasets": {dataset: {
        "expression_path": str(csv), "labels_path": str(labels), "clean_root": str(clean),
    }}})
    write_json(step210 / "run_manifest.json", {"status": "PASS"})
    pd.DataFrame([{"dataset": dataset, "method": "pearson", "subtype": 0, "ratio": 5, "seed": SEED,
                   "planned_action": "RUN_FEI", "run_dir": str(unit)}]).to_csv(
        step210 / "fei_plan_execution_matrix.csv", index=False
    )
    pd.DataFrame(columns=["dataset", "subtype", "method", "artifact_path"]).to_csv(
        step210 / "fei_plan_artifact_provenance.csv", index=False
    )
    candidates = pd.DataFrame({"gene_a": ["MYC", "EGFR", "AKT1"], "gene_b": ["TP53", "STAT3", "PTEN"],
                               "candidate_rank": [1, 2, 3], "subtype": 0})
    for role, frame in (("blind", candidates), ("labeled", candidates.assign(is_injected=[False, False, True]))):
        folder = unit / f"candidate_tables_{role}"
        folder.mkdir(parents=True)
        frame.to_parquet(folder / "pearson.parquet", index=False)
    run("scripts/multicancer_fei_native.py", "--root", ROOT, "--step200-dir", step200,
        "--step210-dir", step210, "--unit", "--unit-dataset", dataset, "--unit-method", "pearson",
        "--unit-subtype", 0, "--unit-ratio", 5, "--unit-seed", SEED, "--unit-run-dir", unit, "--device", "cpu")
    report = json.loads((unit / "01_native_audit/pearson/validation_report.json").read_text(encoding="utf-8"))
    if report["status"] != "PASSED" or report["audited_rows"] != 3 or not report["labels_read_only_after_native_audit"]:
        raise RuntimeError("FEI unit validation did not pass.")


def benchmark(output):
    path = ROOT / "scripts/multicancer_evidence_aware_benchmark.py"
    spec = importlib.util.spec_from_file_location("benchmark_step180", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(module)
    ref = pd.DataFrame({"pair_key": ["|".join(pair) for pair in itertools.combinations(sorted(GENES), 2)],
                        "degree_bin_stratum": "1|1"})
    for offset, column in enumerate(module.METRICS.values()):
        ref[column] = (ref.index + offset) % 3 == 0
    observed = ref.iloc[:3].rename(columns={"pair_key": "skeleton_edge_key"}).assign(
        method="pearson", subtype=0, requested_k=3
    )
    result = module.degree_control(observed, ref, n_random=1, base_seed=SEED)
    if len(result) != len(module.METRICS) or not result["n_random"].eq(1).all():
        raise RuntimeError("Benchmark failed to materialize one degree-matched replicate.")
    result.to_csv(output / "degree_matched_benchmark.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("native", "audit", "fei", "benchmark"))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", default="native_audit.examples.pearson:make_adapter")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "native":
        native(args.dataset, args.output, args.adapter)
    elif args.mode == "audit":
        audit(args.dataset, args.output)
    elif args.mode == "fei":
        fei(args.dataset, args.output)
    else:
        benchmark(args.output)


if __name__ == "__main__":
    main()
