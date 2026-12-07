The experimental results and source data have been deposited in Zenodo (reserved DOI: 10.5281/zenodo.24934094) and are available via a private access link.

# EAAF Research Reproduction

EAAF audits candidate edges in subtype-specific gene networks. It selects candidates using each model's native ranking, tests their stability under model-appropriate perturbations, evaluates graph context, and checks external biological knowledge. An integration stage combines the evidence into edge tiers and recommendations for downstream analysis.

The ten clinical methods are Pearson, Spearman, WGCNA, GENIE3, GRNBoost2, GeSuBNet, DAGMA, GRNFormer, RegDiffusion, and GIRAFFE. Nine methods are eligible for the DREAM4 protocol. Its method registry records the applicability of GIRAFFE separately.

## Getting started

Extract the complete archive into a writable directory. Use Linux and Python 3.11 for the reference environment. Run the following commands from the extracted directory.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-r2.txt tabulate scikit-learn

python run_eaaf.py --list
python run_eaaf.py --mode audit --dataset SYNTHETIC --smoke
python run_eaaf.py --mode paper-policy --dataset BRCA
~~~

The synthetic audit generates a deterministic expression matrix and a small knowledge base. It selects three candidates per correlation method and runs one bootstrap, one sample deletion, and one matched-control draw. The pipeline then builds the candidate registry, audits graph context, evaluates external evidence, and writes `final_audited_edges.parquet`.

The BRCA paper-mode command uses the historical evidence table and frozen classifier included in the archive. It writes `paper-policy/final_audited_edges_policy_v2.parquet` beneath the run directory. The output contains `integration_tier_v2`.

## Experiment modes

| Mode | Dataset | Workflow |
| --- | --- | --- |
| `native` | One cohort, `DREAM4`, or `SYNTHETIC` | Selects candidates and runs a method-specific native audit on one subtype |
| `audit` | `BRCA`, `GBM`, `LGG`, `OV`, or `ALL` | Runs the layered audit and base evidence integration. BRCA starts from historical native-audit outputs. The other cohorts use the multicancer batch runner |
| `paper-policy` | `BRCA` | Applies the frozen paper policy to the exact historical BRCA evidence table |
| `benchmark` | One clinical cohort or `ALL` | Runs the evidence-aware benchmark, including degree-matched controls and N1/N1-CF |
| `fei` | One clinical cohort or `ALL` | Runs false-edge injection, audit, and policy evaluation for the selected experiment matrix |
| `fei-summary` | `ALL` | Rebuilds the four-cohort FEI summary from frozen inputs |
| `dream4` | `DREAM4` | Runs the outer-seed protocol for the nine eligible methods |
| `dream4-holdout` | `DREAM4` | Evaluates the frozen DREAM4 evidence against the held-out conditions |
| `ablation` | `DREAM4` | Runs gate ablation, module ablation, and component complementarity |
| `baselines` | One clinical cohort, `DREAM4`, or `ALL` | Compares native-score, stability, and random edge-selection baselines |
| `rank-baselines` | One clinical cohort, `DREAM4`, or `ALL` | Runs consensus, DREAM5 average rank, COFFEE/Borda, Seidr IRP, and CCN-general |
| `arbitration` | `DREAM4` | Trains supervised score arbitration on the development condition and evaluates held-out and shuffled-label runs |
| `mechanism` | `ALL` | Synthesizes the frozen pathway, external-cohort, literature, and N1/N1-CF evidence |

`audit`, `benchmark`, and `fei` also support `--dataset SYNTHETIC --smoke`. The default run directory is a new subdirectory beneath `_eaaf_runs/`. Use `--output` to choose a different new directory. Per-stage logs and `workflow.json` record execution, expected outputs, and preflight checks.

~~~bash
python run_eaaf.py --mode audit --dataset GBM --plan
python run_eaaf.py --mode benchmark --dataset ALL --smoke
python run_eaaf.py --mode fei --dataset ALL --smoke
python run_eaaf.py --mode dream4-holdout --dataset DREAM4 --smoke
~~~

`--plan` prints the stage order, script names, and arguments. `--smoke` copies the selected assets into an isolated checkout and verifies their sizes and hashes. The included data are used by default. `--inputs PATH` selects a separate copy with the same relative layout. For a formal run, `--root` selects a checkout and `--from-stage` resumes at a listed stage. `--stage-options FILE` accepts a JSON object that maps stage names to argument lists. Keep adjacent input and output paths consistent when overriding stages.

### Native audit on an expression matrix

~~~bash
python run_eaaf.py --mode native --dataset BRCA --subtype 0 \
  --expression expression.csv --top-k 300
~~~

The matrix has one sample per row and one gene per column, with an optional `sample_id` column. The default Pearson adapter is an executable example. Use `--adapter dagma` or `--adapter package.module:factory` for a different implementation. `--options` supplies method-specific settings. `--candidates` accepts a locked table with `gene_a` and `gene_b`.

The adapter declares edge direction, ranking, and supported replay modes. The shared engine schedules perturbations and records selection stability. The outputs include `audited_edges.parquet`, a preview, a run manifest, and validation results.

### Add a new method

Use an importable Python adapter to connect a method to the shared native audit. The adapter implements one network run. EAAF selects candidate edges, supplies resampled and sample-deleted matrices to the adapter, and records how often each candidate survives. Run this example from the extracted repository root after installing the dependencies in [Getting started](#getting-started).

#### 1. Implement the adapter

Save this example as `reader_adapter.py` in the repository root. It gives a Spearman rank-correlation example its own method ID so that the registration step can identify it separately.

~~~python
from native_audit.examples.pearson import PearsonExample
from native_audit.protocol import Capabilities, ReplayMode


class ReaderRankAdapter(PearsonExample):
    capabilities = Capabilities(
        method="reader_rank_example",
        version="1.0",
        modes=(ReplayMode.REFIT,),
        score_type="spearman_r",
        candidate_universe="undirected_variable_gene_pairs",
        directed=False,
        signed=True,
    )

    def evaluate(self, expression, context, mode):
        return super().evaluate(expression.rank(), context, mode)


def make_adapter(options):
    if options:
        raise ValueError("This example has no adapter options.")
    return ReaderRankAdapter()
~~~

For your own method, implement `evaluate(expression, context, mode)` and return a `NetworkScores` object. Its edge table must have `gene_a`, `gene_b`, `score`, and `priority` columns. Use the model's native edge score as `score` and a ranking value where larger means higher priority. Return the ranking for the eligible candidate universe and declare whether the network is directed and signed. For stochastic models, use `context.random_seed` when supported. See the [adapter contract](native_audit/protocol.py) and [Pearson implementation](native_audit/examples/pearson.py) for the full schema.

Declare `REFIT` when the method can rebuild the network using the matrix supplied at each call. Use `FIXED_WEIGHTS` when it can rescore each perturbed matrix with a saved model. Use `STATIC` for a precomputed edge table. Static scores carry an insufficient-evidence status for native stability. Pass method-specific settings as a JSON object with `--options`.

#### 2. Run the native audit

Prepare a samples-by-genes matrix for one subtype. The example joins the included BRCA expression and labels by `sample_id`. The `--subtype` flag labels the run, so select the subtype's samples when preparing the matrix.

~~~bash
python - <<'PY'
from pathlib import Path
import pandas as pd

source = Path("network_inputs/BRCA/tree_grn")
work = Path("_eaaf_runs/reader_method")
work.mkdir(parents=True, exist_ok=True)

expression = pd.read_csv(
    source / "BRCA_expression_102_sample_by_gene.csv", dtype={"sample_id": str}
).set_index("sample_id", verify_integrity=True)
labels = pd.read_csv(
    source / "BRCA_sample_labels.csv", dtype={"sample_id": str}
).set_index("sample_id", verify_integrity=True)
assert set(expression.index) == set(labels.index), "Sample IDs differ"
samples = labels.index[pd.to_numeric(labels["subtype"]).eq(0)]
expression.loc[samples].to_csv(work / "expression.csv", index_label="sample_id")
PY

python run_eaaf.py --mode native --dataset BRCA --subtype 0 \
  --expression _eaaf_runs/reader_method/expression.csv \
  --adapter reader_adapter:make_adapter --top-k 3 \
  --bootstrap 1 --deletion-repeats 1 \
  --output _eaaf_runs/reader_method/native
~~~

This small check selects three candidates and runs one bootstrap and one sample deletion. The native output is `audited_edges.parquet` inside the chosen output directory. To analyze an existing candidate set, add `--candidates PATH`. The adapter still supplies scores and ranks for the actual audit runs.

#### 3. Register the method and run the remaining layers

To continue beyond the native stage, register the audit table and map the method ID to its inference family. Use the same family for methods built on the same inference mechanism, so agreement within that family does not count as input from independent families. For a multi-method analysis, append the native tables for the same dataset and subtype to this registry and register each added method. Supply the actual eligible gene universe for each method and subtype.

~~~bash
python - <<'PY'
import json
from pathlib import Path
import pandas as pd

work = Path("_eaaf_runs/reader_method")
context = work / "context"
context.mkdir(exist_ok=True)
native_file, = (work / "native").rglob("audited_edges.parquet")
registry = pd.read_parquet(native_file)
registry["source_run_id"] = registry["run_id"]
registry["source_file"] = str(native_file.resolve())
registry["registry_run_id"] = "reader-method-demo"
registry.to_parquet(context / "registry.parquet", index=False)

method = "reader_rank_example"
genes = pd.read_csv(work / "expression.csv", nrows=0).columns.drop("sample_id").tolist()
(context / "method_families.json").write_text(
    json.dumps({method: "association"}), encoding="utf-8"
)
(context / "gene_universe.json").write_text(
    json.dumps({method: {"0": genes}}), encoding="utf-8"
)
PY

context=_eaaf_runs/reader_method/context
knowledge=1_native_gen_network_explainer/04_biological_validation/external_databases
pathways="$knowledge/reatcome/ReactomePathways.gmt"

python scripts/frozen/graph_context_audit.py --run_dir "$context" \
  --registry_parquet "$context/registry.parquet" \
  --method_family_json "$context/method_families.json" \
  --gene_universe_json "$context/gene_universe.json" --matched_controls 1

python scripts/frozen/biological_validation.py --run_dir "$context" \
  --string_physical_links "$knowledge/raw/9606.protein.physical.links.v12.0.txt.gz" \
  --string_protein_info "$knowledge/raw/9606.protein.info.v12.0.txt.gz" \
  --reactome_gmt "$pathways"

python scripts/frozen/refine_biological_specificity.py --run_dir "$context" \
  --reactome_gmt "$pathways"

python scripts/frozen/final_evidence_integration.py --run_dir "$context"
~~~

The result is `_eaaf_runs/reader_method/context/05_final_integration/final_audited_edges.parquet`. It records the contributing methods and base evidence tiers. This route adds a method to a new analysis. The paper batch runs still use their published method roster, and `paper-policy` uses the checksum-locked BRCA evidence table.

### BRCA paper evidence tiers

`audit` produces the original layered evidence tiers. `paper-policy` applies the canonical frozen classifier to the historical BRCA baseline evidence table. The classifier uses the bundled baseline at `reproduction/frozen_inputs/brca_paper_baseline.parquet` and checks the original SHA-256 of the table and policy before classifying edges. The historical baseline lives outside the audit output directory so the paper input remains available after a new audit.

The underlying script accepts explicit input and output paths.

~~~bash
python scripts/apply_brca_paper_policy.py --help
~~~

## Included datasets and reference artifacts

| Group | Contents |
| --- | --- |
| Clinical expression | Prepared BRCA, GBM, LGG, and OV expression matrices, subtype labels, gene lists, and available mappings and priors |
| DREAM4 | Five Size 100 multifactorial expression files, their five original gold standards, and prepared expression and truth artifacts |
| External evidence | Human STRING physical links and protein identifiers, Reactome GMT, and the human BioGRID benchmark reference |
| Independent replication | METABRIC expression and clinical tables used by the BRCA replication script |
| Archived experiment inputs | Verified ten-method registry inputs, FEI plans and frozen comparisons, DREAM4 holdout and multiseed inputs, ablation inputs, ranking inputs, and the four-cohort mechanism synthesis inputs |
| BRCA paper policy | Historical Step34 edge table, the canonical Policy v2 implementation, and the archived final edge table for comparison |

`reproduction/data-manifest.json` lists the included files by profile, with their archive paths, sizes, and SHA-256 hashes. `reproduction/frozen-inputs.json` and `reproduction/smoke-inputs.json` preserve the original verification profiles. These commands verify the full data payload or the two BRCA paper-policy inputs.

~~~bash
python reproduction/verify_assets.py included-data --manifest reproduction/data-manifest.json
python reproduction/verify_assets.py brca-paper-policy --manifest reproduction/data-manifest.json
~~~

Treat the bundled cohort inputs and external resources according to their original access terms and licenses. The archive contains the study's prepared clinical matrices. Regenerating those matrices from upstream cohort releases and rerunning every model from scratch also require the original data-access routes, model environments, checkpoints, and any model-specific upstream source or intermediate assets listed by the formal runners. Dependencies are recorded in `requirements-*.txt`. `EAAF_ASSET_ROOT` and `EAAF_GESUBNET_ROOT` can point to separate asset installations.

Source scripts have descriptive filenames. `reproduction/legacy_source_paths.json` maps the historical script paths recorded by existing run manifests to the current names. Historic experiment IDs and checksums are preserved. The exact helpers in `scripts/frozen/` and the canonical policy asset retain the bytes required by the published provenance checks. `reproduction/source-manifest.json` records the source file list and cleanup scope.

## 
