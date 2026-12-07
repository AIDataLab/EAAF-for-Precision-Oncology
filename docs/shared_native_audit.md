# Shared native audit

Run from the EAAF framework root with Python 3.10+, NumPy, pandas and PyArrow. The common CLI reuses the existing output writer and the unified edge schema.

## Run an adapter

```bash
python -m native_audit \
  --adapter native_audit.examples.pearson:make_adapter \
  --expression expression.csv --dataset DEMO --subtype 0 \
  --top-k 10 --bootstrap 10 --deletion-repeats 5 --seed 42 \
  --output-root ./shared-audit-output
```

Expression is one subtype in samples-by-genes orientation. Use the optional `sample_id` column or name a different identifier column with `--sample-id-column`. Each row is a resampling unit. If rows are repeated measures from one participant, prepare participant-level inputs or use a separately validated group-aware protocol before interpreting the resampling. Sample order and seeds must match for paired comparisons.

To audit a supplied candidate set, pass `--candidates edges.csv`, `edges.tsv` or `edges.parquet` with `gene_a` and `gene_b`. The supplied keys determine which results are exported. Each replay still ranks the adapter's full output before identifying its Top-K. The fixed Top-K default uses a deterministic lexical tie break. Pass `--include-boundary-ties` when the experiment calls for all exact ties at the Kth score.

The output manifest is under `<output-root>/runs/<run-id>/`. The standardized Parquet, CSV preview, schema validation report and summary are in `01_native_audit/<method>/outputs/` under that run. Model-specific intermediate files are kept under `<output-root>/cache/<run-id>/`.

## Model-specific inputs

| Adapter | Replay behavior | Options |
|---|---|---|
| `dagma` | Refit linear DAGMA on resampled rows. Keep directed arcs, signed weights and ranking by absolute weight. | An optional JSON object with fields of `DAGMANativeAuditConfig`. The Python environment also needs DAGMA and its dependencies. |
| `grnformer` | Run the existing inference bridge with fixed pretrained weights on each resampled matrix. Rank a skeleton by its strongest available TF-to-target score. Record representative direction separately, with direction ties treated as unevaluable for orientation consistency. | JSON keys `repo`, `checkpoint`, `tf_file`. Optional bridge options include `python_executable`, `cuda_visible_devices`, `coexpression_threshold`, `max_subgraph_size` and `omp_threads`. The backend interpreter needs the dependencies of the GRNFormer source. |
| `static` | Read a saved edge score table and produce candidate rows with `INSUFFICIENT_EVIDENCE`. | JSON keys `edges` and optionally `capabilities` to describe the scored edge units. The input CSV contains `gene_a`, `gene_b`, `score`, `priority`. |

The engine records its scheduled seeds and a hash for each resampling draw. The existing GRNFormer inference script uses its own fixed seed. The engine records that distinction in the manifest.

## Add a model

Implement a trusted Python factory callable with one options dictionary. The returned object exposes a `Capabilities` value and an `evaluate(expression, context, mode)` method. The evaluator does one model run and returns `NetworkScores`. Use `--adapter your_package.your_module:make_adapter`. The factory is imported as Python code, so only load trusted adapters.

Provide unique edges and use the supplied expression column identifiers. `score` is the model's raw score. `priority` is the model's ordering value where higher ranks first. Use a separate priority when the raw score is signed and magnitude determines rank. A skeleton adapter can supply `direction_source` and `direction_target`. It may attach a JSON object per edge in an optional `metrics` column and run-level provenance in `NetworkScores.metadata`.

For a complete thresholded graph, report `known_absence_genes` only when the adapter can classify every omitted pair among those genes as unselected. For a truncated export or a restricted pair universe, the default treats already scored edges as evaluable and omitted edges as unknown. A runtime failure is logged separately. Test the contract with a baseline and at least one replay before using an adapter for experiments.

## Metric interpretation

- Bootstrap samples with replacement, keeping the original number of rows. Deletion samples without replacement after removing the configured fraction, rounded up. Each track uses a separate seeded schedule.
- Selection rate is selected divided by evaluable repeats. Scored edges with unambiguous Top-K membership and known absences are evaluable. A score tie crossing the Kth position is tracked separately and provides no selection evidence for the tied pairs under either export policy. The output records planned, boundary-tied, unavailable and failed counts. Counts and validity thresholds apply separately to each track.
- Rank stability uses inverse-one-plus the median absolute shift from the baseline rank, conditional on an edge having a rank. Equal scores share the same rank. Sign and direction consistency use only applicable observations. See each track's counts and adapter-provided per-repeat observations in `method_specific_metrics`.
- The shared status uses the smaller selection rate across active tracks when each meets the minimum valid fraction. The defaults are operational settings, not calibrated thresholds for a new biological study. Sample perturbation stability is reproducibility evidence under the specified mode.
- For cross-method comparisons, align sample rows, resampling protocol, admissible pair universe, orientation unit, K and tie policy. Fixed-weight inference and refitting answer different stability questions. The shared protocol has its own audit version. Published EAAF result tables retain their versioned evaluation protocols.

Run the regression tests with `python -m unittest discover -s tests -p 'test_shared_native_audit.py' -v`.
