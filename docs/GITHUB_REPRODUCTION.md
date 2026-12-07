# EAAF 10-model reproduction

This checkout contains the current ten-model framework and the batch runners used for the paper. The methods are Pearson, Spearman, WGCNA, GENIE3, GRNBoost2, GeSuBNet, DAGMA, GRNFormer, RegDiffusion, and GIRAFFE. The DREAM4 protocol runs nine eligible methods and records GIRAFFE as not applicable.

See the [release README](../README.md) for the unified command line, the smoke presets, and the experiment coverage. The batch commands below are the underlying entry points.

## Environment and frozen inputs

Run from the checkout directory with Python 3.10 or newer. Install the core packages from `requirements-r1.txt` and the dependencies needed for the chosen runner. A real DAGMA run requires DAGMA. The tree methods may use a separate Python specified by the runner. GRNFormer, RegDiffusion, GIRAFFE and GeSuBNet require their own upstream source, saved assets or checkpoints, and model environments. Record their versions and acquisition instructions with the data release. Preserve the licenses of third-party code and datasets.

`reproduction/source-manifest.json` identifies the source snapshot, the portable launchers, and unchanged frozen helpers. `reproduction/frozen-inputs.json` records exact file names, sizes and hashes for the tested profiles. Put the frozen assets at their manifest-relative locations through the appropriate data-access route. The source package carries their checksums and omits cohort files and model weights. Run the verifier before a paper reproduction.

```bash
python reproduction/verify_assets.py --list
python reproduction/verify_assets.py PROFILE
python -m unittest discover -s tests -p 'test_*audit.py' -v
python -m unittest discover -s tests -p 'test_eaaf_release_portability.py' -v
```

The default project root is the checkout containing `scripts/`. Set `EAAF_PROJECT_ROOT` to use a different project root across the main runner and its subprocesses. Third-party and shared assets default to `external/`, `1_explainer/`, or the equivalent archived relative location under the checkout. Set `EAAF_ASSET_ROOT` to use a separate shared asset directory, and `EAAF_GESUBNET_ROOT` for the separate GeSuBNet tree. Known server prefixes in frozen metadata are translated when consumed by the portable launchers. Frozen artifacts remain byte-for-byte unchanged.

## Entry points

- **Multicancer ten-model orchestrator.** Use `python scripts/multicancer_audit.py --list-steps`. Select GBM, LGG, or OV using `--dataset`, and choose an inclusive stage range using `--from-step` and `--to-step`. Pass `--step126f-root` for an externally staged Step 126F contract. Start at Step 150 to reproduce context from a verified Step 140 registry. Start earlier to regenerate network and audit outputs with the model-specific assets.
- **BRCA ten-model registry.** Step 105 reassembles the 10-method registry from the archived Expanded9 registry and the frozen GIRAFFE result. The original papers' frozen helpers for downstream steps keep their original hashes.
- **BRCA false-edge-injection batch.** Use `python scripts/expanded4_fei_rewrite_batch.py validate-plan --fei-root PATH` to validate the frozen plans first. The `all` subcommand additionally orchestrates the baseline and Expanded4 reruns with the loaded ten-model assets. Provide `--ratios`, `--seeds` and `--subtypes` as specified by the experiment.
- **Multicancer false-edge injection.** Steps 200/210 produce the execution contract and the plans consumed by Step 220. The scientific pipeline continues through Steps 230–260 and the frozen Policy v2 evaluation and synthesis in Steps 270B and 280B. Step 280B can regenerate the paper-facing table from frozen Step 270B results.
- **DREAM4.** Step 112I `all` accepts the frozen final candidate table, validation, manifest, truth and historical evaluator with explicit paths. Use Step 113 `preflight` before using `run-stage`, `run-range` or `run-all` for the nine eligible models and fixed outer seeds. Planned truth access remains separate from the native-audit stages.

The verification record states which commands were exercised in isolation and the inputs used. Rebuilding every trained model and experiment variant requires the full research assets, upstream environments and suitable compute. Keep the formal run manifests with the published tables.

## Verification record

The release checkout passed 17 automated tests, the frozen-input checksum profiles, and the isolated paper-stage checks recorded in \`reproduction/verification.json\`. The evidence record includes DREAM4 five-seed aggregation and direct comparisons with the archived scientific tables.
