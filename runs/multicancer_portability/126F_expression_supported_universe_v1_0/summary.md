# Step126F Expression-supported Analysis Universe Resolution

- Status: **FIXED_EXPRESSION_SUPPORTED_UNIVERSES_READY**
- all datasets can use a fixed dataset-level supported universe: **True**
- canonical_v1 overwritten: **False**
- GeSuBNet retrained: **False**
- GIRAFFE FIMO rerun: **False**

## Dataset resolution

| dataset   |   canonical_gene_count |   global_constant_gene_count |   analysis_gene_count |   subtype_zero_variance_union_count |   all_subtype_constant_gene_count |   global_variable_subtype_constant_gene_count | fixed_dataset_level_universe_sufficient   | formal_policy                                     |   giraffe_source_tf_count_after_global_filter |
|:----------|-----------------------:|-----------------------------:|----------------------:|------------------------------------:|----------------------------------:|----------------------------------------------:|:------------------------------------------|:--------------------------------------------------|----------------------------------------------:|
| GBM       |                    102 |                           31 |                    71 |                                  31 |                                31 |                                             0 | True                                      | FIXED_DATASET_LEVEL_EXPRESSION_SUPPORTED_UNIVERSE |                                            20 |
| LGG       |                    103 |                           37 |                    66 |                                  37 |                                37 |                                             0 | True                                      | FIXED_DATASET_LEVEL_EXPRESSION_SUPPORTED_UNIVERSE |                                             9 |
| OV        |                    109 |                           59 |                    50 |                                  59 |                                59 |                                             0 | True                                      | FIXED_DATASET_LEVEL_EXPRESSION_SUPPORTED_UNIVERSE |                                             3 |

## Interpretation

Genes with global variance <=1e-12 are not called biologically absent. They are expression-unavailable for expression-driven network reconstruction in this dataset. The immutable canonical input is retained for provenance; formal expression-driven analyses use the derived expression_supported_v1 universe.

If `global_variable_subtype_constant_gene_count` is zero, the same fixed analysis universe can be used for every subtype and every expression-driven method, which is directly analogous to the frozen BRCA 146→102 resolution.

Existing GeSuBNet trained assets are not rerun here. Their candidate/output edges should be intersected with the derived analysis universe before unified registration, as was done when BRCA GeSuBNet assets were restricted to the expression-supported universe.

## Next step

If status is FIXED_EXPRESSION_SUPPORTED_UNIVERSES_READY, use analysis_universe_registry.csv as the sole expression-driven input contract for formal LGG network construction and Native Audit. Patch/wrap the legacy Pearson/Spearman/WGCNA/Tree-GRN/DAGMA/GRNFormer/RegDiffusion/GIRAFFE runners against this registry rather than repeatedly filtering the same global constants.