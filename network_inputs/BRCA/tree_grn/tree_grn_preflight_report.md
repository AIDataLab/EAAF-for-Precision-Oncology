# BRCA Tree-GRN Input Preflight

## Dataset structure

- Original genes: `146`
- Samples: `638`
- Labels: `638`
- Retained variable genes: `102`
- Removed global zero-variance genes: `44`
- Missing expression values: `0`
- Infinite expression values: `0`

## Subtype sample counts

| Subtype | Samples | Small-subtype warning |
|---:|---:|:---:|
| 0 | 119 | NO |
| 1 | 54 | NO |
| 2 | 320 | NO |
| 3 | 124 | NO |
| 4 | 21 | YES |

## Variance filtering

The original matrix contains 146 genes. Forty-four genes have variance at or below the configured tolerance across all 638 samples and are removed. The remaining 102 genes retain non-zero variance in every subtype.

## Sample alignment

The expression matrix contains 638 sample columns and the label table contains 638 rows. The label table does not contain sample IDs, so alignment relies on the original row/column order. `BRCA_sample_labels.csv` freezes that mapping by pairing each expression sample ID with its label.

## Prior edges

- Original prior edges: `289`
- Retained after 102-gene filtering: `189`
- Removed because at least one endpoint was filtered: `100`

The prior-edge table must not be supplied to GENIE3 or GRNBoost2 as the inferred network. It is preserved only for later overlap, context, and external-evidence analyses.

## Ready-for-use files

- `BRCA_expression_102_sample_by_gene.csv`
- `BRCA_sample_labels.csv`
- `BRCA_gene_index_mapping_146_to_102.csv`
- `BRCA_prior_edges_102_remapped.csv`
- `tree_grn_input_contract.json`

## Decision

The data are suitable for GRNBoost2 and GENIE3 after the fixed 44-gene zero-variance filter. Start with GRNBoost2 on subtype 0 using all 102 retained genes as candidate regulators and targets.
