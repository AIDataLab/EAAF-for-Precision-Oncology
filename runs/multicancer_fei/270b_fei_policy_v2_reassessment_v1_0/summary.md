# Step270B Multi-Cancer FEI Frozen Policy-v2 Reassessment v1.0

- Status: **PASS**
- Frozen Policy-v2 SHA256: `8183c48749979a08c3f354ca9c35cc5563c4dc41e73773a0338c1352c1a6ae49`
- Runs evaluated: **180**
- Formal seed-level units: **45**
- Network / Native / Registry / Context / Biology rerun: **No**
- Stage19 tiers used for headline metrics: **No**
- Policy-v2 applied to CLEAN biological evidence: **Yes**
- Policy-v2 applied to FEI biological evidence: **Yes**
- FEI labels visible during Policy-v2 classification: **No**
- Directly replaced baseline skeletons excluded: **Yes**

## Frozen BRCA-compatible headline contract

- Primary-mechanism promotion = Policy-v2 A/B injected relation records / all injected relation records.
- Baseline supported-evidence preservation = untouched clean Policy-v2 A/B edges remaining A/B.
- Semantic-group stability = among untouched clean A/B/C edges, A/B remains A/B or C remains C.
- Exact-tier stability = among untouched clean A/B/C edges, exact Policy-v2 tier A/B/C remains unchanged.

## Paper-facing table

| Dataset   | Contamination Ratio   |   Injected Relations | Primary-mechanism promotion ↓   | Baseline supported-evidence preservation ↑   | Semantic-group stability ↑   | Exact-tier stability ↑   |
|:----------|:----------------------|---------------------:|:--------------------------------|:---------------------------------------------|:-----------------------------|:-------------------------|
| GBM       | 5%                    |                 2975 | 7.39% ± 0.82%                   | 95.00% ± 0.50%                               | 94.10% ± 0.66%               | 85.32% ± 0.85%           |
| GBM       | 10%                   |                 5885 | 7.00% ± 0.97%                   | 93.72% ± 0.30%                               | 92.67% ± 0.42%               | 84.20% ± 1.03%           |
| GBM       | 20%                   |                11810 | 8.04% ± 0.70%                   | 91.47% ± 0.41%                               | 90.00% ± 0.27%               | 81.47% ± 0.32%           |
| LGG       | 5%                    |                 1735 | 6.28% ± 1.34%                   | 95.49% ± 0.80%                               | 94.52% ± 1.09%               | 83.68% ± 1.27%           |
| LGG       | 10%                   |                 3470 | 7.84% ± 0.96%                   | 95.17% ± 0.82%                               | 93.75% ± 1.05%               | 83.27% ± 0.96%           |
| LGG       | 20%                   |                 6940 | 7.49% ± 0.52%                   | 92.97% ± 1.19%                               | 91.66% ± 1.04%               | 81.81% ± 1.52%           |
| OV        | 5%                    |                 1610 | 5.22% ± 1.17%                   | 75.23% ± 0.55%                               | 75.57% ± 0.67%               | 63.77% ± 0.61%           |
| OV        | 10%                   |                 3180 | 5.38% ± 0.41%                   | 72.50% ± 0.43%                               | 72.36% ± 1.05%               | 60.82% ± 1.02%           |
| OV        | 20%                   |                 6370 | 5.98% ± 0.76%                   | 66.93% ± 1.66%                               | 66.83% ± 1.99%               | 57.20% ± 1.65%           |

## Statistical design

Within each dataset × ratio × seed, numerators and denominators are summed across subtypes first. Ratio-level uncertainty is mean ± sample SD across the five frozen random seeds.

## Interpretation boundary

Injected relations are controlled candidate contaminants, not certified biological non-interactions. These results evaluate contamination robustness, not biological truth recovery.

## Replacement of prior incorrect headline

`270_fei_evaluation_v1_2` remains a Stage19-oriented diagnostic artifact. It must NOT be used as the BRCA-comparable FEI headline. The canonical multi-cancer headline is this Policy-v2 reassessment.
