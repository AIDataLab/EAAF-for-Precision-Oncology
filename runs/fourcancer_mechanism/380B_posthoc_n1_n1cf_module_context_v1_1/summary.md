# Step380B Multi-Cancer Post-hoc N1/N1-CF Module Context v1.1

- Status: **PASS**
- Frozen Audit modules: **58**
- Frozen mechanism candidates: **12**
- Unique Primary-N1 skeletons across GBM/LGG/OV: **643**
- Unique strict N1-CF skeletons across GBM/LGG/OV: **423**
- Frozen mechanism candidates touched by >=1 strict N1-CF skeleton: **12/12**
- Audit-Core module boundaries modified: **False**
- Step340 mechanism classes modified: **False**
- Primary N1 recomputed: **False**
- N1-CF recomputed: **False**
- v1.1 endpoint-schema fix changed scientific rules: **False**

## v1.1 technical fix

v1.0 did not recognize the frozen final-integration endpoint fields `skeleton_gene_a` / `skeleton_gene_b`. v1.1 adds this canonical skeleton schema plus historical aliases. No upstream result or N1/N1-CF scientific definition was changed.

## Strict N1-CF relation landscape

| relation | unique skeletons |
|---|---:|
| `AUDIT_CORE_OVERLAP` | 64 |
| `INTRA_MODULE_ADDITION` | 41 |
| `MODULE_EXTENSION` | 134 |
| `INTER_MODULE_BRIDGE` | 168 |
| `N1CF_ONLY_COMPONENT` | 16 |

## Subtype-level landscape

| dataset   |   subtype | n1cf_relation_to_audit_core   |   count |
|:----------|----------:|:------------------------------|--------:|
| GBM       |         0 | AUDIT_CORE_OVERLAP            |       7 |
| GBM       |         0 | INTRA_MODULE_ADDITION         |       2 |
| GBM       |         0 | MODULE_EXTENSION              |      20 |
| GBM       |         0 | INTER_MODULE_BRIDGE           |      15 |
| GBM       |         0 | N1CF_ONLY_COMPONENT           |       2 |
| GBM       |         1 | AUDIT_CORE_OVERLAP            |       5 |
| GBM       |         1 | INTRA_MODULE_ADDITION         |       2 |
| GBM       |         1 | MODULE_EXTENSION              |      10 |
| GBM       |         1 | INTER_MODULE_BRIDGE           |      16 |
| GBM       |         2 | AUDIT_CORE_OVERLAP            |       2 |
| GBM       |         2 | INTRA_MODULE_ADDITION         |       4 |
| GBM       |         2 | MODULE_EXTENSION              |      17 |
| GBM       |         2 | INTER_MODULE_BRIDGE           |      10 |
| GBM       |         2 | N1CF_ONLY_COMPONENT           |       5 |
| GBM       |         3 | AUDIT_CORE_OVERLAP            |       6 |
| GBM       |         3 | INTRA_MODULE_ADDITION         |       6 |
| GBM       |         3 | MODULE_EXTENSION              |       9 |
| GBM       |         3 | INTER_MODULE_BRIDGE           |      11 |
| GBM       |         4 | AUDIT_CORE_OVERLAP            |       7 |
| GBM       |         4 | INTRA_MODULE_ADDITION         |       4 |
| GBM       |         4 | MODULE_EXTENSION              |      15 |
| GBM       |         4 | INTER_MODULE_BRIDGE           |      14 |
| GBM       |         4 | N1CF_ONLY_COMPONENT           |       1 |
| LGG       |         0 | AUDIT_CORE_OVERLAP            |       8 |
| LGG       |         0 | INTRA_MODULE_ADDITION         |       3 |
| LGG       |         0 | MODULE_EXTENSION              |       8 |
| LGG       |         0 | INTER_MODULE_BRIDGE           |      26 |
| LGG       |         0 | N1CF_ONLY_COMPONENT           |       2 |
| LGG       |         1 | AUDIT_CORE_OVERLAP            |       8 |
| LGG       |         1 | INTRA_MODULE_ADDITION         |       5 |
| LGG       |         1 | MODULE_EXTENSION              |       5 |
| LGG       |         1 | INTER_MODULE_BRIDGE           |      31 |
| LGG       |         1 | N1CF_ONLY_COMPONENT           |       1 |
| LGG       |         2 | AUDIT_CORE_OVERLAP            |       6 |
| LGG       |         2 | INTRA_MODULE_ADDITION         |       7 |
| LGG       |         2 | MODULE_EXTENSION              |       9 |
| LGG       |         2 | INTER_MODULE_BRIDGE           |      20 |
| LGG       |         2 | N1CF_ONLY_COMPONENT           |       2 |
| OV        |         0 | AUDIT_CORE_OVERLAP            |       4 |
| OV        |         0 | INTRA_MODULE_ADDITION         |       2 |
| OV        |         0 | MODULE_EXTENSION              |       7 |
| OV        |         0 | INTER_MODULE_BRIDGE           |       9 |
| OV        |         1 | AUDIT_CORE_OVERLAP            |       3 |
| OV        |         1 | MODULE_EXTENSION              |      16 |
| OV        |         1 | INTER_MODULE_BRIDGE           |       8 |
| OV        |         1 | N1CF_ONLY_COMPONENT           |       1 |
| OV        |         2 | AUDIT_CORE_OVERLAP            |       5 |
| OV        |         2 | INTRA_MODULE_ADDITION         |       4 |
| OV        |         2 | MODULE_EXTENSION              |       8 |
| OV        |         2 | INTER_MODULE_BRIDGE           |       4 |
| OV        |         3 | AUDIT_CORE_OVERLAP            |       3 |
| OV        |         3 | INTRA_MODULE_ADDITION         |       2 |
| OV        |         3 | MODULE_EXTENSION              |      10 |
| OV        |         3 | INTER_MODULE_BRIDGE           |       4 |
| OV        |         3 | N1CF_ONLY_COMPONENT           |       2 |

## Frozen candidate context

| dataset   |   subtype | module_instance_id   | frozen_mechanism_class                     |   incident_strict_n1cf_unique_skeleton_count |   audit_core_overlap_count |   intra_module_addition_count |   module_extension_count |   inter_module_bridge_count |   new_extension_gene_count |   bridged_other_module_count |
|:----------|----------:|:---------------------|:-------------------------------------------|---------------------------------------------:|---------------------------:|------------------------------:|-------------------------:|----------------------------:|---------------------------:|-----------------------------:|
| GBM       |         1 | GBM:S1:A-M01         | EXPLORATORY_SUBTYPE_MECHANISM_CANDIDATE    |                                           15 |                          3 |                             1 |                        3 |                           8 |                          2 |                            4 |
| GBM       |         1 | GBM:S1:A-M03         | SUBTYPE_SPECIFIC_SIGNAL_PATHWAY_UNRESOLVED |                                            4 |                          0 |                             1 |                        0 |                           3 |                          0 |                            2 |
| GBM       |         2 | GBM:S2:A-M01         | EXPLORATORY_SUBTYPE_MECHANISM_CANDIDATE    |                                           14 |                          0 |                             0 |                        5 |                           9 |                          3 |                            2 |
| GBM       |         4 | GBM:S4:A-M03         | SUBTYPE_SPECIFIC_SIGNAL_PATHWAY_UNRESOLVED |                                           13 |                          4 |                             1 |                        2 |                           6 |                          2 |                            2 |
| GBM       |         4 | GBM:S4:A-M04         | EXPLORATORY_SUBTYPE_SIGNAL                 |                                            6 |                          0 |                             0 |                        3 |                           3 |                          2 |                            1 |
| LGG       |         0 | LGG:S0:A-M04         | PRIORITY_SUBTYPE_MECHANISM_CANDIDATE       |                                           16 |                          1 |                             0 |                        2 |                          13 |                          2 |                            4 |
| LGG       |         0 | LGG:S0:A-M03         | SUBTYPE_SPECIFIC_SIGNAL_PATHWAY_UNRESOLVED |                                            8 |                          2 |                             0 |                        2 |                           4 |                          2 |                            3 |
| LGG       |         1 | LGG:S1:A-M05         | PRIORITY_SUBTYPE_MECHANISM_CANDIDATE       |                                            7 |                          0 |                             0 |                        0 |                           7 |                          0 |                            4 |
| LGG       |         2 | LGG:S2:A-M06         | EXPLORATORY_SUBTYPE_SIGNAL                 |                                            1 |                          0 |                             0 |                        0 |                           1 |                          0 |                            1 |
| OV        |         0 | OV:S0:A-M01          | EXPLORATORY_SUBTYPE_MECHANISM_CANDIDATE    |                                           13 |                          3 |                             2 |                        2 |                           6 |                          1 |                            3 |
| OV        |         1 | OV:S1:A-M02          | PRIORITY_SUBTYPE_MECHANISM_CANDIDATE       |                                           16 |                          2 |                             0 |                        8 |                           6 |                          7 |                            3 |
| OV        |         2 | OV:S2:A-M01          | EXPLORATORY_SUBTYPE_MECHANISM_CANDIDATE    |                                           10 |                          3 |                             3 |                        2 |                           2 |                          2 |                            2 |

## Interpretation boundary

N1/N1-CF was mapped only after the Audit modules and mechanism classes were frozen. AUDIT_CORE_OVERLAP therefore means additional computational corroboration of an existing Audit-Core edge. INTRA_MODULE_ADDITION, MODULE_EXTENSION and INTER_MODULE_BRIDGE describe post-hoc contextual topology only. They do not add genes to the frozen mechanism module, do not redefine module boundaries, and do not upgrade a mechanism class.

N1CF_ONLY_COMPONENT is retained in the subtype-level landscape, but by definition cannot be incident to a frozen Audit module.

## Next step

Proceed to the final four-cancer mechanism evidence synthesis. Integrate the already-frozen mechanism class, expression/random-control evidence, Reactome/Hallmark context, literature corroboration, independent-cohort evidence availability/replication, and this N1/N1-CF post-hoc context as separate evidence dimensions without creating a scalar score.
