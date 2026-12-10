# Experiments

## Sequence and AIS consistency blend

v018 learned from 96 elapsed-time samples per AIS track and included a tabular branch. v019 added 26 measurements of destination, navigation-status and registry consistency. Neither alone cleared its verification gate. v021 learned per-class weights for both models and the earlier motion CatBoost model on three development panels. The two verification panels were excluded from that weight fit.

| Source check | v010 | v021 |
|---|---:|---:|
| Northern verification | 0.30974 | 0.31710 |
| Late temporal verification | 0.36678 | 0.37154 |
| 65%-retained temporal development | 0.36166 | 0.38094 |

The paired 95% intervals for the northern and late gains were [−0.00491, +0.02161] and [−0.00709, +0.01794]. These are source tests. The full refit changed 3,164 test predictions from v010 and preserved the strict swap decoder. The manual upload of `submissions/v021_sequence_claims_blend.csv` scored **0.3838** public Macro-F1, **0.0315** above v010. The detailed report and prediction archives are in `reports/grouped/v021_sequence_claims_blend/`. Sequence training uses `torch==2.9.1` in addition to the existing environment.

## Public baseline and next candidate

The user-reported first manual upload, `v004_sequence_capacity.csv`, scored **0.3408** public Macro-F1. The subsequent v008 candidate refit the reporting-filtered base and added a strict reciprocal dimension and trajectory rule for swaps. Both signals coincided on eight source ships, all labelled identity swap, and on 58 test ships. On the v006 panels, the rule raised geographic Macro-F1 from 0.28808 to 0.32518 and temporal Macro-F1 from 0.34103 to 0.35421. Those gains involve one and two detected holdout ships, respectively.

Conditional transit, stationary and fishing specialists were then tested in v009. The mix improved earlier temporal Macro-F1 from 0.35421 to 0.36040 and thinned temporal Macro-F1 from 0.34114 to 0.35412, with effectively flat southern performance. v010 combined the specialists with class-specific decision adjustments and bounded pair evidence. The calibration subset excluded ships from both northern and late verification blocks. Selection was conditional on improvement across those two blocks.

| Verification block | v008 | v010 |
|---|---:|---:|
| Northern | 0.30277 | 0.30974 |
| Late temporal | 0.36133 | 0.36678 |

The selected full-data file is `submissions/v010_verified_decoder.csv`. It preserves the strict swap rule. Verification results, calibrated decision weights and probability archives are in `reports/grouped/v010_verified_decoder/`. The user's manual v010 upload returned **0.3523** public Macro-F1.

## Follow-up checks after v010

The v010 control scored 0.30974 on the northern source block and 0.36678 on the late source block. Two cases had separate benchmarks for 65%-retained source pings. The motion model and speed alignment used clean and thinned copies of each source training ship with combined weights of 1 per ship, and kept validation ships out of both training views.

| Follow-up | Clean northern Macro-F1 | Clean late Macro-F1 | Outcome |
|---|---:|---:|---|
| v011 Joint pair decoder | 0.30974 | 0.36797 | +0.00120 on the late block |
| v012 Motion and cadence CatBoost blend | 0.31130 | 0.35211 | Late block regressed |
| v013 Confidence-filtered target adaptation | 0.30884 | 0.36684 | Near the control on both blocks |
| v014 Expected Macro-F1 decoding | 0.30528 | 0.35955 | Both blocks regressed |
| v015 Cohort-relative pace and gaps | 0.30839 | 0.36621 | Near the control on both blocks |
| v016 Class-specific motion blend | 0.31732 | 0.36338 | Mixed clean results |

The v016 thinned development panel improved from 0.36166 to 0.37544. The clean verification mean gained 0.00209, below the promotion requirement of 0.008. The frozen v016 challenger was later refit as v017 and scored **0.3509** on the public split, versus **0.3523** for v010. The local probability and score files are in `reports/grouped/v011_*` through `reports/grouped/v016_*`. The CatBoost arm uses `catboost==1.2.8` in addition to the base environment.

## Synchronized feature benchmark

The v007 follow-up used the v006 source folds. The first two additions retained the original encounter features. The synchronized arm replaced those columns with features built using peers within each fold cohort. The temporal stress check retained 65% of source timestamps and recomputed the affected features. Its clean control reproduced the v006 probabilities exactly.

| Variant | Clean geographic | Clean temporal | Thinned temporal |
|---|---:|---:|---:|
| v006 control | 0.28808 | 0.34103 | 0.32863 |
| Add silence and survey | 0.28113 | 0.33751 | 0.33691 |
| Then add side context | 0.27509 | 0.33807 | 0.33548 |
| Then replace legacy encounters with synchronized encounters and swaps | 0.28957 | 0.32697 | 0.34052 |
| Then apply soft grouped OOF label weights | — | 0.33831 | 0.34301 |

Scores are macro-F1. The noise check was scoped to the temporal panel and kept all training labels. Every clean variant scored zero F1 on identity swaps. Local score files and probabilities are under `reports/grouped/v007_sync_feature_benchmark_r1/`.

```sh
python scripts/validate_v2.py --name v007_feature_recheck --threads 3 \
  --stress-cache data/processed/v2_stress65 --noise-check
```

## Fresh-block feature audit

The v006 audit held out a southern block and an earlier forward-time window. The validation ships in each panel were disjoint from their corresponding v005 holdout. The four variants shared the fixed 326-round v002 settings and the exact same ships within each panel.

| Variant | Southern macro-F1 | Earlier temporal macro-F1 | Fit seconds, south / temporal |
|---|---:|---:|---:|
| Frozen v002 | 0.27199 | 0.33269 | 52.2 / 53.0 |
| Drop reporting-related features | 0.28808 | 0.34103 | 31.6 / 35.2 |
| Drop legacy encounters | 0.28021 | 0.32801 | 73.2 / 50.2 |
| Drop both families | 0.29168 | 0.32757 | 39.5 / 36.7 |

Dropping the reporting-related family while keeping encounters gained 0.01609 and 0.00835 macro-F1. Paired encounter-group bootstrap intervals were [−0.00017, +0.03382] and [−0.00977, +0.02671]. The retained gap ratio moves from a median of 4.25 in training to 9.06 in test, so the ablation leaves a reporting shortcut. A fixed square-root class-prior adjustment improved plain accuracy and reduced macro-F1 in all eight ablation comparisons.

The 65% timestamp-thinning scenario reproduced the test 90th-percentile gap reasonably closely, while the median gap ratio was 5.83 versus 9.06. An illustrative 80% retention scenario with two bounded outages produced a ratio of 11.58 and shorter tails than the test set at the 90th percentile. These are covariate stress checks. A model robustness comparison under those perturbations remains pending.

Run with `python scripts/validate_grouped.py --name <new-run> --audit-from v005_grouped_reporting --threads 3`. The completed report, fold assignments, predictions, drift diagnostics and cadence scenarios are local under `reports/grouped/v006_blind_feature_audit/`. The drift checks use only supplied AIS covariates, including those in the unlabelled target set.

## Grouped v002 comparison

Both variants used the archived LightGBM settings and a fixed 326 rounds. They shared the same training and validation ships within each split.

| Source holdout | Train | Validation | Purged | Frozen v002 macro-F1 | Reporting-robust macro-F1 | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Geographic | 16,046 | 2,886 | 6,068 | 0.30985 | 0.31273 | +0.00288 |
| Temporal | 18,714 | 5,183 | 1,103 | 0.33615 | 0.34382 | +0.00767 |

The graph found 151 pairs with matches within 500 m and five minutes, recurring over at least 15 minutes. Connected groups share one fold role. The northern fold uses full latitude extents with a 0.25° buffer on each side of the cutoff. The late fold uses complete track windows with a 24-hour buffer on each side.

The restricted view uses 182 of the original 310 features. It removes absolute cadence, weather, receiver, and encounter-coverage features while retaining relative gap, movement, and context features. Plain accuracy went from 45.81% to 44.07% on the geographic fold and from 47.21% to 46.13% on the temporal fold. The paired encounter-group bootstrap intervals for the macro-F1 gain were [−0.01688, +0.02287] and [−0.00776, +0.02575], respectively. The grouped diagnostics use noisy source labels. The frozen model still uses unlabeled source-wide encounter features, and the fixed iteration count comes from the earlier same-sea run.

Local run files are in `reports/grouped/v005_grouped_reporting/`. They include a summary with per-class metrics, input hashes, fold membership, pair IDs, and predictions.

## Previous validation runs

| Run | Source split | Macro-F1 |
|---|---|---:|
| `v001_invariant` | Random | 0.33575 |
| `v002_context_encounters` | Random | 0.34752 |
| `geo_context_encounters` | Northern latitude, compact model | 0.32466 |
| `v003_fastsequence` | Random | 0.33078 |
| `v004_sequence_capacity` | Random | 0.34352 |

The original run settings and saved validation probabilities are in `reports/`. The v004 candidate is in `submissions/`.
