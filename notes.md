# Dark Fleet Round 2 — Project Notes and Handoff

Last updated: 2026-12-10 (Asia/Kolkata). This file consolidates the known task setup, model history, validation evidence, operating constraints, optimization work, risks, and next steps. It is a working handoff, not a claim that every hypothesis has been proved.

## Mission

Predict one behavior for each of 15,000 Bay of Bengal test ships from AIS tracks and supplied side tables. Training labels cover 25,000 Arabian Sea ships. The competition metric is macro-F1 over 18 classes; public scoring is on roughly 30% of test ships and the final rank uses a private 70% split. The public score is useful feedback, not a guarantee about the private split.

The practical goal established in chat is to improve over the best manually uploaded result and try to exceed 0.4 public Macro-F1. This is an aspiration, not a forecast. The best confirmed public result so far is **0.3838**, so the present evidence does not meet 0.4.

The dataset is synthetic for the challenge. The problem statement says roughly one in ten training labels may be wrong. That is a challenge-provided warning, not a known per-row error probability. Do not identify or relabel target examples by hand.

## Hard rules and operating constraints

- Compute and training are **paused** by the user. Read `docs/CURRENT_STATE.md` and `docs/LOCAL_PROGRESS.md` before any model run. Do not restart paused jobs or start training until explicitly asked.
- Every competition submission upload is manual. Never upload a CSV or submit predictions through the dashboard on the user's behalf.
- Use only supplied competition data; no external AIS/labels, hand-labelled test samples, or cross-team sharing.
- Preserve all 15,000 sample IDs in original sample order and exactly the `id,label` CSV schema.
- Keep experiment names unique; save prediction/validation artifacts and hashes; do not overwrite previous candidates.
- Source-domain validation is diagnostic only. It is not an estimate of target/private leaderboard score.
- CPU cap lifted to all 10 cores by the user (2026-12-10). Avoid overlapping raw-ping, high-memory jobs on the laptop.
- Raw and processed data, models, and detailed validation predictions are normally Git-ignored. Keep the public repository free of supplied data and private local artifacts.
- GitHub repository: `sarveshnimbalkar/hack4hack-1`, existing public visibility. The user authorized pushing code/history when asked; this does not authorize competition uploads. The current published merge commit is `4c072aa` (local `main` was pushed there before this note was requested).

## Data and task details

### Splits and scale

| Split | Domain / time | Ships | Approx. AIS pings |
|---|---|---:|---:|
| Train | Arabian Sea, June–August 2026 | 25,000 labelled | 4.4 million |
| Test | Bay of Bengal, October–November 2026 | 15,000 hidden labels | 1.8 million |
| Unlabelled | Bay of Bengal | 25,000 unlabelled | 3.0 million |

The test and unlabelled cohorts share a target domain but are not labels. They may be used for permitted unsupervised distribution/reference features only. No target labels are available locally.

### Labels

The expected label set, as spelled in the problem statement:

`at_anchor`, `cargo_transit`, `catch_transshipment`, `drifting_breakdown`, `fuel_transfer`, `going_dark`, `gps_spoofing`, `identity_swap`, `longlining`, `mpa_fishing`, `purse_seining`, `rendezvous_wait`, `rescue_assist`, `research_survey`, `sanctions_tanker`, `tanker_transit`, `trawling`, `unlicensed_fishing`.

Some labels are relational: fuel transfer, catch transshipment, rescue assist, and identity swap can involve two ships. Several are rare and difficult to distinguish from behavior alone. Macro-F1 makes every class equally important, so majority accuracy is a poor promotion target.

### Supplied tables and ping columns

Raw inputs described in the problem statement include `train_pings.parquet`, `train_labels.csv`, `test_pings.parquet`, `unlabelled_pings.parquet`, `vessels.csv`, `registry_history.csv`, `port_calls.csv`, `licences.csv`, `ports.csv`, `protected_zones.csv`, `sectors.csv`, and `sample_submission.csv`.

Ping fields include ship ID and Unix timestamp; position (`lat`, `lon`); speed/course/heading/turn (`sog`, `cog`, `heading`, `rot`); nav status; draught; AIS message type and class; receiver and RSSI; dimensions; destination; weather and current; depth, shore distance, night indicator, and firmware. Missing-value sentinels include heading `511` and ROT `-128`; timestamps can have duplicates, gaps, and reporting outages.

Side tables carry potentially useful registry, port-call, licence, port/anchorage, protected-zone, and sector context. Features must be computed using only information legitimately available for the ship/split and without target labels.

## Validation design and what its scores mean

### Grouped holdouts

The project moved away from trusting random ship splits because close encounters and time/geography patterns can leak across folds and do not match Arabian-to-Bay transfer. The main grouped comparisons use source-only labels and two holdouts:

- **Geographic / northern verification:** hold out a spatial region with a 0.25-degree buffer around the cutoff; keep detected encounter-connected ships in the same role.
- **Temporal / forward-time verification:** hold out complete track windows with a 24-hour buffer; group detected encounter-connected ships consistently.
- **Development panels:** used for choosing features/blend weights. Verification panels should stay out of those choices.
- **Cadence stress:** 65%-retained source timestamps, with affected features recomputed, to test sensitivity to reporting sparsity.

The v005 graph found 151 detected ship pairs using proximity within 0.5 km and 300 seconds, recurring over at least 900 seconds; largest detected group was two ships. This only catches detected proximity, not all true partners. Some earlier feature pipelines also used unlabeled peers across source folds, a limitation documented in the reports.

### Critical caveats

- The fixed 326-round LightGBM budget was selected on an earlier same-sea/random split; the grouped holdouts do not early-stop or tune it independently.
- Training labels are noisy; every reported source metric is measured against those labels.
- Bootstrap intervals condition on the fitted model/fold and detected encounter groups; these are not independent retrains and some intervals span zero.
- Recovered v010 control scores differ from earlier published run scores; reconstruction must not be represented as the original artifact.
- The v010 calibration is not fully nested: development calibration/model fitting may contain verification ships in some historical pipeline. New experiments should avoid this.
- Public leaderboard use is a limited noisy validation signal and can be overfit through repeated submissions. Use manual submissions sparingly and interpret them alongside source evidence.

## Best result and candidate ledger

Public results below were manually uploaded by the user (dashboard screenshots or user-confirmed values). These are not internal validation scores.

| Candidate | Public Macro-F1 | Interpretation |
|---|---:|---|
| v004 sequence capacity | 0.3408 | Early public baseline |
| v010 verified decoder | 0.3523 | Improved baseline before later work |
| v017 motion challenger | 0.3509 | Regressed by 0.0014 vs v010 |
| **v021 sequence + AIS-claims + motion blend** | **0.3838** | Current confirmed public best; +0.0315 vs v010 |

Current candidate file: `submissions/v021_sequence_claims_blend.csv`. SHA-256: `2d2ce8cc7b1fba5720affcd237b0913db785a113276e8adb9e7f1717bc404e70`. It was checked for all 15,000 official IDs, sample order, and `id,label` format. Keep the upload manual.

No evidence currently supports a promise that another model will reach 0.4. The next candidate must first beat v021 on both verification blocks and cadence stress under a frozen protocol; a public upload remains the user's decision.

## Model and feature lineage

### v001–v004: early baselines

Initial runs used random source validation. Scores reported in `docs/EXPERIMENTS.md`: v001 invariant 0.33575, v002 context/encounters 0.34752, compact northern geographic 0.32466, v003 fast sequence 0.33078, v004 sequence capacity 0.34352 internal random-split Macro-F1. v004 public score was 0.3408. Random split likely overstates transfer because it does not emulate domain, geography, or time shift.

### v005–v007: grouped feature tests and data robustness

Frozen LightGBM settings used for v005/v006/v007: 326 estimators/rounds, learning rate 0.04, 23 leaves, unlimited depth (`max_depth=-1`), minimum child samples 65, row/column sampling 0.85 (subsample frequency 1), L2 6, L1 0.3, balanced class weights, random seed 42, 3 jobs, quiet verbosity. These are fixed archived settings, not known optimal settings for the grouped distribution.

The v005 frozen v002 comparison:

| Split | Frozen v002 | Reporting-robust subset | Delta |
|---|---:|---:|---:|
| Geographic | 0.30985 | 0.31273 | +0.00288 |
| Temporal | 0.33615 | 0.34382 | +0.00767 |

Restricted subset: 182 of 310 features; removed absolute cadence, weather, receiver, and encounter-coverage features, while retaining relative gaps, motion, and context. Both paired uncertainty intervals spanned zero. Accuracy fell while Macro-F1 rose. This is evidence of modest robustness trade-off, not definitive target improvement.

v006 fresh-block audit scores (geographic / temporal): full v002 0.27199 / 0.33269; remove reporting family 0.28808 / 0.34103; remove legacy encounters 0.28021 / 0.32801; remove both 0.29168 / 0.32757. Dropping reporting features helped on these source holdouts, but retained gap ratio still shifted from median 4.25 in train to 9.06 in test. The restricted model therefore still has a reporting shortcut.

v007 explored silence/survey, side context, synchronized encounter/swap features, and grouped soft label weights. They showed mixed results: synchronized features could help some geographic/thinned panels and hurt clean temporal scores. Identity-swap F1 was zero on clean holdouts. The uniform 65% thinning check is only one cadence perturbation; burst outages and richer domain normalization were still pending in the documented state.

### v008–v010: specialist decoding and public baseline

v008 refit reporting-filtered features and applied a strict reciprocal dimension/trajectory identity-swap rule. In v006 panels, geographic rose 0.28808→0.32518 and temporal 0.34103→0.35421, but based on only one and two detected held-out ships, respectively. Small-support gains are fragile.

v009 conditional specialists used these hand-specified behavior families:

- Transit/identity: cargo, tanker, sanctions tanker, GPS spoofing, identity swap.
- Stationary/assist: anchor, rendezvous wait, drifting breakdown, fuel transfer, rescue assist.
- Fishing/other: trawling, longlining, purse seining, research survey, MPA fishing, unlicensed fishing, catch transshipment, going dark.

v009 model parameters: 180 estimators, learning rate .055, 19 leaves, min child 30, max bin 63, column/row sampling .85, L2 6, L1 .3, balanced class weights, seed 42, 3 jobs. Geographic was flat/slightly lower (0.32518→0.32491), temporal +0.00618 (0.35421→0.36040), thinned temporal +0.01298 (0.34114→0.35412). Promotion failed due lack of consistent geographic improvement.

v010 selected calibrated specialists with class-specific bias and bounded pair evidence, while excluding geographic and temporal verification ships from calibration selection. Scores: north 0.30974, late 0.36678. Its public upload returned 0.3523.

### v011–v017: targeted ideas that did not promote

| Run | Idea | Result / why not accepted |
|---|---|---|
| v011 | Joint pair-event classification / decoding | Very few labeled positive event pairs; rare events and matching rules yielded little change. Verification max gain was small and narrow. |
| v012 | Motion/Cadence CatBoost with 280 engineered features | Useful complementary probability arm, but standalone/frozen learner failed promotion. Late clean verification regressed in the reported comparison. |
| v013 | Confidence-filtered target adaptation | Geographic −0.00090, temporal +0.00006; essentially no gain and risk of self-reinforcing pseudo-label errors. |
| v014 | Batch-level Macro-F1 decoding/penalty | Candidate penalties regressed most panels; predicted batch class counts are fragile under domain prior shift. Failed. |
| v015 | Cohort-relative speed/gap normalization | Geographic −0.00135, temporal −0.00057, thinned −0.00088. Failed. |
| v016 | Per-class motion-model blends | Development and northern verification improved, late temporal verification fell by 0.00340; promotion gate failed. |
| v017 | Frozen motion challenger upload | Public 0.3509, below v010 by 0.0014. |

The v011 pair cache contained 3,901 candidate pairs; 3,786 had no matching event label, and positive labels were sparse (53 catch transshipment, 57 fuel transfer, 5 rescue assist). Identity swaps are not reliably captured by pair proximity alone.

### v018–v021: sequence and AIS-claim models

- v018 sequence network: 96 elapsed-time ticks per track, 29 channels, 28 epochs, PyTorch 2.9.1. Temporal convolutions plus a tabular branch and auxiliary behavior-family head; training alternated clean/thinned examples (38% thinned). Sequence arm alone was weak, especially late temporal verification (0.31876 vs v010 0.36678), but provided complementary information.
- v019 AIS claim-consistency arm: 26 destination, navigation status, dimensions, and registry/port consistency features; LightGBM. By itself it did not clear the promotion gate.
- v020 two-arm classwise sequence/claim blend improved all listed verification panels modestly, but did not pass its strict promotion rule.
- v021 three-arm classwise blend used sequence, AIS claims, and motion CatBoost. Weight fitting used three development panels and kept two verification panels out. Identity swap received zero learned contribution; a separate strict swap decoder remained in use.

The saved per-class weights below are ordered **[sequence, AIS-claims, motion]**. For each class, the blend adds the weighted member-minus-v010 probability deltas to v010, then renormalizes probabilities. The search used a 0.25 grid, limited the sum of member weights to 0.75 per class, and penalized large total weights by `0.006 * mean(class_weight_sum²)`. An all-zero row means that class uses the baseline alone. Identity swap is forced to zero contribution.

| Class | Sequence | AIS claims | Motion |
|---|---:|---:|---:|
| at_anchor | 0.00 | 0.50 | 0.25 |
| cargo_transit | 0.25 | 0.50 | 0.00 |
| catch_transshipment | 0.00 | 0.00 | 0.50 |
| drifting_breakdown | 0.25 | 0.00 | 0.50 |
| fuel_transfer | 0.00 | 0.00 | 0.00 |
| going_dark | 0.00 | 0.25 | 0.25 |
| gps_spoofing | 0.50 | 0.00 | 0.25 |
| identity_swap | 0.00 | 0.00 | 0.00 |
| longlining | 0.00 | 0.00 | 0.00 |
| mpa_fishing | 0.00 | 0.25 | 0.25 |
| purse_seining | 0.00 | 0.00 | 0.25 |
| rendezvous_wait | 0.50 | 0.25 | 0.00 |
| rescue_assist | 0.25 | 0.00 | 0.50 |
| research_survey | 0.50 | 0.25 | 0.00 |
| sanctions_tanker | 0.25 | 0.25 | 0.00 |
| tanker_transit | 0.00 | 0.00 | 0.25 |
| trawling | 0.00 | 0.25 | 0.25 |
| unlicensed_fishing | 0.00 | 0.00 | 0.25 |

Recorded sequence-network implementation settings: 29 channels × 96 ticks; Conv1d width 32, kernel 5, first stride 2, residual dilations 1/2/4; tabular widths 144 then 96; joint width 128; dropout 0.12/0.21/0.22; AdamW learning rate 0.0018 and weight decay 0.008; cosine schedule to 0.00015; batch size 256; 28 epochs; cross-entropy label smoothing 0.015 plus auxiliary family loss weight 0.15; 38% of each batch uses the thinned view; average the final five epoch weights. Seed 917. These values describe the saved v018/v021 pipeline, not a demonstrated global optimum.

v021 source-domain result:

| Panel | v010 | v021 | Gain |
|---|---:|---:|---:|
| Development geographic | 0.34030 | 0.36710 | +0.02680 |
| Development temporal | 0.37979 | 0.38901 | +0.00922 |
| Development 65%-thinned | 0.36166 | 0.38094 | +0.01928 |
| Verification geographic | 0.30974 | 0.31710 | +0.00736 |
| Verification temporal | 0.36678 | 0.37154 | +0.00476 |

Paired 95% intervals on verification gains were [−0.00491, +0.02161] north and [−0.00709, +0.01794] late. Thus point estimates are favorable but uncertainty includes zero. Manual public v021 score 0.3838 is the strongest result so far, +0.0315 vs v010; private performance is unknown.

## Other saved research after the v021 checkpoint

GitHub's newer checkpoint also contains reporting-shift, burst-perturbation, physical-decoder audit, noisy-pair, and robust multiclass work under `src/reporting_normalization.py`, `src/reporting_perturbations.py`, `src/noisy_pair_learning.py`, `src/robust_multiclass.py`, and associated scripts. At the time of the checkpoint:

- The physical GPS override audit made zero prediction changes and yielded zero gain; do not export it as an improvement.
- A label-free cadence probe found a two-burst, 75%-retained scenario closer to target cadence summary statistics than uniform 65% thinning (reported standardized discrepancy 0.0926 vs 0.1768; median gap ratio 9.01 vs 5.86). Covariate similarity is not classification evidence.
- Conditional/burst candidate validation and full-data reconstruction were incomplete/paused; no improved candidate from those jobs was established.
- A symmetric forward-noise loss was implemented as an optional experiment, but its benefit was not established. Compare against unweighted training and calibration; do not assume noisy-label robustness from the method name.
- The reported reconstructed-v010 validation was north 0.31441, late temporal 0.36044, differing from historical v010 figures. This is a reconstruction result, not a new public score and not the original v010 model artifact.

Check `docs/LOCAL_PROGRESS.md` and saved local `reports/` before resuming. Job PIDs/runtime state can be stale after a machine restart.

## What has worked

1. **Use domain-shaped validation rather than random folds.** Geographic and forward-temporal holdouts revealed much lower scores and caught methods that looked good on development but failed elsewhere.
2. **Keep verification panels frozen.** v021 blend weights were selected on development panels and checked on separate geographic and temporal verification panels.
3. **Blend complementary signals conservatively.** Sequence, claim consistency, and motion models were weak alone but their classwise blend improved v021 across all saved panels and the manual public result.
4. **Retain explicit missingness and cadence context.** Sequence resampling uses elapsed time, support indicators, and avoids bridging long reporting gaps; clean and thinned examples augment cadence variation.
5. **Use classwise metric-aware decisions.** Macro-F1 requires attention to rare classes; global accuracy or a one-size prior adjustment can harm it.
6. **Apply relational rules only when evidence is strong and symmetric.** Strict reciprocal swap evidence is safer than weak pair heuristics, though swap classification remains a critical weak spot.
7. **Archive predictions, fold membership, feature lists, hashes, and score reports.** This lets candidate decisions be reconstructed without repeatedly fitting the same baselines.

## What failed or remains weak

- Random split score is optimistic for the actual domain shift.
- Reporting-feature ablation had overlapping uncertainty intervals and still left cadence leakage; it helped source diagnostics but cannot be treated as a guaranteed target gain.
- New features frequently improved one panel and regressed another. v016 is a concrete example; v017 public result also regressed.
- Domain adaptation without trustworthy target labels made negligible change and can reinforce model errors.
- Global/batch Macro-F1 correction and manually chosen class priors were unstable across panels.
- Pair decoding suffers sparse positives and incomplete encounter detection; the no-pair fallback must remain robust.
- Standalone sequence model has a late temporal weakness; do not deploy it alone.
- AIS destinations/status/dimensions can be stale or strategically false; claim-consistency features need missingness handling and stress tests.
- Rare classes (especially identity swap, rescue assist, fuel transfer, GPS spoofing) have unstable per-class estimates. Tiny holdout counts make apparent large gains unreliable.
- No true Bay of Bengal labels are available locally; public score changes are the only target-label feedback and are vulnerable to selection bias.

## Optimization and efficiency techniques already used

- Reuse cached Parquet/NPZ features; build from raw pings once rather than repeatedly scanning multi-million-row files.
- Read Parquet row groups with bounded columns and `use_threads=False`; carry the final ship across row-group boundaries so tracks stay whole.
- Limit LightGBM/CatBoost/PyTorch work to at most 3 CPU threads; avoid simultaneous memory-heavy feature builds.
- Keep one saved probability archive per candidate and calculate ensembles/ablations from those arrays rather than refitting all members.
- Freeze common class order, sample IDs, fold assignments, baseline predictions, and swap masks before comparing candidate probabilities.
- Use mixed clean/thinned source views with combined per-ship training weight so augmentation does not double the label influence.
- Use 96-point elapsed-time trajectory tensors and half-precision storage to control sequence-cache size; explicit support channels prevent long-gap interpolation from looking real.
- Keep decoder/calibration selection on development only; set all unhelpful per-class ensemble weights to zero rather than forcing every model into the blend.
- Save per-run manifests, hashes, OOF/holdout predictions, and unique output directories; fail if an output already exists.
- Import PyTorch before LightGBM-related modules on this Mac environment; previous reverse import order caused native crashes. Keep commands reproducible with Python 3.12 venv `.venv`.

These techniques reduce repeated work and leakage risk. They do not by themselves increase accuracy; accuracy claims require the grouped verification results.

## Best next work, if compute is explicitly resumed

1. **Resume conservatively.** Read current-state and local-progress notes, check whether paused jobs still exist and whether their outputs are complete; do not trust stale PIDs. Never start overlapping raw-ping jobs.
2. **Establish frozen candidate references.** Confirm v021 CSV/hash and saved v010/v021 panel IDs, classes, masks, and probabilities align. Preserve archived original outputs.
3. **Finish the unfinished reporting/burst validation only if inputs and checkpoints are intact.** Use development groups for feature/parameter selection and hold geographic plus late-temporal verification untouched. Compare clean and burst-shift panels and report paired uncertainty.
4. **Audit leakage and nested selection.** Rebuild a strict outer-fold evaluation in which feature selection, calibration, blend weights, class thresholds, and any target normalization are fit only inside outer training data.
5. **Target high-value class confusions.** Use per-class precision/recall and confusion matrices to find confusions between fishing subtypes, tanker/cargo/sanctions, anchor/rendezvous/breakdown, and rare relational labels. Require enough independent groups before changing a class decoder.
6. **Test robustness, not just a single thinning rate.** Try deterministic per-ship cadence thinning, burst outages, point duplication/dropout, and reporting-feature drift; recompute derived features each time. Do not choose perturbations by score on verification.
7. **Compare candidate model changes using paired ship/group predictions.** Keep an unchanged frozen baseline and require consistent verification gains with uncertainty and acceptable class-support behavior.
8. **Refit and validate a new CSV only after a frozen candidate passes.** Verify exact IDs, order, labels, schema, no duplicates/missing values, and SHA-256. Then give it to the user for manual upload.
9. Keep external upload count low and treat public leaderboard feedback as one additional holdout observation, not a tuning loop.

## Repository map

- `data/raw/`: supplied data; Git-ignored.
- `data/processed/`: cached ping features, context, cadence and sequence tensors; Git-ignored.
- `src/`: feature engineering, temporal/side-context/encounter/silence features, sequence and candidate model components.
- `scripts/`: audits, feature/cache builders, validation runs, candidate build/validation, and submission checks.
- `tests/`: unit tests. No tests were run while writing these notes.
- `reports/grouped/<run>/`: local grouped metrics, fold membership and prediction arrays; mostly Git-ignored.
- `models/<run>/`: local model artifacts and predictions; Git-ignored.
- `submissions/`: candidate CSVs and upload ledger; keep all competition uploads manual.
- `docs/CURRENT_STATE.md`, `docs/LOCAL_PROGRESS.md`, `docs/EXPERIMENTS.md`: concise state, paused-job continuation, and detailed experiment history respectively.

## Workspace caveat at note creation

There were unrelated existing uncommitted changes in `scripts/validate_motion_candidate.py`, `scripts/validate_sequence_candidate.py`, and untracked `scripts/validate_sequence_seeds.py` and `scripts/validate_tree_seeds.py` when this file was created. They were not altered as part of this notes task. Inspect `git status` before editing, committing, or pushing anything.

## Experiment log (2026-12-10 continuation, compute resumed by user request)

### v022 seed averaging of the v021 members — FAILED

- **Change / why:** every v021 member was a single seed, and the sequence network looked noisy. I retrained extra seeds on exactly the same development and verification training ships, averaged the probabilities per member, then re-blended. Seed 917 reproduced the archived v018 probabilities exactly (max abs diff 0), which confirms the protocol matches.
- **Settings:** sequence network seeds 11–14 (28 epochs, otherwise v018 settings), claims LightGBM seeds 43–44, motion CatBoost seed 43 (seed 44 stopped part-way). Dev-panel domain features were normalised on the full validation fold before subsetting, the same as the originals. Scripts: `scripts/validate_sequence_seeds.py` and `scripts/validate_tree_seeds.py`, run folders `reports/grouped/v022_*`. Both scripts add a `seed=` argument to `fit_model` / `fit` with the old seed as default, so archived behaviour is unchanged.
- **Results:** member-alone verification scores improved slightly (sequence late 0.3188 → 0.3210, northern 0.3131 → 0.3148). The blend did not improve:

| Variant | North verify | Late verify | 65% thinned (dev) |
|---|---:|---:|---:|
| v021 | 0.31710 | 0.37154 | 0.38094 |
| 5-seed sequence, v021 weights frozen | 0.31968 | 0.37409 | 0.37976 |
| 5-seed sequence, weights reselected on dev | 0.31559 | 0.37047 | 0.37813 |
| all members averaged, v021 weights | 0.32158 | 0.36947 | 0.37764 |
| all members averaged, reselected | 0.31686 | 0.36566 | 0.38498 |

- **Gate:** failed. No variant beats v021 on all three panels. Part of v021's dev advantage comes from its weights being fitted to those specific seeds. Swings of ±0.003–0.005 between seeds are the same size as v021's own verification gains, so blend-weight tweaks are below the noise floor.
- **Runtime:** sequence fit ~110 s, LightGBM ~60–80 s, CatBoost ~90 s per panel at 3 threads; ~45 min wall clock in total.

### Stacking meta-learner on member log-probabilities — FAILED

- Multinomial logistic regression on the concatenated log-probabilities of v010 and the 3 members (72 inputs), trained on the stacked dev panels, C ∈ {0.003…0.1}, with and without balanced weights. Best verification 0.2908 north / 0.3436 late, far below v021. It overfits to source labels. Not pursued.

### Diagnostics worth keeping

- The largest late-temporal confusion is cargo_transit ↔ tanker_transit (393 + 261 errors). The registry type does not separate them: cargo_transit ships are 2598 tanker / 1668 cargo, and tanker_transit ships are 1382 tanker / 1932 cargo. No single cached feature has a univariate AUC above 0.57 for this pair.
- mpa_fishing ships spend only 1.8% of pings in protected-zone polygons, and trawling ships show the highest "fishing without licence" share (0.63). So the rule-like labels do not follow the side tables in the obvious way.

### v023 all-feature LightGBM (screen only) — INCONCLUSIVE, weak

- One LightGBM (700 trees, lr 0.03, 31 leaves, colsample 0.55, balanced) on 479 columns: base, context, encounters, motion, AIS claims, silence/physics and side-context v2, with clean+thin augmentation. Script: `scripts/validate_full_features.py`, run `reports/grouped/v023_full_features`. Screened on the dev temporal panel only: alone 0.3656 (claims member 0.3637, v010 0.3798); thinned 0.3632 (v010 0.3617). Fit time 112 s at 10 threads. A marginally stronger member, not a step change. Not taken further yet.

### Label-structure finding: transit and trawl/research labels do not follow behaviour

- Physical behaviour follows the registry `vessel_type`: cargo ships run at sog ~13 kn / ~210 m, tankers at ~11.2 kn / ~240 m, and research vessels at ~4.6 kn far offshore vs fishing vessels at ~3.4 kn. The training **labels** do not follow it:
  - tanker-type → 65% `cargo_transit`; cargo-type → 54% `tanker_transit`;
  - research-type → 85% `trawling`; fishing-type → 32% `research_survey`.
- Within a vessel type no cached feature predicts the label (best univariate AUC ≤ 0.55, destination ports flat). This screening found weak signal in the cached features within vessel type; it does not establish that labels are random or unrecoverable. v021 learned the observed majority pattern. On the test set it predicts `cargo_transit` for 1,277 tankers and `tanker_transit` for 1,359 cargo ships.
- Source simulation on the verification panels: relabelling transit predictions by type costs about −0.02 if the test labels behave like the training labels (late 0.3715 → 0.3524). It gains about +0.085 if the test labels follow the class definitions (late 0.3265 → 0.4121). The trawl/research pair behaves the same way (−0.023 vs +0.064).
- Probe CSVs, both derived from v021, ID/order/schema checked:
  - `submissions/v022_probe_transit_by_type.csv` — 2,636 changes. SHA-256 `17b1a89eb1f0436fc0d43b4b13d9c2610060d379b6b71948aff4f4b56281558e`.
  - `submissions/v022_probe_trawl_research_by_type.csv` — 1,507 changes. SHA-256 `22bb4bb202dbcb56917ca4246540fd051f64f230aa0d0d5bb9e662c344e6c7fb`.
  - These are rule probes from the supplied registry, not hand labels. Only the public score can decide them. Re-upload the best file at the end, because the last upload counts.
- **Public result (user upload, 2026-12-10):** `v022_probe_transit_by_type.csv` scored **0.3750** vs v021 0.3838 (−0.0088). This public probe favored retaining the learned predictions; it does not establish the true label-generation process or prove the test labels violate class definitions. Relabelling by ship type is **rejected**. Do not upload the trawl/research probe. v021 remains the best; re-upload it if nothing better is found, since the last upload counts.

### v023–v027 new single models (screened on dev, verified after)

| Model | Dev geo | Dev temp | Dev thin | North verify | Late verify | Notes |
|---|---:|---:|---:|---:|---:|---|
| v010 control | 0.3403 | 0.3798 | 0.3617 | 0.3097 | 0.3668 | |
| v021 blend | 0.3671 | 0.3890 | 0.3809 | 0.3171 | 0.3715 | current public best 0.3838 |
| v023 full-feature LightGBM, 3 seeds avg | 0.3167 | 0.3733 | 0.3661 | 0.3015 | **0.3742** | 479 cols, 700 trees, lr .03, 31 leaves, colsample .55 |
| v026 regularised LightGBM (15 leaves, min child 80, colsample .4, 900 trees) | 0.3361 | 0.3671 | 0.3671 | 0.3117 | 0.3717 | better dev geo, no blend gain |
| v027 tiny LightGBM (7 leaves, min child 150, colsample .3) | 0.3318 | 0.3530 | 0.3521 | – | – | worse on dev, stopped |
| v025 sequence net + claims inputs (seed 21) | 0.2813 | 0.3350 | 0.3366 | 0.3144 | 0.3155 | weaker, stopped |
| v024 CatBoost full features (600 it, depth 6) | – | – | – | – | – | >20 min per fit at 3 threads, stopped |

- The full-feature single model is as good as the whole v021 blend on the late panel but weaker on north. Calibrating per-class bias on dev helped dev (+0.01) and did nothing on verification.
- Blending it with the other members by re-picking all weights did not pass (verify mean +0.0007).

### v028 add-on to frozen v021 — PASSED the gate (small margins)

- **Method:** keep v021 fixed and add the 3-seed v023 LightGBM for selected classes: `final = normalized(v021 + w_c * (new − v010))`. w_c ∈ {0, .15, .30, .45}, chosen on the 3 dev panels only, with penalty .006·mean(w²). Weights: going_dark .15, mpa_fishing .15, rescue_assist .15, sanctions_tanker .15, all others 0.
- **Scores vs v021:** dev geo 0.36797 (+0.0009), dev temp 0.39059 (+0.0016), **thinned 0.38101 (+0.00007)**, **north 0.31849 (+0.0014)**, **late 0.37309 (+0.0016)**. All three gate panels are above v021, but the gains are inside the ±0.004 seed noise seen in v022. Treat it as a small, low-risk change; it is not evidence of a large public gain.
- **Selection caveat:** before this 3-seed run I looked at the add-on with v023 seed 7 alone (thinned −0.0001), with v026 (fail) and with v023+v026 (fail). Those choices saw verification scores, so the pass is mildly optimistic.
- **Refit:** 3 LightGBM seeds on all 25,000 source ships (clean+thin65, weights .65/.35), test normalised against test+unlabelled peers, times v010 bias. Strict swap decoder unchanged. Scripts: `scripts/validate_full_features.py`, `scripts/build_addon_candidate.py`. Panel artifacts in `reports/grouped/v023_full_features`, weights and eval scripts in `reports/grouped/v028_addon_full_lgbm/`.
- **Runtime:** a full-feature fit is ~60–260 s per panel depending on contention (10 cores). The full refit of 3 seeds takes ~15 min.
- **Delivered CSV:** `submissions/v028_addon_full_lgbm.csv`. Valid: 15,000 rows, all IDs in sample order, legal labels, `id,label`. SHA-256 `79ed0ff88129cb8f684e3bf8f5eafdd31cbc20d642ff5886f4a5618fe0a6ca98`. It changes 196 predictions vs v021, mainly sanctions_tanker → cargo_transit (64) and mpa_fishing → longlining/research_survey (58). Public score: pending the user's manual upload.


## Resumed experimentation — latest user update

The user explicitly resumed experiments and replaced the 3-thread restriction with permission to use all CPU processors. Host reports 10 logical CPUs. Competition uploads remain manual, supplied-data-only constraints remain in force. Ten-minute progress checks are scheduled in this chat through 12 December 2026, 10:00 Asia/Kolkata. A new CSV is conditional on validation evidence, not on elapsed time. Exact public or private Macro-F1 cannot be computed locally without the organizers' hidden labels; ranking compares teams' public scores, and tie-breaking details are unknown.

User screenshot confirms v028_addon_full_lgbm.csv scored **0.3838**, tying v021; current displayed rank **57**. It therefore did not deliver a measurable public improvement at displayed precision. The transit type probe scored **0.3750**, below v021. These observations supersede pending-public-score text above.

### v029_sqrt_balance_r1 — FAILED PROMOTION

Hypothesis: full inverse-frequency balancing may amplify rare noisy labels; square-root inverse-frequency training weights could improve class probability quality. Frozen settings: 700 estimators, 23 leaves, min child 65, L2 10; remaining full-feature settings inherited from v023; seed 71; clean/thin .65/.35 augmentation. Class weights are square root of N/(18*count) using supplied source labels. Same archived geographic/temporal ship folds. Uses 10 CPU threads and cached features; no overlapping raw-ping jobs.

Scripts: scripts/validate_sqrt_balance.py; scripts/audit_addon_candidate.py. Per-panel predictions saved under reports/grouped/v029_sqrt_balance_r1/seed71. Select additive weights on three development panels only, freeze, then evaluate north/late verification and thinning against v021. A pass still has historical repeated-verification selection bias and needs cautious interpretation. No v029 score or CSV is claimed yet.

### v030_extra_trees_r1 — FAILED PROMOTION

A diversity experiment using randomized decision trees rather than gradient boosting: 240 trees, maximum depth 24, minimum leaf 12, max feature fraction .65, balanced class weights, seed 83. Same source folds, feature families and clean/thin augmentation as v029, category codes aligned across train/evaluation and missing numeric values represented by a fixed sentinel. Config and output archives are separate. Additive class weights will be selected on development only, then compared against both v021 and v028. Only one heavy fit at a time. No result established yet.

Methodological caveat for v029: its frozen class weights use full-source class counts, including validation label priors. This is a mild validation limitation; future strictly nested runs should compute these weights from training-fold counts only.

### v029 completed results

| Panel | v021 | v028 | v029 add-on |
|---|---:|---:|---:|
| development_geographic | 0.367103 | 0.367971 | 0.367276 |
| development_temporal | 0.389012 | 0.390593 | 0.391826 |
| development_thinned | 0.380940 | 0.381014 | 0.379712 |
| verification_geographic | 0.317096 | 0.318490 | 0.318066 |
| verification_temporal | 0.371539 | 0.373091 | 0.373095 |

FAILED: thinning fell 0.00130 vs v028, geographic verification fell 0.00042, late temporal was effectively tied (+0.0000035). No full refit or CSV. This does not support replacing the public best. Selected weights: drift .15, going_dark .45, MPA .15. Artifacts: reports/grouped/v029_sqrt_balance_r1/comparison/.

### v030 completed results

| Panel | v028 | Extra Trees add-on | Delta |
|---|---:|---:|---:|
| development_geographic | 0.367971 | 0.372602 | +0.004631 |
| development_temporal | 0.390593 | 0.388405 | -0.002188 |
| development_thinned | 0.381014 | 0.387789 | +0.006775 |
| verification_geographic | 0.318490 | 0.312576 | -0.005914 |
| verification_temporal | 0.373091 | 0.371371 | -0.001720 |

FAILED: stress improved but both verification regions regressed. No CSV exported.

### v031_ce_control_r1 / v032_noise_loss_r1 — RUNNING / QUEUED

Matched label-noise experiment using identical cached features, folds, seed 97 and model capacity. 350 trees, learning rate .045, 23 leaves, min child 65, L2 10. Both use the custom multiclass loss implementation: epsilon=0 cross-entropy control, epsilon=.04 symmetric forward-noise arm. This assumes uniform off-diagonal label corruption, which is unproven. Exact gradient and approximate positive diagonal curvature, explicitly softmax raw scores at inference. No inverse-frequency training class weights. Fixed square-root prior correction uses only each training fold counts. Clean/thin sample weights .65/.35. Sequential fits, all 10 CPU threads; each run will be scored using frozen development-selected additive weights and separate verification, compared with v021/v028. An apparent gain cannot be credited to noise handling unless it also improves on the matched CE control. No scores or exports claimed yet.

### v033_conservative_probe — USER-REQUESTED EXPLORATORY CSV

Fixed 50/50 probability mixture of v021/v028. This was created on explicit request for a CSV to check publicly; it did NOT pass the improvement gate and is not recommended as a stronger validated candidate. North verification .317321 (v028 .318490), temporal .372426 (v028 .373091), thinning .380675 (v028 .381014). Changes 91 predictions vs v028; valid 15,000 IDs in sample order and exact schema. SHA256 33acc0a5f9eb2d8bee5b96bdd33cf5e37b2d52f4a153e8f6c06cc2c5f0eb2216. Public score pending user manual upload. v031/v032 training continues.

### v031 CE control — FAILED PROMOTION

| Panel | v028 | v031 add-on | Delta |
|---|---:|---:|---:|
| development_geographic | 0.367971 | 0.370049 | +0.002078 |
| development_temporal | 0.390593 | 0.388376 | -0.002216 |
| development_thinned | 0.381014 | 0.383595 | +0.002581 |
| verification_geographic | 0.318490 | 0.312888 | -0.005602 |
| verification_temporal | 0.373091 | 0.372520 | -0.000571 |

Northern paired group-bootstrap 95% interval for delta vs v028: [-0.01067,-0.00065]; late temporal [-0.00455,+0.00311]. Conditional on fitted models and historical folds. No CSV. v032 noise arm is running with matched settings.

### Confirmed public update — v033

v033_conservative_probe.csv scored **0.3841**, displayed rank **59**, confirmed by user screenshot (11 December, 00:18 IST upload). This is +0.0003 over v021/v028. It is the new public best, despite slightly weaker source validation. This is one small leaderboard observation, not proof that interpolation or source-score regression generalizes. Preserve v033 unchanged. Next candidates must include v033 as a reference.

### v032 noise-loss — FAILED PROMOTION

| Panel | Candidate | Delta vs v028 |
|---|---:|---:|
| development_geographic | 0.371011 | +0.003040 |
| development_temporal | 0.390180 | -0.000412 |
| development_thinned | 0.382228 | +0.001214 |
| verification_geographic | 0.315208 | -0.003282 |
| verification_temporal | 0.375165 | +0.002074 |
No CSV exported. Forward-noise improved on its matched CE control, but north still regressed vs v028/v033. Noise assumption is not established. Five focused robust-loss tests passed.

### v034 bounded BBSE — FAILED PROMOTION

| Panel | Candidate | Delta vs v028 |
|---|---:|---:|
| development_geographic | 0.367642 | -0.000329 |
| development_temporal | 0.390075 | -0.000517 |
| development_thinned | 0.380675 | -0.000339 |
| verification_geographic | 0.317321 | -0.001169 |
| verification_temporal | 0.372426 | -0.000665 |
No CSV exported. Selected correction strength was zero on development under a conservative worst-panel objective. No evidence supports applying label-shift correction. Evaluated IDs were excluded from calibration, regularization/bounds controlled rare-class instability.

### Research notes and next experiment — v035 target pretraining — FAILED PROMOTION

References used for methods, not external training data:

- [Lipton et al., ICML 2018: BBSE](https://proceedings.mlr.press/v80/lipton18a.html): label-shift correction requires a stable class-conditional distribution and a usable confusion system. These assumptions are not established across our two seas. Tested bounded/regularized correction in v034; development chose zero correction.
- [Patrini et al., CVPR 2017: loss correction](https://openaccess.thecvf.com/content_cvpr_2017/papers/Patrini_Making_Deep_Neural_CVPR_2017_paper.pdf): forward correction depends on a noise transition model. v032 tested a restricted symmetric case against matched CE; no robust promotion.
- [Bootkrajang and Kaban, UAI 2013](https://proceedings.mlr.press/r11/bootkrajang13a.html): boosting can be sensitive to label noise; method relevance alone is not evidence of a score gain.

v035 changes representation learning: masked reconstruction pretraining on the **25,000 supplied unlabelled Bay of Bengal tracks only**. New 29-channel ×96-tick sequence cache built at data/processed/unlabelled_sequences.npz. No target behavior labels, external AIS, source verification labels, or public-score labels are used for pretraining. 85/15 split of unlabelled target ships; fixed heldout masking pattern; 12 epochs, mask 25% of motion/nav entries, keep support/gap channels, SmoothL1 reconstruction, AdamW .001, weight decay .005, cosine LR to .0001, batch256, seed1401. Select encoder by lowest heldout reconstruction loss. This unsupervised loss does not measure behavior classification quality.

Initialize only the convolutional sequence encoder from that checkpoint; supervised heads and tabular branch initialize normally. Supervised settings remain v018: seed917,28epochs, same folds/clean-thin augmentation. Script scripts/validate_target_pretraining.py, artifacts reports/grouped/v035_target_pretraining_r1/. Then use development-only additive weight selection and compare with v021/v028/v033, including geographic and temporal verification, stress, per-class reports and paired uncertainty. No CSV promised.

### Overnight priority — user request, 11 December

Prepare strongest supported candidate by upcoming morning. User reports leading public score 0.4325 (not independently verified). No guarantee of achieving that score; our public best remains v033 at 0.3841. v035 supervised checks continue. A conditional export watcher at reports/v035_conditional_export.log waits for the comparison gate: only if passed does scripts/build_pretrained_candidate.py refit all source ships with pretrained encoder and export a uniquely named CSV, then validate schema/IDs. It never uploads. If no challenger merits replacement, preserve v033 and report that honestly. Ten-minute follow-ups remain active without further user prompts.

### User-requested latest candidate check

Rechecked v033 CSV/hash and sample order. No completed challenger passed promotion. v032 improved temporal and stress but lost .002113 geographic vs v033; no export. v035 is actively training geographic verification; only two development archives exist and no comparison or new CSV is complete. Report: reports/morning_candidate_check.md. The best ready file is still the unchanged v033, not a newly improved version.

### v035 target pretraining completed — FAILED PROMOTION

| Panel | Candidate | Delta vs v033 |
|---|---:|---:|
| development_geographic | 0.371185 | +0.003543 |
| development_temporal | 0.389942 | -0.000133 |
| development_thinned | 0.385713 | +0.005038 |
| verification_geographic | 0.319249 | +0.001928 |
| verification_temporal | 0.370632 | -0.001794 |

No refit or CSV exported. Target-pretrained encoder improved geographic/stress but regressed temporal. The conditional exporter correctly refused.

### v036 conservative complementary blend completed — FAILED PROMOTION

| Panel | Candidate | Delta vs v033 |
|---|---:|---:|
| development_geographic | 0.369733 | +0.002091 |
| development_temporal | 0.392666 | +0.002591 |
| development_thinned | 0.386442 | +0.005767 |
| verification_geographic | 0.315770 | -0.001551 |
| verification_temporal | 0.372239 | -0.000187 |

No refit or CSV exported. Combining complementary pretrained/noise arms under a worst-development-panel objective still regressed verification. Constituent selection saw historical verification; this was exploratory.

### v037 frozen target representation — FAILED PROMOTION

Rationale: supervised fine-tuning may overwrite useful target-pretrained trajectory structure. Keep the v035 target-only reconstruction encoder frozen, extract its 192 pooled motion features for clean and thinned source tracks, and join them to cached tabular features. Train LightGBM with 500 trees, lr .035,23leaves,minchild65,L2=8,seed107. No target behavior labels or source validation labels are used to learn the encoder. Cache data/processed/v037_frozen_target/, script scripts/validate_frozen_representation.py; source fold training/validation preserved. Development-only additive weight selection then v021/v028/v033 comparisons, per-class metrics and uncertainty. Unknown whether it improves; do not export until validation passes.

### v037 completed results

| Panel | Candidate | Delta vs v033 |
|---|---:|---:|
| development_geographic | 0.368785 | +0.001143 |
| development_temporal | 0.389902 | -0.000173 |
| development_thinned | 0.384005 | +0.003330 |
| verification_geographic | 0.312190 | -0.005132 |
| verification_temporal | 0.373504 | +0.001078 |

Failed geographic verification (−.005132 vs v033); no CSV.

### v038 covariance-aligned frozen representation — FAILED PROMOTION

Matched v037 settings/seed107, only change is CORAL alignment of 192 frozen encoder features: center/scale on training, ridge-regularized whitening/recoloring to evaluation covariate covariance, target mean alignment, bound to target mean ±5std. Other tabular inputs unchanged. Covariance ridge .1*mean diagonal + .001; no evaluation labels used. Validation is explicitly transductive on heldout covariates; stress evaluation shares its fold target-covariance reference with clean view. Source fold exclusion remains unchanged. This tests representation-domain mismatch, not a new feature-hyperparameter search. Matching covariance/known mean-shift check passed. Reference: [Sun et al. AAAI 2016 CORAL](https://cdn.aaai.org/ojs/10306/10306-13-13834-1-2-20201228.pdf). Alignment can harm class structure under differing priors; no gain assumed. Script scripts/validate_coral_representation.py. Logs reports/v038_coral.log, comparisons reports/v038_comparison.log.

### v038 numerical runtime audit

The first CORAL run was stopped after matrix multiplication emitted divide/overflow warnings from the local NumPy/BLAS runtime. The synthetic mean-shift result was finite and correct, but no classification result from that partial run is accepted. Replaced covariance-transform matrix multiplications with explicit einsum (no BLAS optimization), added a finite-output assertion, and reran the mean-shift check with runtime warnings treated as errors. Fresh artifacts use v038_coral_representation_r2; original partial run preserved. Logs reports/v038_coral_r2.log and reports/v038_comparison_r2.log.

### v038 r2 completed results

| Panel | Candidate | Delta vs v033 |
|---|---:|---:|
| development_geographic | 0.368447 | +0.000805 |
| development_temporal | 0.389560 | -0.000515 |
| development_thinned | 0.383208 | +0.002533 |
| verification_geographic | 0.316979 | -0.000342 |
| verification_temporal | 0.372833 | +0.000407 |

FAILED promotion: north −.000342, late +.000407, no consistent gain. No CSV.

### v039 generalized cross entropy — COMPLETED, STRICT GATE FAILED; PROMISING VS v033

Research: [Zhang and Sabuncu, NeurIPS 2018](https://papers.nips.cc/paper/2018/hash/f2925f97bc13ad2852a7a551802feea0-Abstract.html). GCE q=.7 downweights low-probability supplied labels without specifying a symmetric label-flip transition matrix; can underlearn genuinely hard examples and rare classes. Exact logit gradient p_y^q*(p-onehot), positive approximate diagonal curvature p_y^q*p*(1-p), not exact Hessian. Analytic gradients checked against finite differences; q=0 CE limit checked.

Matched model/features/folds/seed97,350trees,.045learning rate,23leaves,minchild65,L2=10 to v031 CE. No observed class training weights, fixed square-root training-fold prior correction at prediction, clean/thin .65/.35. Uses existing matched driver; its inherited log epsilon=0 text is a logging label, actual objective is GCE q=.7 as recorded in config.json and scripts/validate_gce_loss.py. Source diagnostics only; no claim of score gain. Compare with matched CE and v033 before export. Scripts src/generalized_cross_entropy.py and scripts/validate_gce_loss.py. Logs reports/v039_gce.log, reports/v039_comparison.log.

### v039 completed results and stability decision

| Panel | Candidate | Delta vs v033 | Delta vs v028 |
|---|---:|---:|---:|
| development_geographic | 0.369810 | +0.002168 | +0.001839 |
| development_temporal | 0.387606 | -0.002469 | -0.002987 |
| development_thinned | 0.390044 | +0.009369 | +0.009030 |
| verification_geographic | 0.317703 | +0.000382 | -0.000787 |
| verification_temporal | 0.375548 | +0.003122 | +0.002457 |

Unlike earlier methods, this candidate improves both verification blocks and stress vs current public best v033. However, geographic verification remains below v028, so the predeclared stricter gate is still FAILED. Do not relabel as passed or hide the weaker comparison. Single-seed small margins could be noise.

### v040 seed stability / v041 aggregate — RUNNING / QUEUED

Retrain identical GCE settings with seed109 (v040); average probabilities 50/50 with original97 under v041. No extra hyperparameter search, no target/public label feedback. Then fit additive weights on development only and apply original strict comparison against v021/v028/v033. No new CSV until completed evaluation. Fixed a driver hardcoded random_state97 to use supplied seed argument; old seed97 behavior is unchanged. Class/ID alignment asserted in aggregate. Scripts scripts/validate_gce_loss.py --name v040_gce_seed109 --seed109 and scripts/combine_gce_seeds.py. Logs reports/v040_gce.log, reports/v041_comparison.log.

### v041 two-seed GCE — FAILED PROMOTION

| Panel | Candidate | Delta vs v033 |
|---|---:|---:|
| development_geographic | 0.370115 | +0.002473 |
| development_temporal | 0.387166 | -0.002909 |
| development_thinned | 0.388282 | +0.007608 |
| verification_geographic | 0.314595 | -0.002726 |
| verification_temporal | 0.377596 | +0.005170 |
No export. Second seed retained temporal/stress gain but geographic gain did not survive. Frozen original v039 weights on the two-seed average gave north .317320 (effectively v033 tie), late .375828; also failed strict gate. Additional diagnostic is in frozen_weights_check.json.

### v042 fixed GCE probability link — FAILED PROMOTION

| Panel | Candidate | Delta vs v033 |
|---|---:|---:|
| development_geographic | 0.365702 | -0.001941 |
| development_temporal | 0.392115 | +0.002040 |
| development_thinned | 0.386195 | +0.005520 |
| verification_geographic | 0.316136 | -0.001185 |
| verification_temporal | 0.370730 | -0.001696 |
No export. Theoretical GCE population optimum is p proportional to eta^(1/(1-q)); v039 raw softmax is not a proper posterior. Fixed inverse link p^(1-q), q=.7, was tested without tuning the exponent; numerical synthetic inverse-link check passed. Finite regularized model outputs need not satisfy the population optimum; this corrected-link add-on failed verification.

### v043 balanced CE / v044 balanced GCE matched comparison — RUNNING / QUEUED

Rationale: unweighted GCE can underlearn rare noisy/hard classes. Compare matched fold-balanced CE (q0) and GCE(q.7), both with valid population link and prior handling. Same seed131,350trees,lr.045,23leaves,minchild65,L2=10, same source folds. Explicit inverse-frequency weights calculated only from fold training labels, times clean/thin .65/.35. Infer softmax p; recover weighted posterior with p^(1-q), multiply sqrt(training prior) to leave square-root class balancing before inherited v010 bias. No noise transition estimate, no target labels. This is a paired objective/imbalance test, not a grid search. Script scripts/validate_balanced_gce.py; sequential queue, one heavy fit at a time. Logs reports/v043_balanced_ce.log, v043_comparison.log, v044_balanced_gce.log, v044_comparison.log.

### v043 balanced CE — PASSED STRICT SOURCE GATE

| Panel | Candidate | Delta vs v033 | Delta vs v028 |
|---|---:|---:|---:|
| development_geographic | 0.368368 | +0.000725 | +0.000397 |
| development_temporal | 0.390583 | +0.000508 | -0.000010 |
| development_thinned | 0.382785 | +0.002110 | +0.001771 |
| verification_geographic | 0.318870 | +0.001549 | +0.000380 |
| verification_temporal | 0.373674 | +0.001248 | +0.000583 |

Both used seed131 and matching balanced training. CE arm passed the predeclared geographic/temporal/stress comparison against all baselines. Margins are small: paired bootstrap vs v028 is [+.000010,+.000974] north and [-.001713,+.003031] temporal. The temporal interval includes zero, and historical verification has been reused; public gain is not guaranteed. Full refit is running as v045_balanced_ce_candidate, script scripts/build_balanced_ce_candidate.py; logs reports/v045_full_refit.log and reports/v045_submission_check.log. No upload automatic.

### v044 balanced GCE — FAILED PROMOTION

| Panel | Candidate | Delta vs v033 | Delta vs v028 |
|---|---:|---:|---:|
| development_geographic | 0.368587 | +0.000945 | +0.000616 |
| development_temporal | 0.389508 | -0.000567 | -0.001085 |
| development_thinned | 0.382605 | +0.001930 | +0.001591 |
| verification_geographic | 0.319592 | +0.002271 | +0.001102 |
| verification_temporal | 0.372226 | -0.000200 | -0.000865 |

Both used seed131 and matching balanced training. GCE arm regressed temporal verification; no export. This paired result favors balanced CE over robust GCE for this candidate, not a general conclusion about noisy-label methods.

### v045 balanced CE candidate — READY FOR MANUAL UPLOAD

Full refit of the promoted v043 arm completed on all 25,000 source ships (50,000 clean/thin rows), using the exact balanced-CE training, fixed prior conversion and seed131. The frozen additive weights are going_dark .45, mpa_fishing .15, rescue_assist .15; all other classes remain v021 base (strict swap rule retained). File submissions/v045_balanced_ce_candidate.csv has all15,000 official IDs in sample order, exact id,label schema and legal labels. It changes174predictions vs v033. SHA256 2ca6850c3d0a90d58d244712e2dcd2ff53d64bd0fa503c6634bfe04d24b889a5. Saved model models/v045_balanced_ce_candidate/balanced_ce_model.txt and probabilities/manifest in the same folder.

Source vs v033: geographic .318870 vs .317321 (+.001549), temporal .373674 vs .372426 (+.001248), cadence stress .382785 vs .380675 (+.002110). These are source diagnostics, not a prediction of public score. Improvements are modest, single seed, reused historical panels; public gain remains unknown. Public best remains v033 .3841 until manual feedback confirms otherwise. No competition upload made.

### v046/v047 frozen-weight stability check — RUNNING

v045 remains preserved and ready; no new public feedback. Retraining identical balanced CE with seed151 (v046), keeping the original v045 class weights fixed in v047. No weight reselection, no hyperparameter grid. Compare seed131,seed151,and fixed average on the same archived panels to measure seed sensitivity. Explicit flags report whether new seed retains all v033 gains and whether average improves all v045 gate panels. Any instability must be disclosed; v045 CSV is not overwritten. Changed model random_state to supplied seed parameter; default131 and existing full-refit behavior unchanged. Script scripts/audit_balanced_ce_stability.py; logs reports/v046_stability.log and reports/v047_stability.log.

### v047 completed: v045 seed-stability check SUPPORTED

Weights were frozen from v045. Both seeds retained gains over v033 on north/late/stress. Seed151 also narrowly exceeded v028 on all three.

| Panel | v033 | v045 seed131 | Seed151 | Fixed average |
|---|---:|---:|---:|---:|
| development_geographic | 0.367642 | 0.368368 | 0.363350 | 0.365303 |
| development_temporal | 0.390075 | 0.390583 | 0.386933 | 0.390985 |
| development_thinned | 0.380675 | 0.382785 | 0.381906 | 0.382068 |
| verification_geographic | 0.317321 | 0.318870 | 0.318538 | 0.319654 |
| verification_temporal | 0.372426 | 0.373674 | 0.373786 | 0.373739 |

Average improves north and slightly late vs v045, but loses .000717 on stress vs v045, so no replacement CSV under the predeclared all-panel criterion. This is supportive seed evidence, not target/private validation. v045 remains ready, public score unknown.

### v045 saved-booster replay — PASSED

Rebuilt target features and categories from supplied data, loaded the saved booster, reran raw-logit probability conversion, prior/bias adjustment, frozen ensemble and strict swap decoding. Alternate probabilities and final probabilities matched stored arrays exactly (max absolute error 0). All15,000 CSV labels matched exactly. No fitting occurred. Script scripts/replay_balanced_ce_candidate.py, report reports/v045_replay_check.json. This checks delivery/reproducibility, not hidden label performance.

### v045 public result — REJECTED AS AN IMPROVEMENT

User screenshot confirms v045 public Macro-F1 **0.3838**, versus v033 **0.3841**, delta **−0.0003**. Upload at11Dec07:22IST, dashboard rank64. Source validation/second-seed gains did not translate. v033 remains best confirmed public file. The old strict gate is insufficient evidence for public promotion after repeated historical-panel reuse. No further small blend/threshold tweaks should be recommended as stronger without a revised validation/feature audit. Do not claim extra CPU solves the domain mismatch.

### Validation foundation audit after v045 public failure

The historical development-model training sets included outer verification ships: **5,593 of15,911 geographic-development training ships**, and **1,433 of12,195 temporal-development training ships** belonged to at least one outer verification holdout. Although calibration prediction rows excluded those outer ships, their labels still influenced models generating development scores. This is leakage into meta-selection, not evidence of hidden competition-label access. The limitation was previously noted but not repaired before recommending small source gains; that was inadequate.

Reused historical panels and source-to-target distribution shift further weaken small apparent gains. v045 feature-drift diagnostic measured nontrivial source/unlabelled KS distances for important speed/motion inputs (e.g. sog_max .227, sog_q10 .201, implied_speed_mean .195). These diagnostics do not establish causation for −.0003 public movement. Report reports/validation_foundation_audit.json.

### v048 counterfactual nested development audit — RUNNING

Re-fit the v043 balanced-CE arm with exactly the same settings/seed but exclude the union of both verification holdouts from development training. Geographic training falls to10,318 and temporal to10,762; assertions and explicit training-ID JSON artifacts verify no overlap. Only two development fits, no new CSV, no threshold/model search. This measures how much reported development evidence changes when outer-label influence is removed. New optional exclusion parameter in scripts/validate_full_features.py defaults False to preserve old run behavior; audit calls it True. Frozen historical v033 baseline still carries historical selection, so this alone does not create a fully clean new benchmark or justify promotion. Full nested baseline reconstruction and renewed validation protocol remain necessary. Log reports/v048_nested_audit.log.

### v048 concrete counterfactual result

For the balanced-CE component alone, same development evaluation IDs/decoder: geographic historical .306232 → outer-excluded .308123 (+.001890); temporal .351343 → .347358 (−.003985). Removing label influence does not necessarily lower every score and does not itself improve the leaderboard. These are component diagnostics, not v033/candidate scores. File reports/grouped/v048_nested_development_audit/comparison.json.

### v049 strict nested rebuild — RUNNING

Both defects are being repaired in one reproducible pipeline (scripts/rebuild_nested_round2.py):

1. Reserve union of both outer holdouts and close over detected encounter groups (7,482ships). Every development-training and calibration row excludes that union. Per-fit train/evaluation ID manifests and group-overlap assertions are saved. Each outer model later excludes its own complete holdout, as standard outer-fold evaluation. No outer score is read for selection.
2. Recompute **all25,000** thinned ships' silence/physics, side context, synchronized encounters and swap features from the actual thin ping file. No reuse of clean silence/context values for augmented rows. Dedicated cache data/processed/v049_complete_thin_features/. Full25,000-ID checks on every family.
3. Retrain the v033-family core, three conditional specialists, sequence model, claims LightGBM, motion CatBoost, three-seed full-feature LightGBM and balanced CE challenger using the corrected partitions/features. Relearn all class biases, ensemble and additive weights using only corrected development outputs. The baseline is a **nested v033-family control**, not the exact historical v033 file.
4. Freeze selection JSON and its SHA256 before starting outer model fits/evaluation; assert no mutation afterward. Store raw/member and comparison arrays, memberships and checksums. Evaluate clean north/late and recomputed temporal cadence stress.
5. Predeclare a material promotion threshold: each outer gain≥.002, mean outer gain≥.005, development-stress gain≥0. No CSV exported by this rebuild script. Historical panels have already been inspected, so even corrected label flow is not a new blind holdout and cannot establish public/private score.

At initialization the complete-thin caches rebuilt successfully, and geographic development training started on10,318ships with2,298evaluation ships. Actual saved manifests passed train/calibration-vs-reserved overlap assertions. Log reports/v049_nested_rebuild.log. All competition uploads remain manual.

Additional v049 safeguards: six adversarial partition/provenance tests passed in tests/test_nested_validation.py (outer-group closure, training/calibration exclusions, distinct-ship shared-group rejection, valid outer-fold training, contaminated selection manifest rejection, duplicate IDs). src/nested_validation.py centralizes guards; actual saved membership matches guarded partitions. Cache-resume guard rejects changed train/evaluation identities. After nested results, scripts/audit_nested_historical_reference.py adds a descriptive no-loss check against archived v033 on both outer panels; policy recorded during inner training in delivery_policy.json before new outer scores. This does not remove historical selection bias or establish a public score.

### v049 resumed under current resource cap — 11 Dec 2026

Geographic development raw predictions completed and saved; geographic membership is 10,318 training / 2,298 evaluation ships. The prior 10-thread worker was deliberately stopped after that checkpoint to comply with the latest user-supplied 3-thread cap; remaining fits resumed using 3 threads in session38174. The partial temporal fit was discarded and restarted; no completed prediction archive was overwritten. Original protocol records initial execution at10threads; runtime_resume.json records the resource-only change. Selection and delivery gates remain unchanged. Six unittest leakage/provenance checks passed (pytest is not installed; direct unittest runner used). Account weekly quota55%remaining at this check. No new CSV or competition upload.

### v049 selection frozen — outer evaluation started

Selection SHA256 bd95e45cbc8bf2d8410e737c1eb2c27d7f6c66882505af0f5ed1dd5c04c65273, emitted before verification fitting. Corrected development nested-control/candidate scores: geographic .367812539/.368201725 (+.000389186), temporal .387709500/.388395144 (+.000685644), thinning stress .384506516/.386696111 (+.002189595). These are development gains, not promotion evidence. Outer geographic evaluation has2,886ships (16,046 training); outer temporal comparison remains pending. Historical v033 archives were checked for identical outer evaluation ID sets and exactly3full-feature seeds without reading their scores for new selection. No CSV exported.

Frozen corrected CE add-on weights are cargo_transit=.15, fuel_transfer=.30, purse_seining=.15; all other CE weights are zero. This differs from the historically selected v045 weights (going_dark=.45, mpa_fishing=.15, rescue_assist=.15). It demonstrates selection changed after rebuilding, not that any particular public outcome is guaranteed. scripts/report_nested_round2.py records completed fixed-gate results in reports/v049_corrected_comparison.md and appends them here; the historical-reference audit additionally records per-class F1 and changed prediction counts.

### Methods research during frozen outer evaluation

Reviewed primary sources only as method references, not external training data: [RAINCOAT, ICML2023](https://proceedings.mlr.press/v202/he23b.html) treats time-series feature and label shifts using temporal/frequency representations and alignment; [Label Alignment Regularization, JMLR2024](https://jmlr.org/papers/v25/23-0899.html) regularizes target predictions using target-data singular vectors. Neither provides evidence of a Dark Fleet score or a guaranteed improvement. Given prior failed target pretraining, global CORAL and label-shift correction experiments, a fresh complex adaptation model is not justified merely by these papers. The next concrete mechanism to test if v049 fails is conditional reporting/outage normalization, which exists in src/reporting_normalization.py but lacks corrected nested benchmark results. No parameters or weights in frozen v049 were changed during research. Current request raises aspirational public target to >.4325; local scoring still cannot verify that threshold without hidden labels.

### v049 first outer result — geographic gate FAILED

Fixed selected challenger geographic macro-F1=.3096870534; corrected nested-control=.3126583709 (delta−.0029713175); archived v033=.3173212598 (delta−.0076342064), on the same2,886ships. This already fails both the required ≥+.002 nested geographic improvement and no-loss historical-v033 hurdle. No candidate CSV will be exported. Temporal fitting continues only to complete the diagnostic comparison; weights/gates remain frozen. Restoring leakage-free development selection did not make the balanced-CE add-on beneficial. It changed chosen classes and exposed a real out-of-block regression.

Geographic per-class diagnostic versus the nested control: fuel_transfer F1 .222222→.170543 (−.051680), longlining .288355→.274953 (−.013402), tanker_transit .479412→.467572 (−.011840). Fuel-transfer regression contributes approximately−.002871to18-class macro-F1 and accounts for most net decline. No post-outer weight removal was performed; a fuel-transfer weight that helped development failed geographic transfer. This does not establish the public leaderboard cause, but it refutes promotion of the frozen CE adjustment.

### v050 conditional reporting experiment — PREPARED, NOT YET RUN

New runner scripts/validate_conditional_nested.py reuses the completed v049 inner-only nested v033-family control (guarded ID alignment and frozen-selection hash). It fits the same balanced-CE arm (seed131,350trees and unchanged objective settings) with24additional label-free conditional cadence features. Source clean and uniform-thin cohorts each get separate q50/q90 regressors, using receiver/class, previous-ping signal/shore distance/weather/speed/night covariates, then per-ship gap surprise/residual statistics. No behavior labels enter cadence fitting; source-wide unlabeled covariates remain transductive. Cache data/processed/v050_conditional_reporting; output reports/grouped/v050_conditional_reporting_nested. No jobs overlap v049. Candidate bias/add-on weights fit only on corrected development panels, freeze/hash before outer fitting. Same material gate (each outer≥+.002, mean≥+.005, nonnegative stress, no loss versus archivedv033); no CSV export implemented in this validator. This is a new feature hypothesis, not evidence of a score or a completed successful experiment. Scripts parse successfully; runtime test and benchmark still pending.

### v049 completed corrected validation comparison

Public best remains v033: **0.3841**. These are source-domain diagnostics; hidden competition scores cannot be calculated locally.

| Panel | Nested v033-family control | Candidate | Gain |
|---|---:|---:|---:|
| development_geographic | 0.367813 | 0.368202 | +0.000389 |
| development_temporal | 0.387710 | 0.388395 | +0.000686 |
| development_thinned | 0.384507 | 0.386696 | +0.002190 |
| verification_geographic | 0.312658 | 0.309687 | -0.002971 |
| verification_temporal | 0.358784 | 0.358683 | -0.000102 |

| Outer panel | Archived v033 | Candidate | Gain |
|---|---:|---:|---:|
| verification_geographic | 0.317321 | 0.309687 | -0.007634 |
| verification_temporal | 0.372426 | 0.358683 | -0.013743 |

verification_geographic: 389 predictions differ from archived v033. Lowest candidate class scores: identity_swap: F1 0.0000, support 8; gps_spoofing: F1 0.0328, support 40; rescue_assist: F1 0.1538, support 19.

verification_temporal: 664 predictions differ from archived v033. Lowest candidate class scores: research_survey: F1 0.1306, support 215; unlicensed_fishing: F1 0.1642, support 126; mpa_fishing: F1 0.2302, support 114.

verification_geographic: paired encounter-group bootstrap 95% interval for gain versus nested control [-0.007951, +0.001265].

verification_temporal: paired encounter-group bootstrap 95% interval for gain versus nested control [-0.002915, +0.002426].

Nested gate passed: **False**. Eligible for full refit: **False**.

Fixed gate: gain ≥0.002 on each outer panel, mean outer gain ≥0.005, nonnegative development thinning-stress gain, and no outer-panel loss against archived v033.

The union of outer holdouts (7,482 ships, closed over encounter groups) was excluded from development training and calibration. Thin feature families were recomputed for all 25,000 source ships. Selection was frozen before outer fits. Historical outer metrics have previously been inspected; this is not a new blind holdout. Archived v033 was selected under the old protocol. Label-free peer features remain transductive.

Frozen selection SHA-256: `bd95e45cbc8bf2d8410e737c1eb2c27d7f6c66882505af0f5ed1dd5c04c65273`.

Candidate rejected; no new CSV exported. Thresholds were not relaxed.

All competition uploads remain manual.

v049 completion integrity: frozen-selection SHA and all10NPZ archive hashes matched; all model/control/candidate probability arrays were finite, nonnegative and row-normalized. v033 CSV independently rechecked:15,000official IDs in exact order, unique, legal labels and exactid,label schema; SHA unchanged33acc0a5f9eb2d8bee5b96bdd33cf5e37b2d52f4a153e8f6c06cc2c5f0eb2216. Three conditional cadence tests passed (receiver conditioning and outage preservation, uniform clock-scale invariance, Arrow batch/deduplication invariance), in addition to six nested guard tests. v050 started only after v049 exited; no overlapping heavy jobs. Its results are not yet known.

### v050 completed corrected validation comparison

Public best remains v033: **0.3841**. These are source-domain diagnostics; hidden competition scores cannot be calculated locally.

| Panel | Nested v033-family control | Candidate | Gain |
|---|---:|---:|---:|
| development_geographic | 0.367813 | 0.367786 | -0.000026 |
| development_temporal | 0.387710 | 0.388062 | +0.000353 |
| development_thinned | 0.384507 | 0.384657 | +0.000150 |
| verification_geographic | 0.312658 | 0.312818 | +0.000160 |
| verification_temporal | 0.358784 | 0.359941 | +0.001157 |

| Outer panel | Archived v033 | Candidate | Gain |
|---|---:|---:|---:|
| verification_geographic | 0.317321 | 0.312818 | -0.004503 |
| verification_temporal | 0.372426 | 0.359941 | -0.012485 |

verification_geographic: 394 predictions differ from archived v033. Lowest candidate class scores: identity_swap: F1 0.0000, support 8; gps_spoofing: F1 0.0312, support 40; rescue_assist: F1 0.1538, support 19.

verification_temporal: 678 predictions differ from archived v033. Lowest candidate class scores: research_survey: F1 0.1331, support 215; unlicensed_fishing: F1 0.1687, support 126; mpa_fishing: F1 0.2447, support 114.

verification_geographic: paired encounter-group bootstrap 95% interval for gain versus nested control [-0.001737, +0.001508].

verification_temporal: paired encounter-group bootstrap 95% interval for gain versus nested control [-0.000316, +0.002847].

Nested gate passed: **False**. Eligible for full refit: **False**.

Fixed gate: gain ≥0.002 on each outer panel, mean outer gain ≥0.005, nonnegative development thinning-stress gain, and no outer-panel loss against archived v033.

The union of outer holdouts (7,482 ships, closed over encounter groups) was excluded from development training and calibration. Thin feature families were recomputed for all 25,000 source ships. Selection was frozen before outer fits. Historical outer metrics have previously been inspected; this is not a new blind holdout. Archived v033 was selected under the old protocol. Label-free peer features remain transductive.

Frozen selection SHA-256: `a1a4ff0304b3348ff63fb21e08bd3df0f83febb642941306620ef59248c50597`.

Candidate rejected; no new CSV exported. Thresholds were not relaxed.

All competition uploads remain manual.

v050 completion integrity: worker55687 exited0; frozen selection SHA matches summary; all saved conditional-arm and comparison probability arrays are finite, nonnegative and normalized. No full refit or submission CSV was produced, because both fixed promotion hurdles failed. No training job active after completion.

### v051 component/calibration transfer audit — completed

Read-only report reports/v051_calibration_stage_audit.json decomposes all five v049 panels into raw and biased base/sequence/claims/motion/full/specialist stages. Temporal verification full-feature component improves .371501raw→.378296biased, while final nested blend=.358784 (−.019512relative to that component). Geographic biased sequence=.314459 vs final blend=.312658. Base class bias improves inner geographic +.010027 and inner temporal +.015125, but loses outer geographic−.001127 and outer temporal−.002523. Calibration is not universally bad: it helps several other components. Evidence supports poor transfer of some class corrections and the fitted combination; the audit does not isolate a single cause of public leaderboard changes. Restored nesting changed the control too, so v050's small positive deltas over that control were not improvements over archivedv033.

### v052 standalone kernel-margin approach — predeclared and starting

User explicitly requested a completely different modeling approach. This replaces tree/neural stacking with one standalone smooth RBF kernel margin classifier; no inherited class biases, per-class add-ons or probability blends. Existing engineered features (including cached24conditional reporting features) are inputs, so the algorithm changes; this is not a claim of wholly new data. Train-only median imputation plus missing indicators, RobustScaler10/90, clip±6, equal numeric feature-family scale, one-hot categories with unknown ignored. Nyström approximation with768training-only landmarks including up to16perclass, eigenvalue floor1e−6. Modified-Huber SGD, L2alpha.0001,max300iterations,tol.0001,average=True,seed231,n_jobs3. Bounded sqrt inverse source class weights[.2,5], clean/thin.65/.35 normalizedmean1. Fixed softmax(margin/2) preserves rankings. Only one global width multiplier from[.5,1,2] is selected using corrected development worstgain+.5meangain; no class-specific tuning. All preprocessing and landmarks fit on guarded training rows; union7,482outer-reserved ships excluded from development training and calibration. Freeze/hash selected width before outer fitting. Both outer panels, stress and archivedv033 material gates remain unchanged. No submission export in validator.

Methods reference: [scikit-learn kernel approximation documentation](https://scikit-learn.org/stable/modules/kernel_approximation.html) describes explicit nonlinear maps combined with linear margin learners for scalable kernel classification; this is method guidance, not Dark Fleet performance evidence. Initial sklearn Nyström path produced host NumPy matmul floating-point warnings even on bounded toy data. Replaced matrix operations with explicit SciPy BLAS/eigendecomposition and finite guards; direct kernel-distance equivalence plus separation/unknown-category/schema/training-only-imputation tests both pass with warnings treated as errors. No warnings suppressed. Actual benchmark performance remains unknown at start. Runner scripts/validate_kernel_nested.py; model src/kernel_margin.py; artifacts reports/grouped/v052_standalone_kernel; log reports/v052_kernel_nested.log. Quota check51%weekly remaining. No uploads.

### v052 completed corrected validation comparison

Public best remains v033: **0.3841**. These are source-domain diagnostics; hidden competition scores cannot be calculated locally.

| Panel | Nested v033-family control | Candidate | Gain |
|---|---:|---:|---:|
| development_geographic | 0.367813 | 0.313109 | -0.054703 |
| development_temporal | 0.387710 | 0.360855 | -0.026855 |
| development_thinned | 0.384507 | 0.359148 | -0.025359 |
| verification_geographic | 0.312658 | 0.302841 | -0.009817 |
| verification_temporal | 0.358784 | 0.357171 | -0.001613 |

| Outer panel | Archived v033 | Candidate | Gain |
|---|---:|---:|---:|
| verification_geographic | 0.317321 | 0.302841 | -0.014480 |
| verification_temporal | 0.372426 | 0.357171 | -0.015255 |

verification_geographic: 939 predictions differ from archived v033. Lowest candidate class scores: identity_swap: F1 0.0000, support 8; research_survey: F1 0.0635, support 135; mpa_fishing: F1 0.0640, support 65.

verification_temporal: 1626 predictions differ from archived v033. Lowest candidate class scores: research_survey: F1 0.0823, support 215; unlicensed_fishing: F1 0.1131, support 126; mpa_fishing: F1 0.1673, support 114.

verification_geographic: paired encounter-group bootstrap 95% interval for gain versus nested control [-0.029698, +0.010931].

verification_temporal: paired encounter-group bootstrap 95% interval for gain versus nested control [-0.014460, +0.015364].

Nested gate passed: **False**. Eligible for full refit: **False**.

Fixed gate: gain ≥0.002 on each outer panel, mean outer gain ≥0.005, nonnegative development thinning-stress gain, and no outer-panel loss against archived v033.

The union of outer holdouts (7,482 ships, closed over encounter groups) was excluded from development training and calibration. Thin feature families were recomputed for all 25,000 source ships. Selection was frozen before outer fits. Historical outer metrics have previously been inspected; this is not a new blind holdout. Archived v033 was selected under the old protocol. Label-free peer features remain transductive.

Frozen selection SHA-256: `556dc48a719ee56f80eb16b6ee153c323ae689739892d17715d0fe24d58cb8a0`.

Candidate rejected; no new CSV exported. Thresholds were not relaxed.

All competition uploads remain manual.

v052 standalone kernel benchmark completed in minutes, selected width.5beforeouterfits. Geographic .302841 vs v033 .317321 (−.014480), temporal .357171 vs .372426 (−.015255); failed both promotion hurdles, no CSV. New family improved some head classes (geographic at_anchor F1 .661629 vs v033 .549139, cargo_transit .605830 vs .541209), but lost minority/distinctive behaviors (geographic drifting_breakdown .150000 vs .251046). This is a standalone alternative with different errors, not an overall improvement. Do not cherry-pick its outer class wins into a new blend. Frozen hash and all raw probability arrays checked finite/nonnegative/normalized; two kernel tests pass with warnings treated as errors. Worker74652 exited0. No training active.

### User-requested PAUSE — 11 Dec 2026

All work paused immediately on explicit user instruction; continuation automation933a3044-6255-4c7c-b13a-9ada042d0b6b deleted. No training active. No new candidate qualified afterv033. Latest read-only feasibility reportv053 confirms cached96-tick sequences cover all25k/25kthin/15ktest/25kunlabelled ships; target median adjacent supported pairs82vs95source (thin88), and all arraysfinite. Temporal-phase model is only a researched hypothesis, not implemented/trained/promoted. Research primarymethod source: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0158248 (HMM fishing activity method; no external training data used and no DarkFleet result implied). Do not resume without explicit user instruction. No guaranteed ETA to improved hidden-test score is supportable; experimental completion time is distinct from success.

### v054 exploratory standalone CSV — user requested direct leaderboard testing

{
  "run": "v054_standalone_full_lgbm_probe",
  "status": "exploratory; validation gate waived by latest user request; hidden score unknown",
  "method": "Standalone saved full-data three-seed LightGBM component, historical base bias retained, strict swap decoding; no v021/v033 blend",
  "source_probability_sha256": "22147c9391ebec750d010e95c0e2cbacaebe601ad845c871bba437b7eeec48b9",
  "submission_sha256": "916606158699061663d10884e532918f2a2a7b94c51380333341590c829f6928",
  "changes_vs_v033": 5176,
  "rows": 15000,
  "uploads": "manual only",
  "limitations": "Uses historical full refit and its historical thin-feature limitations; not the corrected v049 component or a newly trained model."
}
No automatic upload. Earlier gate-only export policy superseded for this exploratory export by latest user request. No claim of improvement.

v055 tested a global geometric average of corrected v049 member probabilities. One full-feature weight (.25 of .25/.5/.75) selected by worst development panel. Outer north .304309, late .372841; north fails archived v033 .317321. No export. User reports submission_v022_ensemble.csv scored .3938 publicly. Its 15,000 unique official IDs and labels pass format checks; 5,791 labels differ from local v021. No matching validation artifacts identified by filename. Cannot equate its hidden public score to a source-panel score.

User-reported .3938 ensemble recipe: pooled 40k target graph, 289 features, clean/thin weights .55/.45, nine diverse members, .50 global geometric + .25 classwise geometric + .25 classwise arithmetic pooling, regularized macro-F1 multipliers and reciprocal swap override. Per-module contributions unmeasured. Original member probability archives and exact final_ensemble.py not located by name in this checkout. v055 used different members and was not a replication.

### v056/v057 — prior-shift insight from the user's 0.3938 ensemble (11 Dec, exploratory; no source gate possible)

- The user's `submission_v022_ensemble.csv` (public **0.3938**; local copy `submissions/user_v022_ensemble_public3938.csv`) predicts many fewer rare classes than v028: e.g. mpa_fishing 120 vs 759, sanctions_tanker 205 vs 637, drifting_breakdown 287 vs 737, going_dark 458 vs 892. It predicts more of the large classes: longlining 2717 vs 1801, at_anchor 1956 vs 1448.
- I re-weighted v028's test probabilities with per-class multipliers so its predicted class counts match the ensemble's (iterative, step exponent 0.3, 200 iterations). Label agreement with the ensemble rose from **0.618 to 0.778**. Most of the gap between the two files is a target class-prior shift, which source panels cannot measure.
- **v056_ensemble_confident_corrections.csv:** the ensemble's labels, with 305 overrides where prior-matched v028 prefers another class by a probability margin > 0.20; strict swap mask applied. SHA-256 `a2519c617c66ca522fa14f1005b6a0616a351efb6eacd9d92f5a40460a0cd7dd`.
- **v057_v028_prior_matched.csv:** prior-matched v028 alone (3,326 labels differ from the ensemble). It tests whether the prior shift by itself recovers the ensemble's gain. SHA-256 `91041e82a9628b3d55234d466901810d9abaad3a1f48a8d39a79ddba382b3443`.
- Both pass 15,000-ID / order / label / schema checks. There are no source-panel scores, because the ensemble has no source probabilities and the prior is target-specific. These are leaderboard probes, and public scores are pending manual upload.

## 11 Dec 2026 — experiments against the 0.3938 baseline

The Downloads copy of submission_v022_ensemble.csv matches the supplied attachment byte for byte (SHA-256 fdffa59a3880b9082f366155debcbda465dfbd49d7d2e0a4152dcade578a0582). Its public score is user-reported. It contains final test labels only.

| Run | Geographic Macro-F1 | Temporal Macro-F1 | Finding |
|---|---:|---:|---|
| Archived v033 | 0.317321 | 0.372426 | Historical reference, selection previously saw these panels. |
| v056 disagreement stack | 0.298944 | 0.359282 | Regularized logistic stacking of six corrected members on development ships, with repeated ships downweighted and both outer panels excluded. Lost on both. sklearn emitted matrix multiplication warnings during fitting and prediction. |
| v057 shore consistency | 0.312658 | 0.358784 | Same as corrected control. A 0.05-degree reference map and a repeated 12 km residual threshold flagged no source holdout or test ship. |
| v059 GPS step specialist | 0.312658 | 0.358784 | Same as corrected control. Trained on clean and thinned tracks with outer ships excluded. The 0.80 threshold flagged 1/1 labelled GPS on geography and 18/20 on time. Applying the rule to the supplied v022 would change zero labels. |

The first GPS step run (v058) incorrectly interpreted Unix seconds as nanoseconds. Discard its output. v059 uses the raw integer seconds and asserts that more than half of adjacent intervals are valid. Scripts and JSON reports carry the run descriptions. The source control for the two GPS experiments was v049's corrected control. The submitted ensemble's held-out probabilities were unavailable. No new CSV qualified or was uploaded.

## 11 Dec 2026 — v024 baseline and three new challengers

Team repository devaansh28/H4H_PROJECT at a154a35a reports 0.3998 public Macro-F1 for v024. The reference CSV has 15,000 unique IDs in official order, legal labels, and 1,199 changes against the supplied v022. SHA-256 502fecbc4b72d926b7cd8eff1a30004b538f9eaeb1d21d228811f291b1ef8dd7.

The following experiments used the corrected local v049 control. Training excluded both outer panels and development scoring IDs. The panels have been used for previous experiments.

- v060 directed encounter model used 3,288 training ship-partner rows and predicted each ship separately. Its development-selected threshold of 0.70 changed zero outer labels. See reports/v060_directed_encounters.json.
- v061 used 160 random multi-scale motion filters, masked unsupported intervals and trained a boosted tree on clean and thin tracks. Even a 10% blend lost 0.01556 geographic, 0.00300 temporal and 0.00378 thinned development Macro-F1. Selected weight zero. See reports/v061_motion_phase.json.
- v062 redistributed probability among six fishing and survey classes using licence, motion, physical and vessel-type features. A 50% blend gained 0.00055 on thinning but lost 0.00284 geographic and 0.00389 temporal development Macro-F1. Selected weight zero. See reports/v062_fishing_specialist.json.

The v024 handoff lacks member probabilities. Its v3 GBDT training loads nine earlier archives, including xgb_v2_thinaug.npz, whose trainer is absent from the commit. Exact historical reproduction from the documented commands alone is unverified. build_v024.py fits global weights using all OOF labels and reuses them during evaluation. Its north/late alignment checks array lengths rather than IDs. Recover the team's original probs/ folder plus ordered split IDs or original feature cache to test a new blend on aligned ships. None of these local experiments qualified for an upload.

## v063 — v024 probability replay, 11 Dec 2026

Rebuilt the team's clean and 65%-retention train features, and its pooled Bay of Bengal features and encounter graph from official raw pings at team commit a154a35a02e355364e2272d8b74f099d47d7e497. There are 318 model features, 25,000 labelled ships and 40,000 target ships. The target graph contains 68 reciprocal pairs. The local replay is stored under data/processed/v063_team_replay.

The split manifest contains all OOF ship IDs and their fold assignments, 8,028 northern IDs and 8,262 temporal IDs. The date cutoff alone gives 8,250; group expansion adds 12 ships from 12 encounter groups. The handoff lists 8,250 as the temporal prediction count. The exact original panel membership has not been verified. The adapter records IDs, class order, and folds when generating archives. Its reader reorders by ID and class, rejects differing memberships and folds, and chooses the six historical north/late members by name from the manifest. tests/test_v024_archive.py covers reordered rows/classes, incorrect cohorts, duplicates, fold mismatches and invalid probabilities.

Rebuilt the north and late probability matrices of lgb_v3_et_clean using the team's panel fit parameters and original early stopping procedure. Raw single-member argmax Macro-F1 on north was 0.319288 (log loss 1.201215); on late 0.316095 (log loss 1.205852). The reference is a 13-member blend with separate decision multipliers. These two scores cannot establish a direct win against v024. The original early stopping procedure sees the evaluation labels. Any new challenger needs separate fitting and selection data. The cat_d6_v3 probability rebuild was launched; consult its log and inventory before restarting.

The handoff's train_seq_nn.py and train_seq_transformer.py load four seq_*.npz caches; neither creates them. The sequence cache builder is absent. The v3 GBDT OOF noise weights also depend on the v2 teacher archives, including xgb_v2_thinaug, whose trainer is absent. Historical v2 feature and split state differs from the published v3 state. The repository has one main branch, no published releases and no Actions artifacts available via GitHub API. Source-model substitutes would not reproduce v024. No upload candidate qualified.

## v064 — completed CatBoost replay and fleet-owner experiment

cat_d6_v3 finished five OOF fits and both outer fits. All six probability arrays passed ID, class, probability and fold checks. The team's multiplier routine scored this member 0.37652 clean, 0.37015 thinned, 0.36872 north and 0.37506 late. It fitted the multipliers on all clean OOF labels and reused them on these panels. One full member and two LightGBM outer panels are available. See reports/v064_replay_inventory.json. Team GitHub HEAD remained a154a35a on recheck.

v064 fitted decision multipliers on three of four disjoint encounter-group subsets within each source panel and scored the fourth. It compared CatBoost, a 75/25 geometric CatBoost/LightGBM blend, and a fleet-owner adjustment regularized by 40 prior observations. 87.25% of official test ships share an owner with at least one training ship. The owner adjustment nevertheless lost Macro-F1 on both panels. The blend gained 0.01110 versus CatBoost on north (0.35924 to 0.37035) and lost 0.00346 on late (0.38439 to 0.38093). The owner model scored 0.36530 north and 0.37633 late. The underlying team fits used the panel labels for early stopping. These are diagnostic comparisons. See reports/v064_owner_residual.json. No submission exported.

## v065–v066 — full 25,000-ship source benchmark

Trained five class-balanced LightGBM folds on the 318 rebuilt features, with fixed 220 iterations and clean/thin sample weights 0.55/0.45. Every ship was scored in its held-out encounter-group fold. The blend used 65% rebuilt CatBoost and 35% LightGBM in log probability space. Immutable fold predictions with ship IDs and class names are in data/processed/v063_team_replay/v065_source_folds/. All five folds finished.

| Decoder | Clean Macro-F1 | 65% retention Macro-F1 |
|---|---:|---:|
| v024 team-published benchmark | 0.38214 | 0.37999 |
| v065 square-root class balance | 0.35511 | 0.35673 |
| v065 with frozen v024 manifest multipliers | 0.36760 | 0.36438 |
| v066 class-specific rejection costs | 0.37338 | 0.37082 |

v066 optimized smoothed macro-F1 with a penalty on class rejection costs. Calibration was grouped and cross-fitted within each held-out fold, using both clean and thinned views only of the calibration ships. Best challenger fell short by 0.00876 clean and 0.00917 thinned. Reference and challenger cover the full official labelled population. The reference metrics came from the team manifest and original per-ship v024 predictions remain unavailable. Exact reference fold identity and thinned-ping identity have not been established. These are source diagnostics, not public predictions. Rejected all three decoders, created no submission CSV and made no upload.

## v067–v069 — weak-class specialists, 11 Dec 2026

All three challengers used the rebuilt CatBoost probabilities, the same frozen v024 manifest class multipliers and the strict reciprocal swap rule. Trained each specialist only on ships in its class family and outside the scoring fold. Both views of a ship stay in the same fold. Within each family, a fixed 50% specialist weight preserves that family's total probability. All 25,000 source ships were scored on clean and independently recomputed 65%-retention features. The comparison to v024 uses its published aggregate scores; exact per-ship v024 outputs are unavailable.

| Model | Clean | Thinned |
|---|---:|---:|
| Published v024 | 0.38214 | 0.37999 |
| Rebuilt CatBoost, frozen manifest multipliers | 0.37121 | 0.36745 |
| Fishing specialist with existing features | 0.37678 | 0.37120 |
| v067 with per-ping gear licences and 30/90/180-minute leg geometry | 0.37712 | 0.37196 |
| Assistance specialist with existing features | 0.36701 | 0.36143 |
| v068 with current-relative drift runs and before/during/after partner speeds | 0.36733 | 0.36417 |
| v069 with both specialist families | 0.37329 | 0.36920 |

Compared to the CatBoost control, v067 improved unlicensed-fishing F1 from 0.20220 to 0.24535 clean and 0.18885 to 0.23708 thinned. Research-survey F1 fell from 0.16760 to 0.16298 and from 0.17175 to 0.16768. Most overall gains came from training a fishing specialist; adding geometry and licence features to the same specialist contributed only 0.00033 clean and 0.00076 thinned. v068 rescue F1 fell from 0.27160 on both views to 0.22642 clean and 0.23313 thinned. Retain the fishing specialist as an experimental component. Reject the rescue replacement and combined candidate. No submission CSV created or uploaded. Full class results: reports/v067_gear_tracks.json, reports/v068_assist_tracks.json and reports/v069_joint_specialists.json.

### v058 EM label-shift prior estimation (Saerens) — FAILED, no CSV

- Goal: estimate the test class mix from our own probabilities instead of copying the 0.3938 ensemble's counts.
- **Raw v028 probabilities:** EM diverged to degenerate priors (identity_swap ~4,000, at_anchor/transit/trawling 0).
- **After calibration:** I fitted temperature+class-bias calibration on the v021 dev panels (T = 0.91; NLL 1.238; verification mean-prob error ≤ 0.015). EM still collapsed (going_dark 4,008, identity_swap 3,217, rescue 2,322; at_anchor/transit/longlining/trawling 0).
- Cause: the Bay of Bengal shift is covariate shift, not pure label shift, so the EM assumption fails. Matching the ensemble's counts (v056/v057) remains the only usable target-prior signal. Runtime < 1 min, read-only on saved probabilities.
