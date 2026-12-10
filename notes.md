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
- Cap CPU parallelism at 3 threads. Avoid overlapping raw-ping, high-memory jobs on the laptop.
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
