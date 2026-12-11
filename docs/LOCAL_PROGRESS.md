# Local continuation after f64aee4

## Latest experiment state, 11 Dec 2026

The user resumed experiments and lifted the three-thread limit. The supplied submission_v022_ensemble.csv scored 0.3938 publicly according to the user. The local v022 transit probe is a different file. See notes.md for challenger results. Historical status entries follow.

## Historical pause, 11 Dec 2026

User explicitly requested pausing all work. No training job was active at pause. The recurring continuation automation was deleted. Do not start training, feature jobs, research or scheduled continuation until the user explicitly resumes. All completed source/validation/model artifacts remain local. Best confirmed public CSV remains v033 .3841. v049/v050/v052 failed promotion; no new qualifying CSV exists. Latest activity was read-only temporal-phase feasibility research, saved as reports/v053_temporal_phase_feasibility.json; no new phase model was trained. Manual competition uploads only. Earlier resume/active descriptions below are superseded.


## New modeling family tested — v052

User requested a completely different approach. v051 read-only audit found temporal full-feature component .378296 versus final nested blend .358784, showing loss from the fitted combination. Base class-bias gains on development reversed on outer panels; this is not a universal calibration failure or proof of the hidden-test cause.

v052 replaced stacked trees/neural models with a standalone Nyström RBF modified-Huber margin classifier. Completed: geographic .302841 versus archived v033 .317321; temporal .357171 versus .372426. Failed promotion; no CSV exported. Report reports/v052_corrected_comparison.md; model src/kernel_margin.py; runner scripts/validate_kernel_nested.py. Two kernel tests pass with warnings treated as errors; frozen hash/probability integrity checks pass. Worker74652 exited0, no training active. No post-outer class cherry-picking. Best public remains v033 .3841. CPU cap3, work local, all uploads manual. Earlier active-job descriptions below are historical.


## v050 completed — failed promotion

Candidate geographic .312818 vs archived v033 .317321 (−.004503); temporal .359941 vs .372426 (−.012485). Small gains over the corrected nested control fail the fixed material gate. No new CSV exported. Worker55687 has exited successfully; no training job active. Report: reports/v050_corrected_comparison.md; results appended to notes.md. Public best remains v033 .3841. Uploads manual; new work local, CPU cap3. Earlier running notices below are historical.

## v049 complete; v050 active — 11 Dec 2026

v049 worker38174 completed successfully; its candidate failed both outer panels and both promotion hurdles. Completed report reports/v049_corrected_comparison.md, results appended to notes.md. No CSV exported. v050 conditional-reporting experiment has started sequentially under3threads; use reports/v050_conditional_nested.log and its active command session. No other training should start concurrently. No competition submission has been uploaded automatically.

## Active resume — 11 Dec 2026

The latest user explicitly requested continuing corrected validation. v049 resumed from its saved geographic development prediction checkpoint using **3 threads** in command session38174. The prior session34737 was stopped solely to apply the current user-supplied cap. The original protocol and all completed prediction artifacts are retained. Temporal development then outer geographic/temporal fits remain; selection must freeze before outer fits. No CSV until both fixed gates pass; uploads manual. See notes.md and reports/v049_nested_rebuild.log. Earlier paused jobs must not be restarted.

## Resumed by user — 2026-12-10

The user resumed new model experiments and authorized all 10 CPU threads. Historical paused jobs below must not be restarted blindly; v046/v047 stability completed and supported v045; saved-booster replay exact. No heavy job active. v045 public score is 0.3838 (below v033); v048 audit complete; v049 strict nested rebuild is running. See notes.md for current experiments. Competition uploads remain manual.

## PAUSED — latest user instruction

Subsequent update: the user explicitly requested a GitHub push of this saved checkpoint. That authorizes publishing the code/handoff checkpoint, not resuming computation or uploading a competition submission. Raw/processed caches, models and detailed grouped artifacts remain Git-ignored and local.

All active computation was suspended at the user's explicit request. Do not resume without a new user instruction. The user has now authorized pushing the current local changes; compute remains paused.

Three suspended processes are recorded in the Git-ignored `.runtime/paused_jobs.json`: the local finish queue, reconstructed full-data fit, and reporting-candidate validation. Each record includes creation time and command. Verify those before using a PID; resume the worker jobs before the queue. In-progress fits are retained in memory; completed models/panels and all source/features are saved on disk. A machine restart loses unfinished in-memory fitting progress, which can be rerun from the saved inputs.

The complete reconstructed-control validation is saved in `reports/grouped/v018_recovered_v010/`: northern calibrated-specialist macro-F1 **0.3144135741**, late temporal **0.3604359949**. These differ from the earlier documented run and are not new public scores.

The GPS physical-override audit completed with **zero changed predictions and zero gain** on every panel; it failed promotion and must not be exported as an improvement. The control already recognizes those source events.

The conditional/burst comparison reached development-model fitting, but no final scores or promotion decision exist yet. The reconstructed full-data fit was also unfinished when paused. **No new CSV was completed.** The local v021 candidate `submissions/v021_sequence_claims_blend.csv` scored 0.3838 in a user-confirmed manual upload, improving on v010 (0.3523). It is the current public best; competition uploads remain manual.

All source/target clean, silence, side-context, synchronized encounter and swap caches are complete. The full source burst cohort and source conditional reporting cache are complete. The source pair-event cache has3901pairs. The latest complete test run passed47tests.

Latest user instruction: **push the current local version to GitHub**. Preserve the newer remote checkpoint commits while integrating local v021 work. At 5% account weekly quota remaining, checkpoint work and hand over the best validated CSV. First account reading during this continuation:12% weekly remaining. Readings are account-wide and not a per-chat token count.

Best reported public result is v021,0.3838; v010 scored 0.3523. Original ignored v010 artifacts were unavailable locally, so a new, clearly labelled control reconstruction is running; it does not fabricate the original metrics or public score.

## Current jobs and checkpoints

- `reports/control_recovery_validate.log`: `scripts/recover_v010.py --stage validate --name v018_recovered_v010 --threads 2`. Saves each completed development/verification panel plus base/specialist boosters and manifests under `reports/grouped/v018_recovered_v010`.
- `reports/burst_cohort_build.log`: `scripts/build_reporting_cohort.py`. Rebuilds source features under `data/processed/v018_burst` from75%timestamp retention and two outages each3%oftrackduration. Original caches are preserved.
- All three clean ping caches, source silence/context/synchronized encounters/swaps and source conditional reporting features are complete locally.

## New work

- Conditional q50/q90 reporting models: `src/reporting_normalization.py` (24 features; no behavior labels).
- Deterministic bounded outages: `src/reporting_perturbations.py` and `scripts/probe_reporting_shift.py`.
- Candidate comparison: `scripts/validate_reporting_candidate.py`, clean and burst grouped holdouts, new-core development training excludes verification ships.
- Frozen physical GPS check: `scripts/audit_physical_decoder.py`. Source non-dimension event flags identify93GPS labels among101ships. Score against recovered control before exporting.
- Optional noisy pair learner: `src/noisy_pair_learning.py`; ambiguous endpoint labels downweighted/omitted rather than hard positive.
- Optional symmetric forward-noise objective: `src/robust_multiclass.py`. Exact gradient, approximate positive curvature, unweighted comparison required. Not yet benchmarked or promoted.

## Evidence and limitations

The label-free cadence probe chose burst75_2x03 as closest to unlabelled target reporting statistics. Standardized distribution discrepancy dropped from0.1768foruniform65to0.0926; this is **not classification evidence**. Median gap ratio9.01is closer to target thanuniform65at5.86.

Only8source ships change dimensions; all are identity-swap labelled. Seventy other identity labels have no detected event. Missing events alone do not establish label errors. Existing v007 noise weights exempted classes below100examples, including identity and rescue.

The original v010 calibration is not fully nested: some development model training can contain verification ships. Recovery preserves it for control parity and records this limitation. New source diagnostics are not public/private scores.

## Next steps

1. Finish control reconstruction and verify against documented northern0.30974/late0.36678scores.
2. Run `scripts/audit_physical_decoder.py --name v019_physical_gps --control reports/grouped/v018_recovered_v010`.
3. Once burst cohort is complete, run `scripts/validate_reporting_candidate.py --name v019_conditional_burst --threads 2`.
4. Export only a justified candidate via explicit local full stage and validate all 15,000 IDs. Competition uploads remain manual.
