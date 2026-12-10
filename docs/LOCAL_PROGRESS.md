# Local continuation after f64aee4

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
