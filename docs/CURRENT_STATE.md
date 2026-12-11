# Current state

## Latest experiment state, 11 Dec 2026

The user resumed experiments and lifted the three-thread limit. The supplied submission_v022_ensemble.csv scored 0.3938 publicly according to the user. The local v022 transit probe is a different file. See notes.md for challenger results. Historical status entries follow.

## Historical pause, 11 Dec 2026

User explicitly requested pausing all work. No training job was active at pause. The recurring continuation automation was deleted. Do not start training, feature jobs, research or scheduled continuation until the user explicitly resumes. All completed source/validation/model artifacts remain local. Best confirmed public CSV remains v033 .3841. v049/v050/v052 failed promotion; no new qualifying CSV exists. Latest activity was read-only temporal-phase feasibility research, saved as reports/v053_temporal_phase_feasibility.json; no new phase model was trained. Manual competition uploads only. Earlier resume/active descriptions below are superseded.


## New modeling family tested — v052

User requested a completely different approach. v051 read-only audit found temporal full-feature component .378296 versus final nested blend .358784, showing loss from the fitted combination. Base class-bias gains on development reversed on outer panels; this is not a universal calibration failure or proof of the hidden-test cause.

v052 replaced stacked trees/neural models with a standalone Nyström RBF modified-Huber margin classifier. Completed: geographic .302841 versus archived v033 .317321; temporal .357171 versus .372426. Failed promotion; no CSV exported. Report reports/v052_corrected_comparison.md; model src/kernel_margin.py; runner scripts/validate_kernel_nested.py. Two kernel tests pass with warnings treated as errors; frozen hash/probability integrity checks pass. Worker74652 exited0, no training active. No post-outer class cherry-picking. Best public remains v033 .3841. CPU cap3, work local, all uploads manual. Earlier active-job descriptions below are historical.


## v050 completed — failed promotion

Candidate geographic .312818 vs archived v033 .317321 (−.004503); temporal .359941 vs .372426 (−.012485). Small gains over the corrected nested control fail the fixed material gate. No new CSV exported. Worker55687 has exited successfully; no training job active. Report: reports/v050_corrected_comparison.md; results appended to notes.md. Public best remains v033 .3841. Uploads manual; new work local, CPU cap3. Earlier running notices below are historical.

## Corrected validation completed — 11 Dec 2026

v049 failed promotion: candidate geographic .309687 vs archived v033 .317321 (−.007634); temporal .358683 vs .372426 (−.013743). It also lost to the corrected nested control on both outer panels. No CSV exported. Full report: [v049 corrected comparison](../reports/v049_corrected_comparison.md). All ten prediction-archive hashes and the frozen selection hash verified; probability arrays are finite/nonnegative/normalized. Six leakage/provenance tests and three cadence-normalization tests pass. Best confirmed public file remains v033, .3841; its 15,000-ID schema/order and SHA were rechecked.

v050 is now running separately (no overlap), testing 24 conditional reporting features using the same corrected partitions and fixed gate; no result or new CSV yet. Log reports/v050_conditional_nested.log; runner scripts/validate_conditional_nested.py. Keep work local, CPU cap3, uploads manual. Earlier active/paused job descriptions below are historical.

## Active corrected validation — 11 Dec 2026

The user explicitly resumed v049. It excludes all 7,482 group-closed outer-reserved ships from development training and calibration, rebuilds thin feature families for all 25,000 source ships, and freezes selection before outer fitting. The geographic development fold is saved; remaining folds are running under the latest 3-thread cap. Original 10-thread execution is preserved in protocol.json, with the resume change recorded separately. No new candidate has passed yet. Require the fixed nested gate plus no outer-panel loss against archived v033 before any full refit/export. Public best remains v033 (0.3841); v045 (0.3838) is rejected. All competition uploads remain manual. Artifacts: reports/grouped/v049_strict_nested_rebuild/; log: reports/v049_nested_rebuild.log. Historical pause notices and older best-candidate statements below are superseded by this paragraph.

**Latest update: the user resumed model experiments on 2026-12-10 and authorized all available CPU threads. Earlier pause notices below are historical. The user explicitly authorized pushing the current local changes to GitHub. Read [local continuation and resume notes](LOCAL_PROGRESS.md) before doing anything.** Reporting-candidate validation remains suspended. The current best public candidate is v033 (0.3841). v045_balanced_ce_candidate.csv scored 0.3838 publicly, below v033 by 0.0003 despite source/seed checks. It is not the recommended improvement. Validation-to-target mismatch needs auditing. All competition uploads remain manual.

The supplied Round 2 files are in `data/raw/`. Base caches for all three splits, source context and encounters, and the 65%-thinned source base cache are in `data/processed/`.

The v005 grouped comparison and v006 fresh-block audit completed. The v006 variant that drops reporting-related features while retaining encounters improved macro-F1 on both new source panels, with paired uncertainty intervals that span zero. See [experiment results](EXPERIMENTS.md) for the scores, feature drift, and cadence stress results.

Clean ping caches, silence/survey and side-context tables are complete for all three splits. Synchronized encounters and swaps cover 25,000 source ships and the combined 40,000-ship target universe. The v007 follow-up verified the temporal control and recomputed features after retaining 65% of source timestamps. The noise-weighted arm had the highest thinned score, while the v006 control had the highest clean temporal score. The swap class still had zero F1 on both clean holdouts.

The first manual upload used `v004_sequence_capacity.csv` and returned public Macro-F1 **0.3408**. The later manual upload of `submissions/v010_verified_decoder.csv` scored **0.3523**. Its SHA-256 is `d69b3839e41d2d7408d49816e67175952122beda3abb44abf53d10efdbf20b73`. It has exactly the 15,000 sample IDs and the required `id,label` schema. All competition uploads are manual.

Follow-up experiments v011 through v016 covered joint pair classification, elapsed-time motion features with cadence augmentation, confidence-filtered adaptation, batch Macro-F1 decoding, type-relative speed alignment, and class-specific motion blending. The experiments used v010 as the control. Every one failed its verification gate. Source and target motion-window caches are available locally.

The third manual upload, `submissions/v017_motion_challenger.csv`, scored **0.3509** public Macro-F1, **0.0014** below v010. The dashboard shows v010 at **0.3523** as the best result and rank **67** in the supplied screenshot. The reporting-loss validation gain did not carry over to the public split.

The fourth manual upload, `submissions/v021_sequence_claims_blend.csv`, scored **0.3838**, the new public best. It improved on v010 by **0.0315**. It combines the elapsed-time sequence model, AIS claim consistency and the motion CatBoost model. The CSV was verified against the 15,000 official IDs in sample order. Its SHA-256 is `2d2ce8cc7b1fba5720affcd237b0913db785a113276e8adb9e7f1717bc404e70`.

The earlier v002 full-refit and v004 reporting-thinning checkpoints were tied to a different workspace state. Their model and runtime files are absent here. The v007 model stress score covers uniform timestamp thinning on the temporal holdout. Burst-outage and domain-normalization model comparisons remain pending.
