# Current state

**Latest update: all compute remains paused. The user explicitly authorized pushing the current local changes to GitHub. Read [local continuation and resume notes](LOCAL_PROGRESS.md) before doing anything.** Reporting-candidate validation remains suspended. The current best candidate is v021; all competition uploads remain manual.

The supplied Round 2 files are in `data/raw/`. Base caches for all three splits, source context and encounters, and the 65%-thinned source base cache are in `data/processed/`.

The v005 grouped comparison and v006 fresh-block audit completed. The v006 variant that drops reporting-related features while retaining encounters improved macro-F1 on both new source panels, with paired uncertainty intervals that span zero. See [experiment results](EXPERIMENTS.md) for the scores, feature drift, and cadence stress results.

Clean ping caches, silence/survey and side-context tables are complete for all three splits. Synchronized encounters and swaps cover 25,000 source ships and the combined 40,000-ship target universe. The v007 follow-up verified the temporal control and recomputed features after retaining 65% of source timestamps. The noise-weighted arm had the highest thinned score, while the v006 control had the highest clean temporal score. The swap class still had zero F1 on both clean holdouts.

The first manual upload used `v004_sequence_capacity.csv` and returned public Macro-F1 **0.3408**. The later manual upload of `submissions/v010_verified_decoder.csv` scored **0.3523**. Its SHA-256 is `d69b3839e41d2d7408d49816e67175952122beda3abb44abf53d10efdbf20b73`. It has exactly the 15,000 sample IDs and the required `id,label` schema. All competition uploads are manual.

Follow-up experiments v011 through v016 covered joint pair classification, elapsed-time motion features with cadence augmentation, confidence-filtered adaptation, batch Macro-F1 decoding, type-relative speed alignment, and class-specific motion blending. The experiments used v010 as the control. Every one failed its verification gate. Source and target motion-window caches are available locally.

The third manual upload, `submissions/v017_motion_challenger.csv`, scored **0.3509** public Macro-F1, **0.0014** below v010. The dashboard shows v010 at **0.3523** as the best result and rank **67** in the supplied screenshot. The reporting-loss validation gain did not carry over to the public split.

The fourth manual upload, `submissions/v021_sequence_claims_blend.csv`, scored **0.3838**, the new public best. It improved on v010 by **0.0315**. It combines the elapsed-time sequence model, AIS claim consistency and the motion CatBoost model. The CSV was verified against the 15,000 official IDs in sample order. Its SHA-256 is `2d2ce8cc7b1fba5720affcd237b0913db785a113276e8adb9e7f1717bc404e70`.

The earlier v002 full-refit and v004 reporting-thinning checkpoints were tied to a different workspace state. Their model and runtime files are absent here. The v007 model stress score covers uniform timestamp thinning on the temporal holdout. Burst-outage and domain-normalization model comparisons remain pending.
