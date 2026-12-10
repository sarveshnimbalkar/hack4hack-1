# Experiment record

All compute is paused at the user's request. Read `docs/CURRENT_STATE.md` before continuing. No public scores are recorded, and no assistant uploads have occurred.

| Run | Features | Validation | Macro-F1 | State |
|---|---|---|---:|---|
|v001_invariant|Base274 with invariant exclusions|Random22%, seed42|0.335751|Validation done; weaker refit pruned|
|v002_context_encounters|Base+exact context+encounters|Same random holdout|0.347524|Validation done; refit paused for comparison|
|geo_context_encounters|Same families, compact model|Northern22% latitude holdout|0.324658|Validation complete; different hyperparameters from random model|
|v003_fastsequence|Base+context+encounters+74 vectorized sequence features|Same random holdout|0.330777|Validation complete; not promoted|
|v004_sequence_capacity|Same sequence families;31 leaves, learning rate0.07|Same random holdout|0.343523|Full fit complete; checked15000-row candidate ready|

Exact parameters/per-class metrics are in reports/*.json. A running fit is not a completed candidate. Initial baseline early-stopping iteration286. Scores use noisy source labels; none forecasts target leaderboard performance.

```text
python src/features.py
python src/track_context.py
python src/encounters.py --output data/processed
python src/temporal.py --splits train test
python src/features.py --splits train --retain 0.65
python src/train.py --name v001_invariant --trees 600 --threads 3
python src/train.py --name v002_context_encounters --context --encounters --trees 400 --threads 3
python src/train.py --name geo_context_encounters --context --encounters --split geographic --trees 200 --threads 1 --fast --validate-only
```

Run sequentially. Thin65 source features are prepared for reporting-drop stress tests; robustness is not established yet. Vectorized sequence features are complete for train/test. The slower optional temporal extractor has six durable train row-group checkpoints and is superseded for the initial candidate. Explicit out-of-fold noise reweighting is not implemented yet; regularization, early stopping and class balancing are the initial safeguards.

Current compact sequence experiment:

```text
python src/sequence_fast.py --splits train test
python src/train.py --name v003_fastsequence --context --encounters --fast-sequence --fast --f1-stopping --min-child 20 --trees 250 --threads 2 --validate-only
```

After choosing a validated experiment, `python src/train.py --name <run> --fit-only --threads 2` reuses its recorded feature families, parameters and selected iteration to fit all source ships without repeating validation.

v004 reproduction (after user resumes):

```text
python src/train.py --name v004_sequence_capacity --context --encounters --fast-sequence --fast --f1-stopping --min-child 35 --leaves 31 --learning-rate 0.07 --trees 300 --threads 2 --validate-only
python src/train.py --name v004_sequence_capacity --fit-only --threads 2
python scripts/stress_reporting.py --run v004_sequence_capacity
```

v004 selected iteration175. v002 selected iteration326 and its full fit was rescheduled at1thread before the user paused it. Simple v002/v004 probability blends did not improve the shared holdout score. Stress features have been computed, but the final stress score is not yet available.
