# Experiment record

No public scores have been measured for these candidates. No assistant uploads have occurred.

| Run | Features | Validation | Macro-F1 | State |
|---|---|---|---:|---|
|v001_invariant|Base274 with invariant exclusions|Random22%, seed42|0.335751|Validation done; full refit in progress|
|v002_context_encounters|Base+exact context+encounters|Same random holdout|pending|Training|
|geo_context_encounters|Same families, compact model|Northern22% latitude holdout|pending|Queued locally|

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

Run sequentially. Thin65 source features are prepared for reporting-drop stress tests; robustness is not established yet. Temporal extraction is ongoing. Explicit out-of-fold noise reweighting is not implemented yet; regularization, early stopping and class balancing are the initial safeguards.
