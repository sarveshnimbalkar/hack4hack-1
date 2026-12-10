# Dark Fleet

Predict 18 vessel behaviours from AIS tracks and supplied side tables. Training tracks come from the Arabian Sea. The competition evaluates Bay of Bengal predictions by macro-F1. See the [problem statement](docs/PROBLEM_STATEMENT.md) and [current results](docs/EXPERIMENTS.md).

## Run the grouped comparison

Use Python 3.12. Put the supplied Round 2 files directly in `data/raw/`.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.lock.txt

# Reuse these three source caches when they already exist.
POLARS_MAX_THREADS=3 python src/features.py --splits train
python src/track_context.py --splits train
POLARS_MAX_THREADS=3 python src/encounters.py --split train --output data/processed

python scripts/validate_grouped.py --name grouped_v002_recheck --threads 3
python -m unittest discover -s tests
```

Use a fresh run name for each comparison. Find scores, fold membership, detected pairs, and held-out probabilities in the local `reports/grouped/<name>/` directory. Both variants use frozen v002 settings on the same encounter-grouped source folds.

## Check a candidate

```sh
python scripts/validate_submission.py submissions/v004_sequence_capacity.csv
```

Competition uploads are manual. Raw and processed data, model checkpoints, and grouped run files are Git-ignored. The [current state](docs/CURRENT_STATE.md) records available artifacts.
