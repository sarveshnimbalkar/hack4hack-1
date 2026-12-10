# Dark Fleet — Round 2

Team workspace for the synthetic AIS behaviour classification challenge. Train: Arabian Sea; target: Bay of Bengal. Metric: macro-F1 across 18 classes.

**Current status: compute is paused at the user's request. Start with [the current Claude handoff](docs/CURRENT_STATE.md).** One checked candidate is available in `submissions/`; the strongest local baseline's full fit is paused. No leaderboard score is recorded.

For Claude, Gemini, Codex, Copilot or another AI tool, start with [the shared handoff](docs/HANDOFF.md) and [experiment state](docs/EXPERIMENTS.md). Provider entry files point to the same plain Markdown instructions. Chat-only tools can use [the portable prompt](docs/TEAM_PROMPT.md). The Python pipeline has no dependency on an AI provider.

## Setup

Python 3.11 is the tested interpreter. From this directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/unpack.py C:\path\to\dark-fleet-round2.zip
python src/features.py
python src/train.py --name v001_invariant
```

For the exact tested dependency versions, install `requirements.lock.txt`. To rebuild all feature families and a combined candidate sequentially, run `python scripts/run_pipeline.py`. This may take substantial CPU time on a small laptop. For temporal extraction interrupted after a checkpoint, use `python src/temporal.py --splits train test --resume` with unchanged inputs and script.

Raw data, derived data and trained model files are excluded from Git. Teammates need the original competition archive. Do not publish competition data or share predictions/code with other teams during the round. Keep the GitHub repository private.

## Validation and evidence

```powershell
python src/train.py --name geo_v001 --split geographic --validate-only
python src/train.py --name time_v001 --split temporal --validate-only
python scripts/validate_submission.py submissions/v001_invariant.csv
```

The stratified random holdout is a same-sea diagnostic, not a leaderboard forecast. A contiguous northern latitude holdout and a late-track-start holdout probe transfer within the source sea. Neither reproduces the true target domain. Training labels are noisy (~10%); validation is scored against those noisy labels. No labels are inferred by manually inspecting individual test ships.

Features include speed distributions, inferred motion, turning, track geometry, AIS discrepancies, reporting gaps, side-table context, registry history, licences and protected zones. Centroid licence/zone features are explicitly approximations. Absolute coordinates, track timestamps, declared destinations and firmware are excluded from the initial invariant model. Remaining reporting-rate and weather shifts still require stress testing. LightGBM uses class balancing and validation early stopping; explicit label cleaning is not yet implemented.

## Outputs and collaboration

- `src/`: reproducible feature/training code.
- `reports/`: validation metrics, importance, experiment logs.
- `submissions/`: CSV candidates, always checked for all 15,000 test IDs.
- `models/`: local model/probability checkpoints, ignored by Git.
- `SUBMISSION_LOG.csv`: upload ledger; record actual platform scores and remaining daily quota.
- `docs/PLAN.md`: experiment priorities and cautions.

No uploads are automated. The supplied statement says **last valid upload counts**, while the screenshot describes best upload; confirm the platform rule. Preserve the strongest public checkpoint and make the intended final candidate the last valid upload before **12 December 2026, 10:00 AM IST**. Public score covers ~30%; final ranking uses the private ~70%. Do not select a model from a single tiny public gain alone.

User-provided budget: 10 uploads on Dec 10, 10 on Dec 11, 10 before the Dec 12 deadline. Quota resets and server cutoffs have not been independently confirmed. Reserve slots for returning to a known candidate and for final file validation.

No score or rank is guaranteed. The problem statement explicitly says strong scores are expected below 0.5.
