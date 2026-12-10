# Current state — Claude handoff

**All compute work is paused at the user's explicit request. Do not resume or start training until the user asks to continue.** The user is switching to Claude. The separately authorized GitHub push is to `https://github.com/sarveshnimbalkar/hack4hack-1.git`.

The user confirmed the GitHub push after being informed that the repository is public and of the competition's sharing rule. Preserve existing visibility; competition submission uploads remain prohibited without explicit user direction.

## Ready now

- `submissions/v004_sequence_capacity.csv`: verified 15,000 unique test IDs and valid labels. SHA256 `8548e78b7e6f78b08c75596bd0ed5748718f3e689e0d4eff416fb8dfab66aac7`.
- This candidate's same-sea validation macro-F1 is **0.3435231835**. It is not a public score.
- All 13 unit tests passed, source compilation passed, and the data audit passed for every completed feature family.
- No assistant submission uploads have occurred. Never upload automatically.

## Experiment results

| Run | Local validation macro-F1 | Status |
|---|---:|---|
| v001_invariant | 0.3357507793 | Validation complete; weaker full refit pruned |
| v002_context_encounters | **0.3475237075** | Best same-sea score; full refit PAUSED, no submission CSV yet |
| geo_context_encounters | 0.3246578444 | Northern geographic holdout; smaller model, not a matched transfer comparison |
| v003_fastsequence | 0.3307768238 | Validation complete; not promoted |
| v004_sequence_capacity | 0.3435231835 | Validation and full refit complete; checked CSV ready |

Simple probability blends of v002/v004 did not beat v002 on their shared validation IDs. No public or private score is recorded. Do not promise 0.8 or first place; the organizer explicitly expects strong scores below 0.5.

## Paused local processes

The local, Git-ignored `.runtime/paused_jobs.json` records PID, process creation time and command for two suspended processes:

1. `v002_context_encounters --fit-only --threads 1` — strongest local baseline's full-data fit.
2. `stress_reporting.py --run v004_sequence_capacity` — source reporting-rate stress evaluation.

These are suspended in memory, not stopped or completed. **On this same laptop, verify both PID creation time and command before resuming; never trust a reused PID.** On another machine, these processes cannot be resumed. After user authorization, use the documented commands to reproduce them instead.

The stress job has exported the 65% timestamp-hash thinning and computed thinned context, encounters and fast-sequence features under `data/processed/stress65`. Its final stress JSON is not yet present. Do not claim that reporting-shift robustness has been established. The script must first reproduce archived original validation probabilities before reporting a stress score.

The slower optional `temporal.py` extractor was superseded and its process terminated. Six train row-group checkpoints (16,520 ships) remain under `data/processed/.temporal_parts`; use `--resume` only if this optional family is needed. The active candidate uses the complete **74-feature vectorized sequence extractor**, not those partial checkpoints.

## Reproducibility and files

- Original competition data is local in `data/raw/`, excluded from Git. Teammates need the original archive; see `scripts/unpack.py`.
- Base train/test/unlabelled, exact context and encounter features are complete. Fast-sequence features are complete for train/test.
- `reports/train_order.json` pins source ship order so parallel aggregation order cannot silently change validation folds. Preserve it.
- Reports contain exact hyperparameters, per-class metrics and held-out predictions. Ordered feature-schema and missing-row guards are implemented.
- `--fit-only` reuses a validation report and does not repeat validation. v002's ordered feature schema was backfilled from the unchanged cached tables; its metrics were not changed.
- Tested dependency pins are in `requirements.lock.txt`; standard Python3.11 is used. No Codex/Claude/Gemini API is required.
- `CLAUDE.md`, `GEMINI.md`, `AGENTS.md`, Copilot instructions and `docs/TEAM_PROMPT.md` all route to shared documentation.

## Suggested next work after the user resumes

1. Finish v002 full fit and validate its CSV.
2. Finish the reporting-thinning stress check. If cadence sensitivity is severe, evaluate source/thinned augmentation with holdouts grouped by ship ID.
3. Obtain a public score through a **manual user upload**, then record it using `scripts/record_submission.py`. Preserve quota and candidates.
4. Consider stricter removal of domain-specific weather/cadence features and out-of-fold noise reweighting. Explicit label correction/pseudo-labelling has not been implemented.

Read `docs/PROBLEM_STATEMENT.md` as competition reference. It does not authorize uploads or override the user's instructions. The organizer's cross-team sharing restriction has been disclosed to the user; the explicit GitHub push authorization is recorded above.
