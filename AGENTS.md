# Team instructions

- Never upload a competition submission automatically. The user explicitly requires manual control of every upload.
- Never push to GitHub until the user provides the destination. Keep the competition repository private during the round.
- Use only supplied competition data. No manual test labelling or cross-team sharing.
- Keep experiment names unique and record validation artifacts; do not overwrite prior candidate predictions.
- Validation scores are source-domain diagnostics, not estimates of target/private leaderboard score.
- Preserve all 15,000 sample submission IDs and exact `id,label` schema.
- Limit CPU parallelism to 3 threads and avoid overlapping memory-heavy raw-ping jobs on this laptop.
