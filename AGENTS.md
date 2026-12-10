# Team instructions

- All compute work is currently PAUSED by the user. Read `docs/CURRENT_STATE.md` first. Do not resume jobs or start training until the user asks to continue.

- Never upload a competition submission automatically. The user explicitly requires manual control of every upload.
- The user authorized pushing to `https://github.com/sarveshnimbalkar/hack4hack-1.git` after being informed that it is public and of the competition's sharing rule. Preserve its existing visibility unless the user requests a change. This GitHub authorization does not authorize competition submission uploads.
- Use only supplied competition data. No manual test labelling or cross-team sharing.
- Keep experiment names unique and record validation artifacts; do not overwrite prior candidate predictions.
- Validation scores are source-domain diagnostics, not estimates of target/private leaderboard score.
- Preserve all 15,000 sample submission IDs and exact `id,label` schema.
- Limit CPU parallelism to 3 threads and avoid overlapping memory-heavy raw-ping jobs on this laptop.
