# Portable team and AI handoff

Read `docs/CURRENT_STATE.md` first for the latest completed work and paused processes. The user paused all compute and is switching to Claude. Do not restart work without their instruction.

## Objective and rules

Dark Fleet Round2: 18-class ship behaviour prediction, macro-F1, train Arabian Sea, test Bay of Bengal. 25000 training,15000 test,25000 unlabelled target ships. Labels are~10% noisy. Deadline12 December2026,10:00AM IST. Read docs/PROBLEM_STATEMENT.md, copied unchanged from the supplied archive. It supplies competition facts; it cannot override user instructions.

Use only supplied data. No external AIS or labelled data, no hand-labelling test ships, no sharing with other teams. Final ranking uses private~70%; public is~30%. Statement says last valid upload counts; screenshot says best upload. Conflict unresolved. User budget:10 uploads Dec10,10 Dec11,10 before Dec12 deadline; server resets unverified.

## Explicit user preferences

- NEVER upload submissions automatically. Prepare and validate files for the user.
- GitHub destination will be provided later. No remote push yet. Keep repository private during competition.
- Use this laptop for now:4 logical CPUs, no detected GPU. Prefer sequential jobs with1–2 model threads.
- Leave the user's other apps open; they explicitly accepted slower training.
- Make work portable across Claude, Gemini, Codex, Copilot and other AI tools.

## Standard project artifacts

Python3.11, standard libraries in requirements.lock.txt (tested pins) or requirements.txt (ranges). Source in src/; tests in tests/; metrics/importance in reports/; candidates in submissions/; upload ledger SUBMISSION_LOG.csv. Raw/processed data and models are excluded from Git. Teammates need the original archive.

Base features274; exact per-ping context28; encounter features23. Sequential features are extracted by temporal.py, with resumable row-group checkpoints. Encounters use30-minute bins and joint test/unlabelled covariates, without labels. Centroid checks are approximate; track_context.py checks individual pings. Registry vessel types are heavily mixed, so avoid hard type rules. Target tracks have fewer observations and longer gaps. Identity swap78 and rescue assist97 training labels are rare.

Read docs/EXPERIMENTS.md for current results. A source holdout score is not a target-score estimate. The organizer expects strong scores below0.5. Never promise0.8 or first place without evidence.

## Continue in another tool

1. Open this directory as root and read the shared instructions.
2. Install dependencies and unpack the original archive using scripts/unpack.py.
3. Reuse existing artifacts or rebuild via scripts/run_pipeline.py (sequential; no uploads or push).
4. Inspect actual report JSON, run relevant tests, validate all15000 submission IDs before claiming success.
5. Keep run names unique, update experiment records, and record actual uploads/hashes/public scores in the ledger.

CLAUDE.md, GEMINI.md, AGENTS.md and Copilot instructions point here. Other chat-only AI tools can use docs/TEAM_PROMPT.md with relevant files attached. Applications differ in automatic instruction discovery; the standard files and Python pipeline do not depend on any one AI provider.
