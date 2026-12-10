# Paste into any AI tool

Read this Dark Fleet Round2 project handoff: AGENTS.md, docs/CURRENT_STATE.md, README.md, docs/HANDOFF.md and docs/EXPERIMENTS.md. All compute is paused at the user's request. Wait for their instruction before resuming. Use the standard Python files and existing results rather than assuming private chat context.

Predict18 behaviours for all15000test IDs in id,label CSV. Train is Arabian Sea, target Bay of Bengal. Macro-F1/private generalization matters. Labels contain intentional noise. Use only supplied competition data; no external AIS/labelled data, no hand-labelling test ships, no cross-team sharing.

Never upload submissions automatically. Never push to an unspecified GitHub destination. Preserve candidates, record commands/seeds/metrics/hashes, and distinguish source validation from actual public/private scores. Use sequential CPU jobs on this laptop. Do not promise a score or rank without evidence. Update shared handoff/experiment records with verified results so the next teammate or AI can continue.
