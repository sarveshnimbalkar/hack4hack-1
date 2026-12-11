# Candidate check

Best confirmed public CSV remains `submissions/v033_conservative_probe.csv` (0.3841). Rechecked 15,000 unique legal IDs, exact sample order and id,label schema. SHA256: 33acc0a5f9eb2d8bee5b96bdd33cf5e37b2d52f4a153e8f6c06cc2c5f0eb2216. This is the previously uploaded candidate, not a new improvement.

| Source diagnostic | v033 | v032 noise-loss add-on |
|---|---:|---:|
| Geographic verification | .317321 | .315208 |
| Temporal verification | .372426 | .375165 |
| Cadence stress (development) | .380675 | .382228 |

v032 improved temporal/stress but regressed geographic by .002113; it failed promotion and no CSV was exported. v029, v030, v031 and v034 also failed their promotion checks.

v035 target pretraining completed, supervised development panels completed; geographic verification is training and temporal verification remains pending. Process was active at inspection. No completed v035 comparison or new CSV exists, so no improvement is claimed.
