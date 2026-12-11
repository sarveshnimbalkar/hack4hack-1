# v052 corrected validation results

Public best remains v033: **0.3841**. These are source-domain diagnostics; hidden competition scores cannot be calculated locally.

| Panel | Nested v033-family control | Candidate | Gain |
|---|---:|---:|---:|
| development_geographic | 0.367813 | 0.313109 | -0.054703 |
| development_temporal | 0.387710 | 0.360855 | -0.026855 |
| development_thinned | 0.384507 | 0.359148 | -0.025359 |
| verification_geographic | 0.312658 | 0.302841 | -0.009817 |
| verification_temporal | 0.358784 | 0.357171 | -0.001613 |

| Outer panel | Archived v033 | Candidate | Gain |
|---|---:|---:|---:|
| verification_geographic | 0.317321 | 0.302841 | -0.014480 |
| verification_temporal | 0.372426 | 0.357171 | -0.015255 |

verification_geographic: 939 predictions differ from archived v033. Lowest candidate class scores: identity_swap: F1 0.0000, support 8; research_survey: F1 0.0635, support 135; mpa_fishing: F1 0.0640, support 65.

verification_temporal: 1626 predictions differ from archived v033. Lowest candidate class scores: research_survey: F1 0.0823, support 215; unlicensed_fishing: F1 0.1131, support 126; mpa_fishing: F1 0.1673, support 114.

verification_geographic: paired encounter-group bootstrap 95% interval for gain versus nested control [-0.029698, +0.010931].

verification_temporal: paired encounter-group bootstrap 95% interval for gain versus nested control [-0.014460, +0.015364].

Nested gate passed: **False**. Eligible for full refit: **False**.

Fixed gate: gain ≥0.002 on each outer panel, mean outer gain ≥0.005, nonnegative development thinning-stress gain, and no outer-panel loss against archived v033.

The union of outer holdouts (7,482 ships, closed over encounter groups) was excluded from development training and calibration. Thin feature families were recomputed for all 25,000 source ships. Selection was frozen before outer fits. Historical outer metrics have previously been inspected; this is not a new blind holdout. Archived v033 was selected under the old protocol. Label-free peer features remain transductive.

Frozen selection SHA-256: `556dc48a719ee56f80eb16b6ee153c323ae689739892d17715d0fe24d58cb8a0`.

Candidate rejected; no new CSV exported. Thresholds were not relaxed.

All competition uploads remain manual.
