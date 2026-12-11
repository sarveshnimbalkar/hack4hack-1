# v049 corrected validation results

Public best remains v033: **0.3841**. These are source-domain diagnostics; hidden competition scores cannot be calculated locally.

| Panel | Nested v033-family control | Candidate | Gain |
|---|---:|---:|---:|
| development_geographic | 0.367813 | 0.368202 | +0.000389 |
| development_temporal | 0.387710 | 0.388395 | +0.000686 |
| development_thinned | 0.384507 | 0.386696 | +0.002190 |
| verification_geographic | 0.312658 | 0.309687 | -0.002971 |
| verification_temporal | 0.358784 | 0.358683 | -0.000102 |

| Outer panel | Archived v033 | Candidate | Gain |
|---|---:|---:|---:|
| verification_geographic | 0.317321 | 0.309687 | -0.007634 |
| verification_temporal | 0.372426 | 0.358683 | -0.013743 |

verification_geographic: 389 predictions differ from archived v033. Lowest candidate class scores: identity_swap: F1 0.0000, support 8; gps_spoofing: F1 0.0328, support 40; rescue_assist: F1 0.1538, support 19.

verification_temporal: 664 predictions differ from archived v033. Lowest candidate class scores: research_survey: F1 0.1306, support 215; unlicensed_fishing: F1 0.1642, support 126; mpa_fishing: F1 0.2302, support 114.

verification_geographic: paired encounter-group bootstrap 95% interval for gain versus nested control [-0.007951, +0.001265].

verification_temporal: paired encounter-group bootstrap 95% interval for gain versus nested control [-0.002915, +0.002426].

Nested gate passed: **False**. Eligible for full refit: **False**.

Fixed gate: gain ≥0.002 on each outer panel, mean outer gain ≥0.005, nonnegative development thinning-stress gain, and no outer-panel loss against archived v033.

The union of outer holdouts (7,482 ships, closed over encounter groups) was excluded from development training and calibration. Thin feature families were recomputed for all 25,000 source ships. Selection was frozen before outer fits. Historical outer metrics have previously been inspected; this is not a new blind holdout. Archived v033 was selected under the old protocol. Label-free peer features remain transductive.

Frozen selection SHA-256: `bd95e45cbc8bf2d8410e737c1eb2c27d7f6c66882505af0f5ed1dd5c04c65273`.

Candidate rejected; no new CSV exported. Thresholds were not relaxed.

All competition uploads remain manual.
