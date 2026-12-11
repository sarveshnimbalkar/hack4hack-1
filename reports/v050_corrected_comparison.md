# v050 corrected validation results

Public best remains v033: **0.3841**. These are source-domain diagnostics; hidden competition scores cannot be calculated locally.

| Panel | Nested v033-family control | Candidate | Gain |
|---|---:|---:|---:|
| development_geographic | 0.367813 | 0.367786 | -0.000026 |
| development_temporal | 0.387710 | 0.388062 | +0.000353 |
| development_thinned | 0.384507 | 0.384657 | +0.000150 |
| verification_geographic | 0.312658 | 0.312818 | +0.000160 |
| verification_temporal | 0.358784 | 0.359941 | +0.001157 |

| Outer panel | Archived v033 | Candidate | Gain |
|---|---:|---:|---:|
| verification_geographic | 0.317321 | 0.312818 | -0.004503 |
| verification_temporal | 0.372426 | 0.359941 | -0.012485 |

verification_geographic: 394 predictions differ from archived v033. Lowest candidate class scores: identity_swap: F1 0.0000, support 8; gps_spoofing: F1 0.0312, support 40; rescue_assist: F1 0.1538, support 19.

verification_temporal: 678 predictions differ from archived v033. Lowest candidate class scores: research_survey: F1 0.1331, support 215; unlicensed_fishing: F1 0.1687, support 126; mpa_fishing: F1 0.2447, support 114.

verification_geographic: paired encounter-group bootstrap 95% interval for gain versus nested control [-0.001737, +0.001508].

verification_temporal: paired encounter-group bootstrap 95% interval for gain versus nested control [-0.000316, +0.002847].

Nested gate passed: **False**. Eligible for full refit: **False**.

Fixed gate: gain ≥0.002 on each outer panel, mean outer gain ≥0.005, nonnegative development thinning-stress gain, and no outer-panel loss against archived v033.

The union of outer holdouts (7,482 ships, closed over encounter groups) was excluded from development training and calibration. Thin feature families were recomputed for all 25,000 source ships. Selection was frozen before outer fits. Historical outer metrics have previously been inspected; this is not a new blind holdout. Archived v033 was selected under the old protocol. Label-free peer features remain transductive.

Frozen selection SHA-256: `a1a4ff0304b3348ff63fb21e08bd3df0f83febb642941306620ef59248c50597`.

Candidate rejected; no new CSV exported. Thresholds were not relaxed.

All competition uploads remain manual.
