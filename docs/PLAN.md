# Competition plan

1. Establish a reproducible invariant baseline and verify its 15,000 predictions.
2. Audit class-specific errors on random, geographic and temporal holdouts.
3. Add cross-ship encounters; split source encounter groups together when constructing validation folds to avoid partner leakage.
4. Add exact per-ping zone and sector/date/gear licence checks; compare to centroid approximation.
5. Stress-test reporting-rate shift by thinning source pings, then rebuilding features. Bay of Bengal has fewer and less frequent observations.
6. Evaluate out-of-fold confidence weighting for noisy labels, retaining ambiguous rare-class examples. Never discard labels based solely on an in-sample model.
7. Consider a second model family and calibrated probability blending, validated on fixed holdouts.
8. Use target unlabelled covariates for drift analysis and encounters first. Only add pseudo-labels if a held-out source experiment supports it; target confirmation bias is a risk.

Avoid chasing public leaderboard noise. Log every upload, artifact hash, validation result and public score. Make each upload answer a distinct experiment question. Preserve the best candidate for an eventual final restore if last-upload rules apply. Account for private class prevalence differences; macro-F1 rewards rare-class recall but uncontrolled class reweighting may create false positives.

## Constraints

Only supplied competition data. No external AIS or labelled data. No hand-labelling test tracks. No cross-team sharing. Private GitHub repository until organizers permit release.

## Evidence recorded so far

25,000 training ships, 15,000 test ships, 25,000 unlabelled target ships. 18 labels. The rarest training labels are identity_swap (78) and rescue_assist (97). Registry vessel types are mixed across labels. Source and target reporting intervals differ substantially. Source/target longitude and timestamps differ by construction.
