"""Select a constrained macro-F1 decoder on separately held-out source blocks."""
import argparse
import json
from pathlib import Path

from build_round2_candidate import (
    PROCESSED, RAW, REFERENCE, ROOT, STRESS_REFERENCE, decode, file_hash, lgb, load_features,
    load_source, np, pd, prepare, sample_ids, strict_swaps, write_candidate,
)
from validate_round2_specialists import (
    fit_specialists, mix, normalize, observation_and_event_features,
)

SPECIALIST_RUN = ROOT / "reports/grouped/v009_conditional_specialists"
CHECK_RUN = ROOT / "reports/grouped/v005_grouped_reporting"
NAMES = ("v008", "calibrated_v008", "specialists", "specialists_with_pair_evidence", "calibrated_specialists")


def macro_f1(truth, pred, n):
    actual = np.bincount(truth, minlength=n)
    predicted = np.bincount(pred, minlength=n)
    correct = truth == pred
    tp = np.bincount(truth[correct], minlength=n)
    total = actual + predicted
    return float(np.divide(2 * tp, total, out=np.zeros(n), where=total > 0).mean())


def pair_evidence(split, ids, classes, vessel_type, *, surroundings=None):
    if surroundings is None:
        side = "train" if split == "train" else "target"
        surroundings = pd.read_parquet(PROCESSED / f"encounters_sync_{side}.parquet", use_threads=False)
    surroundings = surroundings.loc[ids]
    own = vessel_type.loc[ids]
    dwell = surroundings.senc_best_contiguous_hours.ge(1) & surroundings.senc_pair_count_1km.gt(0)
    condition = {
        "fuel_transfer": dwell & (surroundings.senc_has_bunker_1km.gt(0) | own.eq("bunker")),
        "catch_transshipment": dwell & (surroundings.senc_has_reefer_1km.gt(0) | own.eq("reefer")),
        "rescue_assist": (dwell & own.eq("tug")) | (
            surroundings.senc_has_tug_3km.gt(0) & surroundings.senc_best_moving_matched_hours.ge(1)
        ),
    }
    weights = np.ones((len(ids), len(classes)))
    for label, mask in condition.items():
        weights[mask.to_numpy(), np.flatnonzero(classes == label).item()] = 2.25
    return weights


def normalized(prob):
    return prob / prob.sum(axis=1, keepdims=True)


def optimize_bias(panels, classes):
    """A small, regularized class-specific adjustment for balanced models."""
    weights = np.ones(len(classes))
    swap = np.flatnonzero(classes == "identity_swap").item()

    def objective(candidate):
        scores = [
            macro_f1(truth, decode(prob * candidate, classes, swaps), len(classes))
            for truth, prob, swaps in panels
        ]
        return np.mean(scores) - 0.02 * np.mean(np.log(candidate) ** 2)

    best = objective(weights)
    for _ in range(2):
        for col in range(len(classes)):
            if col == swap:
                continue
            for value in (0.78, 0.88, 1.0, 1.12, 1.28):
                proposal = weights.copy()
                proposal[col] = value
                score = objective(proposal)
                if score > best + 1e-7:
                    best = score
                    weights = proposal
    return weights


def development(excluded, classes, vessel_type):
    base, specialist = [], []
    for split in ("geographic", "temporal"):
        with np.load(STRESS_REFERENCE / f"{split}_drop_reporting_only.npz", allow_pickle=False) as core:
            with np.load(SPECIALIST_RUN / f"{split}.npz", allow_pickle=False) as expert:
                if not np.array_equal(core["ids"], expert["ids"]) or not np.array_equal(core["classes"], classes):
                    raise ValueError("Calibration archives use different ship IDs or classes")
                keep = ~pd.Index(core["ids"]).isin(excluded)
                ids = pd.Index(core["ids"][keep], name="ship_id")
                swaps = strict_swaps("train", ids)
                pair = pair_evidence("train", ids, classes, vessel_type)
                base.append((core["truth"][keep], core["prob"][keep], swaps))
                specialist.append((core["truth"][keep], expert["prob"][keep] * pair, swaps))
    return optimize_bias(base, classes), optimize_bias(specialist, classes), [len(panel[0]) for panel in base]


def proposals(base, expert, pair, base_bias, expert_bias):
    return {
        "v008": base,
        "calibrated_v008": normalized(base * base_bias),
        "specialists": expert,
        "specialists_with_pair_evidence": normalized(expert * pair),
        "calibrated_specialists": normalized(expert * pair * expert_bias),
    }


def run(name, threads):
    output = ROOT / "reports/grouped" / name
    output.mkdir(exist_ok=False)
    v006 = json.loads((REFERENCE / "summary.json").read_text())
    v009 = json.loads((SPECIALIST_RUN / "summary.json").read_text())
    v005 = json.loads((CHECK_RUN / "summary.json").read_text())
    fold_path = CHECK_RUN / "fold_membership.csv"
    if file_hash(fold_path) != v005["artifact_sha256"][fold_path.name]:
        raise ValueError("Verification holdout membership changed")
    check = pd.read_csv(fold_path, index_col="ship_id")
    excluded = check.index[check[["geographic", "temporal"]].eq("validation").any(axis=1)]
    vessel_type = pd.read_csv(RAW / "vessels.csv", index_col="ship_id").vessel_type
    source, labels = load_source()
    source = observation_and_event_features(source, "train")
    classes = np.asarray(sorted(labels.unique()), dtype=str)
    y = pd.Series(pd.Categorical(labels, categories=classes).codes, index=labels.index)
    base_bias, expert_bias, development_counts = development(excluded, classes, vessel_type)
    base_cols = v006["splits"]["temporal"]["models"]["drop_reporting_only"]["features"]
    base_params = {**v006["params"], "n_jobs": threads}
    expert_params = {**v009["params"], "n_jobs": threads}
    panels = {}
    for split in ("geographic", "temporal"):
        train_ids = check.index[check[split].eq("train")]
        val_ids = check.index[check[split].eq("validation")]
        train, val = prepare(normalize(source.loc[train_ids]), normalize(source.loc[val_ids]), "invariant")
        print(f"Verification fold {split}: fitting the frozen base", flush=True)
        model = lgb.LGBMClassifier(**base_params).fit(train[base_cols], y.loc[train_ids].to_numpy())
        if not np.array_equal(model.classes_, np.arange(len(classes))):
            raise ValueError(f"Baseline class order changed on {split}")
        base = model.predict_proba(val[base_cols])
        experts = fit_specialists(train, y.loc[train_ids].to_numpy(), classes, base_cols, expert_params)
        expert = mix(base, experts, val)
        pair = pair_evidence("train", val_ids, classes, vessel_type)
        swaps = strict_swaps("train", val_ids)
        candidates = proposals(base, expert, pair, base_bias, expert_bias)
        truth = y.loc[val_ids].to_numpy()
        panels[split] = {
            variant: macro_f1(truth, decode(prob, classes, swaps), len(classes))
            for variant, prob in candidates.items()
        }
        np.savez_compressed(output / f"{split}.npz", ids=val_ids.to_numpy(dtype=str), truth=truth,
                            classes=classes, swap_mask=np.asarray(swaps), **candidates)
        print(f"{split}: {panels[split]}", flush=True)

    deltas = {variant: [panel[variant] - panel["v008"] for panel in panels.values()] for variant in NAMES}
    eligible = [variant for variant, gain in deltas.items() if min(gain) >= -0.006 and np.mean(gain) >= 0.004]
    selected = max(eligible, key=lambda variant: np.mean(deltas[variant]), default="v008")
    report = {
        "run": name, "development_ships_per_panel": development_counts, "pair_multiplier": 2.25,
        "verification": panels, "selected": selected, "minimum_required_mean_gain": 0.004,
        "maximum_panel_loss": 0.006, "classes": list(classes), "base_bias": base_bias.tolist(),
        "specialist_bias": expert_bias.tolist(),
        "artifact_sha256": {p.name: file_hash(p) for p in output.glob("*.npz")},
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Selected {selected}", flush=True)
    if selected == "v008":
        return

    ids = sample_ids()
    with np.load(ROOT / "models/v008_reporting_swap/predictions.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["ids"], ids.to_numpy(dtype=str)) or not np.array_equal(archive["classes"], classes):
            raise ValueError("Base candidate predictions do not match the official sample or class order")
        baseline = archive["prob"]
    if selected == "calibrated_v008":
        adjusted = normalized(baseline * base_bias)
        experts = []
    else:
        test_base = load_features("test").loc[ids]
        target_peers = pd.concat([test_base, load_features("unlabelled")], verify_integrity=True)
        test = normalize(observation_and_event_features(test_base, "test"), target_peers)
        train, test = prepare(normalize(source), test, "invariant")
        experts = fit_specialists(train, y.to_numpy(), classes, base_cols, expert_params)
        expert = mix(baseline, experts, test)
        pair = pair_evidence("target", ids, classes, vessel_type)
        adjusted = proposals(baseline, expert, pair, base_bias, expert_bias)[selected]
    model_dir = write_candidate(name, ids, classes, adjusted, strict_swaps("target", ids), report.copy())
    for codes, model, _ in experts:
        model.booster_.save_model(str(model_dir / f"expert_{classes[codes[0]]}.txt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 11), default=3)
    args = parser.parse_args()
    if not args.name.isascii() or not args.name.replace("_", "").replace("-", "").isalnum():
        parser.error("Run names may contain letters, numbers, dashes or underscores")
    run(args.name, args.threads)
