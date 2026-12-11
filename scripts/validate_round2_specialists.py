"""Test conditional transit, stationary and fishing models against v008."""
import argparse
import json
from pathlib import Path

from build_round2_candidate import (
    PROCESSED, RAW, REFERENCE, ROOT, STRESS_REFERENCE,
    decode, file_hash, join_complete, lgb, load_features, load_source, np, pd,
    prepare, sample_ids, strict_swaps, write_candidate,
)
from domain_adapt import compute_domain_features
from sklearn.metrics import f1_score
from validate_v2 import feature_table, pair_features

GROUPS = (
    ("cargo_transit", "tanker_transit", "sanctions_tanker", "gps_spoofing", "identity_swap"),
    ("at_anchor", "rendezvous_wait", "drifting_breakdown", "fuel_transfer", "rescue_assist"),
    ("trawling", "longlining", "purse_seining", "research_survey", "mpa_fishing",
     "unlicensed_fishing", "catch_transshipment", "going_dark"),
)
FRACTION = 0.5


def observation_and_event_features(frame, split):
    for suffix in ("silence_physics", "side_context_v2"):
        frame = join_complete(frame, pd.read_parquet(PROCESSED / f"{split}_{suffix}.parquet", use_threads=False))
    side = "train" if split == "train" else "target"
    for family in ("encounters_sync", "swaps"):
        frame = join_complete(frame, pd.read_parquet(PROCESSED / f"{family}_{side}.parquet", use_threads=False))
    return frame


def normalize(frame, reference=None):
    extra, _ = compute_domain_features(frame if reference is None else reference, RAW)
    return join_complete(frame, extra)


def mix(base_prob, specialists, eval_frame, fraction=FRACTION):
    prob = (1 - fraction) * base_prob
    for codes, model, features in specialists:
        local = model.predict_proba(eval_frame[features])
        prob[:, codes] += fraction * base_prob[:, codes].sum(axis=1, keepdims=True) * local
    return prob


def fit_specialists(train, labels, classes, base_columns, params):
    extra = [col for col in train if col.startswith(
        ("sil_", "kin_", "drift_", "geom_", "ctx2_", "senc_", "swap_", "dom_")
    )]
    features = list(dict.fromkeys([*base_columns, *extra]))
    experts = []
    for group in GROUPS:
        codes = np.flatnonzero(np.isin(classes, group))
        keep = np.isin(labels, codes)
        print(f"Specialist {group[0]}: {int(keep.sum()):,} ships, {len(features)} features", flush=True)
        model = lgb.LGBMClassifier(**params).fit(train.loc[keep, features], labels[keep])
        if not np.array_equal(model.classes_, codes):
            raise ValueError(f"Missing class in {group[0]} specialist")
        experts.append((codes, model, features))
    return experts


def evaluate(truth, base, expert, classes, mask):
    expected = np.arange(len(classes))
    scores = {}
    for name, prob in (("v008", base), ("specialists", expert)):
        pred = decode(prob, classes, mask)
        scores[name] = f1_score(truth, pred, labels=expected, average="macro", zero_division=0)
    scores["delta"] = scores["specialists"] - scores["v008"]
    return scores


def run(name, base_name, threads):
    output = ROOT / "reports/grouped" / name
    output.mkdir(exist_ok=False)
    ref = json.loads((REFERENCE / "summary.json").read_text())
    folds = pd.read_csv(REFERENCE / "fold_membership.csv", index_col="ship_id")
    base_cols = ref["splits"]["temporal"]["models"]["drop_reporting_only"]["features"]
    source, labels = load_source()
    source = observation_and_event_features(source, "train")
    classes = np.asarray(sorted(labels.unique()), dtype=str)
    if sorted(label for group in GROUPS for label in group) != list(classes):
        raise ValueError("The specialist groups must partition the competition labels")
    truth = pd.Series(pd.Categorical(labels, categories=classes).codes, index=labels.index)
    params = {**ref["params"], "n_estimators": 180, "learning_rate": 0.055, "num_leaves": 19,
              "min_child_samples": 30, "max_bin": 63, "force_col_wise": True, "n_jobs": threads}
    results = {}
    for split in ("geographic", "temporal"):
        train_ids = folds.index[folds[split].eq("train")]
        val_ids = folds.index[folds[split].eq("validation")]
        train_raw = normalize(source.loc[train_ids])
        validation_raw = normalize(source.loc[val_ids])
        train, val = prepare(train_raw, validation_raw, "invariant")
        experts = fit_specialists(train, truth.loc[train_ids].to_numpy(), classes, base_cols, params)
        with np.load(STRESS_REFERENCE / f"{split}_drop_reporting_only.npz", allow_pickle=False) as z:
            if (not np.array_equal(z["ids"], val_ids.to_numpy(dtype=str))
                    or not np.array_equal(z["classes"], classes)
                    or not np.array_equal(z["truth"], truth.loc[val_ids].to_numpy())):
                raise ValueError(f"Archived controls do not match the {split} panel")
            prob = mix(z["prob"], experts, val)
            mask = strict_swaps("train", val_ids)
            results[split] = evaluate(z["truth"], z["prob"], prob, classes, mask)
            fields = {"ids": z["ids"], "truth": z["truth"], "classes": classes, "prob": prob}
            if split == "temporal":
                cache = PROCESSED / "v2_stress65"
                thin, _, _ = feature_table(cache, val_ids, PROCESSED / "train_thin65_features.parquet")
                thin = join_complete(thin, pair_features(cache / "train_clean_pings.parquet", RAW / "vessels.csv", val_ids))
                _, shifted = prepare(train_raw, normalize(thin), "invariant")
                for col in val.select_dtypes(include="category"):
                    shifted[col] = shifted[col].cat.set_categories(val[col].cat.categories)
                stress_prob = mix(z["thinned_prob"], experts, shifted)
                stress_mask = thin.swap_reciprocal_dim_match.gt(0) & thin.swap_reciprocal_handoff_match.gt(0)
                results["thinned_temporal"] = evaluate(z["truth"], z["thinned_prob"], stress_prob, classes, stress_mask)
                fields["thinned_prob"] = stress_prob
            np.savez_compressed(output / f"{split}.npz", **fields)
        print(f"{split} {results[split]}", flush=True)

    deltas = [results[k]["delta"] for k in ("geographic", "temporal")]
    promote = min(deltas) >= -0.005 and np.mean(deltas) >= 0.005 and results["thinned_temporal"]["delta"] >= -0.003
    report = {"run": name, "baseline": base_name, "specialist_fraction": FRACTION,
              "groups": GROUPS, "params": params, "results": results, "promotion_check_passed": bool(promote),
              "artifact_sha256": {p.name: file_hash(p) for p in output.glob("*.npz")}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Specialist results {results}. Promote={promote}", flush=True)
    if not promote:
        return

    ids = sample_ids()
    test_base = load_features("test").loc[ids]
    test = observation_and_event_features(test_base, "test")
    target_reference = pd.concat([test_base, load_features("unlabelled")], verify_integrity=True)
    train, test = prepare(normalize(source), normalize(test, target_reference), "invariant")
    experts = fit_specialists(train, truth.to_numpy(), classes, base_cols, params)
    with np.load(ROOT / "models" / base_name / "predictions.npz", allow_pickle=False) as z:
        if not np.array_equal(z["ids"], ids.to_numpy(dtype=str)) or not np.array_equal(z["classes"], classes):
            raise ValueError("Base candidate predictions are misaligned")
        candidate = mix(z["prob"], experts, test)
    directory = write_candidate(name, ids, classes, candidate, strict_swaps("target", ids), report.copy())
    for codes, model, _ in experts:
        model.booster_.save_model(str(directory / f"expert_{classes[codes[0]]}.txt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--base-name", default="v008_reporting_swap")
    parser.add_argument("--threads", type=int, choices=range(1, 11), default=3)
    options = parser.parse_args()
    for value in (options.name, options.base_name):
        if not value.isascii() or not value.replace("_", "").replace("-", "").isalnum():
            parser.error("Run names may contain letters, numbers, underscores or dashes")
    run(options.name, options.base_name, options.threads)
