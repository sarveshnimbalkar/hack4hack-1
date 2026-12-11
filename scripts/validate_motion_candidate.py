"""Test a materially different Round 2 model before exporting another candidate."""
import argparse
import json
from time import perf_counter

from build_round2_candidate import (
    PROCESSED, RAW, REFERENCE, ROOT, decode, file_hash, join_complete, lgb,
    load_features, load_source, np, pd, prepare, sample_ids, strict_swaps, write_candidate,
)
from catboost import CatBoostClassifier
from refine_round2_decisions import normalized, pair_evidence
from validate_pair_decoder import BASE, DEVELOPMENT, VERIFICATION, get_v010_view, macro_f1
from validate_round2_specialists import normalize
from validate_v2 import pair_features

STRESS = PROCESSED / "v2_stress65"
SPECIALIST_RUN = ROOT / "reports/grouped/v009_conditional_specialists"
FRACTION = 0.55
KINDS = ("lightgbm", "catboost", "ensemble")


def add_motion(frame, split):
    motion = pd.read_parquet(PROCESSED / f"{split}_motion_windows.parquet", use_threads=False)
    return join_complete(frame, motion)


def add_claims(frame, split):
    return join_complete(frame, pd.read_parquet(PROCESSED / f"{split}_ais_claims.parquet", use_threads=False))


def load_thin(ids):
    frame = pd.read_parquet(PROCESSED / "train_thin65_features.parquet", use_threads=False).loc[ids]
    context = pd.read_parquet(PROCESSED / "train_thin65_context.parquet", use_threads=False)
    legacy = pd.read_parquet(STRESS / "encounters_train.parquet", use_threads=False)
    frame = join_complete(join_complete(frame, context.add_prefix("exact_")), legacy)
    if not frame.n_msgs.eq(frame.exact_ctx_n_pings).all():
        raise ValueError("The fully rebuilt thinned views disagree on ping counts")
    return add_motion(frame, "thin65")


def fit(kind, clean, thin, y, evaluations, columns, classes, threads, *, normalize_training=True, seed=42):
    first = normalize(clean) if normalize_training else clean
    second = normalize(thin) if normalize_training else thin
    train = pd.concat([first, second], ignore_index=True)
    val = pd.concat(evaluations, ignore_index=True)
    train, val = prepare(train, val, "invariant")
    labels = np.tile(y, 2)
    weights = np.repeat([0.65, 0.35], len(y))
    start = perf_counter()
    if kind == "lightgbm":
        model = lgb.LGBMClassifier(
            n_estimators=260, learning_rate=0.055, num_leaves=23, min_child_samples=45,
            reg_lambda=7, reg_alpha=0.35, colsample_bytree=0.85, subsample=0.85, subsample_freq=1,
            max_bin=95, force_col_wise=True, class_weight="balanced", random_state=seed,
            n_jobs=threads, verbosity=-1,
        )
        model.fit(train[columns], labels, sample_weight=weights)
    else:
        categorical = [c for c in columns if isinstance(train[c].dtype, pd.CategoricalDtype)]
        class_weights = len(y) / (len(classes) * np.bincount(y, minlength=len(classes)))
        model = CatBoostClassifier(
            iterations=210, depth=5, learning_rate=0.07, loss_function="MultiClass",
            l2_leaf_reg=8, random_seed=seed, thread_count=threads, allow_writing_files=False,
            border_count=64, class_weights=class_weights.tolist(), cat_features=categorical,
            verbose=False,
        )
        model.fit(train[columns], labels, sample_weight=weights)
    if not np.array_equal(model.classes_, np.arange(len(classes))):
        raise ValueError("The model class order differs from the archived baseline")
    predicted = model.predict_proba(val[columns])
    bounds = np.cumsum([len(frame) for frame in evaluations])[:-1]
    print(f"{kind} fit {len(train):,} clean and thinned rows in {perf_counter() - start:.1f}s", flush=True)
    return model, np.split(predicted, bounds)


def local_view(panel, split, metadata, vessel_type, roles):
    ids, truth, classes, baseline = get_v010_view(panel, split, metadata, vessel_type)
    expected = roles.index[roles[split].eq("validation")].to_numpy(dtype=str)
    if not np.array_equal(ids, expected):
        raise ValueError("Baseline probabilities do not match the saved split")
    ids = pd.Index(ids, name="ship_id")
    return ids, truth, classes, baseline, strict_swaps("train", ids)


def thinned_view(ids, classes, metadata, vessel_type):
    pairs = pair_features(STRESS / "train_clean_pings.parquet", RAW / "vessels.csv", ids)
    with np.load(SPECIALIST_RUN / "temporal.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["ids"], ids.to_numpy(dtype=str)):
            raise ValueError("Thinned reference predictions differ in ship IDs")
        pair = pair_evidence("train", ids, classes, vessel_type, surroundings=pairs)
        probs = normalized(archive["thinned_prob"] * pair * np.asarray(metadata["specialist_bias"]))
    swaps = pairs.swap_reciprocal_dim_match.gt(0) & pairs.swap_reciprocal_handoff_match.gt(0)
    return probs, swaps


def evaluate(key, output, ids, truth, classes, base, swaps, predictions, excluded, bias):
    keep = ~ids.isin(excluded)
    if not keep.any():
        raise ValueError("No independent development ships remain")
    known = truth[keep]
    scores = {"v010": macro_f1(known, decode(base[keep], classes, swaps.loc[ids[keep]]), len(classes))}
    arrays = {"ids": ids[keep].to_numpy(dtype=str), "truth": known, "classes": classes,
              "v010": base[keep], "swap_mask": swaps.loc[ids[keep]].to_numpy()}
    for name, prob in predictions.items():
        p = (1 - FRACTION) * base + FRACTION * normalized(prob * bias)
        scores[name] = macro_f1(known, decode(p[keep], classes, swaps.loc[ids[keep]]), len(classes))
        arrays[name] = p[keep]
    np.savez_compressed(output / f"{key}.npz", **arrays)
    print(f"{key}: {scores}", flush=True)
    return scores


def run(name, threads, *, claims=False, learner=None):
    output = ROOT / "reports/grouped" / name
    output.mkdir(exist_ok=False)
    metadata = json.loads((BASE / "summary.json").read_text())
    bias = np.asarray(metadata["base_bias"])
    columns_ref = json.loads((REFERENCE / "summary.json").read_text())
    base_columns = columns_ref["splits"]["temporal"]["models"]["drop_reporting_only"]["features"]
    source, labels = load_source()
    source = add_motion(source, "train")
    thin = load_thin(source.index)
    if claims:
        source = add_claims(source, "train")
        thin = add_claims(thin, "thin65")
    probe = normalize(source.iloc[:50])
    prefixes = ("motion_", "dom_", "ais_claim_") if claims else ("motion_", "dom_")
    columns = base_columns + [col for col in probe if col.startswith(prefixes)]
    classes = np.asarray(sorted(labels.unique()), dtype=str)
    y = pd.Series(pd.Categorical(labels, categories=classes).codes, index=labels.index)
    vessel_type = pd.read_csv(RAW / "vessels.csv", index_col="ship_id").vessel_type
    verify = pd.read_csv(VERIFICATION / "fold_membership.csv", index_col="ship_id")
    dev = pd.read_csv(DEVELOPMENT / "fold_membership.csv", index_col="ship_id")
    excluded = verify.index[verify[["geographic", "temporal"]].eq("validation").any(axis=1)]
    panels = {}
    selected = None
    development_kinds = (learner,) if learner else KINDS[:2]
    for panel, roles in (("development", dev), ("verification", verify)):
        kinds = development_kinds if panel == "development" else KINDS[:2] if selected == "ensemble" else (selected,)
        for split in ("geographic", "temporal"):
            ids, truth, check_classes, baseline, swaps = local_view(panel, split, metadata, vessel_type, roles)
            if not np.array_equal(check_classes, classes):
                raise ValueError("Source and reference classes differ")
            train_ids = roles.index[roles[split].eq("train")]
            evaluations = [normalize(source.loc[ids])]
            stress = panel == "development" and split == "temporal"
            if stress:
                evaluations.append(normalize(thin.loc[ids]))
            predicted = {
                kind: fit(kind, source.loc[train_ids], thin.loc[train_ids], y.loc[train_ids].to_numpy(),
                          evaluations, columns, classes, threads)[1]
                for kind in kinds
            }
            if len(kinds) == 2:
                predicted["ensemble"] = [(a + b) / 2 for a, b in zip(*predicted.values())]
            never_score = excluded if panel == "development" else pd.Index([])
            key = f"{panel}_{split}"
            panels[key] = evaluate(key, output, ids, truth, classes, baseline, swaps,
                                   {model: p[0] for model, p in predicted.items()}, never_score, bias)
            if stress:
                thinned_base, thinned_swaps = thinned_view(ids, classes, metadata, vessel_type)
                panels["development_thinned"] = evaluate(
                    "development_thinned", output, ids, truth, classes, thinned_base, thinned_swaps,
                    {model: p[1] for model, p in predicted.items()}, excluded, bias,
                )
        if panel == "development":
            available = tuple(kind for kind in KINDS if all(kind in row for row in panels.values()))
            development = {kind: np.mean([row[kind] - row["v010"] for row in panels.values()]) for kind in available}
            selected = max(development, key=development.get)
            print(f"Development gains: {development}. Verifying {selected}", flush=True)
    gains = [row[selected] - row["v010"] for key, row in panels.items() if key.startswith("verification")]
    stress_gain = panels["development_thinned"][selected] - panels["development_thinned"]["v010"]
    promote = min(gains) >= -0.004 and np.mean(gains) >= 0.008 and stress_gain >= 0
    report = {
        "run": name, "baseline": BASE.name, "features": columns, "blend_fraction": FRACTION, "ais_claims": claims,
        "models": panels, "selected": selected, "promotion_check_passed": bool(promote),
        "training_weights": {"clean": 0.65, "thinned": 0.35},
        "limitations": ["Validation scores use source labels.", "The thinned panel is also a development panel."],
        "artifact_sha256": {p.name: file_hash(p) for p in output.glob("*.npz")},
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Selected {selected}, clean gains {gains}, stress gain {stress_gain:.5f}, promote={promote}", flush=True)
    if not promote:
        return

    ids = sample_ids()
    test = add_motion(load_features("test").loc[ids], "test")
    unlabelled = add_motion(load_features("unlabelled"), "unlabelled")
    if claims:
        test = add_claims(test, "test")
        unlabelled = add_claims(unlabelled, "unlabelled")
    target = pd.concat([test, unlabelled], verify_integrity=True)
    evaluations = [normalize(test, target)]
    kinds = KINDS[:2] if selected == "ensemble" else (selected,)
    models = {
        kind: fit(kind, source, thin, y.loc[source.index].to_numpy(), evaluations, columns, classes, threads)
        for kind in kinds
    }
    with np.load(ROOT / "models/v010_verified_decoder/predictions.npz", allow_pickle=False) as z:
        if not np.array_equal(ids.to_numpy(dtype=str), z["ids"]) or not np.array_equal(classes, z["classes"]):
            raise ValueError("v010 target probabilities do not match the official sample")
        scores = np.stack([val[0] for _, val in models.values()]).mean(axis=0)
        blended = (1 - FRACTION) * z["prob"] + FRACTION * normalized(scores * bias)
    output_model = write_candidate(name, ids, classes, blended, strict_swaps("target", ids), report.copy())
    for kind, (model, _) in models.items():
        if kind == "catboost":
            model.save_model(str(output_model / "catboost.cbm"))
        else:
            model.booster_.save_model(str(output_model / "lightgbm.txt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--claims", action="store_true", help="Include destination and AIS consistency features")
    parser.add_argument("--learner", choices=KINDS[:2], help="Benchmark only one learner")
    args = parser.parse_args()
    if not args.name.isascii() or not args.name.replace("_", "").replace("-", "").isalnum():
        parser.error("Use letters, digits, underscores or dashes in the name")
    run(args.name, args.threads, claims=args.claims, learner=args.learner)
