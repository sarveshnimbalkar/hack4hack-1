"""Test target-only pseudo-label adaptation without training on any test label."""
import argparse
import json
from pathlib import Path

from build_round2_candidate import (
    RAW, ROOT, decode, file_hash, lgb, load_features, load_source, np, pd, prepare, sample_ids,
    strict_swaps, write_candidate,
)
from refine_round2_decisions import macro_f1, normalized, pair_evidence
from sklearn.model_selection import GroupKFold
from stress_reporting import prediction_frame
from validate_motion_candidate import add_motion
from validate_pair_decoder import BASE, DEVELOPMENT, VERIFICATION, get_v010_view
from validate_round2_specialists import GROUPS, normalize, observation_and_event_features

BLEND = 0.55
MIN_PRECISION = 0.72


def confidence_thresholds(verification_roles, metadata, classes, vessel_type):
    excluded = verification_roles.index[verification_roles[["geographic", "temporal"]].eq("validation").any(axis=1)]
    labels, probabilities = [], []
    for split in ("geographic", "temporal"):
        ids, truth, order, prob = get_v010_view("development", split, metadata, vessel_type)
        if not np.array_equal(order, classes):
            raise ValueError("Class order differs in teacher development predictions")
        keep = ~pd.Index(ids).isin(excluded)
        labels.append(truth[keep])
        probabilities.append(prob[keep])
    truth = np.concatenate(labels)
    prob = np.concatenate(probabilities)
    pred = prob.argmax(axis=1)
    confident = prob.max(axis=1)
    records = {}
    for index, label in enumerate(classes):
        for cutoff in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
            mask = (pred == index) & (confident >= cutoff)
            support = int(mask.sum())
            if support >= 25:
                precision = float(np.mean(truth[mask] == index))
                if precision >= MIN_PRECISION:
                    records[label] = {"cutoff": cutoff, "support": support, "precision": precision}
                    break
    return records


def pseudo_mask(prob, classes, thresholds, agreement=None):
    target = prob.argmax(axis=1)
    confidence = prob.max(axis=1)
    cutoff = np.asarray([thresholds.get(label, {}).get("cutoff", 2.0) for label in classes])
    selected = confidence >= cutoff[target]
    if agreement is not None:
        selected &= target == agreement.argmax(axis=1)
    return selected, target, confidence


def fit_student(train_clean, pseudo_frame, train_labels, pseudo_prob, classes, thresholds,
                validation, columns, threads, agreement=None):
    selected, target, confidence = pseudo_mask(pseudo_prob, classes, thresholds, agreement)
    if selected.sum() < 25:
        raise ValueError("Too few development-tested pseudo-labels to fit the student")
    mixed = pd.concat([train_clean, pseudo_frame.loc[selected]], ignore_index=True)
    features, val = prepare(mixed, validation.reset_index(drop=True), "invariant")
    y = np.r_[train_labels, target[selected]]
    real_counts = np.bincount(train_labels, minlength=len(classes))
    # Retain source class balancing without letting pseudo-label frequencies set the weights.
    real_weight = len(train_labels) / (len(classes) * real_counts)
    weights = np.r_[real_weight[train_labels], confidence[selected] * 0.45 * real_weight[target[selected]]]
    model = lgb.LGBMClassifier(
        n_estimators=275, learning_rate=0.05, num_leaves=23, min_child_samples=40,
        colsample_bytree=0.85, subsample=0.85, subsample_freq=1, reg_lambda=7, reg_alpha=0.35,
        max_bin=95, force_col_wise=True, n_jobs=threads, verbosity=-1, random_state=42,
    ).fit(features[columns], y, sample_weight=weights)
    if not np.array_equal(model.classes_, np.arange(len(classes))):
        raise ValueError("Student class order differs from the teacher")
    return model, model.predict_proba(val[columns]), dict(zip(
        classes, np.bincount(target[selected], minlength=len(classes)).tolist()
    ))


def saved_prob(model_dir, filename, frame):
    model = lgb.Booster(model_file=str(model_dir / filename))
    cols = model.feature_name()
    return model.predict(prediction_frame(frame[cols], model), num_threads=3, validate_features=True)


def target_teacher(source, target_base, metadata, classes, vessel_type):
    ids = sample_ids()
    richer = pd.concat([
        observation_and_event_features(target_base.loc[ids], "test"),
        observation_and_event_features(target_base.drop(ids), "unlabelled"),
    ], verify_integrity=True)
    src = observation_and_event_features(source, "train")
    _, basic = prepare(source, target_base, "invariant")
    reference = ROOT / "models/v008_reporting_swap"
    base = saved_prob(reference, "booster.txt", basic)
    _, rich = prepare(normalize(src), normalize(richer, target_base), "invariant")
    base = pd.DataFrame(base, index=basic.index).loc[rich.index].to_numpy()
    prob = base * 0.5
    model_dir = ROOT / "models/v010_verified_decoder"
    for names in GROUPS:
        codes = np.flatnonzero(np.isin(classes, names))
        local = saved_prob(model_dir, f"expert_{classes[codes[0]]}.txt", rich)
        prob[:, codes] += 0.5 * base[:, codes].sum(axis=1, keepdims=True) * local
    pair = pair_evidence("target", rich.index, classes, vessel_type)
    calibrated = normalized(prob * pair * np.asarray(metadata["specialist_bias"]))
    with np.load(model_dir / "predictions.npz", allow_pickle=False) as archive:
        if (not np.array_equal(archive["ids"], ids.to_numpy(dtype=str))
                or not np.allclose(calibrated[:len(ids)], archive["prob"], atol=1e-8, rtol=1e-7)):
            raise ValueError("Reconstructed teacher did not reproduce the saved v010 test probabilities")
    return pd.DataFrame(calibrated, index=rich.index), pd.DataFrame(base, index=rich.index)


def run(name, threads):
    output = ROOT / "reports/grouped" / name
    output.mkdir(exist_ok=False)
    metadata = json.loads((BASE / "summary.json").read_text())
    ref = json.loads((DEVELOPMENT / "summary.json").read_text())
    roles = pd.read_csv(VERIFICATION / "fold_membership.csv", index_col="ship_id")
    vessel_type = pd.read_csv(RAW / "vessels.csv", index_col="ship_id").vessel_type
    source_base, labels = load_source()
    source = add_motion(source_base, "train")
    classes = np.asarray(sorted(labels.unique()), dtype=str)
    true_labels = pd.Series(pd.Categorical(labels, categories=classes).codes, index=labels.index)
    thresholds = confidence_thresholds(roles, metadata, classes, vessel_type)
    print(f"Development-tested pseudo-label cutoffs: {thresholds}", flush=True)
    if not thresholds:
        raise ValueError("No source-tested confidence thresholds were eligible")
    columns = ref["splits"]["temporal"]["models"]["drop_reporting_only"]["features"] + [
        col for col in normalize(source.iloc[:50]) if col.startswith(("motion_", "dom_"))
    ]
    scores = {}
    for split in ("geographic", "temporal"):
        ids, truth, order, baseline = get_v010_view("verification", split, metadata, vessel_type)
        val_ids = roles.index[roles[split].eq("validation")]
        if not np.array_equal(ids, val_ids.to_numpy(dtype=str)) or not np.array_equal(order, classes):
            raise ValueError(f"v010 prediction ordering differs for {split}")
        train_ids = roles.index[roles[split].eq("train")]
        train = normalize(source.loc[train_ids])
        validation = normalize(source.loc[val_ids])
        student = np.empty_like(baseline)
        counts = []
        for part, held in GroupKFold(n_splits=2).split(validation, groups=roles.loc[val_ids, "encounter_group"]):
            _, student[held], included = fit_student(
                train, validation.iloc[part], true_labels.loc[train_ids].to_numpy(), baseline[part],
                classes, thresholds, validation.iloc[held], columns, threads,
            )
            counts.append(included)
        probability = (1 - BLEND) * baseline + BLEND * normalized(student * np.asarray(metadata["base_bias"]))
        swaps = strict_swaps("train", val_ids)
        base_score = macro_f1(truth, decode(baseline, classes, swaps), len(classes))
        adapted = macro_f1(truth, decode(probability, classes, swaps), len(classes))
        scores[split] = {"v010": base_score, "adapted": adapted, "gain": adapted - base_score,
                         "counts": counts}
        np.savez_compressed(output / f"{split}.npz", ids=ids, truth=truth, classes=classes, v010=baseline,
                            adapted=probability, swap_mask=swaps.to_numpy())
        print(f"{split}: v010={base_score:.5f}, adapted={adapted:.5f}", flush=True)
    gains = [value["gain"] for value in scores.values()]
    promote = min(gains) >= -0.004 and np.mean(gains) >= 0.008
    report = {"run": name, "baseline": BASE.name, "scores": scores, "thresholds": thresholds, "features": columns,
              "promotion_check_passed": bool(promote), "blend_fraction": BLEND,
              "artifact_sha256": {p.name: file_hash(p) for p in output.glob("*.npz")}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Promote target-adapted candidate: {promote}", flush=True)
    if not promote:
        return

    ids = sample_ids()
    test_base = load_features("test").loc[ids]
    unlab_base = load_features("unlabelled")
    target_base = pd.concat([test_base, unlab_base], verify_integrity=True)
    teacher, agreement = target_teacher(source_base, target_base, metadata, classes, vessel_type)
    pseudo = normalize(add_motion(unlab_base, "unlabelled"), target_base)
    evaluation = normalize(add_motion(test_base, "test"), target_base)
    model, student, counts = fit_student(
        normalize(source), pseudo, true_labels.loc[source.index].to_numpy(),
        teacher.loc[unlab_base.index].to_numpy(), classes, thresholds, evaluation, columns, threads,
        agreement.loc[unlab_base.index].to_numpy(),
    )
    probability = (1 - BLEND) * teacher.loc[ids].to_numpy() + BLEND * normalized(student * np.asarray(metadata["base_bias"]))
    report["actual_target_pseudo_counts"] = counts
    model_dir = write_candidate(name, ids, classes, probability, strict_swaps("target", ids), report)
    model.booster_.save_model(str(model_dir / "adapted_lightgbm.txt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 11), default=3)
    args = parser.parse_args()
    if not args.name.isascii() or not args.name.replace("_", "").replace("-", "").isalnum():
        parser.error("Use letters, numbers, underscores or dashes in the name")
    run(args.name, args.threads)
