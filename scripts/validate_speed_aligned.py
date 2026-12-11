"""Replace absolute regional pace with within-cohort motion and silence measures."""
import argparse
import json

from build_round2_candidate import (
    RAW, REFERENCE, ROOT, decode, file_hash, load_features, load_source, np, pd,
    sample_ids, strict_swaps, write_candidate,
)
from refine_round2_decisions import macro_f1, normalized
from validate_motion_candidate import add_motion, fit, load_thin, thinned_view
from validate_pair_decoder import BASE, DEVELOPMENT, VERIFICATION, get_v010_view

PACE_COLUMNS = ("sog_mean", "sog_q10", "sog_q25", "sog_q50", "sog_q75", "sog_q90", "sog_q99", "sog_std",
                "implied_speed_q10", "implied_speed_q50", "implied_speed_q90", "speed_discrepancy")
BLEND = 0.65


def align(frame, cohort=None):
    """Express pace and the longest gaps relative to vessels in the current domain."""
    peers = frame if cohort is None else cohort
    typical = peers.loc[peers.sog_q50.ge(2)].groupby("registry_vessel_type", observed=True).sog_q50
    type_speed = typical.median().loc[typical.size().ge(30)]
    fallback = peers.loc[peers.sog_q50.ge(2), "sog_q50"].median()
    pace = frame.registry_vessel_type.astype(object).map(type_speed).fillna(fallback).clip(lower=1)
    aligned = frame.copy()
    for column in PACE_COLUMNS:
        aligned[f"aligned_{column}"] = frame[column] / pace
    for column in ("gap_ratio", "dt_max", "dt_q50", "dt_q90"):
        logged = np.log1p(peers[column].clip(lower=0))
        center = logged.groupby(peers.registry_vessel_type, observed=True).median()
        expected = frame.registry_vessel_type.astype(object).map(center).fillna(logged.median())
        aligned[f"aligned_{column}"] = np.log1p(frame[column].clip(lower=0)) - expected
    aligned["aligned_gap_over_6h"] = frame.dt_max.ge(21600).astype(float)
    return aligned


def score(name, output, ids, truth, classes, baseline, alternative, swap_mask, bias):
    prob = (1 - BLEND) * baseline + BLEND * normalized(alternative * bias)
    control = macro_f1(truth, decode(baseline, classes, swap_mask), len(classes))
    candidate = macro_f1(truth, decode(prob, classes, swap_mask), len(classes))
    np.savez_compressed(output / f"{name}.npz", ids=ids.to_numpy(dtype=str), truth=truth, classes=classes,
                        v010=baseline, speed_aligned=prob, swap_mask=np.asarray(swap_mask))
    print(f"{name}: v010={control:.5f}, aligned={candidate:.5f}, gain={candidate-control:+.5f}", flush=True)
    return {"v010": control, "speed_aligned": candidate, "gain": candidate - control}


def run(name, threads):
    output = ROOT / "reports/grouped" / name
    output.mkdir(exist_ok=False)
    metadata = json.loads((BASE / "summary.json").read_text())
    bias = np.asarray(metadata["base_bias"])
    reference = json.loads((REFERENCE / "summary.json").read_text())
    source, labels = load_source()
    source = add_motion(source, "train")
    thinned = load_thin(source.index)
    classes = np.asarray(sorted(labels.unique()), dtype=str)
    y = pd.Series(pd.Categorical(labels, categories=classes).codes, index=labels.index)
    vessel_type = pd.read_csv(RAW / "vessels.csv", index_col="ship_id").vessel_type
    base_cols = reference["splits"]["temporal"]["models"]["drop_reporting_only"]["features"]
    drop_prefix = ("sog_", "implied_speed_", "implied_gt_", "speed_lt_")
    drop = {"path_km", "displacement_km", "speed_discrepancy", "gap_ratio"}
    columns = [col for col in base_cols if col not in drop and not col.startswith(drop_prefix)]
    columns += [col for col in align(source.iloc[:1000]) if col.startswith(("aligned_", "motion_"))]
    results = {}
    for panel, split, path in (
        ("development", "temporal", DEVELOPMENT),
        ("verification", "geographic", VERIFICATION),
        ("verification", "temporal", VERIFICATION),
    ):
        roles = pd.read_csv(path / "fold_membership.csv", index_col="ship_id")
        raw_ids, truth, order, baseline = get_v010_view(panel, split, metadata, vessel_type)
        val_ids = roles.index[roles[split].eq("validation")]
        if not np.array_equal(raw_ids, val_ids.to_numpy(dtype=str)) or not np.array_equal(order, classes):
            raise ValueError("Reference ship or label order differs")
        train_ids = roles.index[roles[split].eq("train")]
        stress = panel == "development"
        view = thinned if stress else source
        if stress:
            baseline, swaps = thinned_view(val_ids, classes, metadata, vessel_type)
        else:
            swaps = strict_swaps("train", val_ids)
        _, predicted = fit(
            "lightgbm", align(source.loc[train_ids]), align(thinned.loc[train_ids]),
            y.loc[train_ids].to_numpy(), [align(view.loc[val_ids])], columns, classes, threads,
            normalize_training=False,
        )
        key = "development_thinned" if stress else f"verification_{split}"
        results[key] = score(key, output, val_ids, truth, classes, baseline, predicted[0], swaps, bias)
    gains = [result["gain"] for key, result in results.items() if key.startswith("verification")]
    promote = min(gains) >= -0.004 and np.mean(gains) >= 0.008 and results["development_thinned"]["gain"] >= 0
    report = {"run": name, "baseline": BASE.name, "columns": columns, "blend_fraction": BLEND,
              "results": results, "promotion_check_passed": bool(promote),
              "artifact_sha256": {p.name: file_hash(p) for p in output.glob("*.npz")}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Promote aligned model: {promote}", flush=True)
    if not promote:
        return

    ids = sample_ids()
    test = add_motion(load_features("test").loc[ids], "test")
    peers = pd.concat([test, add_motion(load_features("unlabelled"), "unlabelled")], verify_integrity=True)
    model, predicted = fit(
        "lightgbm", align(source), align(thinned), y.loc[source.index].to_numpy(), [align(test, peers)],
        columns, classes, threads, normalize_training=False,
    )
    with np.load(ROOT / "models/v010_verified_decoder/predictions.npz", allow_pickle=False) as archive:
        if not np.array_equal(ids.to_numpy(dtype=str), archive["ids"]) or not np.array_equal(classes, archive["classes"]):
            raise ValueError("v010 prediction order differs for the full test set")
        blended = (1 - BLEND) * archive["prob"] + BLEND * normalized(predicted[0] * bias)
    folder = write_candidate(name, ids, classes, blended, strict_swaps("target", ids), report)
    model.booster_.save_model(str(folder / "speed_aligned.txt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--threads", choices=range(1, 11), type=int, default=3)
    args = parser.parse_args()
    if not args.name.isascii() or not args.name.replace("_", "").replace("-", "").isalnum():
        parser.error("Use letters, numbers, underscores or dashes in the name")
    run(args.name, args.threads)
