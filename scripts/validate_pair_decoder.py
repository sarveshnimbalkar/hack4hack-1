"""Evaluate a joint pair decoder against the saved v010 vessel predictions."""
import argparse
import json

from build_round2_candidate import (
    PROCESSED, RAW, ROOT, STRESS_REFERENCE, decode, file_hash, lgb, np, pd,
    sample_ids, strict_swaps, write_candidate,
)
from refine_round2_decisions import macro_f1, normalized, pair_evidence

EVENTS = ("none", "catch_transshipment", "fuel_transfer", "rescue_assist")
BASE = ROOT / "reports/grouped/v010_verified_decoder"
DEVELOPMENT = ROOT / "reports/grouped/v006_blind_feature_audit"
VERIFICATION = ROOT / "reports/grouped/v005_grouped_reporting"
SPECIALISTS = ROOT / "reports/grouped/v009_conditional_specialists"
THRESHOLDS = (0.55, 0.72)


def within(edges, ids):
    return edges.loc[edges.ship_a.isin(ids) & edges.ship_b.isin(ids)].reset_index(drop=True)


def pair_classes(edges, labels):
    left = edges.ship_a.map(labels)
    right = edges.ship_b.map(labels)
    target = np.zeros(len(edges), dtype=int)
    for code, name in enumerate(EVENTS[1:], start=1):
        target[left.eq(name) & right.eq(name)] = code
    return target


def fit_edge_model(edges, labels, threads):
    target = pair_classes(edges, labels)
    params = dict(
        n_estimators=125, learning_rate=0.045, num_leaves=12, min_child_samples=12,
        reg_lambda=5, max_bin=63, colsample_bytree=0.85, verbosity=-1,
        random_state=42, force_col_wise=True, n_jobs=threads,
    )
    model = lgb.LGBMClassifier(**params).fit(edges.drop(columns=["ship_a", "ship_b"]), target)
    if not np.array_equal(model.classes_, np.arange(len(EVENTS))):
        raise ValueError("Edge training partition is missing a paired behaviour")
    return model


def scored_edges(model, edges):
    prob = model.predict_proba(edges.drop(columns=["ship_a", "ship_b"]))
    top = prob[:, 1:].argmax(axis=1) + 1
    result = edges[["ship_a", "ship_b"]].copy()
    result["event"] = np.asarray(EVENTS)[top]
    result["confidence"] = prob[np.arange(len(top)), top]
    return result


def decode_pairs(base, ids, classes, edges, threshold):
    """Use one confident partner per vessel, with competition across its edges."""
    result = base.copy()
    selected = set()
    class_index = {label: i for i, label in enumerate(classes)}
    positions = {ship: i for i, ship in enumerate(ids)}
    matched_pairs = 0
    chosen = edges.loc[edges.confidence.ge(threshold)].sort_values(
        ["confidence", "ship_a", "ship_b"], ascending=[False, True, True], kind="stable",
    )
    for ship_a, ship_b, event, confidence in chosen.itertuples(index=False, name=None):
        if ship_a in selected or ship_b in selected:
            continue
        selected.update((ship_a, ship_b))
        matched_pairs += 1
        influence = 0.65 * confidence
        for ship in (ship_a, ship_b):
            position = positions.get(ship)
            if position is not None:
                result[position] *= 1 - influence
                result[position, class_index[event]] += influence
    return result, matched_pairs, len(selected.intersection(positions))


def get_v010_view(panel, split, metadata, vessel_type):
    if panel == "verification":
        with np.load(BASE / f"{split}.npz", allow_pickle=False) as archive:
            return tuple(archive[key] for key in ("ids", "truth", "classes", metadata["selected"]))
    with np.load(SPECIALISTS / f"{split}.npz", allow_pickle=False) as expert:
        with np.load(STRESS_REFERENCE / f"{split}_drop_reporting_only.npz", allow_pickle=False) as core:
            if not np.array_equal(expert["ids"], core["ids"]):
                raise ValueError("Expert and control ships differ")
            ids, labels, classes = (core[key] for key in ("ids", "truth", "classes"))
            pair = pair_evidence("train", pd.Index(ids, name="ship_id"), classes, vessel_type)
            prob = normalized(expert["prob"] * pair * np.asarray(metadata["specialist_bias"]))
            return ids, labels, classes, prob


def benchmark(edges, labels, metadata, threads):
    vessel_type = pd.read_csv(RAW / "vessels.csv", index_col="ship_id").vessel_type
    verify_roles = pd.read_csv(VERIFICATION / "fold_membership.csv", index_col="ship_id")
    excluded = verify_roles.index[verify_roles[["geographic", "temporal"]].eq("validation").any(axis=1)]
    panels = {}
    records = {}
    for panel, path in (("development", DEVELOPMENT), ("verification", VERIFICATION)):
        roles = pd.read_csv(path / "fold_membership.csv", index_col="ship_id")
        for split in ("geographic", "temporal"):
            name = f"{panel}_{split}"
            ids, truth, classes, base = get_v010_view(panel, split, metadata, vessel_type)
            expected = roles.index[roles[split].eq("validation")].to_numpy(dtype=str)
            if not np.array_equal(ids, expected):
                raise ValueError(f"Ship-level archive is misaligned for {name}")
            if panel == "development":
                keep = ~pd.Index(ids).isin(excluded)
                ids, truth, base = ids[keep], truth[keep], base[keep]
            swaps = strict_swaps("train", pd.Index(ids, name="ship_id"))
            fit = within(edges, roles.index[roles[split].eq("train")])
            valid = within(edges, ids)
            model = fit_edge_model(fit, labels, threads)
            scores = scored_edges(model, valid)
            score = macro_f1(truth, decode(base, classes, swaps), len(classes))
            metrics = {"v010": score, "fit_pairs": len(fit), "validation_pairs": len(valid)}
            arrays = {"ids": ids, "truth": truth, "classes": classes, "v010": base,
                      "swap_mask": swaps.to_numpy()}
            for threshold in THRESHOLDS:
                tuned, pair_count, ships = decode_pairs(base, ids, classes, scores, threshold)
                key = f"pair_{threshold}"
                metrics[key] = {
                    "macro_f1": macro_f1(truth, decode(tuned, classes, swaps), len(classes)),
                    "matched_pairs": pair_count, "ships_with_evidence": ships,
                }
                arrays[key] = tuned
            panels[name], records[name] = metrics, arrays
            print(f"{name}: {metrics}", flush=True)
    return panels, records


def choose_threshold(panels):
    def gains(key, panel):
        return [result[key]["macro_f1"] - result["v010"]
                for name, result in panels.items() if name.startswith(panel)]
    selected = max(THRESHOLDS, key=lambda threshold: np.mean(gains(f"pair_{threshold}", "development")))
    verification = gains(f"pair_{selected}", "verification")
    if min(verification) < -0.004 or np.mean(verification) < 0.003:
        return None
    return selected


def run(name, threads, publish):
    source_edges = PROCESSED / "pair_events_train.parquet"
    target_edges = PROCESSED / "pair_events_target.parquet"
    output = ROOT / "reports/grouped" / name
    output.mkdir(exist_ok=False)
    metadata = json.loads((BASE / "summary.json").read_text())
    if metadata["selected"] != "calibrated_specialists":
        raise ValueError("The current decoder requires the calibrated v010 specialist baseline")
    labels = pd.read_csv(RAW / "train_labels.csv", index_col="ship_id").label
    edges = pd.read_parquet(source_edges, use_threads=False)
    if edges.duplicated(["ship_a", "ship_b"]).any():
        raise ValueError("Pair feature cache contains repeated ship pairs")
    panels, records = benchmark(edges, labels, metadata, threads)
    for panel, values in records.items():
        np.savez_compressed(output / f"{panel}.npz", **values)
    selected = choose_threshold(panels)
    report = {
        "run": name, "baseline": BASE.name, "pairs": len(edges),
        "source_pairs_with_both_labels": dict(zip(EVENTS, np.bincount(pair_classes(edges, labels), minlength=4).tolist())),
        "selected_threshold": selected, "panels": panels,
        "input_sha256": {str(path.relative_to(ROOT)): file_hash(path) for path in (source_edges, BASE / "summary.json")},
        "artifact_sha256": {path.name: file_hash(path) for path in output.glob("*.npz")},
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Selected pair threshold: {selected}", flush=True)
    if selected is None or not publish:
        return
    ids = sample_ids()
    with np.load(ROOT / "models/v010_verified_decoder/predictions.npz", allow_pickle=False) as z:
        if not np.array_equal(z["ids"], ids.to_numpy(dtype=str)):
            raise ValueError("Base prediction file does not match the official sample")
        base, classes = z["prob"], z["classes"]
    predicted = scored_edges(fit_edge_model(edges, labels, threads),
                             pd.read_parquet(target_edges, use_threads=False))
    adjusted, pairs, test_ships = decode_pairs(base.copy(), ids, classes, predicted, selected)
    report.update(target_matched_pairs=pairs, target_test_ships_with_evidence=test_ships,
                  target_pair_cache_sha256=file_hash(target_edges))
    write_candidate(name, ids, classes, adjusted, strict_swaps("target", ids), report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--candidate", action="store_true", help="Write a local CSV only if the evidence passes validation")
    args = parser.parse_args()
    if not args.name.isascii() or not args.name.replace("_", "").replace("-", "").isalnum():
        parser.error("Use letters, digits, underscores or dashes in the name")
    run(args.name, args.threads, args.candidate)
