"""Keep motion-model contributions only for classes with development evidence."""
import argparse
import json
from pathlib import Path

from build_round2_candidate import ROOT, decode, file_hash, load_features, load_source, np, pd, sample_ids, strict_swaps, write_candidate
from refine_round2_decisions import macro_f1, normalized
from validate_motion_candidate import BASE, FRACTION, add_motion, fit, load_thin, normalize

MOTION_RUN = ROOT / "reports/grouped/v012_motion_cadence"
SPLITS = ("development_geographic", "development_temporal", "development_thinned",
          "verification_geographic", "verification_temporal")


def mix(base, motion, weights):
    return normalized(base + (motion - base) * weights)


def panels():
    data = {}
    for split in SPLITS:
        with np.load(MOTION_RUN / f"{split}.npz", allow_pickle=False) as archive:
            base = archive["v010"]
            motion = (archive["catboost"] - (1 - FRACTION) * base) / FRACTION
            if motion.min() < -1e-10 or not np.allclose(motion.sum(axis=1), 1):
                raise ValueError("Saved mixture does not reconstruct motion probabilities")
            data[split] = (
                archive["ids"], archive["truth"], archive["classes"], base,
                np.maximum(motion, 0), archive["swap_mask"],
            )
    return data


def score(panel, weights):
    _, truth, classes, base, motion, swap_mask = panel
    return macro_f1(truth, decode(mix(base, motion, weights), classes, swap_mask), len(classes))


def optimize(development):
    classes = development[0][2]
    weights = np.zeros(len(classes))
    fixed = np.flatnonzero(classes == "identity_swap").item()

    def objective(values):
        return np.mean([score(panel, values) for panel in development]) - 0.006 * np.mean(values ** 2)

    best = objective(weights)
    for _ in range(2):
        for col in range(len(classes)):
            if col == fixed:
                continue
            for value in (0, 0.2, 0.4, 0.6):
                candidate = weights.copy()
                candidate[col] = value
                gain = objective(candidate)
                if gain > best + 1e-7:
                    weights, best = candidate, gain
    return weights


def run(name, threads):
    output = ROOT / "reports/grouped" / name
    output.mkdir(exist_ok=False)
    data = panels()
    weights = optimize([panel for key, panel in data.items() if key.startswith("development")])
    scores = {}
    for key, panel in data.items():
        ids, truth, classes, base, motion, swaps = panel
        adjusted = mix(base, motion, weights)
        initial, revised = score(panel, np.zeros(len(classes))), score(panel, weights)
        scores[key] = {"v010": initial, "classwise_motion": revised, "gain": revised - initial}
        np.savez_compressed(output / f"{key}.npz", ids=ids, truth=truth, classes=classes,
                            v010=base, classwise_motion=adjusted, swap_mask=swaps)
        print(f"{key}: {scores[key]}", flush=True)
    gains = [row["gain"] for key, row in scores.items() if key.startswith("verification")]
    promote = min(gains) >= -0.004 and np.mean(gains) >= 0.008 and scores["development_thinned"]["gain"] >= 0
    report = {"run": name, "baseline": BASE.name, "motion_run": MOTION_RUN.name, "scores": scores,
              "adjustments": dict(zip(classes, weights.tolist())), "promotion_check_passed": bool(promote),
              "artifact_sha256": {p.name: file_hash(p) for p in output.glob("*.npz")}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Classwise motion gains {gains}, promote={promote}", flush=True)
    if promote:
        export_candidate(name, threads, report)


def export_candidate(name, threads, report):
    classes = np.asarray(list(report["adjustments"]), dtype=str)
    weights = np.asarray(list(report["adjustments"].values()))
    original = json.loads((MOTION_RUN / "summary.json").read_text())
    current = json.loads((BASE / "summary.json").read_text())
    source, y = load_source()
    ids = sample_ids()
    source = add_motion(source, "train")
    thin = load_thin(source.index)
    test = add_motion(load_features("test").loc[ids], "test")
    domain = pd.concat([test, add_motion(load_features("unlabelled"), "unlabelled")], verify_integrity=True)
    y_codes = pd.Categorical(y, categories=classes).codes
    model, predicted = fit("catboost", source, thin, y_codes, [normalize(test, domain)],
                           original["features"], classes, threads)
    smooth = normalized(predicted[0] * np.asarray(current["base_bias"]))
    with np.load(ROOT / "models/v010_verified_decoder/predictions.npz", allow_pickle=False) as z:
        if not np.array_equal(ids.to_numpy(dtype=str), z["ids"]) or not np.array_equal(classes, z["classes"]):
            raise ValueError("v010 test predictions have a different ID or class order")
        prob = mix(z["prob"], smooth, weights)
    folder = write_candidate(name, ids, classes, prob, strict_swaps("target", ids), report)
    model.save_model(str(folder / "classwise_motion.cbm"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--threads", choices=range(1, 11), type=int, default=3)
    parser.add_argument("--export-from", type=Path, help="Refit a frozen classwise experiment and export its CSV")
    args = parser.parse_args()
    if not args.name.isascii() or not args.name.replace("_", "").replace("-", "").isalnum():
        parser.error("Use letters, numbers, underscores or dashes in the name")
    if args.export_from:
        saved = json.loads((args.export_from / "summary.json").read_text())
        if saved["motion_run"] != MOTION_RUN.name or saved["baseline"] != BASE.name:
            raise ValueError("The experiment does not match the expected motion and baseline runs")
        for filename, digest in saved["artifact_sha256"].items():
            if file_hash(args.export_from / filename) != digest:
                raise ValueError(f"Saved experiment artifact changed: {filename}")
        if (ROOT / "submissions" / f"{args.name}.csv").exists() or (ROOT / "models" / args.name).exists():
            raise FileExistsError(f"Candidate name already exists: {args.name}")
        report = {**saved, "run": args.name, "exported_from": saved["run"],
                  "experimental_manual_export": not saved["promotion_check_passed"]}
        export_candidate(args.name, args.threads, report)
    else:
        run(args.name, args.threads)
