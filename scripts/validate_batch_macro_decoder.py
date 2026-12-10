"""Use calibrated probabilities to optimize expected macro-F1 across the batch."""
import argparse
import json

from build_round2_candidate import RAW, ROOT, decode, file_hash, np, pd, sample_ids, write_candidate
from refine_round2_decisions import macro_f1
from scipy.optimize import minimize
from scipy.special import logsumexp
from validate_pair_decoder import BASE, DEVELOPMENT, VERIFICATION, get_v010_view
from build_round2_candidate import strict_swaps

PENALTIES = (0.15, 0.35, 0.65)


def calibrate(prob, labels):
    """Fit a common temperature and shrunk class offsets by log loss."""
    values = np.log(np.maximum(prob, 1e-9))
    counts = np.bincount(labels, minlength=prob.shape[1])
    regularization = 0.003 * (1 + 100 / np.maximum(counts, 1))

    def objective(parameters):
        inv_temperature = np.exp(-parameters[0])
        bias = parameters[1:]
        logits = values * inv_temperature + bias
        norm = logsumexp(logits, axis=1)
        loss = np.mean(norm - logits[np.arange(len(labels)), labels])
        prob = np.exp(logits - norm[:, None])
        prob[np.arange(len(labels)), labels] -= 1
        bias_grad = prob.mean(0) + 2 * regularization * bias
        temp_grad = -inv_temperature * np.sum(prob * values) / len(labels)
        return loss + np.dot(regularization, bias ** 2) + 0.005 * parameters[0] ** 2, np.r_[
            temp_grad + 0.01 * parameters[0], bias_grad,
        ]

    fit = minimize(objective, np.zeros(prob.shape[1] + 1), jac=True, method="L-BFGS-B",
                   bounds=[(-1.0, 1.4)] + [(-3.0, 3.0)] * prob.shape[1])
    if not fit.success or not np.isfinite(fit.x).all():
        raise RuntimeError(f"Calibration failed: {fit.message}")
    return fit.x


def posterior(prob, parameters):
    values = np.log(np.maximum(prob, 1e-9)) * np.exp(-parameters[0]) + parameters[1:]
    return np.exp(values - logsumexp(values, axis=1)[:, None])


def optimize_assignments(q, original, fixed, penalty):
    """Greedily improve expected batch F1, penalizing deviations from the control."""
    pred = original.copy()
    n, k = q.shape
    truth_total = q.sum(axis=0)
    predicted = np.bincount(pred, minlength=k).astype(float)
    tp = np.bincount(pred, weights=q[np.arange(n), pred], minlength=k)
    frozen = np.asarray(fixed, dtype=bool)
    # Try the most ambiguous assignments first. Use a stable tie-break.
    margin = q[np.arange(n), pred] - np.partition(q, -2, axis=1)[:, -2]
    order = np.argsort(margin, kind="stable")
    penalty = penalty * k / n
    columns = np.arange(k)
    for _ in range(4):
        changes = 0
        for i in order:
            if frozen[i]:
                continue
            old = pred[i]
            denominator = predicted + truth_total
            delta_add = 2 * ((tp + q[i]) / (denominator + 1) - tp / denominator)
            delta_remove = 2 * (
                (tp[old] - q[i, old]) / (denominator[old] - 1) - tp[old] / denominator[old]
            )
            gain = delta_add + delta_remove
            gain -= penalty * ((columns != original[i]).astype(float) - float(old != original[i]))
            gain[old] = 0.0
            new = int(gain.argmax())
            if gain[new] <= 1e-12:
                continue
            pred[i] = new
            predicted[old] -= 1
            predicted[new] += 1
            tp[old] -= q[i, old]
            tp[new] += q[i, new]
            changes += 1
        if not changes:
            break
    return pred


def load_views(metadata):
    vessel_type = pd.read_csv(RAW / "vessels.csv", index_col="ship_id").vessel_type
    folds = pd.read_csv(VERIFICATION / "fold_membership.csv", index_col="ship_id")
    excluded = folds.index[folds[["geographic", "temporal"]].eq("validation").any(axis=1)]
    views = {}
    for panel in ("development", "verification"):
        for split in ("geographic", "temporal"):
            ids, truth, classes, prob = get_v010_view(panel, split, metadata, vessel_type)
            if panel == "development":
                keep = ~pd.Index(ids).isin(excluded)
                ids, truth, prob = ids[keep], truth[keep], prob[keep]
            swaps = strict_swaps("train", pd.Index(ids, name="ship_id")).to_numpy()
            views[f"{panel}_{split}"] = (ids, truth, classes, prob, swaps)
    return views


def run(name):
    out = ROOT / "reports/grouped" / name
    out.mkdir(exist_ok=False)
    metadata = json.loads((BASE / "summary.json").read_text())
    views = load_views(metadata)
    development = [view for label, view in views.items() if label.startswith("development_")]
    params = calibrate(np.concatenate([view[3] for view in development]), np.concatenate([view[1] for view in development]))
    results = {}
    for label, (ids, truth, classes, prob, swaps) in views.items():
        original = decode(prob, classes, swaps)
        q = posterior(prob, params)
        scores = {"v010": macro_f1(truth, original, len(classes))}
        arrays = {"ids": ids, "truth": truth, "classes": classes, "v010": original, "posterior": q}
        for penalty in PENALTIES:
            pred = optimize_assignments(q, original, swaps, penalty)
            scores[str(penalty)] = macro_f1(truth, pred, len(classes))
            arrays[f"penalty_{penalty}"] = pred
        results[label] = scores
        np.savez_compressed(out / f"{label}.npz", **arrays)
        print(f"{label}: {scores}", flush=True)
    selected = max(PENALTIES, key=lambda p: np.mean([
        scores[str(p)] - scores["v010"] for name, scores in results.items() if name.startswith("development")
    ]))
    gains = [scores[str(selected)] - scores["v010"]
             for label, scores in results.items() if label.startswith("verification")]
    promote = min(gains) >= -0.004 and np.mean(gains) >= 0.008
    report = {"run": name, "baseline": BASE.name, "scores": results,
              "selected_penalty": selected, "calibration_parameters": params.tolist(),
              "promotion_check_passed": bool(promote),
              "artifact_sha256": {p.name: file_hash(p) for p in out.glob("*.npz")}}
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified gains: {gains}; export candidate: {promote}", flush=True)
    if not promote:
        return
    ids = sample_ids()
    with np.load(ROOT / "models/v010_verified_decoder/predictions.npz", allow_pickle=False) as archive:
        if not np.array_equal(ids.to_numpy(dtype=str), archive["ids"]):
            raise ValueError("Target prediction order changed")
        q = posterior(archive["prob"], params)
        pred = optimize_assignments(q, archive["decoded"], archive["swap_mask"], selected)
        write_candidate(name, ids, archive["classes"], q, archive["swap_mask"], report, decoded=pred)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not args.name.isascii() or not args.name.replace("_", "").replace("-", "").isalnum():
        parser.error("Use letters, numbers, underscores or dashes in the name")
    run(args.name)
