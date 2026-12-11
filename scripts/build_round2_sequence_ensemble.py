"""Verify and refit a class-specific blend of the sequence and AIS-claim models."""
import argparse
import json

import torch

from build_round2_candidate import (
    ROOT, decode, file_hash, load_features, load_source, np, pd, sample_ids, strict_swaps, write_candidate,
)
from refine_round2_decisions import macro_f1, normalized
from validate_motion_candidate import add_claims, add_motion, fit as fit_tree, load_thin, normalize
from validate_sequence_candidate import Sequences, fit_model, predict

ARCHIVES = ("v018_sequence_network_r1", "v019_ais_claim_consistency", "v012_motion_cadence")
DEV = ("development_geographic", "development_temporal", "development_thinned")
VERIFY = ("verification_geographic", "verification_temporal")


def stored_panels(archives):
    from contextlib import ExitStack

    result = {}
    for name in (*DEV, *VERIFY):
        with ExitStack() as stack:
            seq, claims, motion = [stack.enter_context(np.load(path / f"{name}.npz", allow_pickle=False)) for path in archives]
            keys = ("ids", "truth", "classes", "swap_mask", "v010")
            for other in (claims, motion):
                if any(not np.array_equal(seq[key], other[key]) for key in keys):
                    raise ValueError(f"Archived controls differ for {name}")
            base = seq["v010"]
            alternate = [seq["sequence_only"], (claims["lightgbm"] - .45 * base) / .55,
                         (motion["catboost"] - .45 * base) / .55]
            result[name] = tuple(seq[key] for key in keys) + (np.stack(alternate),)
    return result


def mixture(base, alternate, weights):
    return normalized(base + np.sum((alternate - base) * weights[:, None, :], axis=0))


def score(panel, weights):
    _, truth, classes, swaps, base, alternate = panel
    return macro_f1(truth, decode(mixture(base, alternate, weights), classes, swaps), len(classes))


def select_weights(panels):
    from itertools import product

    classes = next(iter(panels.values()))[2]
    weights = np.zeros((len(ARCHIVES), len(classes)))
    def objective(candidate):
        return np.mean([score(panels[key], candidate) for key in DEV]) - .006 * np.mean(candidate.sum(0) ** 2)
    best = objective(weights)
    options = [row for row in product((0, .25, .50), repeat=len(ARCHIVES)) if sum(row) <= .75]
    for _ in range(2):
        for j, label in enumerate(classes):
            if label == "identity_swap":
                continue
            for row in options:
                proposal = weights.copy()
                proposal[:, j] = row
                value = objective(proposal)
                if value > best + 1e-7:
                    best, weights = value, proposal
    return weights


def run(name, threads):
    work = ROOT / "reports/grouped" / name
    work.mkdir(exist_ok=False)
    paths = [ROOT / "reports/grouped" / run for run in ARCHIVES]
    panels = stored_panels(paths)
    weights = select_weights(panels)
    scores = {}
    for key, panel in panels.items():
        ids, truth, classes, swaps, base, alternate = panel
        mixed = mixture(base, alternate, weights)
        first, final = score(panel, np.zeros_like(weights)), score(panel, weights)
        scores[key] = {"v010": first, "blend": final, "gain": final - first}
        print(f"{key}: {first:.5f} -> {final:.5f}", flush=True)
        np.savez_compressed(work / f"{key}.npz", ids=ids, truth=truth, classes=classes,
                            swap_mask=swaps, v010=base, blend=mixed)
    export = all(scores[key]["gain"] > 0 for key in VERIFY + ("development_thinned",))
    report = {
        "run": name, "baseline": "v010_verified_decoder", "ensemble_members": list(ARCHIVES),
        "weights": dict(zip(classes, weights.T.tolist())), "scores": scores,
        "passed_both_verification_blocks_and_thinning": export,
        "artifact_sha256": {p.name: file_hash(p) for p in work.glob("*.npz")},
    }
    (work / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if not export:
        return
    seq_ref, claim_ref, motion_ref = [json.loads((path / "summary.json").read_text()) for path in paths]
    v010 = ROOT / "models/v010_verified_decoder/predictions.npz"
    ids = sample_ids()
    with np.load(v010, allow_pickle=False) as saved:
        if not np.array_equal(ids.to_numpy(dtype=str), saved["ids"]) or not np.array_equal(classes, saved["classes"]):
            raise ValueError("v010 prediction IDs or classes do not match")
        base = saved["prob"]
    bias = np.asarray(json.loads((ROOT / "reports/grouped/v010_verified_decoder/summary.json").read_text())["base_bias"])
    source, labels = load_source()
    source = add_motion(source, "train")
    thin = load_thin(source.index)
    test = add_motion(load_features("test").loc[ids], "test")
    unlabelled = add_motion(load_features("unlabelled"), "unlabelled")
    peers = pd.concat([test, unlabelled], verify_integrity=True)
    y = pd.Categorical(labels, categories=classes).codes
    seq_cols = motion_ref["features"]

    seq, encoder = fit_model(normalize(source), normalize(thin), Sequences("train"), Sequences("thin65"),
                             y, classes, seq_cols, seq_ref["epochs"], threads)
    seq_prob = predict(seq, encoder, normalize(test, peers), Sequences("test"))
    claim, claim_prob = fit_tree(
        "lightgbm", add_claims(source, "train"), add_claims(thin, "thin65"), y,
        [normalize(add_claims(test, "test"), peers)], claim_ref["features"], classes, threads,
    )
    motion, motion_prob = fit_tree(
        "catboost", source, thin, y, [normalize(test, peers)], motion_ref["features"], classes, threads,
    )
    parts = np.stack([normalized(p * bias) for p in (seq_prob, claim_prob[0], motion_prob[0])])
    folder = write_candidate(name, ids, classes, mixture(base, parts, weights),
                             strict_swaps("target", ids), report.copy())
    torch.save(seq.state_dict(), folder / "sequence_model.pt")
    np.savez(folder / "tabular_encoder.npz", numeric=np.asarray(encoder.numeric), center=encoder.center,
             scale=encoder.scale, missing=encoder.missing, categorical=np.asarray(encoder.categorical),
             categories=encoder.categories.to_numpy(dtype=str))
    claim.booster_.save_model(str(folder / "claims_model.txt"))
    motion.save_model(str(folder / "motion_model.cbm"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 11), default=3)
    args = parser.parse_args()
    if not args.name.isascii() or not args.name.replace("_", "").replace("-", "").isalnum():
        parser.error("Use letters, numbers, underscores or dashes in the name")
    run(args.name, args.threads)
