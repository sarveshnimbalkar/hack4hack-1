"""Refit a full-feature LightGBM on all source ships and add it to frozen v021 test probabilities.

final = normalized(v021_prob + w_class * (new_prob - v010_prob)), with w chosen on development panels only.
"""
import argparse
import json

import torch  # noqa: F401

from build_round2_candidate import ROOT, load_features, load_source, np, pd, sample_ids, strict_swaps, write_candidate
from refine_round2_decisions import normalized
from validate_full_features import PARAMS, add_extra, fit
from validate_motion_candidate import add_claims, add_motion, load_thin, normalize
from validate_pair_decoder import BASE


def target(split, ids=None):
    frame = load_features(split)
    if ids is not None:
        frame = frame.loc[ids]
    return add_extra(add_claims(add_motion(frame, split), split), split=split)


def run(name, weights_file, seeds, threads, overrides):
    params = {**PARAMS, **overrides}
    w = np.load(weights_file)
    bias = np.asarray(json.loads((BASE / "summary.json").read_text())["base_bias"])
    source, labels = load_source()
    source = add_extra(add_claims(add_motion(source, "train"), "train"))
    thin = add_extra(add_claims(load_thin(source.index), "thin65"))
    columns = [c for c in normalize(source.iloc[:50]).columns if not c.startswith("senc_")]
    classes = np.asarray(sorted(labels.unique()), dtype=str)
    y = pd.Categorical(labels, categories=classes).codes
    ids = sample_ids()
    test = target("test", ids)
    peers = pd.concat([test, target("unlabelled")], verify_integrity=True)
    evaluation = normalize(test, peers)
    probs = [fit(source, thin, y, [evaluation], columns, threads, s, params)[0][0] for s in seeds]
    new = normalized(np.mean(probs, axis=0) * bias)
    with np.load(ROOT / "models/v021_sequence_claims_blend/predictions.npz", allow_pickle=False) as z21, \
         np.load(ROOT / "models/v010_verified_decoder/predictions.npz", allow_pickle=False) as z10:
        for z in (z21, z10):
            if not np.array_equal(z["ids"], ids.to_numpy(dtype=str)) or not np.array_equal(z["classes"], classes):
                raise ValueError("Stored test probabilities do not match the sample")
        final = normalized(np.clip(z21["prob"] + w * (new - z10["prob"]), 1e-9, None))
    manifest = {"run": name, "base": "v021_sequence_claims_blend", "addon_weights": dict(zip(classes, w.tolist())),
                "params": params, "seeds": seeds, "n_columns": len(columns)}
    folder = write_candidate(name, ids, classes, final, strict_swaps("target", ids), manifest)
    np.save(folder / "addon_prob.npy", new)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    overrides = {k: type(PARAMS[k])(v) for k, v in (s.split("=") for s in args.set)}
    run(args.name, args.weights, args.seeds, args.threads, overrides)
