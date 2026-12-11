"""Refit v012/v019-style tree members with extra seeds on the archived v021 panels.

Saves normalized(prob * v010 bias) per panel, aligned with the v018 archive IDs, so the
probabilities are directly comparable with the members that v021 blends.
"""
import argparse
import json

import torch  # noqa: F401

from build_round2_candidate import REFERENCE, ROOT, np, pd, load_source
from refine_round2_decisions import normalized
from validate_motion_candidate import add_claims, add_motion, fit, load_thin, normalize
from validate_pair_decoder import BASE, DEVELOPMENT, VERIFICATION

ARCHIVE = ROOT / "reports/grouped/v018_sequence_network_r1"


def run(name, kind, seeds, threads, claims):
    work = ROOT / "reports/grouped" / name
    work.mkdir(exist_ok=True)
    bias = np.asarray(json.loads((BASE / "summary.json").read_text())["base_bias"])
    ref = json.loads((REFERENCE / "summary.json").read_text())
    source, labels = load_source()
    source = add_motion(source, "train")
    thin = load_thin(source.index)
    if claims:
        source, thin = add_claims(source, "train"), add_claims(thin, "thin65")
    probe = normalize(source.iloc[:50])
    prefixes = ("motion_", "dom_", "ais_claim_") if claims else ("motion_", "dom_")
    columns = ref["splits"]["temporal"]["models"]["drop_reporting_only"]["features"]
    columns = columns + [c for c in probe if c.startswith(prefixes)]
    classes = np.asarray(sorted(labels.unique()), dtype=str)
    y = pd.Series(pd.Categorical(labels, categories=classes).codes, index=source.index)
    verify = pd.read_csv(VERIFICATION / "fold_membership.csv", index_col="ship_id")
    dev = pd.read_csv(DEVELOPMENT / "fold_membership.csv", index_col="ship_id")
    (work / "config.json").write_text(json.dumps({"kind": kind, "claims": claims, "columns": columns}, indent=1))
    for seed in seeds:
        folder = work / f"seed{seed}"
        folder.mkdir(exist_ok=True)
        for panel, roles in (("development", dev), ("verification", verify)):
            for split in ("geographic", "temporal"):
                key = f"{panel}_{split}"
                if (folder / f"{key}.npz").exists():
                    continue
                print(f"{kind} seed {seed} {key}", flush=True)
                train_ids = roles.index[roles[split].eq("train")]
                with np.load(ARCHIVE / f"{key}.npz", allow_pickle=False) as z:
                    ids = pd.Index(z["ids"])
                full = roles.index[roles[split].eq("validation")]
                evaluations = [normalize(source.loc[full])]
                tids = None
                if key == "development_temporal":
                    with np.load(ARCHIVE / "development_thinned.npz", allow_pickle=False) as z:
                        tids = pd.Index(z["ids"])
                    evaluations.append(normalize(thin.loc[full]))
                _, pred = fit(kind, source.loc[train_ids], thin.loc[train_ids], y.loc[train_ids].to_numpy(),
                              evaluations, columns, classes, threads, seed=seed)
                pick = lambda p, want: normalized(pd.DataFrame(p, index=full).loc[want].to_numpy() * bias)
                out = {"ids": ids.to_numpy(dtype=str), "prob": pick(pred[0], ids)}
                if tids is not None:
                    out["thin_ids"] = tids.to_numpy(dtype=str)
                    out["thin_prob"] = pick(pred[1], tids)
                np.savez_compressed(folder / f"{key}.npz", **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--kind", choices=("lightgbm", "catboost"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--claims", action="store_true")
    args = parser.parse_args()
    run(args.name, args.kind, args.seeds, args.threads, args.claims)
