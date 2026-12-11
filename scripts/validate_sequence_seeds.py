"""Train extra seeds of the v018 trajectory network on the archived v021 panels.

Each seed is fitted on exactly the same development and verification training ships as
v018_sequence_network_r1 and its held-out probabilities are saved per panel, aligned with the
archived panel IDs, so seed averages can be compared with v021 without refitting anything else.
"""
import argparse
import json

import torch  # noqa: F401  (load PyTorch before tree libraries on macOS)

from build_round2_candidate import RAW, REFERENCE, ROOT, np, pd, load_source
from validate_motion_candidate import add_claims, add_motion, load_thin, normalize
from validate_pair_decoder import BASE, DEVELOPMENT, VERIFICATION
from validate_sequence_candidate import Sequences, fit_model, predict
from refine_round2_decisions import normalized

ARCHIVE = ROOT / "reports/grouped/v018_sequence_network_r1"


def run(name, seeds, epochs, threads, claims):
    work = ROOT / "reports/grouped" / name
    work.mkdir(exist_ok=True)
    meta = json.loads((BASE / "summary.json").read_text())
    ref = json.loads((REFERENCE / "summary.json").read_text())
    bias = np.asarray(meta["base_bias"])
    source, labels = load_source()
    source = add_motion(source, "train")
    thin = load_thin(source.index)
    if claims:
        source, thin = add_claims(source, "train"), add_claims(thin, "thin65")
    clean_seq, thin_seq = Sequences("train"), Sequences("thin65")
    probe = normalize(source.iloc[:50])
    prefixes = ("motion_", "dom_", "ais_claim_") if claims else ("motion_", "dom_")
    columns = ref["splits"]["temporal"]["models"]["drop_reporting_only"]["features"]
    columns = columns + [c for c in probe if c.startswith(prefixes)]
    classes = np.asarray(sorted(labels.unique()), dtype=str)
    y = pd.Series(pd.Categorical(labels, categories=classes).codes, index=source.index)
    verify = pd.read_csv(VERIFICATION / "fold_membership.csv", index_col="ship_id")
    dev = pd.read_csv(DEVELOPMENT / "fold_membership.csv", index_col="ship_id")
    (work / "config.json").write_text(json.dumps({"epochs": epochs, "claims": claims, "columns": columns}, indent=1))
    for seed in seeds:
        folder = work / f"seed{seed}"
        folder.mkdir(exist_ok=True)
        for panel, roles in (("development", dev), ("verification", verify)):
            for split in ("geographic", "temporal"):
                key = f"{panel}_{split}"
                if (folder / f"{key}.npz").exists():
                    continue
                print(f"seed {seed} {key}", flush=True)
                train_ids = roles.index[roles[split].eq("train")]
                model, encoder = fit_model(
                    normalize(source.loc[train_ids]), normalize(thin.loc[train_ids]), clean_seq, thin_seq,
                    y.loc[train_ids].to_numpy(), classes, columns, epochs, threads, seed=seed,
                )
                with np.load(ARCHIVE / f"{key}.npz", allow_pickle=False) as z:
                    ids = pd.Index(z["ids"])
                full = roles.index[roles[split].eq("validation")]
                prob = predict(model, encoder, normalize(source.loc[full]), clean_seq)
                prob = pd.DataFrame(prob, index=full).loc[ids].to_numpy()
                out = {"ids": ids.to_numpy(dtype=str), "prob": normalized(prob * bias)}
                if key == "development_temporal":
                    with np.load(ARCHIVE / "development_thinned.npz", allow_pickle=False) as z:
                        tids = pd.Index(z["ids"])
                    out["thin_ids"] = tids.to_numpy(dtype=str)
                    prob = predict(model, encoder, normalize(thin.loc[full]), thin_seq)
                    out["thin_prob"] = normalized(pd.DataFrame(prob, index=full).loc[tids].to_numpy() * bias)
                np.savez_compressed(folder / f"{key}.npz", **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--threads", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--claims", action="store_true")
    args = parser.parse_args()
    run(args.name, args.seeds, args.epochs, args.threads, args.claims)
