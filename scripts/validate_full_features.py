"""v023: one LightGBM on every cached per-ship feature family, on the archived v021 panels.

Joins base + exact context + legacy encounters + motion windows + AIS claims + silence/physics
+ side-context v2. Thinned training rows reuse the clean silence/side-context values (only
the dev temporal holdout has rebuilt thinned versions); the dev thinned panel is evaluated
with the rebuilt v2_stress65 tables. Saves normalized(prob * v010 bias) aligned with the
v018 archive IDs, the same format as validate_tree_seeds.py.
"""
import argparse
import json
from time import perf_counter

import torch  # noqa: F401

from build_round2_candidate import PROCESSED, ROOT, join_complete, lgb, load_source, np, pd, prepare
from refine_round2_decisions import normalized
from validate_motion_candidate import add_claims, add_motion, load_thin, normalize
from validate_pair_decoder import BASE, DEVELOPMENT, VERIFICATION

ARCHIVE = ROOT / "reports/grouped/v018_sequence_network_r1"
STRESS = PROCESSED / "v2_stress65"
EXTRA = ("silence_physics", "side_context_v2")
DROP_PREFIX = ("senc_",)


def add_extra(frame, folder=PROCESSED, split="train"):
    for name in EXTRA:
        table = pd.read_parquet(folder / f"{split}_{name}.parquet", use_threads=False)
        frame = join_complete(frame, table.loc[frame.index])
    return frame


PARAMS = dict(n_estimators=700, learning_rate=0.03, num_leaves=31, min_child_samples=40, reg_lambda=6,
              reg_alpha=0.3, colsample_bytree=0.55, subsample=0.8, subsample_freq=1, max_bin=127,
              class_weight="balanced", verbosity=-1, force_col_wise=True)


def fit(train_clean, train_thin, y, evaluations, columns, threads, seed, params, kind="lightgbm"):
    train = pd.concat([normalize(train_clean), normalize(train_thin)], ignore_index=True)
    val = pd.concat(evaluations, ignore_index=True)
    train, val = prepare(train, val, "invariant")
    cols = [c for c in columns if c in train]
    start = perf_counter()
    weights = np.repeat([0.65, 0.35], len(y))
    if kind == "catboost":
        from catboost import CatBoostClassifier
        cats = [c for c in cols if isinstance(train[c].dtype, pd.CategoricalDtype)]
        class_w = len(y) / (18 * np.bincount(y, minlength=18))
        model = CatBoostClassifier(iterations=600, depth=6, learning_rate=0.06, loss_function="MultiClass",
                                   l2_leaf_reg=8, random_seed=seed, thread_count=threads, allow_writing_files=False,
                                   border_count=64, class_weights=class_w.tolist(), cat_features=cats, verbose=False)
    else:
        model = lgb.LGBMClassifier(**params, random_state=seed, n_jobs=threads)
    model.fit(train[cols], np.tile(y, 2), sample_weight=weights)
    print(f"fit {len(train):,} rows x {len(cols)} cols in {perf_counter() - start:.1f}s", flush=True)
    bounds = np.cumsum([len(f) for f in evaluations])[:-1]
    return np.split(model.predict_proba(val[cols]), bounds), cols


def run(name, panels, threads, seed, overrides, kind="lightgbm", exclude_verification_from_development=False):
    work = ROOT / "reports/grouped" / name / f"seed{seed}"
    work.mkdir(parents=True, exist_ok=True)
    params = {**PARAMS, **overrides}
    bias = np.asarray(json.loads((BASE / "summary.json").read_text())["base_bias"])
    source, labels = load_source()
    source = add_extra(add_claims(add_motion(source, "train"), "train"))
    thin_clean_extra = add_extra(add_claims(load_thin(source.index), "thin65"))
    probe = normalize(source.iloc[:50])
    columns = [c for c in probe.columns if not c.startswith(DROP_PREFIX)]
    classes = np.asarray(sorted(labels.unique()), dtype=str)
    y = pd.Series(pd.Categorical(labels, categories=classes).codes, index=source.index)
    roles_by_panel = {"development": pd.read_csv(DEVELOPMENT / "fold_membership.csv", index_col="ship_id"),
                      "verification": pd.read_csv(VERIFICATION / "fold_membership.csv", index_col="ship_id")}
    verification_roles=roles_by_panel['verification']
    outer_ids=verification_roles.index[verification_roles[['geographic','temporal']].eq('validation').any(axis=1)]
    (work.parent / "config.json").write_text(json.dumps({"params": params, "n_columns": len(columns), "exclude_verification_from_development":exclude_verification_from_development}, indent=1))
    for key in panels:
        if (work / f"{key}.npz").exists():
            continue
        panel, split = key.split("_")
        roles = roles_by_panel[panel]
        train_ids = roles.index[roles[split].eq("train")]
        if panel=='development' and exclude_verification_from_development:
            train_ids=train_ids[~train_ids.isin(outer_ids)]
            if len(train_ids.intersection(outer_ids)):raise ValueError('Outer verification label reuse')
        full = roles.index[roles[split].eq("validation")]
        with np.load(ARCHIVE / f"{key}.npz", allow_pickle=False) as z:
            ids = pd.Index(z["ids"])
        evaluations = [normalize(source.loc[full])]
        tids = None
        if key == "development_temporal":
            with np.load(ARCHIVE / "development_thinned.npz", allow_pickle=False) as z:
                tids = pd.Index(z["ids"])
            stress = load_thin(source.index[source.index.isin(full)]).loc[full]
            stress = add_extra(add_claims(stress, "thin65"), STRESS)
            evaluations.append(normalize(stress))
        print(f"{name} seed {seed} {key}", flush=True)
        pred, cols = fit(source.loc[train_ids], thin_clean_extra.loc[train_ids], y.loc[train_ids].to_numpy(),
                         evaluations, columns, threads, seed, params, kind)
        pick = lambda p, want: normalized(pd.DataFrame(p, index=full).loc[want].to_numpy() * bias)
        out = {"ids": ids.to_numpy(dtype=str), "prob": pick(pred[0], ids)}
        if tids is not None:
            out["thin_ids"] = tids.to_numpy(dtype=str)
            out["thin_prob"] = pick(pred[1], tids)
        np.savez_compressed(work / f"{key}.npz", **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--panels", nargs="+", default=["development_geographic", "development_temporal",
                                                        "verification_geographic", "verification_temporal"])
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--kind", choices=("lightgbm", "catboost"), default="lightgbm")
    parser.add_argument("--set", nargs="*", default=[], help="param=value overrides")
    args = parser.parse_args()
    overrides = {k: type(PARAMS[k])(v) for k, v in (s.split("=") for s in args.set)}
    run(args.name, args.panels, args.threads, args.seed, overrides, args.kind)
