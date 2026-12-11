"""Replay the v024 LightGBM geographic and temporal fits without its OOF teacher."""
import argparse
import sys
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss


def run(work):
    sys.path.insert(0, str(work / "src"))
    from eval_utils import load_data, get_splits, CLASSES
    tr, thin, _, _, y, groups, cols = load_data()
    _, north, late = get_splits(tr, y, groups)
    directory = work / "partial_lgb_v3_et_clean"
    directory.mkdir(exist_ok=True)
    for panel, (fit, val) in (("north", north), ("late", late)):
        out = directory / f"{panel}.npz"
        if out.exists():
            raise FileExistsError(out)
        if np.intersect1d(groups[fit], groups[val]).size:
            raise ValueError("Encounter group crosses the holdout")
        x = pd.concat([tr.iloc[fit][cols], thin.iloc[fit][cols]], ignore_index=True)
        model = lgb.LGBMClassifier(objective="multiclass", num_class=len(CLASSES),
            n_estimators=1400, learning_rate=.038, num_leaves=55, min_child_samples=80,
            subsample=.75, subsample_freq=1, colsample_bytree=.45, extra_trees=True,
            reg_alpha=2., reg_lambda=12., random_state=777, n_jobs=6, verbose=-1)
        model.fit(x, np.tile(y[fit], 2), sample_weight=np.repeat([.55,.45], len(fit)),
                  eval_set=[(tr.iloc[val][cols],y[val])], callbacks=[lgb.early_stopping(55, verbose=False)])
        assert np.array_equal(model.classes_,np.arange(len(CLASSES)))
        p = model.predict_proba(tr.iloc[val][cols])
        np.savez_compressed(out, ids=tr.ship_id.iloc[val].to_numpy(dtype=str),
                            train_ids=tr.ship_id.iloc[fit].to_numpy(dtype=str),classes=np.asarray(CLASSES),
                            probabilities=p, truth=y[val], best_iteration=model.best_iteration_)
        print(panel, len(val), "raw argmax Macro-F1", f1_score(y[val],p.argmax(1),average="macro"),
              "log loss", log_loss(y[val],p),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    run(parser.parse_args().work.resolve())
