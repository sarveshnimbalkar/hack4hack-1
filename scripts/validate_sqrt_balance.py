"""Evaluate square-root class balancing, preserving archived split protocols."""
import os
os.environ.setdefault('OMP_NUM_THREADS', str(os.cpu_count() or 1))
import json
import torch
import numpy as np
import pandas as pd
from validate_full_features import run, ROOT

if __name__ == '__main__':
    labels = pd.read_csv(ROOT / 'data/raw/train_labels.csv').label
    counts = labels.value_counts()
    classes = sorted(counts.index)
    weights = {i: float(np.sqrt(len(labels)/(len(classes)*counts[c]))) for i,c in enumerate(classes)}
    name = 'v029_sqrt_balance_r1'
    folder = ROOT / 'reports/grouped' / name
    if folder.exists():
        raise FileExistsError(folder)
    folder.mkdir()
    (folder / 'protocol.json').write_text(json.dumps({'hypothesis':'Softer class weights reduce noisy rare-label influence', 'class_weight':weights,'selection':'Development only; verification scored after configuration frozen','baseline':'v028_addon_full_lgbm','seed':71},indent=2))
    run(name, ['development_geographic','development_temporal','verification_geographic','verification_temporal'], os.cpu_count() or 1, 71,
        {'class_weight':weights,'n_estimators':700,'num_leaves':23,'min_child_samples':65,'reg_lambda':10})
