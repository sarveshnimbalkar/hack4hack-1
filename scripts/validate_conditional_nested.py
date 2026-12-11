"""v050: conditional cadence features, with v049's isolated inner/outer partitions.

Only this new feature arm is fitted. The completed nested v033-family control
is reused with its frozen inner-only selection. No CSV export is implemented.
"""
import os
for name, value in [('OMP_NUM_THREADS', '3'), ('OPENBLAS_NUM_THREADS', '1'), ('POLARS_MAX_THREADS', '3')]:
    os.environ[name] = value
import torch  # Must precede native tree libraries on this host.
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
from rebuild_nested_round2 import (
    ROOT, RAW, PROCESSED, THIN, DEV, VERIFY, WORK as CONTROL,
    save_json, load_source, observation_and_event_features, add_motion,
    add_claims, load_thin, join_complete, normalize, calibrated,
    select_addon, score, normalized, optimize_bias, decode, file_hash,
)
from nested_validation import outer_reserved_ids, guarded_partition, validate_selection_ids
from reporting_normalization import build_features, FEATURE_COLUMNS
import validate_balanced_gce as balanced
from audit_addon_candidate import uncertainty

WORK = ROOT / 'reports/grouped/v050_conditional_reporting_nested'
CACHE = PROCESSED / 'v050_conditional_reporting'


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def main():
    # Do not compete with an unfinished v049 worker or select before its audit.
    completed = json.loads((CONTROL / 'historical_comparison.json').read_text())
    if completed['eligible_for_full_refit']:
        raise ValueError('Promoted v049 should be refitted before a new experiment')
    control_settings = json.loads((CONTROL / 'frozen_selection.json').read_text())
    control_hash = file_hash(CONTROL / 'frozen_selection.json')
    control_summary = json.loads((CONTROL / 'summary.json').read_text())
    if control_hash != control_summary['frozen_selection_sha256']:
        raise ValueError('Control selection artifact changed')
    WORK.mkdir(exist_ok=True)
    policy = json.loads((CONTROL / 'delivery_policy.json').read_text())
    protocol = {
        'hypothesis': 'Conditional within-cohort reporting surprise transfers better than absolute gaps.',
        'features': FEATURE_COLUMNS, 'threads': 3, 'seed': 131,
        'model': 'Matched v049 balanced CE arm plus 24 conditional reporting features; same 350-tree settings.',
        'model_parameters': {'q': 0., 'n_estimators': 350, 'learning_rate': .045,
                             'num_leaves': 23, 'min_child_samples': 65, 'reg_lambda': 10,
                             'reg_alpha': .3, 'colsample_bytree': .55, 'subsample': .8,
                             'subsample_freq': 1, 'max_bin': 127,
                             'class_weights': 'inverse fold frequency',
                             'clean_thin_weights': [.65, .35],
                             'probability_conversion': 'softmax logits times sqrt(fold prior), renormalized'},
        'control_selection_sha256': control_hash,
        'policy': 'Same group-closed outer exclusion as v049; no outer predictions read before selection freezes.',
        'calibration': 'Separate label-free clean/thin cohort regressors, no behavior labels; source-wide transductive covariates.',
        'gate': control_summary['protocol']['gate'],
        'historical_limitation': 'Historical outer results have been inspected; structurally nested, not blind.',
    }
    path = WORK / 'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('Refusing a changed v050 protocol')
    save_json(path, protocol)
    save_json(WORK / 'delivery_policy.json', policy)
    CACHE.mkdir(exist_ok=True)
    for cohort, pings in [('clean', PROCESSED / 'train_clean_pings.parquet'),
                          ('thin', PROCESSED / 'v2_stress65/source_thin65.parquet')]:
        output = CACHE / f'{cohort}.parquet'
        if not output.exists():
            build_features([pings], output, model_dir=CACHE / f'{cohort}_calibrator', cohort=f'v050_{cohort}')
        features = pd.read_parquet(output, use_threads=False)
        if len(features) != 25000 or not features.index.is_unique or list(features) != FEATURE_COLUMNS:
            raise ValueError('Incomplete conditional reporting features')
    source, labels = load_source()
    source = add_claims(add_motion(observation_and_event_features(source, 'train'), 'train'), 'train')
    thin = add_claims(load_thin(source.index), 'thin65')
    for family in ['silence_physics', 'side_context_v2']:
        thin = join_complete(thin, pd.read_parquet(THIN / f'train_{family}.parquet', use_threads=False))
    for family in ['encounters_sync', 'swaps']:
        thin = join_complete(thin, pd.read_parquet(THIN / f'{family}_train.parquet', use_threads=False))
    source = join_complete(source, pd.read_parquet(CACHE / 'clean.parquet', use_threads=False))
    thin = join_complete(thin, pd.read_parquet(CACHE / 'thin.parquet', use_threads=False))
    classes = np.asarray(sorted(labels.unique()), dtype=str)
    if not np.array_equal(classes, control_settings['classes']):
        raise ValueError('Control class order differs')
    truth = pd.Series(pd.Categorical(labels, categories=classes).codes, index=labels.index)
    previous_protocol = control_summary['protocol']
    inner = pd.read_csv(Path(previous_protocol['inner_source']) / 'fold_membership.csv', index_col='ship_id')
    outer = pd.read_csv(Path(previous_protocol['outer_selection_source']) / 'fold_membership.csv', index_col='ship_id')
    reserved = outer_reserved_ids(outer)
    columns = [c for c in normalize(source.iloc[:50]) if not c.startswith(('senc_', 'swap_'))]
    panels = {}

    def fit_panel(panel, split):
        key = f'{panel}_{split}'
        roles = inner if panel == 'development' else outer
        tr, ids = guarded_partition(roles, split, reserved, panel == 'development')
        old = read_npz(CONTROL / f'{key}_raw.npz')
        if not np.array_equal(old['ids'], ids.to_numpy(dtype=str)) or not np.array_equal(old['truth'], truth.loc[ids]):
            raise ValueError('Control rows differ from guarded fold')
        membership = {'train': tr.tolist(), 'evaluation': ids.tolist()}
        manifest = WORK / f'{key}_membership.json'
        destination = WORK / f'{key}_prob.npz'
        if destination.exists():
            if json.loads(manifest.read_text()) != membership:
                raise ValueError('Cached training membership differs')
            probs = read_npz(destination)
            if not np.array_equal(probs['ids'], old['ids']):
                raise ValueError('Cached evaluation IDs differ')
            predictions = [probs['prob']]
            if key == 'development_temporal':
                predictions.append(probs['thin_prob'])
        else:
            save_json(manifest, membership)
            evaluations = [normalize(source.loc[ids])]
            if key == 'development_temporal':
                evaluations.append(normalize(thin.loc[ids]))
            print(key, len(tr), 'training ships; conditional-feature arm', flush=True)
            balanced.Q = 0.
            predictions, _ = balanced.fit(source.loc[tr], thin.loc[tr], truth.loc[tr].to_numpy(), evaluations, columns, 3, 131, {})
            saved = {'ids': old['ids'], 'prob': predictions[0]}
            if len(predictions) == 2:
                saved['thin_prob'] = predictions[1]
            np.savez_compressed(destination, **saved)
            gc.collect()
        old['balanced'] = predictions[0]
        panels[key] = old
        if len(predictions) == 2:
            stress = read_npz(CONTROL / 'development_thinned_raw.npz')
            if not np.array_equal(stress['ids'], old['ids']):
                raise ValueError('Stress and clean IDs differ')
            stress['balanced'] = predictions[1]
            panels['development_thinned'] = stress

    for split in ['geographic', 'temporal']:
        fit_panel('development', split)
    frozen = WORK / 'frozen_selection.json'
    if frozen.exists():
        settings = json.loads(frozen.read_text())
    else:
        settings = dict(control_settings)
        settings['candidate_bias'] = optimize_bias([(p['truth'], p['balanced'], p['swap_mask']) for p in panels.values()], classes).tolist()
        control = {k: calibrated(p, control_settings)[0] for k, p in panels.items()}
        reference = {k: normalized(p['expert'] * p['pair'] * np.asarray(settings['expert_bias'])) for k, p in panels.items()}
        alternate = {k: normalized(p['balanced'] * np.asarray(settings['candidate_bias'])) for k, p in panels.items()}
        settings['candidate_weights'] = select_addon(panels, control, alternate, reference).tolist()
        settings['fit_ids'] = {k: p['ids'].tolist() for k, p in panels.items()}
        save_json(frozen, settings)
    validate_selection_ids(settings['fit_ids'], reserved)
    frozen_hash = file_hash(frozen)
    print('SELECTION FROZEN', frozen_hash, flush=True)
    for split in ['geographic', 'temporal']:
        fit_panel('verification', split)
        if file_hash(frozen) != frozen_hash:
            raise ValueError('Selection changed during outer evaluation')
    scores = {}
    for key, p in panels.items():
        control, candidate = calibrated(p, settings)
        a, b = score(p, control), score(p, candidate)
        scores[key] = {'nested_v033_family_control': a, 'candidate': b, 'gain': b-a}
        if key in VERIFY:
            scores[key]['paired_group_bootstrap_95'] = uncertainty(p['ids'], p['truth'], decode(control, classes, p['swap_mask']), decode(candidate, classes, p['swap_mask']), classes)
        np.savez_compressed(WORK / f'{key}_comparison.npz', ids=p['ids'], truth=p['truth'], classes=classes, swap_mask=p['swap_mask'], control=control, candidate=candidate)
        print(key, scores[key], flush=True)
    gains = [scores[k]['gain'] for k in VERIFY]
    passed = min(gains) >= .002 and np.mean(gains) >= .005 and scores['development_thinned']['gain'] >= 0
    save_json(WORK / 'summary.json', {'run': WORK.name, 'protocol': protocol, 'scores': scores, 'passed': bool(passed), 'frozen_selection_sha256': frozen_hash})


if __name__ == '__main__':
    main()
