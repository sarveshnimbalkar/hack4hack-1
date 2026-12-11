"""v052: standalone approximate RBF margin classification, no inherited blends."""
import os
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '1'
os.environ['POLARS_MAX_THREADS'] = '3'
import torch  # Host import ordering, although this experiment trains no neural net.
import json
from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from rebuild_nested_round2 import (ROOT, PROCESSED, THIN, WORK as CONTROL,
    load_source, observation_and_event_features, add_motion, add_claims, load_thin,
    join_complete, normalize, prepare, score, save_json, file_hash, decode)
from nested_validation import outer_reserved_ids, guarded_partition, validate_selection_ids
from kernel_margin import KernelMargin
from audit_addon_candidate import uncertainty

WORK = ROOT / 'reports/grouped/v052_standalone_kernel'
DEV = ['development_geographic', 'development_temporal', 'development_thinned']
VERIFY = ['verification_geographic', 'verification_temporal']
WIDTHS = [.5, 1., 2.]


def read_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def main():
    WORK.mkdir(exist_ok=True)
    control_summary = json.loads((CONTROL / 'summary.json').read_text())
    protocol = {'hypothesis': 'Smooth nonlinear margin classification may transfer better than brittle tree partitions and class-specific stacked decoding.',
                'family': 'Standalone Nyström RBF kernel plus modified-Huber margin classifier',
                'widths': WIDTHS, 'landmarks': 768, 'seed': 231, 'threads': 3,
                'regularization_alpha': .0001, 'max_iterations': 300,
                'class_weights': 'bounded sqrt inverse frequency [0.2,5], training labels only',
                'clean_thin_weights': [.65, .35],
                'selection': 'One global width maximizes worst development gain plus half mean gain; no per-class bias/ensemble selection.',
                'probabilities': 'Fixed softmax(margins/2), preserving class ranking; no probability calibration.',
                'preprocessing': 'All fitting and class-diverse landmark selection use guarded training rows only.',
                'gate': control_summary['protocol']['gate'],
                'limitations': 'Historical source outer metrics already observed; no blind target/private score claim. Existing label-free peer covariates remain transductive.'}
    path = WORK / 'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('Kernel protocol changed')
    save_json(path, protocol)
    save_json(WORK / 'delivery_policy.json', json.loads((CONTROL / 'delivery_policy.json').read_text()))
    previous = control_summary['protocol']
    inner = pd.read_csv(Path(previous['inner_source']) / 'fold_membership.csv', index_col='ship_id')
    outer = pd.read_csv(Path(previous['outer_selection_source']) / 'fold_membership.csv', index_col='ship_id')
    reserved = outer_reserved_ids(outer)
    source, labels = load_source()
    source = add_claims(add_motion(observation_and_event_features(source, 'train'), 'train'), 'train')
    thin = add_claims(load_thin(source.index), 'thin65')
    for family in ['silence_physics', 'side_context_v2']:
        thin = join_complete(thin, pd.read_parquet(THIN / f'train_{family}.parquet', use_threads=False))
    for family in ['encounters_sync', 'swaps']:
        thin = join_complete(thin, pd.read_parquet(THIN / f'{family}_train.parquet', use_threads=False))
    for cohort, frame in [('clean', source), ('thin', thin)]:
        extra = pd.read_parquet(PROCESSED / f'v050_conditional_reporting/{cohort}.parquet', use_threads=False)
        merged = join_complete(frame, extra)
        if cohort == 'clean': source = merged
        else: thin = merged
    classes = np.asarray(sorted(labels.unique()), dtype=str)
    y = pd.Series(pd.Categorical(labels, categories=classes).codes, index=labels.index)

    def fit_panel(panel, split, width):
        key = f'{panel}_{split}'
        tr, ids = guarded_partition(inner if panel == 'development' else outer, split, reserved, panel == 'development')
        reference = read_npz(CONTROL / f'{key}_comparison.npz')
        if not np.array_equal(reference['ids'], ids.to_numpy(dtype=str)) or not np.array_equal(reference['truth'], y.loc[ids]):
            raise ValueError('Comparison IDs or truth differ')
        folder = WORK / f'width_{width:g}'
        folder.mkdir(exist_ok=True)
        destination = folder / f'{key}.npz'
        provenance = {'train': tr.tolist(), 'evaluation': ids.tolist()}
        membership = folder / f'{key}_membership.json'
        if destination.exists():
            cached = read_npz(destination)
            if json.loads(membership.read_text()) != provenance or not np.array_equal(cached['ids'], reference['ids']):
                raise ValueError('Cached kernel provenance differs')
            return cached
        save_json(membership, provenance)
        train = pd.concat([normalize(source.loc[tr]), normalize(thin.loc[tr])], ignore_index=True)
        evaluations = [normalize(source.loc[ids])]
        if key == 'development_temporal': evaluations.append(normalize(thin.loc[ids]))
        train, evaluation = prepare(train, pd.concat(evaluations, ignore_index=True), 'invariant')
        truth = y.loc[tr].to_numpy()
        counts = np.bincount(truth, minlength=18)
        if not counts.min(): raise ValueError('Missing source class')
        class_weight = np.clip(np.sqrt(len(tr)/(18*counts)), .2, 5)
        weights = np.repeat([.65, .35], len(tr))*np.tile(class_weight[truth], 2)
        weights /= weights.mean()
        print(key, 'width', width, len(tr), 'training ships: fitting standalone kernel', flush=True)
        start = perf_counter()
        model = KernelMargin(width=width).fit(train, np.tile(truth, 2), weights)
        if not np.array_equal(model.classes_, np.arange(18)): raise ValueError('Kernel class order differs')
        probabilities = model.predict_proba(evaluation)
        out = {'ids': reference['ids'], 'prob': probabilities[:len(ids)]}
        if len(evaluations) == 2: out['thin_prob'] = probabilities[len(ids):]
        joblib.dump(model, folder / f'{key}.joblib', compress=3)
        save_json(folder / f'{key}_model.json', model.metadata_)
        np.savez_compressed(destination, **out)
        print(key, 'width', width, f'completed in {perf_counter()-start:.1f}s', flush=True)
        return out

    development = {key: read_npz(CONTROL / f'{key}_comparison.npz') for key in DEV}
    alternatives = {}
    for width in WIDTHS:
        panels = {}
        for split in ['geographic', 'temporal']:
            out = fit_panel('development', split, width)
            panels[f'development_{split}'] = out['prob']
            if split == 'temporal': panels['development_thinned'] = out['thin_prob']
        alternatives[width] = panels
    gains = {width: [score(development[k], alternatives[width][k])-score(development[k], development[k]['control']) for k in DEV] for width in WIDTHS}
    width = max(WIDTHS, key=lambda w: min(gains[w])+.5*np.mean(gains[w]))
    settings = {'width': width, 'development_gains': gains,
                'fit_ids': {k: p['ids'].tolist() for k, p in development.items()}}
    validate_selection_ids(settings['fit_ids'], reserved)
    frozen = WORK / 'frozen_selection.json'
    if frozen.exists() and json.loads(frozen.read_text()) != json.loads(json.dumps(settings)):
        raise ValueError('Kernel selection changed')
    save_json(frozen, settings)
    frozen_hash = file_hash(frozen)
    print('SELECTION FROZEN', width, frozen_hash, flush=True)
    candidates = dict(alternatives[width])
    for split in ['geographic', 'temporal']:
        candidates[f'verification_{split}'] = fit_panel('verification', split, width)['prob']
        if file_hash(frozen) != frozen_hash: raise ValueError('Selection mutated during verification')
    scores = {}
    for key, probability in candidates.items():
        p = read_npz(CONTROL / f'{key}_comparison.npz')
        a, b = score(p, p['control']), score(p, probability)
        scores[key] = {'nested_v033_family_control': a, 'candidate': b, 'gain': b-a}
        if key in VERIFY:
            scores[key]['paired_group_bootstrap_95'] = uncertainty(p['ids'], p['truth'], decode(p['control'], classes, p['swap_mask']), decode(probability, classes, p['swap_mask']), classes)
        np.savez_compressed(WORK / f'{key}_comparison.npz', **{k: p[k] for k in ['ids', 'truth', 'classes', 'swap_mask', 'control']}, candidate=probability)
        print(key, scores[key], flush=True)
    outer_gains = [scores[k]['gain'] for k in VERIFY]
    passed = min(outer_gains) >= .002 and np.mean(outer_gains) >= .005 and scores['development_thinned']['gain'] >= 0
    save_json(WORK / 'summary.json', {'run': WORK.name, 'protocol': protocol, 'scores': scores,
                                    'passed': bool(passed), 'frozen_selection_sha256': frozen_hash})


if __name__ == '__main__':
    main()
