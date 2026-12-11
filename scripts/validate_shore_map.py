"""Check spatial consistency of reported shore distance against disjoint reference ships."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed'
WORK = ROOT / 'reports/grouped/v049_strict_nested_rebuild'


def pings(split):
    cols = ['ship_id', 'lat', 'lon', 'dist_shore_km']
    df = pd.read_parquet(DATA / f'{split}_clean_pings.parquet', columns=cols).dropna()
    df['cell'] = (np.floor(df.lat * 20).astype('int32') * 10000
                  + np.floor(df.lon * 20).astype('int32'))
    return df


def evidence(reference, query):
    # A stationary ship can emit hundreds of pings in one cell. Give each ship one vote.
    points = reference.groupby(['cell', 'ship_id']).dist_shore_km.median()
    grouped = points.groupby(level='cell')
    mapping = grouped.median().where(grouped.size() >= 3)
    residual = (query.dist_shore_km - query.cell.map(mapping)).abs()
    counts = pd.DataFrame({'id': query.ship_id, 'hit': residual.gt(12)}).groupby('id').hit.sum()
    # A cell spans at most 8 km diagonally. Require repeated excess above that width.
    return counts.ge(3)


def main():
    output = ROOT / 'reports/v057_shore_map.json'
    if output.exists():
        raise FileExistsError(output)
    labels = pd.read_csv(ROOT/'data/raw/train_labels.csv').set_index('ship_id').label
    reserved = set(json.loads((WORK/'outer_reserved_ids.json').read_text()))
    ids = sorted(set(labels.index) - reserved)
    reference_ids = set(ids[::2])
    source = pings('train')
    use = source.ship_id.isin(reference_ids)
    evidence_train = evidence(source[use], source[~use])
    del source
    report = {}
    for panel in ['geographic', 'temporal']:
        with np.load(WORK/f'verification_{panel}_comparison.npz') as z:
            truth = z['truth']
            classes = z['classes']
            gps = list(classes).index('gps_spoofing')
            swap = list(classes).index('identity_swap')
            before = z['control'].argmax(1)
            before[z['swap_mask']] = swap
            flag = evidence_train.reindex(z['ids'], fill_value=False).to_numpy() & ~z['swap_mask']
            after = np.where(flag, gps, before)
            metric = dict(average='macro', labels=np.arange(18), zero_division=0)
            report[panel] = dict(flagged=int(flag.sum()), flagged_gps=int((truth[flag]==gps).sum()),
                                 control=f1_score(truth,before,**metric), candidate=f1_score(truth,after,**metric))
    flag = evidence(pings('unlabelled'), pings('test'))
    old = pd.read_csv(Path.home()/'Downloads/submission_v022_ensemble.csv').set_index('id').label
    candidates = flag.reindex(old.index, fill_value=False) & ~old.isin(['identity_swap','gps_spoofing'])
    report['target'] = dict(flagged=int(flag.sum()), possible_changes=int(candidates.sum()),
                            previous_classes=old[candidates].value_counts().to_dict())
    output.write_text(json.dumps(report, indent=2)+'\n')
    print(report)


if __name__ == '__main__':
    main()
