"""Descriptive check against archived v033, in addition to nested-control gate."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from refine_round2_decisions import normalized,macro_f1
from build_round2_candidate import decode

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,default=ROOT/'reports/grouped/v049_strict_nested_rebuild')
    work=parser.parse_args().work.resolve();summary=json.loads((work/'summary.json').read_text());policy=json.loads((work/'delivery_policy.json').read_text())
    weights=np.load(ROOT/'reports/grouped/v028_addon_full_lgbm/addon_weights.npy');rows={}
    for key in ['verification_geographic','verification_temporal']:
        with np.load(ROOT/f'reports/grouped/v021_sequence_claims_blend/{key}.npz') as b,np.load(work/f'{key}_comparison.npz') as new:
            if not np.array_equal(b['classes'],new['classes']):raise ValueError('Class order differs')
            parts=[]
            for p in sorted((ROOT/'reports/grouped/v023_full_features').glob(f'seed*/{key}.npz')):
                with np.load(p) as z:
                    if not np.array_equal(z['ids'],b['ids']):raise ValueError('Historical members differ')
                    parts.append(z['prob'])
            if len(parts)!=3:raise ValueError('Expected exactly three historical full-feature seeds')
            b28=normalized(np.clip(b['blend']+weights*(np.mean(parts,0)-b['v010']),1e-9,None));b33=normalized(.5*b['blend']+.5*b28)
            pos=pd.Index(b['ids']).get_indexer(new['ids'])
            if np.any(pos<0) or not np.array_equal(new['truth'],b['truth'][pos]):raise ValueError('Reference identities/labels differ')
            old_labels=decode(b33[pos],new['classes'],new['swap_mask'])
            new_labels=decode(new['candidate'],new['classes'],new['swap_mask'])
            baseline=macro_f1(new['truth'],old_labels,18)
            candidate=macro_f1(new['truth'],new_labels,18)
            def per_class(predicted):
                cm=np.bincount(new['truth'].astype(int)*18+predicted.astype(int),minlength=324).reshape(18,18)
                denominator=cm.sum(0)+cm.sum(1)
                f1=np.divide(2*np.diag(cm),denominator,out=np.zeros(18),where=denominator>0)
                return f1,cm.sum(1)
            old_f1,support=per_class(old_labels);new_f1,_=per_class(new_labels)
            rows[key]={'historical_v033':baseline,'new_candidate':candidate,'gain':candidate-baseline,
                       'changed_predictions':int(np.sum(old_labels!=new_labels)),
                       'per_class':{c:{'support':int(support[i]),'v033_f1':float(old_f1[i]),'candidate_f1':float(new_f1[i]),'gain':float(new_f1[i]-old_f1[i])} for i,c in enumerate(new['classes'])}}
    allowed=bool(summary['passed'] and all(v['gain']>=0 for v in rows.values()))
    report={'historical_outer_comparison':rows,'nested_gate_passed':summary['passed'],'eligible_for_full_refit':allowed,'policy':policy,'limitations':'Archived v033 selection was not nested; this is a descriptive additional hurdle, not a clean independent test or public-score estimate.'}
    path=work/'historical_comparison.json'
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
