"""Undo GCE's population-optimal probability power distortion, fixed q=.7."""
import json
import torch
import numpy as np
import pandas as pd
from build_round2_candidate import ROOT,RAW
from validate_pair_decoder import DEVELOPMENT,VERIFICATION
from refine_round2_decisions import normalized

NAME='v042_gce_probability_link_r1'
if __name__=='__main__':
    work=ROOT/'reports/grouped'/NAME;dest=work/'seed0';dest.mkdir(parents=True,exist_ok=False)
    labels=pd.read_csv(RAW/'train_labels.csv',index_col='ship_id').label
    meta=json.loads((ROOT/'reports/grouped/v010_verified_decoder/summary.json').read_text());classes=np.asarray(meta['classes']);bias=np.asarray(meta['base_bias'])
    y=pd.Series(pd.Categorical(labels,categories=classes).codes,index=labels.index)
    for key in ['development_geographic','development_temporal','verification_geographic','verification_temporal']:
        panel,split=key.split('_');roles=pd.read_csv((DEVELOPMENT if panel=='development' else VERIFICATION)/'fold_membership.csv',index_col='ship_id')
        fit_ids=roles.index[roles[split].eq('train')]
        counts=np.bincount(y.loc[fit_ids],minlength=18);prior=counts/counts.sum();parts=[]
        for name,seed in [('v039_generalized_ce_r1',97),('v040_gce_seed109',109)]:
            with np.load(ROOT/f'reports/grouped/{name}/seed{seed}/{key}.npz') as z:
                row={k:z[k].copy() for k in z.files}
            def inverse(p):
                raw=normalized(p*np.sqrt(prior)/bias)
                eta=normalized(np.power(np.maximum(raw,1e-15),.3))
                return normalized(eta/np.sqrt(prior)*bias)
            row['prob']=inverse(row['prob'])
            if 'thin_prob' in row:row['thin_prob']=inverse(row['thin_prob'])
            parts.append(row)
        for field in parts[0]:
            if not field.endswith('prob') and not np.array_equal(parts[0][field],parts[1][field]):raise ValueError('ID mismatch')
        merged={k:(.5*(parts[0][k]+parts[1][k]) if k.endswith('prob') else parts[0][k]) for k in parts[0]}
        np.savez_compressed(dest/f'{key}.npz',**merged)
    (work/'config.json').write_text(json.dumps({'q':.7,'link_exponent':.3,'method':'GCE p proportional to eta^(1/(1-q)); recover eta by p^(1-q), then fixed prior/bias transform','seeds':[97,109],'selection':'power fixed from loss derivation, not tuned to scores','limitations':'Population optimum argument need not yield calibrated probabilities for finite regularized boosted models.'},indent=2))
