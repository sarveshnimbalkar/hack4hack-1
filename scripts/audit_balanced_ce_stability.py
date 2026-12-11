"""Seed perturbation check with v045 class weights frozen; no weight reselection."""
import json
import torch
import numpy as np
from build_round2_sequence_ensemble import ROOT,DEV,VERIFY,normalized,decode,macro_f1

if __name__=='__main__':
    first=ROOT/'reports/grouped/v043_balanced_ce_link_r1'
    second=ROOT/'reports/grouped/v046_balanced_ce_seed151'
    work=ROOT/'reports/grouped/v047_balanced_ce_stability';work.mkdir(exist_ok=False)
    original=json.loads((first/'comparison/summary.json').read_text());weights=np.asarray(list(original['weights'].values()))
    report={'method':'Frozen v045 weights; no new hyperparameters or class-weight search','seeds':[131,151],'scores':{}}
    for key in (*DEV,*VERIFY):
        src='development_temporal' if key=='development_thinned' else key
        with np.load(first/f'seed131/{src}.npz') as a,np.load(second/f'seed151/{src}.npz') as b,np.load(ROOT/f'reports/grouped/v021_sequence_claims_blend/{key}.npz') as z:
            field='thin_prob' if key=='development_thinned' else 'prob';idfield='thin_ids' if key=='development_thinned' else 'ids'
            if not np.array_equal(a[idfield],b[idfield]) or not np.array_equal(a[idfield],z['ids']):raise ValueError('IDs differ')
            scores={}
            for name,p in [('seed131',a[field]),('seed151',b[field]),('average',.5*(a[field]+b[field]))]:
                final=normalized(np.clip(z['blend']+weights*(p-z['v010']),1e-9,None))
                scores[name]=macro_f1(z['truth'],decode(final,z['classes'],z['swap_mask']),18)
            scores.update(v033=original['scores'][key]['v033'],v028=original['scores'][key]['v028']);report['scores'][key]=scores
    report['average_improves_v045_all_gate_panels']=all(report['scores'][key]['average']>report['scores'][key]['seed131'] for key in (*VERIFY,'development_thinned'))
    report['seed151_retains_v033_gains_all_gate_panels']=all(report['scores'][key]['seed151']>report['scores'][key]['v033'] for key in (*VERIFY,'development_thinned'))
    (work/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
