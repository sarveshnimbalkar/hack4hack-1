"""Bounded BBSE label-shift audit using archived model outputs, no target labels."""
import json
import torch
import numpy as np
from scipy.optimize import lsq_linear
from build_round2_sequence_ensemble import ROOT,DEV,VERIFY,decode,macro_f1,normalized

RUN='v034_bounded_label_shift_r1'

def estimate(reference,truth,target):
    prior=np.bincount(truth,minlength=18)/len(truth)
    if np.any(prior==0):raise ValueError('Missing calibration class')
    confusion=np.stack([reference[truth==c].mean(0) for c in range(18)],axis=1)
    cond=float(np.linalg.cond(confusion))
    # Ridge-to-source regularization controls weakly identified class pairs.
    ridge=.05
    a=np.vstack([confusion,np.sqrt(ridge)*np.eye(18),np.ones((1,18))])
    b=np.r_[target.mean(0),np.sqrt(ridge)*prior,1.]
    sol=lsq_linear(a,b,bounds=(.5*prior,2*prior),tol=1e-9).x
    sol/=sol.sum()
    ratio=np.clip(sol/prior,.5,2.)
    return ratio,{'condition_number':cond,'residual':float(np.linalg.norm(confusion@sol-target.mean(0))),'source_prior':prior.tolist(),'estimated_prior':sol.tolist()}

def main():
    work=ROOT/'reports/grouped'/RUN;work.mkdir(exist_ok=False)
    weights=np.load(ROOT/'reports/grouped/v028_addon_full_lgbm/addon_weights.npy')
    panels={}
    for key in (*DEV,*VERIFY):
        with np.load(ROOT/f'reports/grouped/v021_sequence_claims_blend/{key}.npz') as z:b={k:z[k] for k in z.files}
        src='development_temporal' if key=='development_thinned' else key
        parts=[]
        for path in sorted((ROOT/'reports/grouped/v023_full_features').glob(f'seed*/{src}.npz')):
            with np.load(path) as z:
                ids,p=(z['thin_ids'],z['thin_prob']) if key=='development_thinned' else (z['ids'],z['prob'])
                assert np.array_equal(ids,b['ids']);parts.append(p)
        p28=normalized(np.clip(b['blend']+weights*(np.mean(parts,0)-b['v010']),1e-9,None))
        b['p28']=p28;b['p33']=normalized(.5*b['blend']+.5*p28);panels[key]=b
    ratios={};diagnostics={}
    for key,b in panels.items():
        refs=['development_temporal'] if key=='development_geographic' else ['development_geographic'] if key.startswith('development') else ['development_geographic','development_temporal']
        ids=[];pred=[];truth=[];seen=set()
        for name in refs:
            r=panels[name]
            keep=np.asarray([i not in seen and i not in set(b['ids']) for i in r['ids']])
            seen.update(r['ids'][keep]);pred.extend(r['p33'][keep]);truth.extend(r['truth'][keep])
        ratio,diag=estimate(np.asarray(pred),np.asarray(truth,dtype=int),b['p33'])
        ratios[key]=ratio;diagnostics[key]=diag
    def prediction(key,strength):return normalized(panels[key]['p33']*np.power(ratios[key],strength))
    def sc(key,p):
        b=panels[key];return macro_f1(b['truth'],decode(p,b['classes'],b['swap_mask']),18)
    options=(0.,.15,.3,.5)
    # Penalize the worst development-panel loss as well as mean performance.
    def objective(t):
        gains=np.array([sc(k,prediction(k,t))-sc(k,panels[k]['p33']) for k in DEV])
        return gains.min()+.3*gains.mean()-.001*t*t
    selected=max(options,key=objective)
    report={'run':RUN,'method':'Ridge-regularized bounded soft BBSE','strength':selected,'selection':'Leave-panel-out calibration; exclude all evaluated IDs from calibration; choose strength on development only','scores':{},'diagnostics':diagnostics,'limitations':['Class conditional invariance under label shift is unproven across seas.','Historical model/fold selection is not fully nested.','No hidden target labels used or locally available.']}
    for k,b in panels.items():
        pred=prediction(k,selected);v33=sc(k,b['p33']);v28=sc(k,b['p28']);s=sc(k,pred)
        report['scores'][k]={'v033':v33,'v028':v28,'candidate':s,'gain_vs_v033':s-v33,'gain_vs_v028':s-v28}
        np.savez_compressed(work/f'{k}.npz',ids=b['ids'],truth=b['truth'],classes=b['classes'],prob=pred)
    report['passed']=all(min(report['scores'][k]['gain_vs_v033'],report['scores'][k]['gain_vs_v028'])>0 for k in (*VERIFY,'development_thinned'))
    (work/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='diagnostics'},indent=2))

if __name__=='__main__':main()
