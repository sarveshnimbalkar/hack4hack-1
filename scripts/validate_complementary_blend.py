"""Development-selected conservative blend of complementary noise/sequence models."""
import json,itertools
import torch
import numpy as np
from build_round2_sequence_ensemble import ROOT,DEV,VERIFY,decode,macro_f1,normalized

RUN='v036_complementary_blend_r1'
MEMBERS=('v035_target_pretraining_r1','v032_noise_loss_r1')

def main():
    out=ROOT/'reports/grouped'/RUN;out.mkdir(exist_ok=False)
    oldw=np.load(ROOT/'reports/grouped/v028_addon_full_lgbm/addon_weights.npy')
    panels={}
    for key in (*DEV,*VERIFY):
        with np.load(ROOT/f'reports/grouped/v021_sequence_claims_blend/{key}.npz') as z:b={k:z[k] for k in z.files}
        src='development_temporal' if key=='development_thinned' else key
        def read(run):
            arr=[]
            for path in sorted((ROOT/'reports/grouped'/run).glob(f'seed*/{src}.npz')):
                with np.load(path) as z:
                    ids,p=(z['thin_ids'],z['thin_prob']) if key=='development_thinned' else (z['ids'],z['prob'])
                    if not np.array_equal(ids,b['ids']):raise ValueError('ID mismatch')
                    arr.append(p)
            if not arr:raise ValueError('Missing panel '+run)
            return np.mean(arr,0)
        p28=normalized(np.clip(b['blend']+oldw*(read('v023_full_features')-b['v010']),1e-9,None))
        b['v033']=normalized(.5*b['blend']+.5*p28)
        b['alternates']=np.stack([read(m) for m in MEMBERS]);panels[key]=b
    def pred(key,w):
        b=panels[key]
        return normalized(np.clip(b['v033']+np.sum(w[:,None,:]*(b['alternates']-b['v010']),axis=0),1e-9,None))
    def sc(key,w):
        b=panels[key];return macro_f1(b['truth'],decode(pred(key,w),b['classes'],b['swap_mask']),18)
    w=np.zeros((2,18));base={k:sc(k,w) for k in DEV}
    def objective(w):
        gains=np.array([sc(k,w)-base[k] for k in DEV])
        return gains.min()+.5*gains.mean()-.01*np.mean(w.sum(0)**2)
    best=objective(w);choices=[x for x in itertools.product((0,.1,.2,.3),repeat=2) if sum(x)<=.3+1e-9]
    classes=panels[DEV[0]]['classes']
    for _ in range(2):
        for j,c in enumerate(classes):
            if c=='identity_swap':continue
            for option in choices:
                p=w.copy();p[:,j]=option;value=objective(p)
                if value>best+1e-7:w,best=p,value
    report={'run':RUN,'members':MEMBERS,'weights':dict(zip(classes,w.T.tolist())),'selection':'Development-only worst-panel + .5*mean gain, .01 shrinkage, per-class total cap .3','scores':{},'limitations':['Constituent models were selected after seeing historical verification; evaluation is exploratory, not fresh.','Source scores do not estimate hidden public/private score.']}
    for key,b in panels.items():
        before=sc(key,np.zeros_like(w));after=sc(key,w)
        report['scores'][key]={'v033':before,'candidate':after,'gain':after-before}
        np.savez_compressed(out/f'{key}.npz',ids=b['ids'],truth=b['truth'],classes=classes,swap_mask=b['swap_mask'],v033=b['v033'],candidate=pred(key,w))
    report['passed']=all(report['scores'][k]['gain']>0 for k in (*VERIFY,'development_thinned'))
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
