"""Fixed two-seed stability test; validate aggregate without test-label feedback."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    out=ROOT/'reports/grouped/v041_gce_stability_r1';out.mkdir(exist_ok=False);dest=out/'seed0';dest.mkdir()
    for key in ['development_geographic','development_temporal','verification_geographic','verification_temporal']:
        with np.load(ROOT/f'reports/grouped/v039_generalized_ce_r1/seed97/{key}.npz') as a,np.load(ROOT/f'reports/grouped/v040_gce_seed109/seed109/{key}.npz') as b:
            if a.files!=b.files:raise ValueError('Schema differs')
            merged={}
            for k in a.files:
                if k.endswith('prob'):merged[k]=.5*(a[k]+b[k])
                else:
                    if not np.array_equal(a[k],b[k]):raise ValueError('IDs differ')
                    merged[k]=a[k]
            np.savez_compressed(dest/f'{key}.npz',**merged)
    (out/'config.json').write_text(json.dumps({'method':'GCE q=.7 fixed average of seeds97,109','sources':['v039_generalized_ce_r1','v040_gce_seed109'],'purpose':'Stability check against v021,v028,v033'},indent=2))
