"""User-authorized exploratory export; no claim of validation promotion."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
name='v054_standalone_full_lgbm_probe'
folder=ROOT/'models/v028_addon_full_lgbm'
path=ROOT/'submissions'/f'{name}.csv'
if path.exists():raise FileExistsError(path)
with np.load(folder/'predictions.npz',allow_pickle=False) as z:
 ids,classes,swaps=z['ids'],z['classes'],z['swap_mask']
p=np.load(folder/'addon_prob.npy',allow_pickle=False)
sample=pd.read_csv(ROOT/'data/raw/sample_submission.csv')
assert np.array_equal(ids,sample.id.to_numpy()) and len(ids)==15000 and len(set(ids))==15000
assert p.shape==(15000,len(classes)) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1)
labels=classes[p.argmax(1)];labels[swaps.astype(bool)]='identity_swap'
out=pd.DataFrame({'id':ids,'label':labels})
assert list(out)==['id','label'] and out.label.isin(pd.read_csv(ROOT/'data/raw/train_labels.csv').label).all()
with path.open('x') as f:out.to_csv(f,index=False)
old=pd.read_csv(ROOT/'submissions/v033_conservative_probe.csv').set_index('id').loc[ids,'label'].to_numpy()
report={'run':name,'status':'exploratory; validation gate waived by latest user request; hidden score unknown','method':'Standalone saved full-data three-seed LightGBM component, historical base bias retained, strict swap decoding; no v021/v033 blend','source_probability_sha256':hashlib.sha256((folder/'addon_prob.npy').read_bytes()).hexdigest(),'submission_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'changes_vs_v033':int((labels!=old).sum()),'rows':15000,'uploads':'manual only','limitations':'Uses historical full refit and its historical thin-feature limitations; not the corrected v049 component or a newly trained model.'}
(ROOT/'reports'/f'{name}.json').write_text(json.dumps(report,indent=2)+'\n')
with (ROOT/'notes.md').open('a') as f:f.write('\n### v054 exploratory standalone CSV — user requested direct leaderboard testing\n\n'+json.dumps(report,indent=2)+'\nNo automatic upload. Earlier gate-only export policy superseded for this exploratory export by latest user request. No claim of improvement.\n')
print(json.dumps(report,indent=2))
