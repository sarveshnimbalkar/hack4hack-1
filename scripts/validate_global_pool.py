"""Evaluate global logarithmic pooling on the corrected v049 member archives."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score

root = Path(__file__).resolve().parents[1]
work = root/'reports/grouped/v049_strict_nested_rebuild'
out = root/'reports/v055_global_pool.json'
if out.exists():
    raise FileExistsError(out)
members = ['expert','claims','sequence','motion','full']
def evaluate(panel, weight):
    with np.load(work/f'{panel}_raw.npz') as z:
        scores = np.mean([np.log(z[k].clip(1e-12)) for k in members[:-1]], axis=0)
        scores = (1-weight)*scores + weight*np.log(z['full'].clip(1e-12))
        pred = scores.argmax(1)
        pred[z['swap_mask']] = list(z['classes']).index('identity_swap')
        return f1_score(z['truth'],pred,average='macro',labels=np.arange(18),zero_division=0)
dev = ['development_geographic','development_temporal','development_thinned']
grid = {w:[evaluate(p,w) for p in dev] for w in [.25,.5,.75]}
winner = max(grid,key=lambda w:min(grid[w]))
outer = {p:evaluate(p,winner) for p in ['verification_geographic','verification_temporal']}
result = dict(development=grid,selected_weight=winner,outer=outer)
out.write_text(json.dumps(result,indent=2))
print(result)
