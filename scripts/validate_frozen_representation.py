"""Use frozen target-pretrained trajectory representations as tree-model inputs."""
import os,json
import torch
import numpy as np
import pandas as pd
from torch.nn import functional as F
import validate_full_features as full
from validate_sequence_candidate import TrajectoryNet,Sequences

NAME='v037_frozen_representation_r1'
CACHE=full.ROOT/'data/processed/v037_frozen_target'

@torch.no_grad()
def extract(split,model):
    path=CACHE/f'{split}.parquet'
    if path.exists():return pd.read_parquet(path,use_threads=False)
    data=Sequences(split);parts=[]
    for start in range(0,len(data.ids),512):
        x=model.initial(torch.from_numpy(data.values[start:start+512].astype(np.float32)))
        for block in model.residual:x=x+block(x)
        time=x.shape[-1]
        h=torch.cat((x.mean(-1),x.amax(-1),x.reshape(len(x),x.shape[1],4,time//4).mean(-1).flatten(1)),dim=1)
        parts.append(h.numpy())
    values=np.concatenate(parts)
    table=pd.DataFrame(values,index=data.ids,columns=[f'target_repr_{i}' for i in range(values.shape[1])]);table.index.name='ship_id'
    if not np.isfinite(values).all():raise ValueError('Nonfinite encoder output')
    table.to_parquet(path);print(f'Saved frozen {split} representation {table.shape}',flush=True)
    return table

if __name__=='__main__':
    work=full.ROOT/'reports/grouped'/NAME
    if work.exists():raise FileExistsError(NAME)
    CACHE.mkdir(exist_ok=False)
    torch.set_num_threads(os.cpu_count() or 1)
    model=TrajectoryNet(1,18)
    state=torch.load(full.ROOT/'reports/grouped/v035_target_pretraining_r1/encoder.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=False);model.eval()
    tables={split:extract(split,model) for split in ['train','thin65']}
    old_motion,old_thin=full.add_motion,full.load_thin
    def motion(frame,split):return full.join_complete(old_motion(frame,split),tables[split])
    def thin(ids):return full.join_complete(old_thin(ids),tables['thin65'].loc[ids])
    full.add_motion,full.load_thin=motion,thin
    full.run(NAME,['development_geographic','development_temporal','verification_geographic','verification_temporal'],os.cpu_count() or 1,107,
        {'n_estimators':500,'learning_rate':.035,'num_leaves':23,'min_child_samples':65,'reg_lambda':8})
