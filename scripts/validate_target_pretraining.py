"""Masked trajectory pretraining on supplied unlabelled target ships only."""
import os,json,copy
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import validate_sequence_candidate as seq
import validate_sequence_seeds as seeds
from build_round2_candidate import ROOT

NAME='v035_target_pretraining_r1'

def pretrain(work):
    torch.set_num_threads(os.cpu_count() or 1)
    torch.manual_seed(1401)
    values=seq.Sequences('unlabelled').values
    rng=np.random.default_rng(1401)
    order=rng.permutation(len(values));cut=int(.85*len(order));train,valid=order[:cut],order[cut:]
    encoder=seq.TrajectoryNet(1,18)
    decoder=nn.Sequential(nn.Conv1d(32,32,5,padding=2),nn.GELU(),nn.Conv1d(32,len(seq.CHANNELS),1))
    params=list(encoder.initial.parameters())+list(encoder.residual.parameters())+list(decoder.parameters())
    optimizer=torch.optim.AdamW(params,lr=.001,weight_decay=.005)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=12,eta_min=.0001)
    best=float('inf');state=None;history=[]
    def batch_loss(indices,noise_rng):
        target=torch.from_numpy(values[indices].astype(np.float32))
        mask=torch.from_numpy(noise_rng.random(target.shape)<.25)
        # Keep support/gap information visible; mask actual motion and nav observations.
        mask[:,:4]=False
        valid_values=mask & (target[:,0:1]>0)
        damaged=target.masked_fill(mask,0)
        x=encoder.initial(damaged)
        for block in encoder.residual:x=x+block(x)
        output=F.interpolate(decoder(x),size=target.shape[-1],mode='linear',align_corners=False)
        error=F.smooth_l1_loss(output,target,reduction='none')
        return error[valid_values].mean()
    for epoch in range(12):
        encoder.train();decoder.train();losses=[]
        for start in range(0,len(train),256):
            ids=rng.permutation(train) if start==0 else ids
            loss=batch_loss(ids[start:start+256],rng)
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,5);optimizer.step();losses.append(loss.item())
        schedule.step();encoder.eval();decoder.eval();check=[]
        vrng=np.random.default_rng(1402)
        with torch.no_grad():
            for start in range(0,len(valid),512):check.append(batch_loss(valid[start:start+512],vrng).item())
        value=float(np.mean(check));row={'epoch':epoch+1,'train_loss':float(np.mean(losses)),'heldout_mask_loss':value};history.append(row);print(row,flush=True)
        if value<best:
            best=value;state={k:v.detach().clone() for k,v in encoder.state_dict().items() if k.startswith(('initial.','residual.'))}
    torch.save(state,work/'encoder.pt')
    (work/'pretraining.json').write_text(json.dumps({'data':'unlabelled target ships only; no test/source labels','epochs':12,'mask_fraction':.25,'seed':1401,'target_holdout_fraction':.15,'history':history},indent=2))
    return state

if __name__=='__main__':
    work=ROOT/'reports/grouped'/NAME
    work.mkdir(exist_ok=False)
    state=pretrain(work)
    original=seeds.fit_model
    def warm(*args,**kwargs):return original(*args,**kwargs,pretrained_state=state)
    seeds.fit_model=warm
    seeds.run(NAME,[917],28,os.cpu_count() or 1,False)
