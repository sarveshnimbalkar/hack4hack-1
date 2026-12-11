"""GCE exact logit gradient with positive approximate diagonal curvature."""
from dataclasses import dataclass
import numpy as np
from robust_multiclass import softmax_logits

@dataclass
class GeneralizedCrossEntropy:
    q: float=.7
    def __post_init__(self):
        if not 0<=self.q<=1:raise ValueError('q must be in [0,1]')
    def __call__(self,y_true,raw_predictions,weight=None):
        p=softmax_logits(raw_predictions,18);y=np.asarray(y_true,dtype=int)
        influence=np.power(p[np.arange(len(y)),y],self.q)
        if weight is not None:influence=influence*np.asarray(weight)
        grad=p.copy();grad[np.arange(len(y)),y]-=1
        grad*=influence[:,None]
        hess=np.maximum(p*(1-p),1e-12)*influence[:,None]
        return grad,hess
    def loss(self,y,raw):
        raw=np.asarray(raw,dtype=float);center=raw-raw.max(1,keepdims=True)
        logp=center[np.arange(len(y)),y]-np.log(np.exp(center).sum(1))
        return float((-logp if self.q==0 else -np.expm1(self.q*logp)/self.q).sum())
