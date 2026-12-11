"""GCE q=.7 versus archived matched CE v031, no noise-transition assumption."""
import os,argparse
import torch
import validate_noise_loss as control
from generalized_cross_entropy import GeneralizedCrossEntropy
from build_round2_candidate import ROOT

NAME='v039_generalized_ce_r1'
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--name',default=NAME);parser.add_argument('--seed',type=int,default=97);args=parser.parse_args()
    NAME=args.name
    if (ROOT/'reports/grouped'/NAME).exists():raise FileExistsError(NAME)
    control.SymmetricNoiseObjective=lambda **kwargs:GeneralizedCrossEntropy(q=.7)
    control.full.fit=control.fit
    control.full.run(NAME,['development_geographic','development_temporal','verification_geographic','verification_temporal'],os.cpu_count() or 1,args.seed,
        {'objective_name':'GeneralizedCrossEntropy','q':.7,'curvature':'positive diagonal approximation','training_class_weight':'none','posterior_correction':'sqrt fold training prior','matched_ce':'v031_ce_control_r1'})
