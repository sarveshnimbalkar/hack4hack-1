"""Counterfactual audit: exclude both outer holdouts from development model training."""
import os,json
import torch
import validate_full_features as full
import validate_balanced_gce as ce

if __name__=='__main__':
    name='v048_nested_development_audit'
    if (full.ROOT/'reports/grouped'/name).exists():raise FileExistsError(name)
    ce.Q=0.;full.fit=ce.fit
    full.run(name,['development_geographic','development_temporal'],os.cpu_count() or 1,131,
        {'audit':'counterfactual outer-verification exclusion','objective':'balanced CE q0','source_control':'v043_balanced_ce_link_r1','warning':'Frozen v033 baseline selection remains historical; this audit alone cannot justify a new CSV'},exclude_verification_from_development=True)
