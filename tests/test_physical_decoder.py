import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_physical_decoder import physical_decode,panel_metrics


class PhysicalDecoderTests(unittest.TestCase):
    def test_strict_swap_priority_and_class_mapping(self):
        classes=np.array(['cargo_transit','identity_swap','gps_spoofing'])
        prob=np.array([[.9,.05,.05],[.8,.1,.1],[.7,.1,.2]])
        features=pd.DataFrame({'swap_event_count':[1,2,0],'swap_dim_changed':[0,0,0]})
        baseline,prediction,mask=physical_decode(prob,classes,np.array([True,False,False]),features)
        np.testing.assert_array_equal(baseline,[1,0,0])
        np.testing.assert_array_equal(prediction,[1,2,0])
        np.testing.assert_array_equal(mask,[False,True,False])

    def test_metrics_count_improvement_harm_and_pure_rule_support(self):
        classes=np.array(['cargo_transit','identity_swap','gps_spoofing'])
        truth=np.array([2,0,2,1])
        baseline=np.array([0,0,2,1])
        decoded=np.array([2,2,2,1])
        eligible=np.array([True,True,True,False])
        scores=panel_metrics(truth,baseline,decoded,eligible,classes)
        self.assertEqual(scores['rule_support'],3)
        self.assertEqual(scores['rule_labelled_gps_spoofing'],2)
        self.assertEqual(scores['changed_predictions'],2)
        self.assertEqual(scores['wrong_to_correct'],1)
        self.assertEqual(scores['correct_to_wrong'],1)
        self.assertEqual(scores['wrong_to_other_wrong'],0)


if __name__=='__main__':unittest.main()
