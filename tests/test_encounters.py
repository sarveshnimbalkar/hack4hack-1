"""Geometry/identity regressions independent of training labels."""
import sys,unittest
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from encounters import build_features

class EncounterTests(unittest.TestCase):
    def test_partner_persistence_and_isolation(self):
        rows=[]
        for t in [1,2,3]:
            rows += [('a',t,10.,70.,1.,359.),('b',t,10.,70.001,1.,1.),('c',t,20.,70.,12.,90.)]
        f=build_features(pd.DataFrame(rows,columns=['ship_id','time_bin','lat','lon','sog','cog']))
        self.assertEqual(f.loc['a','enc_best_partner_bins'],3)
        self.assertEqual(f.loc['a','enc_best_partner_run_bins'],3)
        self.assertEqual(f.loc['c','enc_partner_count'],0)
        self.assertAlmostEqual(f.loc['a','enc_nearest_course_diff_mean'],2.)

    def test_position_ties_exclude_self(self):
        f=build_features(pd.DataFrame([('a',1,10.,70.,1.,0.),('b',1,10.,70.,2.,0.)],columns=['ship_id','time_bin','lat','lon','sog','cog']))
        self.assertTrue((f.enc_partner_count==1).all())
        self.assertTrue((f.enc_nearest_speed_diff_mean==1).all())

if __name__=='__main__':unittest.main()
