import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from side_context_v2 import extract
from recover_v010 import calibrate


class RecoveryTests(unittest.TestCase):
    def test_calibration_excludes_both_verification_blocks(self):
        arrays={'ids':np.array(['a','b','c']),'truth':np.array([0,1,0]),
                'base':np.full((3,2),.5),'specialist':np.full((3,2),.5),
                'pair':np.ones((3,2)),'swap_mask':np.zeros(3,dtype=bool)}
        roles={'geographic':pd.Series(['train','validation','train'],index=['a','b','c']),
               'temporal':pd.Series(['train','train','validation'],index=['a','b','c'])}
        with patch('recover_v010.optimize_bias',return_value=np.ones(2)) as optimize:
            _,_,counts=calibrate({'geographic':arrays,'temporal':arrays},roles,np.array(['x','y']))
        self.assertEqual(counts,[1,1])
        for call in optimize.call_args_list:
            for truth,prob,swaps in call.args[0]:
                np.testing.assert_array_equal(truth,[0])
                self.assertEqual(prob.shape,(1,2))

    def test_context_batch_boundaries_preserve_whole_track_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            pd.DataFrame({'zone_id':['Z']*4,'vertex':[0,1,2,3],
                          'lat':[9,9,11,11],'lon':[69,71,71,69]}).to_csv(path/'protected_zones.csv',index=False)
            pd.DataFrame({'sector_id':['S'],'lat_min':[8],'lat_max':[12],
                          'lon_min':[68],'lon_max':[72]}).to_csv(path/'sectors.csv',index=False)
            pd.DataFrame({'ship_id':['a'],'sector_id':['S'],'gear':['trawl'],
                          'valid_from':['2026-01-01'],'valid_to':['2026-12-31']}).to_csv(path/'licences.csv',index=False)
            pd.DataFrame({'port_id':['P'],'lat':[10.0],'lon':[70.0],
                          'kind':['fishing']}).to_csv(path/'ports.csv',index=False)
            pd.DataFrame({'ship_id':['a'],'port_id':['P'],'arrival':['2026-06-01'],
                          'departure':['2026-06-02']}).to_csv(path/'port_calls.csv',index=False)
            pd.DataFrame({'ship_id':['a'],'date':['2025-12-01'],'field':['flag'],
                          'old_value':['IN'],'new_value':['PA']}).to_csv(path/'registry_history.csv',index=False)
            pings=pd.DataFrame({'ship_id':['a']*5+['b']*3+['c']*3,
                                'ts':1782864000+np.arange(11)*600,
                                'lat':[10.]*11,'lon':np.linspace(69.5,71.5,11),
                                'sog':[3.]*11,'nav_status':[7]*11})
            pings.to_parquet(path/'train_clean_pings.parquet',index=False)
            small=extract('train',raw_dir=path,processed_dir=path,output_path=path/'small.parquet',batch_size=3)
            large=extract('train',raw_dir=path,processed_dir=path,output_path=path/'large.parquet',batch_size=100)
            pd.testing.assert_frame_equal(small,large)
            self.assertEqual(list(small.index),['a','b','c'])


if __name__=='__main__':unittest.main()
