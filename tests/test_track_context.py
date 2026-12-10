"""Geometry and temporal licence semantics for the exact context extractor."""
import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from track_context import inside_polygon, process


class TrackContextTests(unittest.TestCase):
    def test_polygon(self):
        vx=np.array([0.,1.,1.,0.]);vy=np.array([0.,0.,1.,1.])
        self.assertEqual(inside_polygon(np.array([.5,2]),np.array([.5,.5]),vx,vy).tolist(),[True,False])

    def test_duplicate_and_licence_semantics(self):
        z=pd.DataFrame({'vertex':range(4),'lon':[0.,1.,1.,0.],'lat':[0.,0.,1.,1.]})
        s=pd.DataFrame([dict(sector_id='s',region='x',lat_min=0,lat_max=1,lon_min=0,lon_max=1)])
        l=pd.DataFrame([dict(ship_id='A',sector_id='s',gear='trawl',from_ts=100,to_ts=200)])
        ports=pd.DataFrame([dict(lat=.5,lon=.5,kind='commercial')])
        p=pd.DataFrame(dict(ship_id=['A']*4,ts=[110,110,150,250],lat=[.5,.5,2,.5],lon=[.5,.5,2,.5],sog=[3.]*4))
        f=process(p,([z],s,l,ports)).loc['A']
        self.assertEqual(f.ctx_n_pings,3)
        self.assertAlmostEqual(f.ctx_zone_share,2/3)
        self.assertAlmostEqual(f.ctx_licence_any_valid_share,1/3)
        self.assertAlmostEqual(f.ctx_licence_trawl_valid_share,1/3)
        self.assertAlmostEqual(f.ctx_fishing_without_any_licence_conditional,2/3)
        self.assertEqual(f.ctx_port_all_min_km,0)


if __name__=='__main__':unittest.main()
