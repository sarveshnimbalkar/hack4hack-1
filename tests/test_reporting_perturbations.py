import sys,unittest
from pathlib import Path
import polars as pl
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from reporting_perturbations import perturb


class ReportingPerturbationTests(unittest.TestCase):
    def setUp(self):
        self.frame=pl.DataFrame({'ship_id':['a']*101+['b']*101,
            'ts':list(range(101))*2,'sog':[3.]*202})

    def test_preserves_endpoints_values_and_schema(self):
        result=perturb(self.frame.lazy(),retain=.5,burst_fraction=.1).collect()
        self.assertEqual(result.schema,self.frame.schema)
        for ship in ['a','b']:
            times=result.filter(pl.col('ship_id')==ship)['ts'].to_list()
            self.assertEqual((min(times),max(times)),(0,100))
        self.assertTrue((result['sog']==3).all())
        self.assertLess(len(result),len(self.frame))

    def test_ship_partition_and_row_order_invariant(self):
        whole=perturb(self.frame.lazy()).collect().sort(['ship_id','ts'])
        separate=pl.concat([perturb(self.frame.filter(pl.col('ship_id')==s).lazy()).collect()
                            for s in ['b','a']]).sort(['ship_id','ts'])
        reverse=perturb(self.frame.reverse().lazy()).collect().sort(['ship_id','ts'])
        self.assertTrue(whole.equals(separate))
        self.assertTrue(whole.equals(reverse))

    def test_identity_and_invalid_settings(self):
        self.assertTrue(perturb(self.frame.lazy(),retain=1,bursts=0).collect().equals(self.frame))
        with self.assertRaises(ValueError):perturb(self.frame.lazy(),retain=0)

if __name__=='__main__':unittest.main()
