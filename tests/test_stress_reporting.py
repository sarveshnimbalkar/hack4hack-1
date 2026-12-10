"""Verify the thinning rule and categorical restoration without model fitting."""
import sys,tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from stress_reporting import export_thinned,prediction_frame


class ReportingStressTests(unittest.TestCase):
    def test_streaming_filter_exact_and_ordered(self):
        table=pa.table({'ship_id':['A']*60+['B']*60,'ts':list(range(60))+list(range(60)),
            'lat':[10.]*120,'sog':pa.array([1.]*120,type=pa.float32())})
        with tempfile.TemporaryDirectory() as temporary:
            source=Path(temporary)/'source.parquet';dest=Path(temporary)/'stress.parquet'
            pq.write_table(table,source)
            info=export_thinned(source,dest,batch_size=17)
            output=pq.read_table(dest)
            mask=(pl.from_arrow(table['ts']).hash(seed=123)%10000<6500).to_arrow()
            expected=table.filter(mask)
            self.assertTrue(output.equals(expected))
            self.assertEqual(output.schema,table.schema)
            self.assertEqual(info['retained_rows'],expected.num_rows)
            self.assertEqual(pq.read_table(source).num_rows,120)

    def test_restore_categories_and_reject_reordered_features(self):
        booster=SimpleNamespace(feature_name=lambda:['type','speed'],pandas_categorical=[['A','B','C']])
        data=pd.DataFrame({'type':pd.Categorical(['B','A'],categories=['B','A']), 'speed':[1.,2.]})
        prepared=prediction_frame(data,booster)
        self.assertEqual(prepared['type'].cat.categories.tolist(),['A','B','C'])
        self.assertEqual(prepared['type'].cat.codes.tolist(),[1,0])
        with self.assertRaises(ValueError):prediction_frame(data[['speed','type']],booster)


if __name__=='__main__':unittest.main()
