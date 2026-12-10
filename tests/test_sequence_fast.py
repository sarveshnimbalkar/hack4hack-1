"""Independent expected statistics for ordered synthetic tracks."""
import sys
from pathlib import Path
import unittest
import math
import polars as pl
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from sequence_fast import aggregate


class FastSequenceTests(unittest.TestCase):
    @staticmethod
    def track():
        n=16
        return pl.DataFrame(dict(ship_id=['A']*n,ts=[i*60 for i in range(n)],
            lat=[10.]*n,lon=[70.]*n,sog=list(map(float,range(n))),cog=[359. if i%2==0 else 1. for i in range(n)],
            heading=[359 if i%2==0 else 1 for i in range(n)],draught=[4.]*8+[5.]*8,
            dim_bow=[20.]*8+[40.]*8,dim_stern=[5.]*n))

    def test_lags_phases_jumps(self):
        p=self.track()
        row=aggregate(p.lazy()).collect().row(0,named=True)
        self.assertAlmostEqual(row['fastseq_sog_autocorr1'],1)
        self.assertAlmostEqual(row['fastseq_sog_autocorr10'],1)
        self.assertAlmostEqual(row['fastseq_cog_alignment1'],math.cos(math.radians(2)))
        self.assertAlmostEqual(row['fastseq_cog_alignment2'],1)
        self.assertAlmostEqual(row['fastseq_phase0_speed'],.5)
        self.assertAlmostEqual(row['fastseq_phase7_speed'],14.5)
        self.assertEqual(row['fastseq_sogjump_q100'],1)
        self.assertEqual(row['fastseq_draughtjump_q100'],1)
        self.assertEqual(row['fastseq_dimjump_q100'],20)
        self.assertEqual(row['fastseq_headingjump_q100'],2)

    def test_gap_context_and_deduplication(self):
        p=self.track().with_columns(pl.when(pl.col('ts')>=480).then(pl.col('ts')+1000).otherwise(pl.col('ts')).alias('ts'))
        p=pl.concat([p,p.head(1)])
        row=aggregate(p.lazy()).collect().row(0,named=True)
        self.assertEqual(row['fastseq_max_gap_before_speed'],7)
        self.assertEqual(row['fastseq_max_gap_after_speed'],8)
        self.assertEqual(row['fastseq_max_gap_dt'],1060)
        self.assertEqual(row['fastseq_max_gap_dimjump'],20)
        self.assertEqual(row['fastseq_max_gap_phase'],4)


if __name__=='__main__':unittest.main()
