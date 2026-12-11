import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from kernel_margin import KernelMargin, rbf_kernel


class KernelMarginTests(unittest.TestCase):
    def test_kernel_matches_direct_squared_distance(self):
        left=np.asarray([[0,0], [1,2], [-3,4]],dtype=np.float32)
        right=np.asarray([[1,0], [2,-1]],dtype=np.float32)
        expected=np.exp(-.3*np.square(left[:,None,:]-right[None,:,:]).sum(2))
        np.testing.assert_allclose(rbf_kernel(left,right,.3),expected,atol=1e-6)

    def test_separation_unknown_categories_and_no_evaluation_refit(self):
        rng = np.random.default_rng(12)
        y = np.repeat(np.arange(3), 60)
        frame = pd.DataFrame({'sog_mean': y*4+rng.normal(0, .2, len(y)),
                              'geom_turn': y*3+rng.normal(0, .2, len(y)),
                              'type': ['a', 'b', 'c']*60,
                              'empty': np.nan})
        model = KernelMargin(landmarks=48).fit(frame, y, np.ones(len(y)))
        self.assertGreater((model.predict_proba(frame).argmax(1) == y).mean(), .95)
        medians = model.imputer_.statistics_.copy()
        query = frame.iloc[:4].copy()
        query['type'] = 'unseen'
        query.loc[query.index[0], 'sog_mean'] = np.nan
        query.loc[query.index[1], 'sog_mean'] = 1e12
        p = model.predict_proba(query)
        self.assertTrue(np.isfinite(p).all())
        np.testing.assert_allclose(p.sum(1), 1)
        np.testing.assert_array_equal(model.imputer_.statistics_, medians)
        with self.assertRaisesRegex(ValueError, 'schema'):
            model.predict_proba(query[list(reversed(query.columns))])


if __name__ == '__main__':
    unittest.main()
