"""Lightweight correctness tests; run: python -m unittest discover -s tests -v"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmark import FEATURES, get_segments, metrics, run, support_bucket


class MetricsTests(unittest.TestCase):
    def test_exact_predictions(self):
        score = metrics(np.array([1., 2., 3.]), np.array([1., 2., 3.]))
        self.assertEqual(score['mae_min'], 0.)
        self.assertEqual(score['within_5_min_pct'], 100.)

    def test_rare_routes_are_from_training_only(self):
        past = pd.DataFrame({'pu_zone': [1,1,1,2], 'do_zone': [2,2,2,3]})
        future = pd.DataFrame({'pu_zone': [1,9,2], 'do_zone': [2,9,3], 'hour': [1,8,23], 'weekend':[0,0,1]})
        categories = support_bucket(future, past).tolist()
        self.assertEqual(categories, ['rare (<100)', 'unseen', 'rare (<100)'])
        self.assertTrue(get_segments(future, past).loc[0, 'overnight (00–05)'])

    def test_small_baseline_pipeline(self):
        try:
            import lightgbm  # noqa: F401
        except ImportError:
            self.skipTest('lightgbm not installed')
        rg = np.random.default_rng(42)
        n = 1250
        frame = pd.DataFrame({
            'pu_zone': rg.integers(1,40,n),
            'do_zone': rg.integers(1,40,n),
            'hour': rg.integers(0,24,n),
            'ten_min_bin':rg.integers(0,6,n),
            'weekday':rg.integers(0,7,n),
            'weekend':rg.integers(0,2,n),
        })
        frame['duration_min'] = (7 + frame['hour'] * .3 + (frame['pu_zone'] == frame['do_zone']) * 4 + rg.random(n) * 2).astype('float32')
        with tempfile.TemporaryDirectory() as d:
            scores = run(frame.iloc[:1000].copy(), frame.iloc[1000:].copy(), ['100'], ['lightgbm'], Path(d), confirm_api_cost=False)
            self.assertEqual(len(scores), 1)
            self.assertEqual(scores.iloc[0]['n'], 250)
            self.assertTrue((Path(d) / 'metrics.csv').exists())


if __name__ == '__main__':
    unittest.main()
