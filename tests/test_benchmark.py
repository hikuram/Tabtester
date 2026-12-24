import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from scripts import benchmark as report


class BenchmarkTest(unittest.TestCase):
    def test_nested(self):
        folds = list(report.splits(103, range(10), True))
        self.assertEqual(len(folds), 50)
        for seed in range(10):
            group = folds[seed*5:seed*5+5]
            _, full, holdout = group[-1]
            self.assertEqual([len(t) for _, t, _ in group], [10, 20, 40, 60, 82])
            self.assertEqual(len(holdout), 21)
            for _, train, test in group:
                np.testing.assert_array_equal(train, full[:len(train)])
                np.testing.assert_array_equal(test, holdout)
                self.assertFalse(set(train) & set(test))

    def test_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            argv = ["batch", "--models", "tabicl", "sdm", "--out", directory, "--device", "cpu"]
            with patch("sys.argv", argv), patch("builtins.print"), patch.object(
                report, "make_backend", side_effect=lambda *args: DummyRegressor()
            ) as make:
                report.main()
                report.main(legacy=True)
                self.assertEqual(make.call_count, 60)
            self.assertEqual(len(pd.read_csv(out / "predictions.csv")), 1260)
            self.assertEqual(pd.read_csv(out / "reference_comparison.csv").reference_R2.count(), 3)
            pairs = pd.read_csv(out / "tabicl_pairs.csv")
            self.assertEqual(len(pairs), 30)
            self.assertTrue((pairs.max_abs_diff == 0).all())
            self.assertEqual(pd.read_csv(out / "table6_comparison.csv").report_R2.count(), 3)
            self.assertEqual(json.loads((out / "errors.json").read_text()), [])
