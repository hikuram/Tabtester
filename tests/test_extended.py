import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import benchmark_openml as runner
from scripts.openml_data import official_splits, partitions
from tabtester.uncertainty import empirical_crps, gaussian_crps


class ExtendedTest(unittest.TestCase):
    def test_empirical_crps(self):
        q = np.array([[3., -1., 2.], [8., 8., 8.]])
        y = np.array([1., 6.])
        absolute = np.abs(q - y[:, None]).mean(axis=1)
        pair = np.abs(q[:, :, None] - q[:, None, :]).mean(axis=(1, 2))
        np.testing.assert_allclose(empirical_crps(q, y), absolute - 0.5 * pair)

    def test_normal_crps(self):
        score = gaussian_crps(np.zeros(2), np.array([1., 0.]), [0., -3.])
        np.testing.assert_allclose(score, [(np.sqrt(2) - 1) / np.sqrt(np.pi), 3.])

    def test_groups(self):
        x = pd.DataFrame({"cement": np.repeat(np.arange(12), 2), "Age": [1, 7]*12})
        for _, _, train, test in partitions("strength", x, None, "group", 3):
            self.assertFalse(set(x.cement[train]) & set(x.cement[test]))

    def test_split_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "split.arff"
            path.write_text("@data\nTRAIN,2,0,0\nTRAIN,0,0,0\nTEST,1,0,0\n")
            _, _, train, test = next(official_splits(path, 3))
            self.assertEqual(train.tolist(), [2, 0])
            self.assertEqual(test.tolist(), [1])

    def test_gp_limit(self):
        args = SimpleNamespace(models=["large", "gp"], estimators=[8, 16], gp_limit=500)
        jobs = list(runner.jobs(args, {"n_train": 501}))
        self.assertEqual([j["estimators"] for j in jobs], [8, 16])

    def test_batch_resume_and_pairs(self):
        x = pd.DataFrame({"cement": np.arange(103)})
        y = x.cement * 0.1
        class Fake:
            def fit(self, x, y):
                pass

            def predict_distribution(self, x, observed):
                from tabtester.uncertainty import normal_prediction
                dist = normal_prediction(np.ones(len(x), dtype=np.float32), np.ones(len(x)))
                dist["crps"] = np.abs(observed - 1.)
                return dist

        with tempfile.TemporaryDirectory() as tmp:
            argv = ["batch", "--datasets", "strength", "--out", tmp, "--smoke",
                    "--batch", "10", "--models", "small", "--curve", "10"]
            with patch("sys.argv", argv), patch("builtins.print"), patch.object(
                    runner, "read_task", return_value=(x, y, {})), patch.object(
                    runner, "make_backend", return_value=Fake()) as make, patch.object(
                    runner.metadata, "version", return_value="test"):
                runner.main()
                runner.main()
                self.assertEqual(make.call_count, 4)
            out = Path(tmp)
            self.assertEqual(len(pd.read_csv(out / "predictions.csv")), 84)
            self.assertEqual(len(pd.read_csv(out / "estimator_pairs.csv")), 2)
            self.assertEqual(len(pd.read_csv(out / "interval_summary.csv")), 12)
            self.assertEqual(json.loads((out / "errors.json").read_text()), [])
