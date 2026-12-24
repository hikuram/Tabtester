import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from scripts import benchmark
from tabtester.backends import BackendConfig, make_backend
from tabtester.uncertainty import interval_metrics, normal_prediction, quantile_prediction


class UncertaintyTest(unittest.TestCase):
    def test_kumo_quantile_indices(self):
        q = torch.arange(999, 0, -1, dtype=torch.float32).reshape(1, -1)
        result = quantile_prediction(q)
        self.assertEqual(result["median"][0], 500)
        self.assertEqual(result["predicted"][0], 500)
        for level, bound in [(50, 250), (80, 100), (90, 50)]:
            self.assertEqual(result[f"lower_{level}"][0], bound)
            self.assertEqual(result[f"upper_{level}"][0], 1000 - bound)

    def test_gp_observation_variance(self):
        x = pd.DataFrame({"x": np.linspace(0, 1, 12)})
        y = 15 + x.x ** 2
        gp = make_backend("GP (Generic Matern)", BackendConfig("Regression", gp_max_iter=5))
        gp.fit(x[:9], y[:9])
        out = gp.predict_distribution(x[9:])
        np.testing.assert_array_equal(out["predicted"], gp.predict(x[9:]))
        with torch.no_grad():
            z = gp.preprocessor.transform(x[9:])
            t, model = gp.X_train_, gp.model
            k = model.kernel(t, z)
            cov = model.covariance(z) - k.T @ torch.linalg.solve(model.covariance(t), k)
            var = (cov.diagonal().numpy() - 1e-6) * gp.y_scale_**2
        np.testing.assert_allclose(out["predictive_sd"]**2, var, atol=1e-10)
        np.testing.assert_allclose(out["upper_90"] - out["median"], 1.644853627 * np.sqrt(var))

    def test_metrics(self):
        data = normal_prediction(np.zeros(3), np.ones(3))
        data["observed"] = np.array([-1., 1., 3.])
        data["lower_50"], data["upper_50"] = -np.ones(3), np.ones(3)
        stats = next(interval_metrics(data))
        self.assertAlmostEqual(stats["coverage"], 2/3)
        self.assertAlmostEqual(stats["interval_score"], 2 + 8/3)
        self.assertIsNone(stats["width_error_rho"])

    def test_smoke_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["batch", "--out", tmp, "--uncertainty", "--smoke", "--models", "gp"]
            with patch("sys.argv", args), patch("builtins.print"):
                benchmark.main()
                with patch.object(benchmark, "make_backend") as make:
                    benchmark.main()
                    make.assert_not_called()
            summary = pd.read_csv(Path(tmp) / "interval_summary.csv")
            self.assertEqual(len(summary), 9)
            self.assertTrue((summary.predictions == 21).all())
            self.assertTrue(summary.coverage.between(0, 1).all())
