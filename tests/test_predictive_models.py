import json
import unittest

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

from src.features import (
    build_features,
    make_pipeline,
    transform_features,
)
from src.modelling import (
    DATA,
    MODELS,
    ROOT,
    classification_metrics,
    digest,
    threshold_sweep,
)
from src.neural import CancellationMLP, expected_parameter_count


class PredictiveModelTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.train = pd.read_csv(DATA / "train.csv")
        cls.test = pd.read_csv(DATA / "test.csv")

        cls.frequency = (
            cls.train["restaurant_id"].value_counts().to_dict()
        )

    def test_unknown_restaurant_frequency(self):
        sample = self.test.head(1).copy()
        sample["restaurant_id"] = 999999

        features = build_features(
            sample, self.frequency
        )

        self.assertEqual(
            features["restaurant_frequency"].iloc[0], 0
        )

    def test_feature_leakage_exclusion(self):
        frame = build_features(
            self.train.head(5), self.frequency
        )

        for column in (
            "order_id",
            "customer_id",
            "refund_issued",
            "delivery_time_min",
            "cancelled",
        ):
            self.assertNotIn(column, frame.columns)

    def test_outcome_changes_do_not_change_features(self):
        sample = self.test.head(10).copy()
        altered = sample.copy()

        altered["cancelled"] = 1 - altered["cancelled"]
        altered["refund_issued"] = 99
        altered["delivery_time_min"] = 999

        pd.testing.assert_frame_equal(
            build_features(sample, self.frequency),
            build_features(altered, self.frequency),
        )

    def test_smote_pipeline_order(self):
        pipeline = make_pipeline(
            LogisticRegression(),
            self.frequency,
            linear=True,
            oversample=True,
        )

        self.assertEqual(
            list(pipeline.named_steps),
            ["features", "preprocess", "smote", "model"],
        )

    def test_business_cost(self):
        y = [0, 0, 1, 1]
        probability = [0.1, 0.9, 0.1, 0.9]

        result = classification_metrics(
            y, probability, 0.5
        )

        self.assertEqual(result["fp"], 1)
        self.assertEqual(result["fn"], 1)
        self.assertAlmostEqual(
            result["cost_per_1000"], 33750.0
        )

    def test_threshold_search(self):
        y = [0, 0, 1, 1]
        probability = [0.1, 0.2, 0.8, 0.9]

        best, rows = threshold_sweep(y, probability)

        self.assertEqual(len(rows), 91)
        self.assertEqual(best["cost_per_1000"], 0)
        self.assertTrue(0.05 <= best["threshold"] <= 0.95)

    def test_neural_parameter_count(self):
        model = CancellationMLP(25)

        self.assertEqual(
            expected_parameter_count(25),
            sum(p.numel() for p in model.parameters()),
        )

        self.assertEqual(
            sum(
                isinstance(layer, nn.BatchNorm1d)
                for layer in model.modules()
            ),
            2,
        )

    def test_saved_eta_pipeline(self):
        model = joblib.load(
            MODELS / "eta_pipeline.joblib"
        )

        self.assertEqual(
            next(iter(model.named_steps)), "features"
        )

        prediction = model.predict(self.test.head(5))

        self.assertEqual(len(prediction), 5)
        self.assertTrue(np.isfinite(prediction).all())

    def test_saved_cancellation_pipeline(self):
        model = joblib.load(
            MODELS / "cancel_pipeline.joblib"
        )

        probability = model.predict_proba(
            self.test.head(5)
        )

        self.assertEqual(probability.shape, (5, 2))

        np.testing.assert_allclose(
            probability.sum(axis=1), 1.0, atol=1e-6
        )

        threshold = json.loads(
            (MODELS / "cancel_threshold.json").read_text()
        )["threshold"]

        self.assertTrue(0.05 <= threshold <= 0.95)

    def test_saved_neural_checkpoint(self):
        pipeline = joblib.load(
            MODELS / "cancel_pipeline.joblib"
        )

        features = transform_features(
            pipeline, self.test.head(5)
        )

        model = CancellationMLP(features.shape[1])

        model.load_state_dict(
            torch.load(
                MODELS / "cancel_mlp.pt",
                map_location="cpu",
                weights_only=True,
            )
        )

        model.eval()

        with torch.no_grad():
            result = model(
                torch.as_tensor(
                    features, dtype=torch.float32
                )
            )

        self.assertEqual(tuple(result.shape), (5,))
        self.assertTrue(torch.isfinite(result).all())

    def test_experiment_register(self):
        log = pd.read_csv(
            ROOT / "experiments" / "experiment_log.csv"
        )

        self.assertGreaterEqual(len(log), 12)
        self.assertTrue(log["run_id"].is_unique)

        self.assertTrue(
            log["data_version"].eq(
                digest(DATA / "train.csv")
            ).all()
        )

        final = log["run_id"].eq("FINAL")
        self.assertEqual(int(final.sum()), 1)

        columns = ["test_rmse", "test_mae", "test_r2"]

        self.assertTrue(
            log.loc[~final, columns].isna().all().all()
        )
        self.assertTrue(
            log.loc[final, columns].notna().all().all()
        )

    def test_model_sizes(self):
        for name in (
            "eta_pipeline.joblib",
            "cancel_pipeline.joblib",
            "cancel_mlp.pt",
        ):
            self.assertLess(
                (MODELS / name).stat().st_size,
                25_000_000,
            )


if __name__ == "__main__":
    unittest.main()
