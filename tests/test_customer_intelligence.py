import unittest

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from src.customer_intelligence import (
    anomaly_metrics,
    dunn_index,
    select_cluster_count,
)
from src.recommender import (
    ItemRecommender,
    fit_recommender,
)


class CustomerIntelligenceTests(unittest.TestCase):

    def test_dunn_index_matches_definition(self):
        points = np.array([[0.0], [2.0], [5.0], [6.0]])
        labels = np.array([0, 0, 1, 1])

        distances = cdist(points, points)

        self.assertAlmostEqual(
            dunn_index(distances, labels),
            3.0 / 2.0,
        )

    def test_cluster_selection_agreement(self):
        results = pd.DataFrame({
            "k": [2, 3, 4, 5],
            "wcss": [100.0, 25.0, 20.0, 18.0],
            "dunn": [0.1, 0.5, 0.2, 0.15],
        })

        selected, elbow, maximum_dunn, _ = (
            select_cluster_count(results)
        )

        self.assertEqual(selected, 3)
        self.assertEqual(elbow, 3)
        self.assertEqual(maximum_dunn, 3)

    def test_anomaly_confusion_metrics(self):
        truth = [True, True, False, False]
        flagged = [True, False, True, False]

        metrics = anomaly_metrics(truth, flagged)

        self.assertEqual(metrics["flagged"], 2)
        self.assertEqual(metrics["true_positives"], 1)
        self.assertEqual(metrics["false_positives"], 1)
        self.assertEqual(metrics["false_negatives"], 1)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)

    def test_user_mean_and_cold_start_fallback(self):
        ratings = pd.DataFrame({
            "user_id": [1, 1, 2],
            "restaurant_id": [1, 2, 1],
            "rating": [5, 3, 1],
        })

        model = fit_recommender(
            ratings,
            n_users=3,
            n_items=4,
        )

        self.assertAlmostEqual(model.user_means[0], 4.0)
        self.assertAlmostEqual(model.predict(1, 3), 4.0)
        self.assertAlmostEqual(model.predict(3, 3), 3.0)

        np.testing.assert_allclose(
            model.centred_ratings[0],
            [1.0, -1.0, 0.0, 0.0],
        )

    def test_positive_similarity_and_weighted_prediction(self):
        similarities = np.zeros((4, 4))

        similarities[3] = [0.6, 0.3, -0.9, 0.0]
        similarities[:, 3] = similarities[3]

        model = ItemRecommender(
            known=np.array([[True, True, True, False]]),
            user_means=np.array([3.0]),
            centred_ratings=np.array([[2.0, -1.0, -1.0, 0.0]]),
            similarities=similarities,
            global_mean=3.0,
        )

        expected = 3.0 + (
            0.6 * 2.0 + 0.3 * -1.0
        ) / 0.9

        self.assertAlmostEqual(
            model.predict(1, 4),
            expected,
        )

    def test_neighbour_limit_and_similarity_ties(self):
        similarities = np.zeros((12, 12))
        similarities[11, :11] = 0.5
        similarities[:11, 11] = 0.5

        ratings = np.array([
            [0.1] * 10 + [-1.0, 0.0]
        ])

        model = ItemRecommender(
            known=np.array([[True] * 11 + [False]]),
            user_means=np.array([3.0]),
            centred_ratings=ratings,
            similarities=similarities,
            global_mean=3.0,
        )

        self.assertAlmostEqual(
            model.predict(1, 12),
            3.1,
        )

    def test_recommendation_excludes_known_items_and_orders_ties(self):
        ratings = pd.DataFrame({
            "user_id": [1, 1],
            "restaurant_id": [2, 4],
            "rating": [4, 4],
        })

        model = fit_recommender(
            ratings,
            n_users=1,
            n_items=7,
        )

        result = model.recommend(1, k=5)

        self.assertEqual(
            result,
            [
                (1, 4.0),
                (3, 4.0),
                (5, 4.0),
                (6, 4.0),
                (7, 4.0),
            ],
        )


if __name__ == "__main__":
    unittest.main()
