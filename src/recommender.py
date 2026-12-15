"""Mean-centred item-based collaborative filtering."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

USER_COUNT = 3000
ITEM_COUNT = 80
NEIGHBOUR_LIMIT = 10


@dataclass(frozen=True)
class ItemRecommender:
    known: np.ndarray
    user_means: np.ndarray
    centred_ratings: np.ndarray
    similarities: np.ndarray
    global_mean: float

    def predict(self, user_id: int, restaurant_id: int) -> float:
        user = int(user_id) - 1
        item = int(restaurant_id) - 1

        if not 0 <= item < self.known.shape[1]:
            raise ValueError("Unknown restaurant identifier")

        if not 0 <= user < self.known.shape[0]:
            return self.global_mean

        if not self.known[user].any():
            return self.global_mean

        similarities = self.similarities[item]

        candidates = np.flatnonzero(
            self.known[user] & (similarities > 0)
        )

        if not len(candidates):
            return float(self.user_means[user])

        ranked = np.lexsort((
            candidates,
            -similarities[candidates],
        ))

        neighbours = candidates[
            ranked[:NEIGHBOUR_LIMIT]
        ]

        weights = similarities[neighbours]

        adjustment = (
            np.dot(
                weights,
                self.centred_ratings[user, neighbours],
            )
            / np.abs(weights).sum()
        )

        return float(
            self.user_means[user] + adjustment
        )

    def recommend(self, user_id: int, k: int = 5) -> list:
        user = int(user_id) - 1

        if not 0 <= user < self.known.shape[0]:
            raise ValueError("Unknown user identifier")

        if k < 1:
            raise ValueError("Recommendation count must be positive")

        unrated = np.flatnonzero(~self.known[user]) + 1

        candidates = [
            (
                int(item),
                round(self.predict(user_id, int(item)), 6),
            )
            for item in unrated
        ]

        ranked = sorted(
            candidates,
            key=lambda row: (-row[1], row[0]),
        )

        return ranked[:k]


def fit_recommender(
    ratings: pd.DataFrame,
    n_users: int = USER_COUNT,
    n_items: int = ITEM_COUNT,
) -> ItemRecommender:
    if ratings.empty:
        raise ValueError("Cannot fit an empty rating set")

    if ratings.duplicated(
        ["user_id", "restaurant_id"]
    ).any():
        raise ValueError("Duplicate user-restaurant ratings")

    users = ratings["user_id"].to_numpy(dtype=int) - 1
    items = ratings["restaurant_id"].to_numpy(dtype=int) - 1
    values = ratings["rating"].to_numpy(dtype=float)

    if not np.all((users >= 0) & (users < n_users)):
        raise ValueError("User identifier outside matrix domain")

    if not np.all((items >= 0) & (items < n_items)):
        raise ValueError("Restaurant identifier outside matrix domain")

    if not np.all(np.isfinite(values) & (values >= 1) & (values <= 5)):
        raise ValueError("Ratings must be finite and between 1 and 5")

    matrix = np.full(
        (n_users, n_items),
        np.nan,
        dtype=float,
    )

    matrix[users, items] = values

    known = ~np.isnan(matrix)
    counts = known.sum(axis=1)

    global_mean = float(values.mean())

    means = np.divide(
        np.nansum(matrix, axis=1),
        counts,
        out=np.full(n_users, global_mean),
        where=counts > 0,
    )

    centred = np.where(
        known,
        matrix - means[:, None],
        0.0,
    )

    similarities = cosine_similarity(centred.T)

    np.fill_diagonal(similarities, 0.0)

    assert np.isfinite(similarities).all()

    np.testing.assert_allclose(
        similarities,
        similarities.T,
        atol=1e-12,
        rtol=0,
    )

    np.testing.assert_allclose(
        centred.sum(axis=1),
        0.0,
        atol=1e-12,
        rtol=0,
    )

    assert np.count_nonzero(known) == len(ratings)

    return ItemRecommender(
        known=known,
        user_means=means,
        centred_ratings=centred,
        similarities=similarities,
        global_mean=global_mean,
    )
