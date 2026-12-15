import unittest

import pandas as pd
from pandas.testing import assert_frame_equal

from src.cleaning import (
    clean_orders,
    flag_outliers,
    impute_train_test,
    parse_order_timestamp,
)


class CleaningTests(unittest.TestCase):

    def test_explicit_date_formats(self):
        values = pd.Series([
            "2026-02-03 12:00",
            "03/02/2026 12:00",
            "04/03/2026 19:15",
        ])

        actual = parse_order_timestamp(values)

        expected = pd.Series(pd.to_datetime([
            "2026-02-03 12:00",
            "2026-02-03 12:00",
            "2026-03-04 19:15",
        ]))

        assert_frame_equal(
            actual.to_frame(),
            expected.to_frame(),
            check_dtype=False,
        )

    def test_invalid_date_format_rejected(self):
        with self.assertRaises(ValueError):
            parse_order_timestamp(pd.Series(["2026/02/03"]))

    def test_cleaning_sequence_and_input_immutability(self):
        frame = pd.DataFrame({
            "order_id": [1, 1, 2, 3, 4],
            "city": [
                " Bangalore ", " Bangalore ",
                "MUMBAI", "Delhi", "Pune",
            ],
            "weather": ["NA", "NA", "rain", "clear", "clear"],
            "payment_mode": ["upi"] * 5,
            "order_value_inr": ["INR 1,240"] * 5,
            "order_ts": ["03/02/2026 12:00"] * 5,
            "items": [2, 2, 1, 0, 2],
            "distance_km": [2.0, 2.0, None, 3.0, -1.0],
            "prep_time_min": [15.0] * 5,
            "rider_load": [2.0] * 5,
        })

        original = frame.copy(deep=True)
        audit = []

        result = clean_orders(frame, audit=audit)

        self.assertEqual(len(result), 2)
        self.assertEqual(result["order_id"].tolist(), [1, 2])
        self.assertEqual(result["city"].tolist(), ["Bengaluru", "Mumbai"])
        self.assertEqual(result["order_value_inr"].tolist(), [1240.0, 1240.0])
        self.assertTrue(pd.isna(result.loc[0, "weather"]))
        self.assertTrue(pd.isna(result.loc[1, "distance_km"]))
        self.assertEqual([row[1] for row in audit], [5, 4, 4, 4, 2])
        self.assertEqual([row[2] for row in audit], [1, 1, 2, 2, 2])

        assert_frame_equal(frame, original)

    def test_outlier_fences_use_training_data_only(self):
        train = pd.DataFrame({
            "order_value_inr": [10.0, 20.0, 30.0, 40.0],
        })
        test = pd.DataFrame({
            "order_value_inr": [25.0, 10000.0],
        })

        train_result, test_result, lower, upper = flag_outliers(
            train, test
        )

        self.assertAlmostEqual(lower, -5.0)
        self.assertAlmostEqual(upper, 55.0)
        self.assertEqual(train_result["is_value_outlier"].sum(), 0)
        self.assertEqual(test_result["is_value_outlier"].tolist(), [0, 1])
        self.assertEqual(len(test_result), len(test))
        self.assertNotIn("is_value_outlier", train.columns)

    def test_imputation_does_not_learn_from_test_data(self):
        train = pd.DataFrame({
            "distance_km": [1.0, 3.0, None],
            "prep_time_min": [10.0, 20.0, None],
            "rider_load": [1.0, 3.0, None],
            "weather": ["clear", "clear", None],
        })

        test = pd.DataFrame({
            "distance_km": [None, 100.0],
            "prep_time_min": [None, 100.0],
            "rider_load": [None, 100.0],
            "weather": [None, "heavy_rain"],
        })

        train_result, test_result, values = impute_train_test(
            train, test
        )

        self.assertEqual(values["distance_km"], 2.0)
        self.assertEqual(values["prep_time_min"], 15.0)
        self.assertEqual(values["rider_load"], 2.0)
        self.assertEqual(values["weather"], "clear")

        self.assertEqual(test_result.loc[0, "distance_km"], 2.0)
        self.assertEqual(test_result.loc[0, "weather"], "clear")
        self.assertFalse(train_result.isna().any().any())
        self.assertFalse(test_result.isna().any().any())
        self.assertTrue(pd.isna(test.loc[0, "distance_km"]))


if __name__ == "__main__":
    unittest.main()
