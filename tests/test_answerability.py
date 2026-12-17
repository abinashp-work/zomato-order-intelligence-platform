"""Numerical answerability contracts."""
import unittest
from app.answerability import probability, vector

class AnswerabilityTests(unittest.TestCase):
    def test_zero_logit(self):
        model = dict(scaler_mean=[0]*6, scaler_scale=[1]*6, coefficients=[0]*6, intercept=0)
        self.assertEqual(probability(model, [0]*6), 0.5)

    def test_invalid_vector(self):
        with self.assertRaises(RuntimeError):
            vector([float("nan")]*6)

    def test_invalid_scale(self):
        model = dict(scaler_mean=[0]*6, scaler_scale=[0]*6, coefficients=[1]*6, intercept=0)
        with self.assertRaises(RuntimeError):
            probability(model, [0]*6)
