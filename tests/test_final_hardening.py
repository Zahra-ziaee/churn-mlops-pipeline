"""Regression checks for the serving and training contracts."""
import unittest
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from api.main import app, CustomerInput, convert_api_input_to_model_input
from src.preprocessing import create_binary_target
from src.config import METRICS_FILE
from src.train import load_model


VALID = {
    "gender": "Female", "age": 45, "married": "No",
    "number_of_dependents": 0, "number_of_referrals": 0,
    "tenure_in_months": 12, "offer": "No Offer", "phone_service": "Yes",
    "avg_monthly_long_distance_charges": 20.0, "multiple_lines": "No",
    "internet_service": "Yes", "internet_type": "Fiber Optic",
    "avg_monthly_gb_download": 25.0, "online_security": "No",
    "online_backup": "No", "device_protection_plan": "No",
    "premium_tech_support": "No", "streaming_tv": "No",
    "streaming_movies": "No", "streaming_music": "No",
    "unlimited_data": "Yes", "contract": "Month-to-Month",
    "paperless_billing": "Yes", "payment_method": "Credit Card",
    "monthly_charge": 85.0,
}
ADDONS = ("online_security", "online_backup", "device_protection_plan",
          "premium_tech_support", "streaming_tv", "streaming_movies",
          "streaming_music", "unlimited_data")


class HardeningTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_unseen_category_rejected(self):
        for field in ("contract", "offer", "payment_method", "internet_type"):
            with self.subTest(field=field):
                self.assertEqual(self.client.post(
                    "/predict", json={**VALID, field: "unknown"}
                ).status_code, 422)

    def test_inconsistent_service_rejected(self):
        for changes in ({"phone_service": "No"},
                        {"internet_service": "No"},
                        {"internet_type": "No Internet Service"}):
            with self.subTest(changes=changes):
                self.assertEqual(self.client.post(
                    "/predict", json={**VALID, **changes}
                ).status_code, 422)

    def test_canonical_no_service_valid(self):
        payload = {**VALID, **dict.fromkeys(ADDONS, "No Internet Service"),
                   "phone_service": "No", "multiple_lines": "No Phone Service",
                   "avg_monthly_long_distance_charges": 0.0,
                   "internet_service": "No", "internet_type": "No Internet Service",
                   "avg_monthly_gb_download": 0.0}
        result = self.client.post("/predict", json=payload)
        self.assertEqual(result.status_code, 200, result.text)

    def test_schema_matches_saved_model(self):
        customer = CustomerInput.model_validate(VALID)
        converted = convert_api_input_to_model_input(customer)
        self.assertEqual(list(converted), list(load_model().feature_names_in_))

    def test_nonfinite_numeric_rejected(self):
        for value in (float("inf"), float("nan")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    CustomerInput.model_validate({**VALID, "monthly_charge": value})

    def test_model_readiness(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        with patch("api.main.load_model", side_effect=FileNotFoundError("private path")):
            response = self.client.get("/health")
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json(), {"detail": "Model unavailable"})

    def test_unknown_target_rejected(self):
        for value in ("TYPO", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    create_binary_target(pd.DataFrame({"Customer Status": [value]}))

    def test_valid_target(self):
        df = pd.DataFrame({"Customer Status": ["Churned", "Stayed", "Joined"]})
        self.assertEqual(create_binary_target(df)["Churn"].tolist(), [1, 0, 0])

    def test_current_metrics_path(self):
        self.assertEqual(METRICS_FILE.name, "metrics_25features.csv")

    def test_loaded_model_cached(self):
        self.assertIs(load_model(), load_model())


if __name__ == "__main__":
    unittest.main()
