import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from Website.model.app import predict_price


class LaptopPriceAppTests(unittest.TestCase):
    def test_predict_price_returns_positive_value(self):
        payload = {
            "company": "Dell",
            "product": "Inspiron 3567",
            "type_name": "Notebook",
            "inches": "15.6",
            "screen_resolution": "Full HD 1920x1080",
            "cpu": "Intel Core i3 6006U 2GHz",
            "ram": "4GB",
            "gpu": "AMD Radeon R5 M430",
            "operating_system": "Windows 10",
            "weight": "2.2kg",
        }
        prediction = predict_price(payload)
        self.assertGreater(prediction, 0)


if __name__ == "__main__":
    unittest.main()
