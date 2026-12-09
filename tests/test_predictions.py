import unittest
from app import app


class TestPredictions(unittest.TestCase):

    def setUp(self):
        self.client = app.test_client()

    def test_health_endpoint(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)

    def test_predict_endpoint(self):
        response = self.client.post(
            "/api/predict",
            json={
                "review_text": (
                    "This is an excellent product "
                    "with outstanding quality"
                )
            }
        )
        self.assertEqual(response.status_code, 200)


if __name__ == "__main__":
    unittest.main()