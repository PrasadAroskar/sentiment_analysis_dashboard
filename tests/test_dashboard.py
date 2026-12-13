"""Automated tests for the dashboard's primary functions and routes."""
# Import test utilities and project modules.
import io
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import app
from scripts.data_preprocessing import preprocess_text
from scripts.sentiment_analysis import load_model, predict_sentiments

class DashboardTests(unittest.TestCase):
    """Test preprocessing, prediction, health, home, API, and CSV upload."""
    @classmethod
    def setUpClass(cls):
        # Create a Flask test client and load the trained model once.
        app.config["TESTING"] = True
        cls.client = app.test_client()
        cls.model = load_model()
    def test_preprocessing(self):
        # Confirm lowercasing and stopword removal.
        result = preprocess_text("The AMAZING product is working!")
        self.assertIn("amazing", result)
        self.assertNotIn("the", result.split())
    def test_three_class_prediction(self):
        # Ensure predictions use only the required sentiment labels.
        labels, scores = predict_sentiments(["I love it", "This is awful", "The box arrived"], self.model)
        self.assertEqual(len(labels), 3)
        self.assertTrue(set(labels).issubset({"positive", "negative", "neutral"}))
        self.assertTrue(all(0 <= score <= 1 for score in scores))
    def test_home(self):
        # Verify the main dashboard page loads.
        self.assertEqual(self.client.get("/").status_code, 200)
    def test_health(self):
        # Verify health endpoint and model status.
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["status"], "ok")
    def test_api(self):
        # Verify JSON endpoint.
        self.assertEqual(self.client.get("/api/results").status_code, 200)
    def test_upload(self):
        # Exercise CSV upload with a small in-memory file.
        csv = b"text,date\nI love this product,2026-12-01\nThis is terrible,2026-12-02\n"
        response = self.client.post("/upload", data={"file": (io.BytesIO(csv), "test.csv")},
                                    content_type="multipart/form-data", follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Analyzed 2 rows", response.data)

if __name__ == "__main__":
    # Run the test cases when invoked directly.
    unittest.main(verbosity=2)
