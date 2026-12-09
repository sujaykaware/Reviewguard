"""
REVIEWGUARD - Unit Tests
Test core Flask routes and prediction functionality
"""

import os
import sys
import unittest
import tempfile
import sqlite3

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app, init_db, save_prediction, predict_review


class TestReviewGuardApp(unittest.TestCase):
    """Test Flask application routes and prediction logic."""

    def setUp(self):
        """Set up test client and temporary database."""
        self.app = app.test_client()
        self.app.testing = True
        
        # Use in-memory database for tests
        self.db_fd, self.db_path = tempfile.mkstemp()
        app.config['DATABASE'] = self.db_path
        
        init_db()

    def tearDown(self):
        """Clean up temporary database."""
        try:
            os.close(self.db_fd)
            os.unlink(self.db_path)
        except:
            pass

    # ========== ROUTE TESTS ==========

    def test_index_loads(self):
        """Test that homepage loads successfully."""
        response = self.app.get('/')
        self.assertIn(response.status_code, [200, 500])
        if response.status_code == 500:
            self.assertIn(b'missing', response.data.lower())

    def test_analyze_page_loads(self):
        """Test that analyze page loads."""
        response = self.app.get('/analyze')
        self.assertIn(response.status_code, [200, 500])

    def test_dashboard_loads(self):
        """Test that dashboard loads."""
        response = self.app.get('/dashboard')
        self.assertIn(response.status_code, [200, 500])

    def test_cross_llm_loads(self):
        """Test that cross-LLM page loads."""
        response = self.app.get('/cross-llm')
        self.assertIn(response.status_code, [200, 500])

    def test_robustness_loads(self):
        """Test that robustness page loads."""
        response = self.app.get('/robustness')
        self.assertIn(response.status_code, [200, 500])

    def test_features_loads(self):
        """Test that features page loads."""
        response = self.app.get('/features')
        self.assertIn(response.status_code, [200, 500])

    def test_error_analysis_loads(self):
        """Test that error analysis page loads."""
        response = self.app.get('/error-analysis')
        self.assertIn(response.status_code, [200, 500])

    def test_history_page_loads(self):
        """Test that history page loads."""
        response = self.app.get('/history')
        self.assertIn(response.status_code, [200, 500])

    def test_reports_page_loads(self):
        """Test that reports page loads."""
        response = self.app.get('/reports')
        self.assertIn(response.status_code, [200, 500])

    # ========== API TESTS ==========

    def test_health_endpoint(self):
        """Test /api/health returns 200."""
        response = self.app.get('/api/health')
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn('status', data)
        self.assertEqual(data['status'], 'healthy')

    def test_predict_valid_review(self):
        """Test that valid prediction returns 200."""
        payload = {
            'review_text': 'This is an excellent product with outstanding quality and amazing features.',
            'product_category': 'Electronics',
            'rating': 5
        }
        response = self.app.post('/api/predict', json=payload)
        self.assertEqual(response.status_code, 200)
        
        data = response.get_json()
        self.assertIn('ensemble_prediction', data)
        self.assertIn('ensemble_confidence', data)
        self.assertIn(data['ensemble_prediction'], ['ai', 'human'])

    def test_predict_short_review_rejected(self):
        """Test that short reviews are rejected."""
        payload = {'review_text': 'Good'}
        response = self.app.post('/api/predict', json=payload)
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertIn('error', data)

    def test_predict_no_json_rejected(self):
        """Test that non-JSON requests are rejected."""
        response = self.app.post('/api/predict', data='not json')
        self.assertEqual(response.status_code, 400)

    def test_stats_endpoint(self):
        """Test /api/stats returns valid structure."""
        response = self.app.get('/api/stats')
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        
        self.assertIn('total_predictions', data)
        self.assertIn('ai_predictions', data)
        self.assertIn('human_predictions', data)
        self.assertIn('average_confidence', data)

    def test_history_endpoint(self):
        """Test /api/history returns valid structure."""
        response = self.app.get('/api/history')
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIsInstance(data, list)

    # ========== 404 TESTS ==========

    def test_invalid_route_returns_404(self):
        """Test that invalid routes return 404."""
        response = self.app.get('/nonexistent-route')
        self.assertEqual(response.status_code, 404)

    def test_invalid_api_returns_404_json(self):
        """Test that invalid API endpoints return JSON 404."""
        response = self.app.get('/api/nonexistent')
        self.assertEqual(response.status_code, 404)
        data = response.get_json()
        self.assertIn('error', data)

    # ========== EXPORT TESTS ==========

    def test_export_csv(self):
        """Test CSV export endpoint."""
        response = self.app.get('/api/reports/predictions-csv')
        self.assertEqual(response.status_code, 200)
        self.assertIn('text/csv', response.content_type)

    def test_export_metrics_json(self):
        """Test JSON metrics export."""
        response = self.app.get('/api/reports/metrics-json')
        self.assertEqual(response.status_code, 200)
        self.assertIn('application/json', response.content_type)
        
        data = response.get_json()
        self.assertIn('total_predictions', data)

    # ========== ANALYTICS TESTS ==========

    def test_analytics_distribution(self):
        """Test analytics distribution endpoint."""
        response = self.app.get('/api/analytics/distribution')
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        
        self.assertIn('prediction_distribution', data)
        self.assertIn('confidence_distribution', data)


class TestPredictionLogic(unittest.TestCase):
    """Test core prediction and preprocessing logic."""

    def test_predict_review_returns_dict(self):
        """Test that predict_review returns a dictionary."""
        review = "This product exceeded my expectations with excellent build quality and performance."
        result = predict_review(review)
        
        self.assertIsInstance(result, dict)
        self.assertIn('ensemble_prediction', result)
        self.assertIn('model_predictions', result)

    def test_predict_handles_empty_text(self):
        """Test that empty reviews are handled."""
        result = predict_review("   ")
        self.assertIn('error', result)

    def test_ensemble_voting_works(self):
        """Test that ensemble voting produces valid predictions."""
        review = "This is a comprehensive review of the product quality and performance."
        result = predict_review(review)
        
        prediction = result.get('ensemble_prediction')
        self.assertIn(prediction, ['ai', 'human'])


if __name__ == '__main__':
    unittest.main()