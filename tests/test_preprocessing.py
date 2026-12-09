"""
Test preprocessing and feature extraction modules
"""

import sys
import os
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocessing import clean_text
from features import LinguisticFeatureExtractor


class TestPreprocessing(unittest.TestCase):
    """Test text cleaning and preprocessing."""

    def test_clean_text_basic(self):
        """Test basic text cleaning."""
        text = "Hello WORLD!!!"
        result = clean_text(text)
        self.assertEqual(result.lower(), result)
        self.assertNotIn("!!!", result)

    def test_clean_removes_urls(self):
        """Test that URLs are removed."""
        text = "Check this out http://example.com for more info"
        result = clean_text(text)
        self.assertNotIn("http", result)
        self.assertNotIn("example", result)

    def test_clean_removes_email(self):
        """Test that emails are removed."""
        text = "Contact me at test@example.com for questions"
        result = clean_text(text)
        self.assertNotIn("@", result)

    def test_clean_whitespace_normalization(self):
        """Test that whitespace is normalized."""
        text = "Hello     world    test"
        result = clean_text(text)
        self.assertNotIn("     ", result)


class TestFeatureExtraction(unittest.TestCase):
    """Test linguistic feature extraction."""

    def setUp(self):
        self.extractor = LinguisticFeatureExtractor()

    def test_extract_returns_dict(self):
        """Test that feature extraction returns a dictionary."""
        text = "This is a test sentence for feature extraction."
        result = self.extractor.extract_all_features(text)
        
        self.assertIsInstance(result, dict)

    def test_feature_keys_present(self):
        """Test that expected features are extracted."""
        text = "This is a test sentence for feature extraction with multiple words."
        result = self.extractor.extract_all_features(text)
        
        expected_keys = [
            'word_count', 'character_count', 'sentence_count',
            'avg_word_length', 'avg_sentence_length'
        ]
        
        for key in expected_keys:
            self.assertIn(key, result)

    def test_word_count_accuracy(self):
        """Test that word count is calculated correctly."""
        text = "one two three four five"
        result = self.extractor.extract_all_features(text)
        
        self.assertEqual(result['word_count'], 5)


if __name__ == '__main__':
    unittest.main()