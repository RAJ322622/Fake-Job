#!/usr/bin/env python3
"""
Basic unit tests for Fake Job Post Detection System.
"""

import unittest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data.download_dataset import DatasetDownloader
from data.preprocess import TextPreprocessor, FeatureEngineer, DataPreprocessor
from models.base_model import BaseModel, TraditionalMLModel

class TestDataDownloader(unittest.TestCase):
    """Test the dataset downloader."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.downloader = DatasetDownloader()
    
    def test_create_sample_dataset(self):
        """Test sample dataset creation."""
        df = self.downloader.create_sample_dataset()
        
        # Check basic properties
        self.assertIsInstance(df, pd.DataFrame)
        self.assertGreater(len(df), 0)
        self.assertIn('fraudulent', df.columns)
        
        # Check fraudulent ratio
        fraud_ratio = df['fraudulent'].mean()
        self.assertGreater(fraud_ratio, 0)
        self.assertLess(fraud_ratio, 0.5)  # Should be less than 50%
        
        # Check required columns
        required_columns = ['title', 'description', 'requirements', 'benefits', 'company_profile']
        for col in required_columns:
            self.assertIn(col, df.columns)

class TestTextPreprocessor(unittest.TestCase):
    """Test the text preprocessor."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.preprocessor = TextPreprocessor()
    
    def test_clean_text(self):
        """Test text cleaning."""
        # Test with HTML tags
        text = "<p>This is a <b>test</b> job posting</p>"
        cleaned = self.preprocessor.clean_text(text)
        self.assertNotIn('<', cleaned)
        self.assertNotIn('>', cleaned)
        
        # Test with URLs
        text = "Visit our website at http://example.com for more info"
        cleaned = self.preprocessor.clean_text(text)
        self.assertNotIn('http://', cleaned)
        
        # Test with email
        text = "Contact us at test@example.com"
        cleaned = self.preprocessor.clean_text(text)
        self.assertNotIn('@', cleaned)
        
        # Test with phone numbers
        text = "Call us at 123-456-7890"
        cleaned = self.preprocessor.clean_text(text)
        self.assertNotIn('123-456-7890', cleaned)
    
    def test_remove_stopwords(self):
        """Test stopword removal."""
        text = "This is a job posting for a software engineer"
        cleaned = self.preprocessor.remove_stopwords(text)
        self.assertNotIn('is', cleaned)
        self.assertNotIn('a', cleaned)
        self.assertIn('software', cleaned)
        self.assertIn('engineer', cleaned)
    
    def test_preprocess_text(self):
        """Test complete text preprocessing."""
        text = "<p>This is a TEST job posting with HTML tags!</p>"
        processed = self.preprocessor.preprocess_text(text, remove_stopwords=True, use_stemming=True)
        
        # Should be lowercase
        self.assertEqual(processed, processed.lower())
        
        # Should not contain HTML
        self.assertNotIn('<', processed)
        self.assertNotIn('>', processed)

class TestFeatureEngineer(unittest.TestCase):
    """Test the feature engineer."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.feature_engineer = FeatureEngineer()
    
    def test_extract_text_statistics(self):
        """Test text statistics extraction."""
        text = "This is a test job posting! It has multiple sentences. And some punctuation?"
        stats = self.feature_engineer.extract_text_statistics(text)
        
        # Check required keys
        required_keys = ['text_length', 'word_count', 'avg_word_length', 'sentence_count']
        for key in required_keys:
            self.assertIn(key, stats)
        
        # Check values
        self.assertGreater(stats['text_length'], 0)
        self.assertGreater(stats['word_count'], 0)
        self.assertGreater(stats['sentence_count'], 0)
    
    def test_extract_suspicious_patterns(self):
        """Test suspicious pattern extraction."""
        # Real job posting
        real_text = "We are looking for a software engineer with 3+ years of experience."
        real_patterns = self.feature_engineer.extract_suspicious_patterns(real_text)
        
        # Fake job posting
        fake_text = "EARN MONEY FAST! No experience needed. Make $5000/month working from home!"
        fake_patterns = self.feature_engineer.extract_suspicious_patterns(fake_text)
        
        # Fake should have more suspicious patterns
        self.assertGreater(fake_patterns['money_mentions'], real_patterns['money_mentions'])
        self.assertGreater(fake_patterns['urgent_words'], real_patterns['urgent_words'])
        self.assertGreater(fake_patterns['no_experience'], real_patterns['no_experience'])

class TestDataPreprocessor(unittest.TestCase):
    """Test the data preprocessor."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.preprocessor = DataPreprocessor()
    
    def test_load_data(self):
        """Test data loading."""
        # Create a small test dataset
        test_data = pd.DataFrame({
            'title': ['Software Engineer', 'Data Scientist'],
            'description': ['We are hiring...', 'Join our team...'],
            'fraudulent': [0, 1]
        })
        
        # Save test data
        test_path = Path('test_data.csv')
        test_data.to_csv(test_path, index=False)
        
        try:
            # Load data
            df = self.preprocessor.load_data('test_data.csv')
            self.assertEqual(len(df), 2)
            self.assertIn('fraudulent', df.columns)
        finally:
            # Clean up
            test_path.unlink(missing_ok=True)

class TestBaseModel(unittest.TestCase):
    """Test the base model class."""
    
    def test_traditional_ml_model(self):
        """Test traditional ML model."""
        model = TraditionalMLModel()
        
        # Test data preparation
        X = pd.DataFrame({
            'feature1': [1, 2, 3, 4, 5],
            'feature2': [0.1, 0.2, 0.3, 0.4, 0.5]
        })
        y = pd.Series([0, 0, 1, 1, 1])
        
        X_array, y_array = model.prepare_data(X, y)
        
        self.assertIsInstance(X_array, np.ndarray)
        self.assertIsInstance(y_array, np.ndarray)
        self.assertEqual(X_array.shape[0], len(X))
        self.assertEqual(y_array.shape[0], len(y))

def run_tests():
    """Run all tests."""
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test classes
    test_classes = [
        TestDataDownloader,
        TestTextPreprocessor,
        TestFeatureEngineer,
        TestDataPreprocessor,
        TestBaseModel
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    return result.wasSuccessful()

if __name__ == "__main__":
    success = run_tests()
    if success:
        print("\n✅ All tests passed!")
    else:
        print("\nFAILED: Some tests failed!") 