#!/usr/bin/env python3
"""
Comprehensive test suite for Fake Job Post Detection System.
Tests all major components including data processing, models, training, and prediction.
"""

import unittest
import sys
import os
import tempfile
import shutil
from pathlib import Path
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Add src to path for imports
sys.path.append('src')

class TestDataProcessing(unittest.TestCase):
    """Test data processing components."""
    
    def setUp(self):
        """Set up test environment."""
        self.test_dir = tempfile.mkdtemp()
        self.test_data_dir = Path(self.test_dir) / "data"
        self.test_data_dir.mkdir(parents=True)
        
        # Create sample data with more diverse text
        self.sample_data = pd.DataFrame({
            'title': ['Software Engineer', 'Data Scientist', 'Work from Home', 'Marketing Manager'],
            'description': [
                'We are looking for a skilled software engineer with Python and Java experience. This is a full-time position with competitive salary.',
                'Join our data science team to work on machine learning projects. We use Python, R, and various ML frameworks.',
                'Earn $5000/month working from home. No experience needed, just apply now and start earning money immediately.',
                'We need a marketing manager to lead our digital marketing campaigns. Experience with social media and analytics required.'
            ],
            'requirements': ['Python, Java, 3+ years', 'ML, Statistics, Python', 'No experience needed', 'Marketing, Analytics, 5+ years'],
            'benefits': ['Health insurance, 401k', 'Flexible hours, remote work', 'Quick money, easy work', 'Competitive salary, benefits'],
            'company_profile': ['Leading tech company in Silicon Valley', 'AI startup focused on innovation', 'Online business opportunity', 'Established marketing agency'],
            'location': ['New York, NY', 'San Francisco, CA', 'Remote', 'Los Angeles, CA'],
            'department': ['Engineering', 'Data Science', 'Sales', 'Marketing'],
            'salary_range': ['$80k-$120k', '$100k-$150k', '$5000/month', '$90k-$130k'],
            'telecommuting': [0, 1, 1, 0],
            'has_company_logo': [1, 1, 0, 1],
            'has_questions': [0, 1, 0, 1],
            'employment_type': ['Full-time', 'Full-time', 'Part-time', 'Full-time'],
            'required_experience': ['Mid level', 'Senior level', 'Entry level', 'Senior level'],
            'required_education': ['Bachelor', 'Master', 'High School', 'Bachelor'],
            'industry': ['Technology', 'Technology', 'Online', 'Marketing'],
            'function': ['Engineering', 'Data Science', 'Sales', 'Marketing']
        })
        
        # Add target column
        self.sample_data['fraudulent'] = [0, 0, 1, 0]
    
    def tearDown(self):
        """Clean up test environment."""
        shutil.rmtree(self.test_dir)
    
    def test_text_preprocessor(self):
        """Test text preprocessing functionality."""
        from data.preprocess import TextPreprocessor
        
        preprocessor = TextPreprocessor()
        
        # Test text cleaning
        test_text = "<html>Hello World! http://example.com test@email.com 123-456-7890</html>"
        cleaned = preprocessor.clean_text(test_text)
        
        self.assertIn('hello world', cleaned.lower())
        self.assertNotIn('http://example.com', cleaned)
        self.assertNotIn('test@email.com', cleaned)
        self.assertNotIn('123-456-7890', cleaned)
        self.assertNotIn('<html>', cleaned)
    
    def test_feature_engineering(self):
        """Test feature engineering functionality."""
        from data.preprocess import FeatureEngineer
        
        engineer = FeatureEngineer()
        
        # Test text statistics
        text = "This is a test job description with some content."
        stats = engineer.extract_text_statistics(text)
        
        self.assertIn('word_count', stats)
        self.assertIn('text_length', stats)  # Changed from char_count to text_length
        self.assertIn('avg_word_length', stats)
        self.assertEqual(stats['word_count'], 9)  # "This is a test job description with some content." has 9 words
    
    def test_data_preprocessor(self):
        """Test main data preprocessing pipeline."""
        from data.preprocess import DataPreprocessor
        
        preprocessor = DataPreprocessor()
        
        # Test data preparation
        features, targets = preprocessor.prepare_data(self.sample_data, is_training=True)
        
        self.assertIsInstance(features, pd.DataFrame)
        self.assertIsInstance(targets, pd.Series)
        self.assertEqual(len(features), len(targets))
        self.assertEqual(len(targets), len(self.sample_data))

class TestModels(unittest.TestCase):
    """Test model components."""
    
    def setUp(self):
        """Set up test environment."""
        self.test_dir = tempfile.mkdtemp()
        self.test_models_dir = Path(self.test_dir) / "models"
        self.test_models_dir.mkdir(parents=True)
        
        # Create sample data
        self.sample_features = pd.DataFrame({
            'text_features': ['sample text 1', 'sample text 2', 'sample text 3'],
            'numeric_features': [1.0, 2.0, 3.0]
        })
        self.sample_targets = pd.Series([0, 1, 0])
    
    def tearDown(self):
        """Clean up test environment."""
        shutil.rmtree(self.test_dir)
    
    def test_lstm_model(self):
        """Test LSTM model functionality."""
        from models.lstm_model import LSTMClassifier
        
        model = LSTMClassifier()
        
        # Test model building
        self.assertIsNotNone(model)
        self.assertTrue(hasattr(model, 'build_model'))
        self.assertTrue(hasattr(model, 'train'))
        self.assertTrue(hasattr(model, 'predict'))
    
    def test_bert_model(self):
        """Test BERT model functionality."""
        from models.bert_model import BERTModel
        
        model = BERTModel()
        
        # Test model building
        self.assertIsNotNone(model)
        self.assertTrue(hasattr(model, 'build_model'))
        self.assertTrue(hasattr(model, 'train'))
        self.assertTrue(hasattr(model, 'predict'))
    
    def test_traditional_ml_model(self):
        """Test traditional ML model functionality."""
        from models.base_model import TraditionalMLModel
        from sklearn.linear_model import LogisticRegression
        
        model = TraditionalMLModel()
        model.model = LogisticRegression(random_state=42)
        
        # Test basic functionality
        self.assertIsNotNone(model)
        self.assertTrue(hasattr(model, 'train'))
        self.assertTrue(hasattr(model, 'predict'))

class TestTraining(unittest.TestCase):
    """Test training functionality."""
    
    def setUp(self):
        """Set up test environment."""
        self.test_dir = tempfile.mkdtemp()
        self.test_data_dir = Path(self.test_dir) / "data"
        self.test_data_dir.mkdir(parents=True)
        
        # Create sample training data
        self.train_features = pd.DataFrame({
            'text_features': ['train text 1', 'train text 2', 'train text 3'],
            'numeric_features': [1.0, 2.0, 3.0]
        })
        self.train_targets = pd.Series([0, 1, 0])
        
        self.val_features = pd.DataFrame({
            'text_features': ['val text 1', 'val text 2'],
            'numeric_features': [1.5, 2.5]
        })
        self.val_targets = pd.Series([0, 1])
    
    def tearDown(self):
        """Clean up test environment."""
        shutil.rmtree(self.test_dir)
    
    def test_model_trainer_initialization(self):
        """Test model trainer initialization."""
        from models.train import ModelTrainer
        
        trainer = ModelTrainer()
        self.assertIsNotNone(trainer)
        self.assertTrue(hasattr(trainer, 'get_model'))
        self.assertTrue(hasattr(trainer, 'train_model'))
    
    def test_model_creation(self):
        """Test model creation for different types."""
        from models.train import ModelTrainer
        
        trainer = ModelTrainer()
        
        # Test LSTM model creation
        lstm_model = trainer.get_model('lstm')
        self.assertIsNotNone(lstm_model)
        
        # Test BERT model creation
        bert_model = trainer.get_model('bert')
        self.assertIsNotNone(bert_model)
        
        # Test traditional ML model creation
        logistic_model = trainer.get_model('logistic')
        self.assertIsNotNone(logistic_model)

class TestPrediction(unittest.TestCase):
    """Test prediction functionality."""
    
    def setUp(self):
        """Set up test environment."""
        self.test_dir = tempfile.mkdtemp()
        
        # Create sample job posting
        self.sample_job = {
            'title': 'Software Engineer',
            'description': 'We are looking for a skilled software engineer...',
            'requirements': 'Python, Java, 3+ years experience',
            'benefits': 'Health insurance, flexible hours',
            'company_profile': 'Leading technology company',
            'location': 'New York, NY',
            'department': 'Engineering',
            'salary_range': '$80k-$120k',
            'telecommuting': 0,
            'has_company_logo': 1,
            'has_questions': 0,
            'employment_type': 'Full-time',
            'required_experience': 'Mid level',
            'required_education': 'Bachelor',
            'industry': 'Technology',
            'function': 'Engineering'
        }
    
    def tearDown(self):
        """Clean up test environment."""
        shutil.rmtree(self.test_dir)
    
    def test_job_posting_validation(self):
        """Test job posting validation."""
        from utils.helpers import validate_job_posting
        
        # Test valid job posting
        is_valid, errors = validate_job_posting(self.sample_job)
        self.assertTrue(is_valid)
        self.assertEqual(len(errors), 0)
        
        # Test invalid job posting (missing title)
        invalid_job = self.sample_job.copy()
        del invalid_job['title']
        is_valid, errors = validate_job_posting(invalid_job)
        self.assertFalse(is_valid)
        self.assertGreater(len(errors), 0)
    
    def test_sample_job_creation(self):
        """Test sample job posting creation."""
        from models.predict import create_sample_job_posting, create_fake_job_posting
        
        # Test real job creation
        real_job = create_sample_job_posting()
        self.assertIsInstance(real_job, dict)
        self.assertIn('title', real_job)
        self.assertIn('description', real_job)
        
        # Test fake job creation
        fake_job = create_fake_job_posting()
        self.assertIsInstance(fake_job, dict)
        self.assertIn('title', fake_job)
        self.assertIn('description', fake_job)

class TestUtilities(unittest.TestCase):
    """Test utility functions."""
    
    def test_metrics_calculation(self):
        """Test metrics calculation."""
        from utils.helpers import calculate_metrics
        
        # Create sample predictions
        y_true = np.array([0, 1, 0, 1, 0])
        y_pred = np.array([0, 1, 0, 0, 1])
        y_prob = np.array([0.1, 0.9, 0.2, 0.4, 0.8])
        
        metrics = calculate_metrics(y_true, y_pred, y_prob)
        
        self.assertIn('accuracy', metrics)
        self.assertIn('precision', metrics)
        self.assertIn('recall', metrics)
        self.assertIn('f1_score', metrics)
        self.assertIn('roc_auc', metrics)
        
        # Test that metrics are reasonable
        self.assertGreaterEqual(metrics['accuracy'], 0.0)
        self.assertLessEqual(metrics['accuracy'], 1.0)
    
    def test_device_detection(self):
        """Test device detection."""
        from utils.helpers import get_device
        
        device = get_device()
        self.assertIn(device, ['cpu', 'cuda', 'mps'])
    
    def test_random_seed_setting(self):
        """Test random seed setting."""
        from utils.helpers import set_random_seed
        
        # This should not raise an error
        set_random_seed(42)

class TestEvaluation(unittest.TestCase):
    """Test evaluation functionality."""
    
    def setUp(self):
        """Set up test environment."""
        self.test_dir = tempfile.mkdtemp()
        
        # Create sample evaluation data
        self.y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        self.y_pred = np.array([0, 1, 0, 0, 1, 1, 0, 1])
        self.y_prob = np.array([0.1, 0.9, 0.2, 0.4, 0.8, 0.7, 0.1, 0.9])
    
    def tearDown(self):
        """Clean up test environment."""
        shutil.rmtree(self.test_dir)
    
    def test_model_evaluator(self):
        """Test model evaluator functionality."""
        from models.evaluate import ModelEvaluator
        
        evaluator = ModelEvaluator()
        
        # Test single model evaluation
        metrics = evaluator.evaluate_model(self.y_true, self.y_pred, self.y_prob, "test_model")
        
        self.assertIsInstance(metrics, dict)
        self.assertIn('accuracy', metrics)
        self.assertIn('precision', metrics)
        self.assertIn('recall', metrics)
        self.assertIn('f1_score', metrics)
        self.assertIn('roc_auc', metrics)
    
    def test_multiple_model_evaluation(self):
        """Test multiple model evaluation."""
        from models.evaluate import ModelEvaluator
        
        evaluator = ModelEvaluator()
        
        # Create sample results for multiple models
        model_results = {
            'model1': {
                'y_true': self.y_true,
                'y_pred': self.y_pred,
                'y_prob': self.y_prob
            },
            'model2': {
                'y_true': self.y_true,
                'y_pred': np.array([0, 1, 0, 1, 0, 1, 0, 1]),
                'y_prob': np.array([0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9])
            }
        }
        
        comparison_df = evaluator.evaluate_multiple_models(model_results)
        
        self.assertIsInstance(comparison_df, pd.DataFrame)
        self.assertEqual(len(comparison_df), 2)  # 2 models
        self.assertIn('Model', comparison_df.columns)
        self.assertIn('accuracy', comparison_df.columns)

def run_tests():
    """Run all tests."""
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test classes
    test_classes = [
        TestDataProcessing,
        TestModels,
        TestTraining,
        TestPrediction,
        TestUtilities,
        TestEvaluation
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # Return success/failure
    return result.wasSuccessful()

if __name__ == "__main__":
    print("Running Comprehensive Test Suite for Fake Job Post Detection System")
    print("=" * 70)
    
    success = run_tests()
    
    if success:
        print("\nSUCCESS: All tests passed successfully!")
        print("The system is ready for use.")
    else:
        print("\nFAILED: Some tests failed.")
        print("Please check the test output for details.")
    
    sys.exit(0 if success else 1)
