#!/usr/bin/env python3
"""
Example usage script for Fake Job Post Detection System.
Demonstrates all major features including data processing, training, evaluation, and prediction.
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Add src to path for imports
sys.path.append('src')

def main():
    """Main example function."""
    print("Fake Job Post Detection System - Example Usage")
    print("=" * 60)
    
    try:
        # 1. Data Processing Example
        print("\n1. Data Processing Example")
        print("-" * 30)
        
        from data.download_dataset import DatasetDownloader
        from data.preprocess import DataPreprocessor
        
        # Create sample dataset
        downloader = DatasetDownloader()
        sample_df = downloader.create_sample_dataset()
        print(f"Created sample dataset with {len(sample_df)} job postings")
        print(f"Fraudulent ratio: {sample_df['fraudulent'].mean():.2%}")
        
        # Preprocess data
        preprocessor = DataPreprocessor()
        features, targets = preprocessor.prepare_data(sample_df, is_training=True)
        print(f"Preprocessed features shape: {features.shape}")
        print(f"Targets shape: {targets.shape}")
        
        # 2. Model Training Example
        print("\n2. Model Training Example")
        print("-" * 30)
        
        from models.train import ModelTrainer
        
        trainer = ModelTrainer()
        
        # Split data for training
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            features, targets, test_size=0.2, random_state=42
        )
        
        # Train a simple model
        print("Training Random Forest model...")
        train_result = trainer.train_model(
            'random_forest', 
            (X_train, y_train), 
            (X_test, y_test)
        )
        print(f"Training completed! Loss: {train_result.get('loss', 'N/A')}")
        
        # 3. Model Evaluation Example
        print("\n3. Model Evaluation Example")
        print("-" * 30)
        
        from models.evaluate import ModelEvaluator
        
        evaluator = ModelEvaluator()
        
        # Make predictions
        from models.predict import JobPostPredictor
        predictor = JobPostPredictor()
        
        # Create sample job posting
        sample_job = {
            'title': 'Software Engineer',
            'description': 'We are looking for a skilled software engineer with Python experience.',
            'requirements': 'Python, JavaScript, 3+ years experience',
            'benefits': 'Health insurance, flexible hours, remote work',
            'company_profile': 'Leading tech company in Silicon Valley',
            'location': 'San Francisco, CA',
            'department': 'Engineering',
            'salary_range': '$120k-$180k',
            'telecommuting': 1,
            'has_company_logo': 1,
            'has_questions': 0,
            'employment_type': 'Full-time',
            'required_experience': 'Mid level',
            'required_education': 'Bachelor',
            'industry': 'Technology',
            'function': 'Engineering'
        }
        
        # Predict using single model
        print("Making prediction on sample job posting...")
        try:
            # Try to load the trained model
            predictor.load_model('random_forest', 'models/random_forest_model.pkl')
            result = predictor.predict_single('random_forest', sample_job)
            print(f"Prediction: {'FAKE' if result['is_fake'] else 'REAL'}")
            print(f"Confidence: {result['confidence']:.2%}")
        except Exception as e:
            print(f"Prediction failed: {e}")
            print("This is expected since we only trained one model for demonstration")
        
        # 4. Web App Example
        print("\n4. Web App Example")
        print("-" * 30)
        print("To run the web app, use: streamlit run web_app/app.py")
        print("The web app provides an interactive interface for job posting analysis.")
        
        # 5. API Example
        print("\n5. API Example")
        print("-" * 30)
        print("To run the API server, use: python -m src.api.app")
        print("The API provides REST endpoints for programmatic access.")
        
        # 6. Command Line Example
        print("\n6. Command Line Example")
        print("-" * 30)
        print("Main commands available:")
        print("  python run.py --download-data    # Download dataset")
        print("  python run.py --preprocess      # Preprocess data")
        print("  python run.py --train           # Train models")
        print("  python run.py --predict         # Make predictions")
        print("  python run.py --web-app         # Launch web app")
        print("  python run.py --api             # Launch API server")
        
        print("\nSUCCESS: Example usage completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Error during example usage: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 