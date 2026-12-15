#!/usr/bin/env python3
"""
Main execution script for Fake Job Post Detection System.
Provides a unified command-line interface for all system components.
"""

import argparse
import sys
import os
import json
import asyncio
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def setup_environment():
    """Setup the environment and check dependencies."""
    logger.info("Setting up environment...")
    
    # Check if required directories exist
    required_dirs = ['data', 'models', 'results', 'logs']
    for dir_name in required_dirs:
        Path(dir_name).mkdir(exist_ok=True)
    
    # Check if config file exists
    if not Path('config.yaml').exists():
        logger.warning("config.yaml not found. Using default configuration.")
    
    logger.info("Environment setup complete!")

def download_data():
    """Download and prepare the dataset."""
    logger.info("Downloading and preparing dataset...")
    
    try:
        from src.data.download_dataset import main as download_main
        download_main()
        logger.info("Dataset preparation completed!")
    except Exception as e:
        logger.error(f"Error preparing dataset: {e}")
        return False
    
    return True

def preprocess_data():
    """Preprocess the data."""
    logger.info("Preprocessing data...")
    
    try:
        from src.data.preprocess import main as preprocess_main
        preprocess_main()
        logger.info("Data preprocessing completed!")
    except Exception as e:
        logger.error(f"Error preprocessing data: {e}")
        return False
    
    return True

def train_models(model_type='all', epochs=None, learning_rate=None):
    """Train models."""
    logger.info(f"Training models (type: {model_type})...")
    
    try:
        from src.models.train import ModelTrainer
        
        trainer = ModelTrainer()
        train_data, val_data, test_data = trainer.load_data()
        
        if model_type == 'all':
            model_types = ['lstm', 'bert', 'logistic', 'random_forest', 'xgboost']
            results = trainer.train_all_models(train_data, val_data, test_data, model_types)
            
            # Display results
            comparison_df = trainer.create_comparison_table()
            print("\nModel Comparison:")
            print(comparison_df.to_string(index=False))
            
            # Save results
            trainer.save_results()
            
        else:
            train_params = {}
            if epochs:
                train_params['num_epochs'] = epochs
            if learning_rate:
                train_params['learning_rate'] = learning_rate
            
            train_result = trainer.train_model(model_type, train_data, val_data, **train_params)
            test_metrics = trainer.evaluate_model(model_type, test_data)
            
            print(f"\n{model_type.upper()} Model Results:")
            for metric, value in test_metrics.items():
                print(f"{metric}: {value:.4f}")
        
        logger.info("Model training completed!")
        return True
        
    except Exception as e:
        logger.error(f"Error training models: {e}")
        return False

def predict_job_posting(model_type='ensemble', input_text=None, input_file=None, sample=False):
    """Predict on job postings."""
    logger.info(f"Making predictions (model: {model_type})...")
    
    try:
        from src.models.predict import JobPostPredictor, create_sample_job_posting, create_fake_job_posting
        
        predictor = JobPostPredictor()
        
        # Load model(s)
        if model_type == 'ensemble':
            predictor.load_all_models()
        else:
            predictor.load_model(model_type)
        
        if sample:
            # Use sample data
            real_job = create_sample_job_posting()
            fake_job = create_fake_job_posting()
            
            print("\n=== Sample Predictions ===")
            
            # Predict on real job
            print("\n1. Real Job Posting:")
            print(f"Title: {real_job['title']}")
            print(f"Description: {real_job['description'][:100]}...")
            
            if model_type == 'ensemble':
                result = predictor.ensemble_predict(real_job)
                print(f"Ensemble Prediction: {'FAKE' if result['is_fake'] else 'REAL'}")
                print(f"Confidence: {result['confidence']:.2%}")
            else:
                result = predictor.predict_single(model_type, real_job)
                print(f"Prediction: {'FAKE' if result['is_fake'] else 'REAL'}")
                print(f"Confidence: {result['confidence']:.2%}")
            
            # Predict on fake job
            print("\n2. Fake Job Posting:")
            print(f"Title: {fake_job['title']}")
            print(f"Description: {fake_job['description'][:100]}...")
            
            if model_type == 'ensemble':
                result = predictor.ensemble_predict(fake_job)
                print(f"Ensemble Prediction: {'FAKE' if result['is_fake'] else 'REAL'}")
                print(f"Confidence: {result['confidence']:.2%}")
            else:
                result = predictor.predict_single(model_type, fake_job)
                print(f"Prediction: {'FAKE' if result['is_fake'] else 'REAL'}")
                print(f"Confidence: {result['confidence']:.2%}")
        
        elif input_text:
            # Predict on text input
            job_data = {
                'title': 'Job Posting',
                'description': input_text,
                'requirements': '',
                'benefits': '',
                'company_profile': '',
                'location': '',
                'department': '',
                'salary_range': '',
                'telecommuting': 0,
                'has_company_logo': 0,
                'has_questions': 0,
                'employment_type': '',
                'required_experience': '',
                'required_education': '',
                'industry': '',
                'function': ''
            }
            
            if model_type == 'ensemble':
                result = predictor.ensemble_predict(job_data)
                print(f"\nEnsemble Prediction: {'FAKE' if result['is_fake'] else 'REAL'}")
                print(f"Confidence: {result['confidence']:.2%}")
            else:
                result = predictor.predict_single(model_type, job_data)
                print(f"\nPrediction: {'FAKE' if result['is_fake'] else 'REAL'}")
                print(f"Confidence: {result['confidence']:.2%}")
        
        elif input_file:
            # Predict on file input
            import json
            with open(input_file, 'r') as f:
                job_data = json.load(f)
            
            if model_type == 'ensemble':
                result = predictor.ensemble_predict(job_data)
                print(f"\nEnsemble Prediction: {'FAKE' if result['is_fake'] else 'REAL'}")
                print(f"Confidence: {result['confidence']:.2%}")
            else:
                result = predictor.predict_single(model_type, job_data)
                print(f"\nPrediction: {'FAKE' if result['is_fake'] else 'REAL'}")
                print(f"Confidence: {result['confidence']:.2%}")
        
        else:
            print("Please provide input using --input-text, --input-file, or --sample")
            return False
        
        logger.info("Prediction completed!")
        return True
        
    except Exception as e:
        logger.error(f"Error making predictions: {e}")
        return False

def run_web_app():
    """Run the Streamlit web application."""
    logger.info("Starting web application...")
    
    try:
        import subprocess
        import sys
        
        # Run Streamlit app
        subprocess.run([sys.executable, "-m", "streamlit", "run", "web_app/app.py"])
        
    except Exception as e:
        logger.error(f"Error starting web app: {e}")
        return False
    
    return True

def run_api():
    """Run the FastAPI server."""
    logger.info("Starting API server...")
    
    try:
        from src.api.app import main as api_main
        api_main()
        
    except Exception as e:
        logger.error(f"Error starting API server: {e}")
        return False
    
    return True

def run_dashboard():
    """Run enhanced dashboard."""
    logger.info("Starting enhanced dashboard...")
    try:
        from web_app.dashboard import main as dashboard_main
        dashboard_main()
    except Exception as e:
        logger.error(f"Failed to start dashboard: {e}")
        return False
    return True

def run_monitor():
    """Run performance monitoring."""
    logger.info("Starting performance monitoring...")
    try:
        from src.utils.performance_monitor import PerformanceMonitor
        monitor = PerformanceMonitor()
        
        # Generate and display report
        report = monitor.generate_performance_report(days=30)
        print("Performance Report:")
        print(json.dumps(report, indent=2))
        
        # Create visualizations
        monitor.create_performance_visualizations(days=30)
        print("Visualizations created in results/performance_plots/")
        
    except Exception as e:
        logger.error(f"Failed to run performance monitoring: {e}")
        return False
    return True

def run_collect_data():
    """Run live data collection."""
    logger.info("Starting live data collection...")
    try:
        from src.data.live_data_collector import LiveDataCollector
        
        async def collect():
            collector = LiveDataCollector()
            jobs = await collector.collect_all_sources(limit_per_source=20)
            output_path = collector.save_collected_data()
            stats = collector.get_statistics()
            
            print(f"Collected {len(jobs)} jobs")
            print(f"Saved to: {output_path}")
            print("Statistics:")
            print(json.dumps(stats, indent=2))
        
        asyncio.run(collect())
        
    except Exception as e:
        logger.error(f"Failed to collect live data: {e}")
        return False
    return True

def run_report():
    """Generate performance report."""
    logger.info("Generating performance report...")
    try:
        from src.utils.performance_monitor import PerformanceMonitor
        monitor = PerformanceMonitor()
        
        # Generate comprehensive report
        report = monitor.generate_performance_report(days=30)
        
        # Save report
        output_path = Path("results/performance_report.json")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"Performance report saved to: {output_path}")
        print("\nReport Summary:")
        print(f"Total Predictions: {report['summary']['total_predictions']}")
        print(f"System Health: {report['summary']['system_health']}")
        print(f"Average Confidence: {report['summary']['avg_confidence']:.1%}")
        
    except Exception as e:
        logger.error(f"Failed to generate report: {e}")
        return False
    return True

def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description='Fake Job Post Detection System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Setup and prepare data
  python run.py --setup --download-data --preprocess
  
  # Train all models
  python run.py --train all
  
  # Train specific model
  python run.py --train lstm --epochs 20 --learning-rate 0.001
  
  # Make predictions
  python run.py --predict --model ensemble --sample
  
  # Predict on text
  python run.py --predict --model bert --input-text "We are hiring..."
  
  # Run web app
  python run.py --web-app
  
  # Run API server
  python run.py --api
        """
    )
    
    # Setup and data preparation
    parser.add_argument('--setup', action='store_true', help='Setup environment')
    parser.add_argument('--download-data', action='store_true', help='Download and prepare dataset')
    parser.add_argument('--preprocess', action='store_true', help='Preprocess data')
    
    # Training
    parser.add_argument('--train', type=str, choices=['all', 'lstm', 'bert', 'logistic', 'svm', 'random_forest', 'xgboost'],
                       help='Train models')
    parser.add_argument('--epochs', type=int, help='Number of training epochs')
    parser.add_argument('--learning-rate', type=float, help='Learning rate')
    
    # Prediction
    parser.add_argument('--predict', action='store_true', help='Make predictions')
    parser.add_argument('--model', type=str, default='ensemble',
                       choices=['ensemble', 'lstm', 'bert', 'logistic', 'svm', 'random_forest', 'xgboost'],
                       help='Model to use for prediction')
    parser.add_argument('--input-text', type=str, help='Job posting text to analyze')
    parser.add_argument('--input-file', type=str, help='JSON file with job posting data')
    parser.add_argument('--sample', action='store_true', help='Use sample data for testing')
    
    # Applications
    parser.add_argument('--web-app', action='store_true', help='Run Streamlit web application')
    parser.add_argument('--api', action='store_true', help='Run FastAPI server')
    parser.add_argument('--dashboard', action='store_true', help='Run enhanced dashboard')
    
    # Monitoring and Analytics
    parser.add_argument('--monitor', action='store_true', help='Start performance monitoring')
    parser.add_argument('--collect-data', action='store_true', help='Collect live data from sources')
    parser.add_argument('--report', action='store_true', help='Generate performance report')
    
    # Full pipeline
    parser.add_argument('--full-pipeline', action='store_true', 
                       help='Run complete pipeline: setup, data, training, and web app')
    
    args = parser.parse_args()
    
    # Setup environment
    if args.setup or args.full_pipeline:
        setup_environment()
    
    # Download data
    if args.download_data or args.full_pipeline:
        if not download_data():
            sys.exit(1)
    
    # Preprocess data
    if args.preprocess or args.full_pipeline:
        if not preprocess_data():
            sys.exit(1)
    
    # Train models
    if args.train:
        if not train_models(args.train, args.epochs, args.learning_rate):
            sys.exit(1)
    
    # Make predictions
    if args.predict:
        if not predict_job_posting(args.model, args.input_text, args.input_file, args.sample):
            sys.exit(1)
    
    # Run web application
    if args.web_app or args.full_pipeline:
        run_web_app()
    
    # Run API server
    if args.api:
        run_api()
    
    # Run enhanced dashboard
    if args.dashboard:
        run_dashboard()
    
    # Performance monitoring
    if args.monitor:
        run_monitor()
    
    # Live data collection
    if args.collect_data:
        run_collect_data()
    
    # Generate performance report
    if args.report:
        run_report()
    
    # If no specific action, show help
    if not any([args.setup, args.download_data, args.preprocess, args.train, 
                args.predict, args.web_app, args.api, args.dashboard, args.monitor,
                args.collect_data, args.report, args.full_pipeline]):
        parser.print_help()

if __name__ == "__main__":
    main() 