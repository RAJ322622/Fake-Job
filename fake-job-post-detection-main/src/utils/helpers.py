#!/usr/bin/env python3
"""
Utility functions for Fake Job Post Detection System.
Provides common helper functions used across the system.
"""

import os
import json
import yaml
import logging
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logger = logging.getLogger(__name__)

def setup_logging(log_level: str = "INFO", log_file: str = None) -> None:
    """Setup logging configuration."""
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    if log_file:
        logging.basicConfig(
            level=getattr(logging, log_level.upper()),
            format=log_format,
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
    else:
        logging.basicConfig(
            level=getattr(logging, log_level.upper()),
            format=log_format
        )

def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    try:
        with open(config_path, 'r') as file:
            return yaml.safe_load(file)
    except FileNotFoundError:
        logger.warning(f"Config file {config_path} not found. Using default configuration.")
        return {}
    except yaml.YAMLError as e:
        logger.error(f"Error parsing config file: {e}")
        return {}

def save_config(config: dict, config_path: str = "config.yaml") -> None:
    """Save configuration to YAML file."""
    try:
        with open(config_path, 'w') as file:
            yaml.dump(config, file, default_flow_style=False, indent=2)
        logger.info(f"Configuration saved to {config_path}")
    except Exception as e:
        logger.error(f"Error saving config: {e}")

def ensure_directories(directories: List[str]) -> None:
    """Ensure that required directories exist."""
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.debug(f"Directory ensured: {directory}")

def save_model(model: Any, filepath: str) -> None:
    """Save a trained model to disk."""
    try:
        # Create directory if it doesn't exist
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(model, f)
        logger.info(f"Model saved to {filepath}")
    except Exception as e:
        logger.error(f"Error saving model: {e}")
        raise

def load_model(filepath: str) -> Any:
    """Load a trained model from disk."""
    try:
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        logger.info(f"Model loaded from {filepath}")
        return model
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise

def save_results(results: Dict[str, Any], filepath: str) -> None:
    """Save results to JSON file."""
    try:
        # Create directory if it doesn't exist
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        logger.info(f"Results saved to {filepath}")
    except Exception as e:
        logger.error(f"Error saving results: {e}")
        raise

def load_results(filepath: str) -> Dict[str, Any]:
    """Load results from JSON file."""
    try:
        with open(filepath, 'r') as f:
            results = json.load(f)
        logger.info(f"Results loaded from {filepath}")
        return results
    except Exception as e:
        logger.error(f"Error loading results: {e}")
        raise

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray = None) -> Dict[str, float]:
    """Calculate comprehensive evaluation metrics."""
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    
    metrics = {}
    
    # Basic metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
    metrics['f1_score'] = f1_score(y_true, y_pred, zero_division=0)
    
    # ROC-AUC if probabilities are provided
    if y_prob is not None:
        try:
            metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics['roc_auc'] = 0.0
    
    return metrics

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                         save_path: str = None, title: str = "Confusion Matrix") -> None:
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Confusion matrix saved to {save_path}")
    
    plt.show()

def plot_roc_curve(y_true: np.ndarray, y_prob: np.ndarray, 
                   save_path: str = None, title: str = "ROC Curve") -> None:
    """Plot ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"ROC curve saved to {save_path}")
    
    plt.show()

def plot_training_history(history: Dict[str, List[float]], 
                         save_path: str = None, title: str = "Training History") -> None:
    """Plot training history (loss and accuracy)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot loss
    if 'loss' in history and 'val_loss' in history:
        ax1.plot(history['loss'], label='Training Loss')
        ax1.plot(history['val_loss'], label='Validation Loss')
        ax1.set_title('Model Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
    
    # Plot accuracy
    if 'accuracy' in history and 'val_accuracy' in history:
        ax2.plot(history['accuracy'], label='Training Accuracy')
        ax2.plot(history['val_accuracy'], label='Validation Accuracy')
        ax2.set_title('Model Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True)
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Training history saved to {save_path}")
    
    plt.show()

def create_sample_data(n_samples: int = 100) -> Tuple[pd.DataFrame, pd.Series]:
    """Create sample data for testing purposes."""
    np.random.seed(42)
    
    # Generate sample features
    data = {
        'title': [f'Job Title {i}' for i in range(n_samples)],
        'description': [f'This is a sample job description {i} with some text content.' for i in range(n_samples)],
        'requirements': [f'Requirements for job {i}' for i in range(n_samples)],
        'benefits': [f'Benefits for job {i}' for i in range(n_samples)],
        'company_profile': [f'Company profile {i}' for i in range(n_samples)],
        'location': [f'Location {i}' for i in range(n_samples)],
        'department': [f'Department {i}' for i in range(n_samples)],
        'salary_range': [f'Salary range {i}' for i in range(n_samples)],
        'telecommuting': np.random.choice([0, 1], size=n_samples),
        'has_company_logo': np.random.choice([0, 1], size=n_samples),
        'has_questions': np.random.choice([0, 1], size=n_samples),
        'employment_type': np.random.choice(['Full-time', 'Part-time', 'Contract'], size=n_samples),
        'required_experience': np.random.choice(['Entry', 'Mid', 'Senior'], size=n_samples),
        'required_education': np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], size=n_samples),
        'industry': np.random.choice(['Technology', 'Finance', 'Healthcare', 'Retail'], size=n_samples),
        'function': np.random.choice(['Engineering', 'Sales', 'Marketing', 'Operations'], size=n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Generate sample targets (80% real, 20% fake)
    targets = np.random.choice([0, 1], size=n_samples, p=[0.8, 0.2])
    
    return df, pd.Series(targets)

def validate_job_posting(job_data: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate job posting data format."""
    required_fields = ['title', 'description']
    errors = []
    
    # Check required fields
    for field in required_fields:
        if field not in job_data or not job_data[field]:
            errors.append(f"Missing required field: {field}")
    
    # Check data types
    if 'title' in job_data and not isinstance(job_data['title'], str):
        errors.append("Title must be a string")
    
    if 'description' in job_data and not isinstance(job_data['description'], str):
        errors.append("Description must be a string")
    
    # Check text length
    if 'description' in job_data and isinstance(job_data['description'], str):
        if len(job_data['description']) < 10:
            errors.append("Description must be at least 10 characters long")
        if len(job_data['description']) > 10000:
            errors.append("Description must be less than 10,000 characters")
    
    return len(errors) == 0, errors

def get_device() -> str:
    """Get the best available device for PyTorch."""
    import torch
    
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"

def set_random_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility."""
    import torch
    import random
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    logger.info(f"Random seed set to {seed}")

def format_time(seconds: float) -> str:
    """Format time in seconds to human-readable format."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"

def print_model_summary(model: Any) -> None:
    """Print a summary of the model architecture."""
    try:
        if hasattr(model, 'summary'):
            model.summary()
        elif hasattr(model, 'parameters'):
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.info(f"Total parameters: {total_params:,}")
            logger.info(f"Trainable parameters: {trainable_params:,}")
        else:
            logger.info("Model summary not available")
    except Exception as e:
        logger.warning(f"Could not print model summary: {e}")
