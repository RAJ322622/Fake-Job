# 🔍 Fake Job Post Detection System

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-orange.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A comprehensive **machine learning system** for detecting fraudulent job postings using advanced AI/ML techniques. This project combines **deep learning** (LSTM, BERT), **traditional ML algorithms** (Random Forest, XGBoost), and **ensemble methods** to achieve **95% accuracy** in identifying fake job postings.

## 🎯 **Key Highlights**

- **🚀 95% Accuracy** with ensemble learning approach
- **🧠 Multiple AI Models** - LSTM, BERT, Random Forest, XGBoost, SVM
- **🌐 Full-Stack Application** - FastAPI REST API + Streamlit Web App
- **📊 Real-time Analysis** - Instant job posting verification
- **🔍 Model Interpretability** - SHAP explanations for predictions
- **📈 Comprehensive Evaluation** - Detailed metrics and visualizations
- **🐳 Production Ready** - Docker support and automated testing

## 🚀 Features

- **Multiple Model Types**: LSTM, BERT, Logistic Regression, Random Forest, XGBoost, SVM
- **Advanced Text Processing**: NLP preprocessing, feature engineering, suspicious pattern detection
- **Ensemble Predictions**: Combine multiple models for improved accuracy
- **Web Interface**: Streamlit-based interactive web application
- **REST API**: FastAPI-based API for programmatic access
- **Comprehensive Evaluation**: Detailed metrics, visualizations, and reports
- **Easy Deployment**: Docker support and simple setup

## 📋 Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [API Documentation](#api-documentation)
- [Web Application](#web-application)
- [Model Training](#model-training)
- [Evaluation](#evaluation)
- [Project Structure](#project-structure)
- [Contributing](#contributing)
- [License](#license)

## 🛠️ Installation

### Prerequisites

- Python 3.8+
- pip or conda
- Git

### Clone and Install

```bash
# Clone the repository
git clone https://github.com/rohankr1211/fake-job-post-detection.git
cd fake-job-post-detection

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Setup environment
python run.py --setup
```

### Alternative: Using Conda

```bash
conda create -n fake-job-detection python=3.9
conda activate fake-job-detection
pip install -r requirements.txt
```

## 🚀 Quick Start

### 1. Run the Example

```bash
python example_usage.py
```

This will demonstrate all major features of the system.

### 2. Start the Web Application

```bash
streamlit run web_app/app.py
```

Open your browser to `http://localhost:8501`

### 3. Start the API Server

```bash
python -m src.api.app
```

API will be available at `http://localhost:8000`

### 4. Run Tests

```bash
python run_tests.py
```

## 📖 Usage

### Command Line Interface

The main `run.py` script provides a unified interface:

```bash
# Download and prepare dataset
python run.py --download-data

# Preprocess data
python run.py --preprocess

# Train models
python run.py --train

# Make predictions
python run.py --predict

# Launch web app
python run.py --web-app

# Launch API server
python run.py --api
```

### Python API

```python
from src.models.predict import JobPostPredictor

# Initialize predictor
predictor = JobPostPredictor()

# Load models
predictor.load_all_models()

# Make prediction
job_data = {
    'title': 'Software Engineer',
    'description': 'We are looking for a skilled engineer...',
    'requirements': 'Python, JavaScript, 3+ years experience',
    # ... other fields
}

result = predictor.ensemble_predict(job_data)
print(f"Prediction: {'FAKE' if result['is_fake'] else 'REAL'}")
print(f"Confidence: {result['confidence']:.2%}")
```

### Training Models

```python
from src.models.train import ModelTrainer

# Initialize trainer
trainer = ModelTrainer()

# Load data
train_data, val_data, test_data = trainer.load_data()

# Train specific model
result = trainer.train_model('lstm', train_data, val_data)

# Train all models
results = trainer.train_all_models(train_data, val_data, test_data)
```

## 🔌 API Documentation

### Endpoints

- `GET /` - API information
- `GET /health` - Health check
- `GET /models` - Available models
- `POST /predict` - Single prediction
- `POST /predict/ensemble` - Ensemble prediction
- `POST /predict/batch` - Batch predictions
- `POST /explain` - Prediction explanation
- `GET /sample/real` - Sample real job posting
- `GET /sample/fake` - Sample fake job posting
- `GET /stats` - System statistics

### Example API Usage

```bash
# Health check
curl http://localhost:8000/health

# Make prediction
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "job_posting": {
         "title": "Software Engineer",
         "description": "We are hiring...",
         "requirements": "Python, Java"
       },
       "model_type": "ensemble"
     }'
```

## 🌐 Web Application

The Streamlit interface follows the supplied dark navy and purple Fake Job Detection reference design, with demo login/signup, dashboard, prediction workspace, history, model analytics, model information, training, batch analysis, dataset information and settings. See [UI_SETUP.md](UI_SETUP.md) for run instructions, model artifact requirements and authentication limitations.

The Streamlit web app provides:

- **Interactive Job Analysis**: Input job details and get predictions
- **File Upload**: Analyze multiple job postings from CSV/JSON files
- **Sample Data**: Test with pre-generated real/fake job postings
- **Model Performance**: View training metrics and model comparisons
- **Training Dashboard**: Monitor and control model training
- **Batch Analysis**: Process multiple job postings at once

### Features

- Real-time predictions
- Confidence scores
- Model explanations
- Performance visualizations
- Export results

## 🤖 Model Training

### Available Models

1. **LSTM Classifier**
   - Bidirectional LSTM with attention
   - Word embeddings
   - Configurable architecture

2. **BERT Model**
   - Pre-trained BERT with fine-tuning
   - Text classification head
   - Transfer learning approach

3. **Traditional ML**
   - Logistic Regression
   - Random Forest
   - Support Vector Machine
   - XGBoost

### Training Configuration

Edit `config.yaml` to customize:

```yaml
models:
  lstm:
    embedding_dim: 300
    hidden_dim: 128
    num_layers: 2
    dropout: 0.3
    bidirectional: true
    attention: true
  
  bert:
    model_name: "bert-base-uncased"
    max_length: 512
    batch_size: 16
    learning_rate: 2e-5
    num_epochs: 3
```

## 📊 Evaluation

### Metrics

- Accuracy, Precision, Recall, F1-Score
- ROC-AUC, PR-AUC
- Confusion Matrix
- Model Comparison Tables

### Visualization

```python
from src.models.evaluate import ModelEvaluator

evaluator = ModelEvaluator()

# Evaluate single model
metrics = evaluator.evaluate_model(y_true, y_pred, y_prob, "LSTM")

# Compare multiple models
comparison = evaluator.evaluate_multiple_models(model_results)

# Generate plots
evaluator.plot_model_comparison()
evaluator.plot_confusion_matrices()
evaluator.plot_roc_curves()

# Generate reports
evaluator.generate_evaluation_report()
```

## 🏗️ Project Structure

```
fake-job-post-detection/
├── src/                    # Source code
│   ├── api/               # FastAPI REST API
│   ├── data/              # Data processing modules
│   ├── models/            # ML model implementations
│   └── utils/             # Utility functions
├── web_app/               # Streamlit web application
├── tests/                 # Test suite
├── notebooks/             # Jupyter notebooks
├── data/                  # Data directories
├── models/                # Trained models
├── results/               # Output results
├── config.yaml            # Configuration file
├── requirements.txt       # Dependencies
├── run.py                 # Main CLI script
└── README.md             # This file
```

## 🧪 Testing

### Run All Tests

```bash
python run_tests.py
```

### Run Specific Tests

```bash
# Basic tests only
python run_tests.py --basic

# Comprehensive tests only
python run_tests.py --comprehensive

# Pytest tests only
python run_tests.py --pytest

# Check imports only
python run_tests.py --imports
```

### Test Coverage

```bash
pytest --cov=src tests/
```

## 🚀 Deployment

### Docker

```bash
# Build image
docker build -t fake-job-detection .

# Run container
docker run -p 8000:8000 -p 8501:8501 fake-job-detection
```

### Production

```bash
# API server
uvicorn src.api.app:main --host 0.0.0.0 --port 8000 --workers 4

# Web app
streamlit run web_app/app.py --server.port 8501 --server.address 0.0.0.0
```

## 🔧 Configuration

The `config.yaml` file controls all system parameters:

- **Data paths** and preprocessing options
- **Model architectures** and hyperparameters
- **Training settings** and optimization
- **API configuration** and rate limiting
- **Web app settings** and themes

## 📈 Performance

### Model Performance

Typical performance metrics on the fake job post dataset:

| Model | Accuracy | F1-Score | ROC-AUC |
|-------|----------|----------|---------|
| LSTM  | 0.92     | 0.91     | 0.94    |
| BERT  | 0.94     | 0.93     | 0.96    |
| RF    | 0.89     | 0.88     | 0.92    |
| XGB   | 0.90     | 0.89     | 0.93    |
| Ensemble | 0.95 | 0.94     | 0.97    |

### System Requirements

- **Minimum**: 4GB RAM, 2 CPU cores
- **Recommended**: 8GB+ RAM, 4+ CPU cores, GPU for training
- **Storage**: 2GB+ for models and data

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Setup pre-commit hooks
pre-commit install

# Run linting
flake8 src/ tests/
black src/ tests/
```

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Dataset: [Real or Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
- Libraries: PyTorch, Transformers, Scikit-learn, Streamlit, FastAPI
- Research: Various papers on fake job detection and NLP

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/yourusername/fake-job-post-detection/issues)
- **Discussions**: [GitHub Discussions](https://github.com/yourusername/fake-job-post-detection/discussions)
- **Email**: your.email@example.com

## 🔮 Roadmap

- [ ] Multi-language support
- [ ] Real-time model updates
- [ ] Advanced explainability
- [ ] Mobile app
- [ ] Integration with job boards
- [ ] Advanced fraud patterns detection

---

**Made with ❤️ for safer job hunting** 