#!/usr/bin/env python3
"""
FastAPI REST API for Fake Job Post Detection System.
Provides endpoints for model prediction and analysis.
"""

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import uvicorn
import logging
import yaml
from pathlib import Path
import json
import time
from datetime import datetime

# Import prediction functionality
import sys
sys.path.append('src')
from models.predict import JobPostPredictor

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pydantic models for API
class JobPosting(BaseModel):
    """Job posting data model."""
    title: str = Field(..., description="Job title")
    location: Optional[str] = Field(None, description="Job location")
    department: Optional[str] = Field(None, description="Department")
    salary_range: Optional[str] = Field(None, description="Salary range")
    company_profile: Optional[str] = Field(None, description="Company profile")
    description: str = Field(..., description="Job description")
    requirements: Optional[str] = Field(None, description="Job requirements")
    benefits: Optional[str] = Field(None, description="Job benefits")
    telecommuting: Optional[int] = Field(0, description="Telecommuting available (0/1)")
    has_company_logo: Optional[int] = Field(0, description="Company logo available (0/1)")
    has_questions: Optional[int] = Field(0, description="Has questions (0/1)")
    employment_type: Optional[str] = Field(None, description="Employment type")
    required_experience: Optional[str] = Field(None, description="Required experience")
    required_education: Optional[str] = Field(None, description="Required education")
    industry: Optional[str] = Field(None, description="Industry")
    function: Optional[str] = Field(None, description="Job function")

class PredictionRequest(BaseModel):
    """Prediction request model."""
    job_posting: JobPosting
    model_type: Optional[str] = Field("ensemble", description="Model type to use")
    explain: Optional[bool] = Field(False, description="Provide explanation")

class BatchPredictionRequest(BaseModel):
    """Batch prediction request model."""
    job_postings: List[JobPosting]
    model_type: Optional[str] = Field("ensemble", description="Model type to use")

class PredictionResponse(BaseModel):
    """Prediction response model."""
    prediction: int
    probability: float
    is_fake: bool
    confidence: float
    model_type: str
    timestamp: str

class EnsemblePredictionResponse(BaseModel):
    """Ensemble prediction response model."""
    ensemble_prediction: int
    ensemble_probability: float
    is_fake: bool
    confidence: float
    model_agreement: float
    individual_predictions: Dict[str, int]
    individual_probabilities: Dict[str, float]
    timestamp: str

class HealthResponse(BaseModel):
    """Health check response model."""
    status: str
    models_loaded: List[str]
    timestamp: str

class APIApp:
    """Main API application class."""
    
    def __init__(self):
        """Initialize the API application."""
        self.app = FastAPI(
            title="Fake Job Post Detection API",
            description="API for detecting fake job postings using machine learning",
            version="1.0.0",
            docs_url="/docs",
            redoc_url="/redoc"
        )
        
        # Load configuration
        self.config = self._load_config()
        
        # Initialize predictor
        self.predictor = JobPostPredictor()
        
        # Load models
        self.load_models()
        
        # Setup CORS
        self.setup_cors()
        
        # Setup routes
        self.setup_routes()
    
    def _load_config(self) -> dict:
        """Load configuration from YAML file."""
        try:
            with open("config.yaml", 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning("Config file not found. Using default configuration.")
            return {}
    
    def load_models(self):
        """Load all available models."""
        try:
            self.predictor.load_all_models()
            logger.info("Models loaded successfully")
        except Exception as e:
            logger.error(f"Error loading models: {e}")
    
    def setup_cors(self):
        """Setup CORS middleware."""
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    
    def setup_routes(self):
        """Setup API routes."""
        
        @self.app.get("/", response_model=Dict[str, str])
        async def root():
            """Root endpoint."""
            return {
                "message": "Fake Job Post Detection API",
                "version": "1.0.0",
                "docs": "/docs"
            }
        
        @self.app.get("/health", response_model=HealthResponse)
        async def health_check():
            """Health check endpoint."""
            models_loaded = list(self.predictor.models.keys()) if self.predictor else []
            return HealthResponse(
                status="healthy" if models_loaded else "unhealthy",
                models_loaded=models_loaded,
                timestamp=datetime.now().isoformat()
            )
        
        @self.app.get("/models")
        async def get_models():
            """Get available models."""
            models = list(self.predictor.models.keys()) if self.predictor else []
            return {
                "available_models": models,
                "ensemble_available": len(models) > 1
            }
        
        @self.app.post("/predict", response_model=PredictionResponse)
        async def predict_single(request: PredictionRequest):
            """Predict on a single job posting."""
            try:
                # Convert job posting to dict
                job_data = request.job_posting.dict()
                
                # Make prediction
                if request.model_type == "ensemble":
                    result = self.predictor.ensemble_predict(job_data)
                    return PredictionResponse(
                        prediction=result['ensemble_prediction'],
                        probability=result['ensemble_probability'],
                        is_fake=result['is_fake'],
                        confidence=result['confidence'],
                        model_type="ensemble",
                        timestamp=datetime.now().isoformat()
                    )
                else:
                    if request.model_type not in self.predictor.models:
                        raise HTTPException(
                            status_code=400,
                            detail=f"Model {request.model_type} not available"
                        )
                    
                    result = self.predictor.predict_single(request.model_type, job_data)
                    return PredictionResponse(
                        prediction=result['prediction'],
                        probability=result['probability'],
                        is_fake=result['is_fake'],
                        confidence=result['confidence'],
                        model_type=request.model_type,
                        timestamp=datetime.now().isoformat()
                    )
            
            except Exception as e:
                logger.error(f"Prediction error: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/predict/ensemble", response_model=EnsemblePredictionResponse)
        async def predict_ensemble(request: PredictionRequest):
            """Make ensemble prediction."""
            try:
                job_data = request.job_posting.dict()
                result = self.predictor.ensemble_predict(job_data)
                
                return EnsemblePredictionResponse(
                    ensemble_prediction=result['ensemble_prediction'],
                    ensemble_probability=result['ensemble_probability'],
                    is_fake=result['is_fake'],
                    confidence=result['confidence'],
                    model_agreement=result['model_agreement'],
                    individual_predictions=result['individual_predictions'],
                    individual_probabilities=result['individual_probabilities'],
                    timestamp=datetime.now().isoformat()
                )
            
            except Exception as e:
                logger.error(f"Ensemble prediction error: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/predict/batch")
        async def predict_batch(request: BatchPredictionRequest):
            """Predict on multiple job postings."""
            try:
                job_data_list = [job.dict() for job in request.job_postings]
                
                if request.model_type == "ensemble":
                    results = []
                    for job_data in job_data_list:
                        result = self.predictor.ensemble_predict(job_data)
                        results.append(result)
                else:
                    if request.model_type not in self.predictor.models:
                        raise HTTPException(
                            status_code=400,
                            detail=f"Model {request.model_type} not available"
                        )
                    
                    results = self.predictor.predict_batch(request.model_type, job_data_list)
                
                return {
                    "predictions": results,
                    "model_type": request.model_type,
                    "total_jobs": len(results),
                    "timestamp": datetime.now().isoformat()
                }
            
            except Exception as e:
                logger.error(f"Batch prediction error: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/explain")
        async def explain_prediction(request: PredictionRequest):
            """Explain a prediction using SHAP."""
            try:
                if not request.explain:
                    raise HTTPException(
                        status_code=400,
                        detail="Explain parameter must be True"
                    )
                
                job_data = request.job_posting.dict()
                
                if request.model_type == "ensemble":
                    raise HTTPException(
                        status_code=400,
                        detail="Explanation not available for ensemble predictions"
                    )
                
                explanation = self.predictor.explain_prediction(request.model_type, job_data)
                
                return {
                    "explanation": explanation,
                    "model_type": request.model_type,
                    "timestamp": datetime.now().isoformat()
                }
            
            except Exception as e:
                logger.error(f"Explanation error: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.get("/sample/real")
        async def get_sample_real():
            """Get a sample real job posting."""
            from models.predict import create_sample_job_posting
            return create_sample_job_posting()
        
        @self.app.get("/sample/fake")
        async def get_sample_fake():
            """Get a sample fake job posting."""
            from models.predict import create_fake_job_posting
            return create_fake_job_posting()
        
        @self.app.get("/stats")
        async def get_stats():
            """Get API statistics."""
            return {
                "models_loaded": len(self.predictor.models) if self.predictor else 0,
                "available_models": list(self.predictor.models.keys()) if self.predictor else [],
                "api_version": "1.0.0",
                "timestamp": datetime.now().isoformat()
            }
    
    def run(self, host: str = "0.0.0.0", port: int = 8000):
        """Run the API server."""
        uvicorn.run(self.app, host=host, port=port)

def main():
    """Main function to run the API."""
    api_config = {
        'host': '0.0.0.0',
        'port': 8000
    }
    
    # Load config if available
    try:
        with open("config.yaml", 'r') as f:
            config = yaml.safe_load(f)
            api_config.update(config.get('api', {}))
    except FileNotFoundError:
        pass
    
    app = APIApp()
    app.run(host=api_config['host'], port=api_config['port'])

if __name__ == "__main__":
    main() 