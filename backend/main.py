import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, List

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Application configuration"""
    MODEL_PATH = Path("../models/final_tuned_ensemble_gridsearch.pkl")
    MODEL_LOAD_TIMEOUT = 300  # 5 minutes for large models
    
    # Feature configuration
    FEATURE_NAMES = [
        "country",
        "loan_amount",
        "down_payment",
        "property_size_sqft",
        "emi_to_income_ratio",
        "customer_salary"
    ]
    EXPECTED_FEATURES = len(FEATURE_NAMES)


# ============================================================================
# GLOBAL STATE
# ============================================================================

model: Optional[object] = None
config = Config()


# ============================================================================
# PYDANTIC MODELS
# ============================================================================

class PredictionRequest(BaseModel):
    """Request schema for predictions"""
    features: List[float] = Field(
        ..., 
        description="List of numerical features for prediction",
        min_items=6,
        max_items=6,
        example=[0, 250000, 50000, 1500, 0.35, 75000]
    )
    feature_names: Optional[List[str]] = Field(
        None,
        description="Optional feature names for validation"
    )
    
    @validator('features')
    def validate_features(cls, v):
        if len(v) != config.EXPECTED_FEATURES:
            raise ValueError(
                f'Expected {config.EXPECTED_FEATURES} features, got {len(v)}. '
                f'Required: {", ".join(config.FEATURE_NAMES)}'
            )
        return v


class PredictionResponse(BaseModel):
    """Response schema for predictions"""
    prediction: float
    prediction_label: str
    confidence: float
    features_received: int
    model_type: str
    interpretation: dict


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    model_path: str
    model_type: Optional[str] = None
    expected_features: int
    feature_names: List[str]


class FeaturesInfoResponse(BaseModel):
    """Feature information response"""
    feature_names: List[str]
    feature_count: int
    example: List[float]
    descriptions: dict


# ============================================================================
# STARTUP/SHUTDOWN LOGIC
# ============================================================================

def load_model():
    """Load model with error handling and logging"""
    global model
    
    print("=" * 70)
    print("🚀 STARTING MODEL LOADING")
    print("=" * 70)
    print(f"📁 Current directory: {os.getcwd()}")
    print(f"📂 Model path: {config.MODEL_PATH}")
    print(f"📂 Absolute path: {config.MODEL_PATH.resolve()}")
    
    # Check if model exists
    if not config.MODEL_PATH.exists():
        print(f"❌ ERROR: Model file not found!")
        print(f"   Expected location: {config.MODEL_PATH.resolve()}")
        print(f"   Please ensure the model file exists at this location.")
        return
    
    # Get file size
    file_size_bytes = config.MODEL_PATH.stat().st_size
    file_size_mb = file_size_bytes / (1024 * 1024)
    file_size_gb = file_size_bytes / (1024 * 1024 * 1024)
    
    print(f"📦 Model file size: {file_size_mb:.2f} MB ({file_size_gb:.2f} GB)")
    
    if file_size_gb > 1:
        print(f"⚠️  Large model detected! Loading may take 30-90 seconds...")
        print(f"💡 Tip: Consider model compression to reduce size")
    
    try:
        print("⏳ Loading model...")
        
        # Use mmap_mode for memory-efficient loading of large models
        if file_size_gb > 0.5:
            print("   Using memory-mapped mode for large model...")
            model = joblib.load(config.MODEL_PATH, mmap_mode='r')
        else:
            model = joblib.load(config.MODEL_PATH)
        
        print(f"✅ Model loaded successfully!")
        print(f"📊 Model type: {type(model).__name__}")
        
        # Try to get model info
        if hasattr(model, 'n_features_in_'):
            print(f"🔢 Model expects: {model.n_features_in_} features")
            if model.n_features_in_ != config.EXPECTED_FEATURES:
                print(f"⚠️  WARNING: Config expects {config.EXPECTED_FEATURES} features")
        
        print(f"📋 Configured features: {', '.join(config.FEATURE_NAMES)}")
        print("=" * 70)
        
    except MemoryError:
        print("=" * 70)
        print("❌ MEMORY ERROR")
        print("=" * 70)
        print("Not enough RAM to load this model.")
        print("\nSolutions:")
        print("1. Increase system RAM or add swap space")
        print("2. Deploy to cloud with more memory (AWS, GCP, Azure)")
        print("3. Compress/optimize your model")
        print("4. Use model quantization or distillation")
        print("=" * 70)
        
    except Exception as e:
        print("=" * 70)
        print("❌ ERROR LOADING MODEL")
        print("=" * 70)
        print(f"Error type: {type(e).__name__}")
        print(f"Error message: {str(e)}")
        print("\nFull traceback:")
        import traceback
        traceback.print_exc()
        print("=" * 70)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager - runs on startup and shutdown"""
    # Startup
    print("\n🎯 Application Starting Up...")
    load_model()
    print("✅ Startup Complete\n")
    
    yield
    
    # Shutdown
    print("\n🛑 Application Shutting Down...")
    global model
    model = None
    print("✅ Cleanup Complete\n")


# ============================================================================
# FASTAPI APPLICATION
# ============================================================================

app = FastAPI(
    title="Loan Approval Prediction API",
    description="AI-powered loan approval prediction based on customer and property data",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to specific origins in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint - basic health check"""
    return HealthResponse(
        status="online",
        model_loaded=model is not None,
        model_path=str(config.MODEL_PATH),
        model_type=type(model).__name__ if model else None,
        expected_features=config.EXPECTED_FEATURES,
        feature_names=config.FEATURE_NAMES
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Detailed health check"""
    model_loaded = model is not None
    
    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        model_path=str(config.MODEL_PATH),
        model_type=type(model).__name__ if model else None,
        expected_features=config.EXPECTED_FEATURES,
        feature_names=config.FEATURE_NAMES
    )


@app.get("/features", response_model=FeaturesInfoResponse)
async def get_features_info():
    """Get information about required features"""
    return FeaturesInfoResponse(
        feature_names=config.FEATURE_NAMES,
        feature_count=config.EXPECTED_FEATURES,
        example=[0, 250000, 50000, 1500, 0.35, 75000],
        descriptions={
            "country": "Country code (0=USA, 1=UK, 2=Canada, 3=Australia, 4=India, 5=Other)",
            "loan_amount": "Total loan amount in USD",
            "down_payment": "Down payment amount in USD",
            "property_size_sqft": "Property size in square feet",
            "emi_to_income_ratio": "EMI to income ratio (0.0 to 1.0)",
            "customer_salary": "Annual customer salary in USD"
        }
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Make loan approval predictions
    
    **Features (in order):**
    1. country (0-5)
    2. loan_amount (USD)
    3. down_payment (USD)
    4. property_size_sqft
    5. emi_to_income_ratio (0.0-1.0)
    6. customer_salary (USD)
    
    **Example Request:**
    ```json
    {
        "features": [0, 250000, 50000, 1500, 0.35, 75000]
    }
    ```
    """
    # Check if model is loaded
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please check server logs and ensure model file exists."
        )
    
    try:
        # Prepare input as DataFrame with column names
        import pandas as pd
        X = pd.DataFrame([request.features], columns=config.FEATURE_NAMES)
        
        # Make prediction
        raw_prediction = model.predict(X)[0]
        
        # Interpret prediction (adjust based on your model's output)
        # For classification: prediction is likely 0 or 1
        # For regression: you might need to threshold it
        if raw_prediction >= 0.5:
            prediction_label = "Approved"
            confidence = float(raw_prediction) * 100
        else:
            prediction_label = "Rejected"
            confidence = (1 - float(raw_prediction)) * 100
        
        # Create interpretation
        interpretation = {
            "loan_amount": f"${request.features[1]:,.2f}",
            "down_payment": f"${request.features[2]:,.2f}",
            "down_payment_percentage": f"{(request.features[2] / request.features[1] * 100):.1f}%",
            "property_size": f"{request.features[3]:,.0f} sqft",
            "emi_ratio": f"{request.features[4] * 100:.1f}%",
            "annual_salary": f"${request.features[5]:,.2f}",
        }
        
        # Return response
        return PredictionResponse(
            prediction=float(raw_prediction),
            prediction_label=prediction_label,
            confidence=round(confidence, 2),
            features_received=len(request.features),
            model_type=type(model).__name__,
            interpretation=interpretation
        )
        
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid input data: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )


@app.get("/model-info")
async def model_info():
    """Get detailed information about the loaded model"""
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )
    
    info = {
        "model_type": type(model).__name__,
        "model_path": str(config.MODEL_PATH),
        "expected_features": config.EXPECTED_FEATURES,
        "feature_names": config.FEATURE_NAMES,
    }
    
    # Try to extract additional model info
    if hasattr(model, 'n_features_in_'):
        info["n_features"] = model.n_features_in_
    
    if hasattr(model, 'n_estimators'):
        info["n_estimators"] = model.n_estimators
    
    if hasattr(model, 'feature_importances_'):
        info["has_feature_importances"] = True
        # Optionally include feature importances
        try:
            importances = model.feature_importances_
            info["feature_importances"] = {
                name: float(importance) 
                for name, importance in zip(config.FEATURE_NAMES, importances)
            }
        except:
            pass
    
    return JSONResponse(content=info)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
        timeout_keep_alive=config.MODEL_LOAD_TIMEOUT
    )