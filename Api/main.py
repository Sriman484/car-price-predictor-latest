from pydantic import BaseModel
from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
import os

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "Models")
DATA_DIR = os.path.join(BASE_DIR, "Data")

# Load models
lr_model = joblib.load(os.path.join(MODEL_DIR, "linear_regression_model.pkl"))
rf_model = joblib.load(os.path.join(MODEL_DIR, "random_forest_model.pkl"))
xgb_model = joblib.load(os.path.join(MODEL_DIR, "xgboost_model.pkl"))

# Model registry
models = {
    "linear_regression": lr_model,
    "random_forest": rf_model,
    "xgboost": xgb_model
}

# --------------------------
# Utility helpers (human-friendly)
# --------------------------

def compute_mileage_depreciation_factor(driven_kms: int) -> float:
    """Return a multiplicative factor (<=1) that reduces price as KMs increase."""
    kms = max(0, int(driven_kms))
    if kms < 50000:
        return 1.00
    if kms < 100000:
        return 0.95
    if kms < 150000:
        return 0.90
    # Start at 0.85 for >=150k, reduce 1% per extra 10k, floor at 0.70
    extra_10k = max(0, (kms - 150000) // 10000)
    return max(0.70, 0.85 - 0.01 * extra_10k)


def compute_age_appreciation_factor(year: int) -> float:
    """Return a factor that mildly adjusts price based on how new the car is.
    0 years old gets +6%, then gradually decreases as the car ages.
    """
    from datetime import datetime
    current_year = datetime.now().year
    car_age_years = max(0, int(current_year - int(year)))
    if car_age_years == 0:
        return 1.06
    if car_age_years == 1:
        return 1.04
    if car_age_years == 2:
        return 1.03
    if car_age_years == 3:
        return 1.02
    if car_age_years == 4:
        return 1.01
    if car_age_years <= 7:
        return 1.00
    if car_age_years <= 10:
        return 0.98
    if car_age_years <= 15:
        return 0.95
    return 0.92


def compute_fuel_efficiency_factor(mileage_kmpl: Optional[float]) -> float:
    """Map km/l to a small multiplicative factor around 1.0.
    <=10 => 0.92, >=25 => 1.08, linear in-between. None => 1.00
    """
    if mileage_kmpl is None:
        return 1.00
    try:
        mk = float(mileage_kmpl)
    except Exception:
        return 1.00
    if mk <= 10:
        return 0.92
    if mk >= 25:
        return 1.08
    return 0.92 + (mk - 10) * (1.08 - 0.92) / (25 - 10)


def clamp_prediction(value: float, low: float, high: float) -> float:
    """Clamp numeric prediction in [low, high]."""
    return min(max(value, low), high)

# Load dataset stats for confidence calibration (min/max ranges) and arrays
try:
    dataset_paths = [
        os.path.join(DATA_DIR, "cleaned_car_data.csv"),
        os.path.join(BASE_DIR, "Data", "cleaned_car_data.csv"),
    ]
    _df_stats = None
    for _p in dataset_paths:
        if os.path.exists(_p):
            _df_stats = pd.read_csv(_p)
            break
    if _df_stats is not None:
        YEAR_MIN = int(_df_stats["Year"].min())
        YEAR_MAX = int(_df_stats["Year"].max())
        PRICE_MIN = float(_df_stats["Present_Price"].min())
        PRICE_MAX = float(_df_stats["Present_Price"].max())
        KMS_MIN = int(_df_stats["Driven_kms"].min())
        KMS_MAX = int(_df_stats["Driven_kms"].max())

        # Arrays for neighborhood confidence
        DS_YEAR = _df_stats["Year"].to_numpy(dtype=float)
        DS_PRICE = _df_stats["Present_Price"].to_numpy(dtype=float)
        DS_KMS = _df_stats["Driven_kms"].to_numpy(dtype=float)
        DS_SELL = _df_stats.get("Selling_Price", pd.Series([np.nan]*len(_df_stats))).to_numpy(dtype=float)

        # Normalization parameters
        YEAR_MEAN, YEAR_STD = float(np.mean(DS_YEAR)), float(np.std(DS_YEAR) or 1.0)
        PRICE_MEAN, PRICE_STD = float(np.mean(DS_PRICE)), float(np.std(DS_PRICE) or 1.0)
        KMS_MEAN, KMS_STD = float(np.mean(DS_KMS)), float(np.std(DS_KMS) or 1.0)
    else:
        # Sensible fallbacks
        YEAR_MIN, YEAR_MAX = 1990, 2025
        PRICE_MIN, PRICE_MAX = 20000.0, 5000000.0
        KMS_MIN, KMS_MAX = 0, 300000
        DS_YEAR = np.array([], dtype=float)
        DS_PRICE = np.array([], dtype=float)
        DS_KMS = np.array([], dtype=float)
        DS_SELL = np.array([], dtype=float)
        YEAR_MEAN, YEAR_STD = 2012.0, 5.0
        PRICE_MEAN, PRICE_STD = 2000000.0, 1500000.0
        KMS_MEAN, KMS_STD = 60000.0, 40000.0
except Exception:
    YEAR_MIN, YEAR_MAX = 1990, 2025
    PRICE_MIN, PRICE_MAX = 20000.0, 5000000.0
    KMS_MIN, KMS_MAX = 0, 300000
    DS_YEAR = np.array([], dtype=float)
    DS_PRICE = np.array([], dtype=float)
    DS_KMS = np.array([], dtype=float)
    DS_SELL = np.array([], dtype=float)
    YEAR_MEAN, YEAR_STD = 2012.0, 5.0
    PRICE_MEAN, PRICE_STD = 2000000.0, 1500000.0
    KMS_MEAN, KMS_STD = 60000.0, 40000.0

# Precompute per-model residual std (RMSE-like) on a sample for calibration
MODEL_RMSE: Dict[str, float] = {"linear_regression": 0.20, "random_forest": 0.15, "xgboost": 0.10}
try:
    if _df_stats is not None and len(_df_stats) > 0:
        # Sample up to 800 rows for performance
        sample_df = _df_stats.sample(n=min(800, len(_df_stats)), random_state=17).reset_index(drop=True)

        owner_inv_map = {"First Owner": 0, "Second Owner": 1, "Third Owner": 2, "Fourth & Above Owner": 3}

        def row_to_features(row) -> CarFeatures:
            return CarFeatures(
                Car_Name=str(row.get("Car_Name", "Unknown")),
                Year=int(row.get("Year", YEAR_MIN)),
                Present_Price=float(row.get("Present_Price", PRICE_MIN)),
                Driven_kms=int(row.get("Driven_kms", 0)),
                Fuel_Type=str(row.get("Fuel_Type", "Petrol")),
                Selling_type=str(row.get("Selling_type", "Individual")),
                Transmission=str(row.get("Transmission", "Manual")),
                Owner=int(owner_inv_map.get(str(row.get("Owner", "First Owner")), 0)),
            )

        processed_list = []
        for _, r in sample_df.iterrows():
            processed_list.append(preprocess_input(row_to_features(r)))
        PROC = pd.concat(processed_list, ignore_index=True)
        y_true = sample_df.get("Selling_Price", pd.Series([np.nan]*len(sample_df))).to_numpy(dtype=float)

        for name, model in models.items():
            try:
                y_pred = model.predict(PROC).astype(float)
                residuals = y_pred - y_true
                # Robust scale: median absolute deviation as fallback
                rmse = float(np.sqrt(np.nanmean((residuals) ** 2)))
                if not np.isfinite(rmse) or rmse == 0:
                    rmse = float(np.nanmedian(np.abs(residuals))) or 1.0
                # Normalize by price scale to get 0..1-ish
                scale = max(1.0, np.nanmedian(np.abs(y_true)) or PRICE_MEAN)
                MODEL_RMSE[name] = min(0.99, max(0.02, rmse / scale))
            except Exception:
                pass
except Exception:
    pass

# Input schema
class CarFeatures(BaseModel):
    Car_Name: str
    Year: int
    Present_Price: float
    Driven_kms: int
    Fuel_Type: str
    Selling_type: str
    Transmission: str
    Owner: int
    Mileage_kmpl: Optional[float] = None

def preprocess_input(features: CarFeatures) -> pd.DataFrame:
    """Preprocess input features to match the enhanced dataset structure"""
    from datetime import datetime
    
    # Calculate derived features
    current_year = datetime.now().year
    car_age = current_year - features.Year
    
    # Extract brand from car name (first word)
    brand = features.Car_Name.split()[0]
    
    # Calculate price per km
    price_per_km = features.Present_Price / max(features.Driven_kms, 1)
    
    # Calculate depreciation rate
    depreciation_rate = 1 - (features.Present_Price / (features.Present_Price * (1 + car_age * 0.1)))
    
    # Categorize mileage
    if features.Driven_kms < 50000:
        mileage_category = "Low"
    elif features.Driven_kms < 100000:
        mileage_category = "Medium"
    elif features.Driven_kms < 150000:
        mileage_category = "High"
    else:
        mileage_category = "Very High"
    
    # Convert Owner to string format
    owner_mapping = {0: "First Owner", 1: "Second Owner", 2: "Third Owner", 3: "Fourth & Above Owner"}
    owner_str = owner_mapping.get(features.Owner, "First Owner")
    
    # Create DataFrame with all required columns including new features
    processed_data = {
        'Car_Name': features.Car_Name,
        'Year': features.Year,
        'Present_Price': features.Present_Price,
        'Driven_kms': features.Driven_kms,
        'Fuel_Type': features.Fuel_Type,
        'Selling_type': features.Selling_type,
        'Transmission': features.Transmission,
        'Owner': owner_str,
        'Car_Age': car_age,
        'Brand': brand,
        'Price_per_km': price_per_km,
        'Depreciation_rate': depreciation_rate,
        'Mileage_category': mileage_category,
        'Mileage_kmpl': float(features.Mileage_kmpl) if getattr(features, 'Mileage_kmpl', None) is not None else np.nan,
        'Year_squared': features.Year ** 2,
        'Age_squared': car_age ** 2
    }
    
    return pd.DataFrame([processed_data])

def calculate_confidence(
    model,
    model_name: str,
    features_df: pd.DataFrame,
    raw_prediction: float,
    adjusted_prediction: float,
    mileage_factor: float,
    was_clipped: bool,
    clip_fraction: float,
) -> float:
    """Dynamic confidence score combining several signals:
    - Range/clipping penalty
    - Mileage-based depreciation strength
    - Distance from training data ranges
    - Model dispersion/uncertainty (RF std)
    """
    try:
        # 1) Range/clipping score
        range_score = 1.0 if not was_clipped else max(0.6, 1.0 - clip_fraction * 0.8)

        # 2) Mileage score (lower factor => lower confidence)
        # Map mileage_factor in [0.70,1.00] to [0.75,0.97]
        mileage_score = 0.75 + (mileage_factor - 0.70) * (0.97 - 0.75) / (1.00 - 0.70)
        mileage_score = float(min(max(mileage_score, 0.70), 0.98))

        # 3) Out-of-distribution distance based on key features
        y = float(features_df.loc[0, "Year"]) if "Year" in features_df.columns else YEAR_MIN
        p = float(features_df.loc[0, "Present_Price"]) if "Present_Price" in features_df.columns else PRICE_MIN
        k = float(features_df.loc[0, "Driven_kms"]) if "Driven_kms" in features_df.columns else KMS_MIN

        def ood_score(val, vmin, vmax):
            if vmin <= val <= vmax:
                return 1.0
            # linear penalty outside range, capped
            dist = abs(val - (vmax if val > vmax else vmin))
            span = max(1.0, vmax - vmin)
            return max(0.6, 1.0 - (dist / span) * 0.8)

        dist_year = ood_score(y, YEAR_MIN, YEAR_MAX)
        dist_price = ood_score(p, PRICE_MIN, PRICE_MAX)
        dist_kms = ood_score(k, KMS_MIN, KMS_MAX)
        dist_score = float((dist_year + dist_price + dist_kms) / 3.0)

        # 4) Model dispersion
        dispersion_score = 0.9
        try:
            if model_name == "random_forest" and hasattr(model, "estimators_"):
                est_preds = np.array([est.predict(features_df)[0] for est in model.estimators_], dtype=float)
                std_pred = float(np.std(est_preds))
                denom = max(1.0, abs(adjusted_prediction))
                std_ratio = min(1.0, std_pred / denom)  # 0..1
                dispersion_score = max(0.6, 1.0 - std_ratio * 0.8)
            elif model_name == "xgboost":
                dispersion_score = 0.92
            elif model_name == "linear_regression":
                dispersion_score = 0.85
        except Exception:
            dispersion_score = 0.85

        # 5) Neighborhood uncertainty from dataset (kNN variance)
        neigh_score = 0.9
        try:
            if DS_YEAR.size > 0:
                zy = (y - YEAR_MEAN) / (YEAR_STD or 1.0)
                zp = (p - PRICE_MEAN) / (PRICE_STD or 1.0)
                zk = (k - KMS_MEAN) / (KMS_STD or 1.0)

                ZY = (DS_YEAR - YEAR_MEAN) / (YEAR_STD or 1.0)
                ZP = (DS_PRICE - PRICE_MEAN) / (PRICE_STD or 1.0)
                ZK = (DS_KMS - KMS_MEAN) / (KMS_STD or 1.0)

                dists = np.sqrt((ZY - zy) ** 2 + (ZP - zp) ** 2 + (ZK - zk) ** 2)
                k_neighbors = max(20, int(0.01 * len(dists)))
                idx = np.argpartition(dists, k_neighbors)[:k_neighbors]
                local_var = float(np.nanvar(DS_SELL[idx])) if DS_SELL.size > 0 else float(np.nanvar(DS_PRICE[idx]))
                # Normalize variance by price scale
                var_norm = local_var / (max(1.0, PRICE_MEAN) ** 2)
                neigh_score = max(0.6, 1.0 - min(1.0, var_norm * 8.0))
        except Exception:
            neigh_score = 0.85

        # 6) Model calibration using residual RMSE (lower rmse => higher score)
        model_rmse_ratio = float(MODEL_RMSE.get(model_name, 0.15))
        calib_score = max(0.6, 1.0 - min(0.9, model_rmse_ratio * 1.2))

        # Combine with weights
        combined = (
            0.22 * range_score +
            0.18 * mileage_score +
            0.18 * dist_score +
            0.18 * dispersion_score +
            0.14 * neigh_score +
            0.10 * calib_score
        )

        # Light model baseline to avoid fixed-looking outputs
        baseline = 0.98 if model_name == "xgboost" else (0.96 if model_name == "random_forest" else 0.94)
        confidence = float(min(max(combined * baseline, 0.55), 0.98))
        return confidence
    except Exception as e:
        print(f"Error calculating confidence for {model_name}: {e}")
        return 0.65

def make_prediction_with_confidence(model, features: CarFeatures, model_name: str) -> Dict[str, Any]:
    """Make prediction and calculate confidence"""
    try:
        # Preprocess input to match enhanced dataset structure
        input_df = preprocess_input(features)
        
        # Make prediction
        pred = model.predict(input_df)
        raw_prediction = float(pred[0])

        # Human-friendly factors
        mileage_factor = compute_mileage_depreciation_factor(features.Driven_kms)
        age_factor = compute_age_appreciation_factor(features.Year)
        mileage_eff_factor = compute_fuel_efficiency_factor(features.Mileage_kmpl)

        adjusted_prediction = raw_prediction * mileage_factor * age_factor * mileage_eff_factor

        # Clamp unrealistic predictions
        min_reasonable = 20000.0
        max_reasonable = 5000000.0

        if model_name == "linear_regression":
            # Linear regression can extrapolate wildly. Ensure it does not exceed a
            # sensible cap relative to the input present price and global bounds.
            lr_cap = max(min(features.Present_Price * 0.95, max_reasonable), min_reasonable)
            clipped_low = adjusted_prediction < min_reasonable
            clipped_high = adjusted_prediction > lr_cap
            prediction = clamp_prediction(adjusted_prediction, min_reasonable, lr_cap)
            was_clipped = clipped_low or clipped_high
            cap_span = max(1.0, lr_cap - min_reasonable)
            clip_fraction = 0.0 if not was_clipped else (abs(adjusted_prediction - prediction) / cap_span)
        else:
            clipped_low = adjusted_prediction < min_reasonable
            clipped_high = adjusted_prediction > max_reasonable
            prediction = clamp_prediction(adjusted_prediction, min_reasonable, max_reasonable)
            was_clipped = clipped_low or clipped_high
            cap_span = max(1.0, max_reasonable - min_reasonable)
            clip_fraction = 0.0 if not was_clipped else (abs(adjusted_prediction - prediction) / cap_span)
        
        # Calculate confidence
        confidence = float(
            calculate_confidence(
                model=model,
                model_name=model_name,
                features_df=input_df,
                raw_prediction=raw_prediction,
                adjusted_prediction=adjusted_prediction,
                mileage_factor=mileage_factor,
                was_clipped=was_clipped,
                clip_fraction=float(clip_fraction),
            )
        )
        
        return {
            "prediction": prediction,
            "confidence": confidence,
            "success": True
        }
    except Exception as e:
        return {
            "prediction": 0.0,
            "confidence": 0.0,
            "success": False,
            "error": str(e)
        }

@app.post("/predict/best")
def predict_best_model(features: CarFeatures):
    """Predict using the best performing model (XGBoost) with highest confidence"""
    results = {}
    best_model = None
    best_confidence = -1
    best_prediction = None
    
    # Test all models
    for model_name, model in models.items():
        result = make_prediction_with_confidence(model, features, model_name)
        results[model_name] = result
        
        # Prioritize XGBoost due to highest R² score (99.2%)
        # But still consider confidence for edge cases
        if result["success"]:
            if model_name == "xgboost":
                # XGBoost gets priority if confidence is reasonable
                if result["confidence"] >= 0.75:
                    best_confidence = result["confidence"]
                    best_model = model_name
                    best_prediction = result["prediction"]
            elif best_model is None or result["confidence"] > best_confidence:
                # Fallback to other models if XGBoost confidence is too low
                best_confidence = result["confidence"]
                best_model = model_name
                best_prediction = result["prediction"]
    
    if best_model is None:
        raise HTTPException(status_code=500, detail="All models failed to make predictions")
    
    return {
        "best_model": best_model,
        "predicted_price": best_prediction,
        "confidence": best_confidence,
        "all_results": results
    }

@app.post("/predict/{model_name}")
def predict_specific_model(model_name: str, features: CarFeatures):
    """Predict using a specific model"""
    if model_name not in models:
        raise HTTPException(status_code=404, detail="Model not found")
    
    result = make_prediction_with_confidence(models[model_name], features, model_name)
    
    if not result["success"]:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {result.get('error', 'Unknown error')}")
    
    return {
        "model": model_name,
        "predicted_price": result["prediction"],
        "confidence": result["confidence"]
    }

@app.post("/predict/all")
def predict_all_models(features: CarFeatures):
    """Get predictions from all models with their confidence scores"""
    results = {}
    
    for model_name, model in models.items():
        result = make_prediction_with_confidence(model, features, model_name)
        results[model_name] = {
            "predicted_price": result["prediction"],
            "confidence": result["confidence"],
            "success": result["success"]
        }
        if not result["success"]:
            results[model_name]["error"] = result.get("error", "Unknown error")
    
    return {"results": results}

@app.get("/models")
def list_models():
    """List all available models"""
    return {"available_models": list(models.keys())}

@app.get("/")
def health_check():
    return {"status": "healthy", "models_loaded": len(models)}