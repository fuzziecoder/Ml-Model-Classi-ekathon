"""
Inference API for Clinical Deterioration Risk Prediction - REGRESSION Model
Provides continuous risk score predictions with explanations.
"""

import numpy as np
import pandas as pd
import torch
import os

from feature_engineering import extract_window_features, get_feature_names
from patchtst_encoder import create_encoder, normalize_vitals
from xgboost_regressor import ClinicalDeteriorationRegressor


# Global model cache
_encoder = None
_regressor = None
_feature_names = None


def load_models():
    """Load trained models (cached for performance)"""
    global _encoder, _regressor, _feature_names
    
    if _encoder is None:
        # Check for regression model first, fall back to classification
        encoder_path = 'models/patchtst_encoder_regression.pt'
        if not os.path.exists(encoder_path):
            encoder_path = 'models/patchtst_encoder.pt'
        
        _encoder = create_encoder()
        _encoder.load_state_dict(torch.load(encoder_path))
        _encoder.eval()
        print(f"✅ Loaded PatchTST encoder from {encoder_path}")
    
    if _regressor is None:
        regressor_path = 'models/xgboost_regressor.json'
        if os.path.exists(regressor_path):
            _regressor = ClinicalDeteriorationRegressor()
            _regressor.load(regressor_path)
        else:
            raise FileNotFoundError("Regression model not found. Run train_regression.py first.")
    
    if _feature_names is None:
        import json
        schema_path = 'models/feature_schema_regression.json'
        if not os.path.exists(schema_path):
            schema_path = 'models/feature_schema.json'
        
        if os.path.exists(schema_path):
            with open(schema_path, 'r') as f:
                schema = json.load(f)
            _feature_names = schema.get('feature_names', get_feature_names())
    
    return _encoder, _regressor, _feature_names


def predict_risk_score(vitals_df):
    """
    Predict continuous risk score (0-100) from 6-hour vital signs.
    
    Args:
        vitals_df: DataFrame with 6 rows of vital signs
                   Columns: heart_rate, systolic_bp, diastolic_bp,
                           respiratory_rate, spo2, temperature
    
    Returns:
        dict: {
            'risk_score': float (0-100),
            'risk_category': str,
            'explanation': str,
            'clinical_scores': dict,
            'top_risk_factors': list,
            'vital_trends': dict
        }
    """
    encoder, regressor, feature_names = load_models()
    
    # Validate input
    required_cols = ['heart_rate', 'systolic_bp', 'diastolic_bp', 
                     'respiratory_rate', 'spo2', 'temperature']
    
    for col in required_cols:
        if col not in vitals_df.columns:
            raise ValueError(f"Missing required column: {col}")
    
    if len(vitals_df) < 6:
        raise ValueError(f"Need at least 6 hours of data, got {len(vitals_df)}")
    
    # Use last 6 hours
    window_df = vitals_df.tail(6).copy()
    
    # Normalize vitals and get embedding
    vitals_array = window_df[required_cols].values
    normalized = normalize_vitals(vitals_array)
    
    with torch.no_grad():
        tensor = torch.tensor(normalized, dtype=torch.float32).unsqueeze(0)
        embedding = encoder(tensor).numpy().flatten()
    
    # Extract clinical features
    features = extract_window_features(window_df)
    
    # Combine features
    clinical_names = get_feature_names()
    clinical_vec = [features.get(name, 0) for name in clinical_names]
    
    X = np.concatenate([embedding, clinical_vec]).reshape(1, -1)
    
    # Predict risk score
    risk_score = regressor.predict(X)[0]
    
    # Get risk category
    risk_category = regressor.get_risk_category(risk_score)
    
    # Calculate vital trends
    latest = window_df.iloc[-1]
    first = window_df.iloc[0]
    
    vital_trends = {
        'heart_rate': {
            'current': float(latest['heart_rate']),
            'change': float(latest['heart_rate'] - first['heart_rate']),
            'trend': 'rising' if latest['heart_rate'] > first['heart_rate'] else 'falling'
        },
        'systolic_bp': {
            'current': float(latest['systolic_bp']),
            'change': float(latest['systolic_bp'] - first['systolic_bp']),
            'trend': 'rising' if latest['systolic_bp'] > first['systolic_bp'] else 'falling'
        },
        'spo2': {
            'current': float(latest['spo2']),
            'change': float(latest['spo2'] - first['spo2']),
            'trend': 'rising' if latest['spo2'] > first['spo2'] else 'falling'
        },
        'respiratory_rate': {
            'current': float(latest['respiratory_rate']),
            'change': float(latest['respiratory_rate'] - first['respiratory_rate']),
            'trend': 'rising' if latest['respiratory_rate'] > first['respiratory_rate'] else 'falling'
        },
        'temperature': {
            'current': float(latest['temperature']),
            'change': float(latest['temperature'] - first['temperature']),
            'trend': 'rising' if latest['temperature'] > first['temperature'] else 'falling'
        }
    }
    
    # Clinical scores
    clinical_scores = {
        'qSOFA': features.get('qsofa_score', 0),
        'SIRS': features.get('sirs_score', 0),
        'Shock_Index': round(features.get('shock_index', 0), 2)
    }
    
    # Generate explanation
    explanation = generate_explanation(risk_score, risk_category, vital_trends, clinical_scores, features)
    
    # Get top risk factors from feature importance
    top_factors = get_top_risk_factors(regressor, features, embedding)
    
    return {
        'risk_score': round(risk_score, 1),
        'risk_category': risk_category,
        'explanation': explanation,
        'clinical_scores': clinical_scores,
        'top_risk_factors': top_factors,
        'vital_trends': vital_trends
    }


def generate_explanation(risk_score, category, trends, clinical_scores, features):
    """Generate human-readable explanation"""
    
    explanations = []
    
    # Risk level context
    if category == 'HIGH':
        explanations.append(f"⚠️ HIGH RISK ({risk_score:.0f}/100): Patient showing significant deterioration indicators.")
    elif category == 'MODERATE':
        explanations.append(f"⚡ MODERATE RISK ({risk_score:.0f}/100): Some concerning trends detected.")
    else:
        explanations.append(f"✅ LOW RISK ({risk_score:.0f}/100): Vitals within acceptable ranges.")
    
    # Vital sign concerns
    concerns = []
    
    if trends['heart_rate']['current'] > 100:
        concerns.append(f"Tachycardia (HR: {trends['heart_rate']['current']:.0f} bpm)")
    if trends['systolic_bp']['current'] < 90:
        concerns.append(f"Hypotension (SBP: {trends['systolic_bp']['current']:.0f} mmHg)")
    if trends['spo2']['current'] < 95:
        concerns.append(f"Low oxygen saturation (SpO2: {trends['spo2']['current']:.0f}%)")
    if trends['respiratory_rate']['current'] > 22:
        concerns.append(f"Tachypnea (RR: {trends['respiratory_rate']['current']:.0f}/min)")
    if trends['temperature']['current'] > 38:
        concerns.append(f"Fever (Temp: {trends['temperature']['current']:.1f}°C)")
    
    if concerns:
        explanations.append("Current concerns: " + ", ".join(concerns))
    
    # Trend concerns
    trend_concerns = []
    if trends['heart_rate']['change'] > 20:
        trend_concerns.append(f"HR rising (+{trends['heart_rate']['change']:.0f})")
    if trends['systolic_bp']['change'] < -15:
        trend_concerns.append(f"BP dropping ({trends['systolic_bp']['change']:.0f})")
    if trends['spo2']['change'] < -3:
        trend_concerns.append(f"SpO2 declining ({trends['spo2']['change']:.0f})")
    
    if trend_concerns:
        explanations.append("Trending concerns: " + ", ".join(trend_concerns))
    
    # Clinical scores
    score_concerns = []
    if clinical_scores['qSOFA'] >= 2:
        score_concerns.append(f"qSOFA ≥2 ({clinical_scores['qSOFA']})")
    if clinical_scores['SIRS'] >= 2:
        score_concerns.append(f"SIRS criteria met ({clinical_scores['SIRS']})")
    if clinical_scores['Shock_Index'] > 1.0:
        score_concerns.append(f"Elevated Shock Index ({clinical_scores['Shock_Index']:.2f})")
    
    if score_concerns:
        explanations.append("Clinical scores: " + ", ".join(score_concerns))
    
    return " ".join(explanations)


def get_top_risk_factors(regressor, features, embedding):
    """Get top contributing risk factors"""
    
    if regressor.feature_importance is None:
        return []
    
    top_factors = []
    
    # Get top important features
    for name, importance in list(regressor.feature_importance.items())[:5]:
        if importance > 0.02:  # Only significant features
            if name.startswith('embed_'):
                top_factors.append({
                    'factor': 'Temporal pattern',
                    'importance': round(importance * 100, 1)
                })
            else:
                value = features.get(name, 0)
                top_factors.append({
                    'factor': name.replace('_', ' ').title(),
                    'value': round(value, 2) if isinstance(value, float) else value,
                    'importance': round(importance * 100, 1)
                })
    
    return top_factors


def format_prediction_report(result):
    """Format prediction result as a readable report"""
    
    report = []
    report.append("=" * 60)
    report.append("🏥 CLINICAL DETERIORATION RISK ASSESSMENT")
    report.append("=" * 60)
    
    # Risk summary
    icon = {'LOW': '🟢', 'MODERATE': '🟡', 'HIGH': '🔴'}[result['risk_category']]
    report.append(f"\n{icon} RISK SCORE: {result['risk_score']}/100 ({result['risk_category']})")
    
    # Explanation
    report.append(f"\n📋 Assessment: {result['explanation']}")
    
    # Clinical scores
    report.append(f"\n📊 Clinical Scores:")
    for score, value in result['clinical_scores'].items():
        report.append(f"   • {score}: {value}")
    
    # Vital trends
    report.append(f"\n📈 Vital Sign Trends (6-hour window):")
    for vital, data in result['vital_trends'].items():
        trend_icon = '↗️' if data['trend'] == 'rising' else '↘️'
        report.append(f"   • {vital.replace('_', ' ').title()}: {data['current']:.1f} ({trend_icon} {data['change']:+.1f})")
    
    # Top risk factors
    if result['top_risk_factors']:
        report.append(f"\n🎯 Top Risk Factors:")
        for factor in result['top_risk_factors']:
            if 'value' in factor:
                report.append(f"   • {factor['factor']}: {factor['value']} (importance: {factor['importance']}%)")
            else:
                report.append(f"   • {factor['factor']} (importance: {factor['importance']}%)")
    
    report.append("\n" + "=" * 60)
    
    return "\n".join(report)


if __name__ == "__main__":
    # Test with sample data
    print("🧪 Testing Regression Inference API")
    print("=" * 50)
    
    # Deteriorating patient example
    deteriorating = pd.DataFrame({
        'heart_rate': [85, 95, 105, 115, 125, 135],
        'systolic_bp': [110, 102, 95, 88, 82, 78],
        'diastolic_bp': [72, 68, 62, 55, 50, 45],
        'respiratory_rate': [18, 20, 22, 25, 28, 32],
        'spo2': [97, 95, 93, 91, 89, 87],
        'temperature': [37.2, 37.8, 38.4, 39.0, 39.4, 39.8]
    })
    
    print("\n📊 Deteriorating Patient:")
    try:
        result = predict_risk_score(deteriorating)
        print(format_prediction_report(result))
    except FileNotFoundError as e:
        print(f"   ⚠️ {e}")
        print("   Run 'python train_regression.py' first!")
    
    # Stable patient example
    stable = pd.DataFrame({
        'heart_rate': [72, 74, 73, 75, 74, 73],
        'systolic_bp': [118, 120, 119, 121, 120, 119],
        'diastolic_bp': [78, 79, 78, 80, 79, 78],
        'respiratory_rate': [14, 15, 14, 15, 14, 15],
        'spo2': [98, 98, 99, 98, 99, 98],
        'temperature': [36.6, 36.7, 36.6, 36.7, 36.6, 36.7]
    })
    
    print("\n📊 Stable Patient:")
    try:
        result = predict_risk_score(stable)
        print(format_prediction_report(result))
    except FileNotFoundError as e:
        print(f"   ⚠️ {e}")
