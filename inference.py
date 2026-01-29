"""
Inference Module for Clinical Deterioration Prediction
Provides the main predict_deterioration_risk function with explainability.
"""

import os
import json
import numpy as np
import pandas as pd
import torch

from feature_engineering import (
    extract_window_features, 
    generate_explanation, 
    get_feature_names,
    VITAL_COLUMNS
)
from patchtst_encoder import PatchTSTEncoder, create_encoder, normalize_vitals
from xgboost_classifier import ClinicalDeteriorationClassifier


class DeteriorationPredictor:
    """
    Main inference class for clinical deterioration risk prediction.
    
    Usage:
        predictor = DeteriorationPredictor()
        predictor.load_models()
        result = predictor.predict(vitals_6hr)
    """
    
    def __init__(self, models_dir="models"):
        self.models_dir = models_dir
        self.encoder = None
        self.classifier = None
        self.feature_schema = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    def load_models(self):
        """Load trained PatchTST encoder and XGBoost classifier"""
        
        # Load encoder
        encoder_path = os.path.join(self.models_dir, "patchtst_encoder.pt")
        if os.path.exists(encoder_path):
            self.encoder = create_encoder()
            self.encoder.load_state_dict(torch.load(encoder_path, map_location=self.device))
            self.encoder.eval()
            self.encoder = self.encoder.to(self.device)
            print(f"✅ Loaded PatchTST encoder from {encoder_path}")
        else:
            raise FileNotFoundError(f"Encoder not found at {encoder_path}")
        
        # Load classifier
        classifier_path = os.path.join(self.models_dir, "xgboost_model.json")
        if os.path.exists(classifier_path):
            self.classifier = ClinicalDeteriorationClassifier()
            self.classifier.load(classifier_path)
            print(f"✅ Loaded XGBoost classifier from {classifier_path}")
        else:
            raise FileNotFoundError(f"Classifier not found at {classifier_path}")
        
        # Load feature schema
        schema_path = os.path.join(self.models_dir, "feature_schema.json")
        if os.path.exists(schema_path):
            with open(schema_path, 'r') as f:
                self.feature_schema = json.load(f)
            print(f"✅ Loaded feature schema from {schema_path}")
    
    def _prepare_vitals(self, vitals_df):
        """Prepare and validate input vitals DataFrame"""
        required_cols = ['heart_rate', 'systolic_bp', 'diastolic_bp', 
                        'respiratory_rate', 'spo2', 'temperature']
        
        # Check required columns
        for col in required_cols:
            if col not in vitals_df.columns:
                raise ValueError(f"Missing required column: {col}")
        
        # Ensure we have 6 hours of data
        if len(vitals_df) < 6:
            raise ValueError(f"Need at least 6 hours of data, got {len(vitals_df)}")
        
        # Take last 6 hours
        return vitals_df[required_cols].tail(6).reset_index(drop=True)
    
    def _get_embedding(self, vitals_df):
        """Get PatchTST embedding from vitals"""
        vitals_array = vitals_df.values
        normalized = normalize_vitals(vitals_array)
        
        tensor = torch.tensor(normalized, dtype=torch.float32)
        tensor = tensor.unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            embedding = self.encoder(tensor)
        
        return embedding.cpu().numpy().flatten()
    
    def _prepare_features(self, embedding, clinical_features):
        """Combine embedding with clinical features"""
        clinical_names = get_feature_names()
        clinical_vector = [clinical_features.get(name, 0) for name in clinical_names]
        
        return np.concatenate([embedding, clinical_vector])
    
    def predict(self, vitals_df):
        """
        Predict deterioration risk from vital signs.
        
        Args:
            vitals_df: DataFrame with 6 hours of vital signs
                      Columns: heart_rate, systolic_bp, diastolic_bp,
                              respiratory_rate, spo2, temperature
        
        Returns:
            dict: {
                'risk_percentage': float (0-100),
                'risk_category': str ('LOW', 'MODERATE', 'HIGH'),
                'explanation': str (human-readable explanation),
                'clinical_scores': dict (qSOFA, SIRS, Shock Index),
                'top_risk_factors': list (top contributing factors)
            }
        """
        if self.encoder is None or self.classifier is None:
            raise RuntimeError("Models not loaded. Call load_models() first.")
        
        # Prepare vitals
        vitals = self._prepare_vitals(vitals_df)
        
        # Get embedding
        embedding = self._get_embedding(vitals)
        
        # Extract clinical features
        clinical_features = extract_window_features(vitals)
        
        # Prepare feature vector
        X = self._prepare_features(embedding, clinical_features).reshape(1, -1)
        
        # Get prediction
        probability = self.classifier.predict_proba(X)[0]
        risk_percentage = round(probability * 100, 1)
        risk_category = self.classifier.get_risk_category(probability)
        
        # Generate explanation
        explanation = generate_explanation(clinical_features)
        
        # Get clinical scores
        clinical_scores = {
            'qSOFA': clinical_features.get('qsofa_score', 0),
            'SIRS': clinical_features.get('sirs_score', 0),
            'Shock_Index': round(clinical_features.get('shock_index', 0), 2)
        }
        
        # Identify top risk factors from feature importance
        top_factors = self._identify_risk_factors(clinical_features, X[0])
        
        return {
            'risk_percentage': risk_percentage,
            'risk_category': risk_category,
            'explanation': explanation,
            'clinical_scores': clinical_scores,
            'top_risk_factors': top_factors
        }
    
    def _identify_risk_factors(self, clinical_features, feature_vector, top_n=5):
        """Identify top risk factors based on feature importance and values"""
        risk_factors = []
        
        # Check clinical scores
        if clinical_features.get('qsofa_score', 0) >= 2:
            risk_factors.append({
                'factor': 'qSOFA Score',
                'value': clinical_features['qsofa_score'],
                'concern': 'Elevated (sepsis risk indicator)'
            })
        
        if clinical_features.get('sirs_score', 0) >= 2:
            risk_factors.append({
                'factor': 'SIRS Score',
                'value': clinical_features['sirs_score'],
                'concern': 'Systemic inflammatory response'
            })
        
        if clinical_features.get('shock_index', 0) > 1.0:
            risk_factors.append({
                'factor': 'Shock Index',
                'value': round(clinical_features['shock_index'], 2),
                'concern': 'Hemodynamic instability'
            })
        
        # Check vital trends
        vital_names = {
            'heart_rate': 'Heart Rate',
            'systolic_bp': 'Systolic BP',
            'diastolic_bp': 'Diastolic BP',
            'respiratory_rate': 'Respiratory Rate',
            'spo2': 'SpO2',
            'temperature': 'Temperature'
        }
        
        for vital, name in vital_names.items():
            pct = clinical_features.get(f'{vital}_pct_change', 0)
            if abs(pct) > 15:
                direction = 'increasing' if pct > 0 else 'decreasing'
                risk_factors.append({
                    'factor': f'{name} Trend',
                    'value': f'{pct:+.1f}%',
                    'concern': f'Rapidly {direction}'
                })
        
        return risk_factors[:top_n]


def predict_deterioration_risk(vitals_6hr, models_dir="models"):
    """
    Main inference function for clinical deterioration risk prediction.
    
    This is the primary API for the prediction system.
    
    Args:
        vitals_6hr: pd.DataFrame with 6 hours of vital signs
                   Required columns: heart_rate, systolic_bp, diastolic_bp,
                                    respiratory_rate, spo2, temperature
        models_dir: Path to saved models directory
    
    Returns:
        dict: {
            'risk_percentage': float (0-100),
            'risk_category': str ('LOW', 'MODERATE', 'HIGH'),
            'explanation': str (human-readable),
            'clinical_scores': dict,
            'top_risk_factors': list
        }
    
    Example:
        >>> vitals = pd.DataFrame({
        ...     'heart_rate': [75, 80, 88, 95, 105, 115],
        ...     'systolic_bp': [115, 112, 108, 100, 95, 90],
        ...     'diastolic_bp': [75, 72, 70, 65, 60, 55],
        ...     'respiratory_rate': [16, 18, 20, 22, 24, 26],
        ...     'spo2': [98, 97, 96, 94, 93, 91],
        ...     'temperature': [36.8, 37.0, 37.5, 38.0, 38.5, 39.0]
        ... })
        >>> result = predict_deterioration_risk(vitals)
        >>> print(f"Risk: {result['risk_percentage']}% - {result['risk_category']}")
        Risk: 78.3% - HIGH
    """
    predictor = DeteriorationPredictor(models_dir)
    predictor.load_models()
    return predictor.predict(vitals_6hr)


def format_prediction_report(result):
    """Format prediction result as a clinical report"""
    
    report = []
    report.append("=" * 60)
    report.append("🏥 CLINICAL DETERIORATION RISK ASSESSMENT")
    report.append("=" * 60)
    
    # Risk level with visual indicator
    risk_emoji = {'LOW': '🟢', 'MODERATE': '🟡', 'HIGH': '🔴'}
    emoji = risk_emoji.get(result['risk_category'], '⚪')
    
    report.append(f"\n{emoji} Risk Level: {result['risk_category']}")
    report.append(f"   Risk Score: {result['risk_percentage']}%")
    
    # Clinical scores
    report.append("\n📊 Clinical Scores:")
    scores = result['clinical_scores']
    report.append(f"   • qSOFA: {scores['qSOFA']}/3")
    report.append(f"   • SIRS: {scores['SIRS']}/3")
    report.append(f"   • Shock Index: {scores['Shock_Index']}")
    
    # Explanation
    report.append("\n📝 Assessment:")
    for line in result['explanation'].split('\n'):
        report.append(f"   {line}")
    
    # Risk factors
    if result['top_risk_factors']:
        report.append("\n⚠️ Key Risk Factors:")
        for factor in result['top_risk_factors']:
            report.append(f"   • {factor['factor']}: {factor['value']} - {factor['concern']}")
    
    # Disclaimer
    report.append("\n" + "-" * 60)
    report.append("⚕️ DISCLAIMER: This is a risk prioritization tool, NOT a diagnosis.")
    report.append("   Clinical judgment should always be applied.")
    report.append("=" * 60)
    
    return "\n".join(report)


if __name__ == "__main__":
    print("🧪 Testing Inference Module")
    print("=" * 50)
    
    # Check if models exist
    if not os.path.exists("models/patchtst_encoder.pt"):
        print("⚠️ Models not found. Run train_pipeline.py first.")
        print("\nCreating test with mock models...")
        
        # Create mock prediction for demo
        mock_result = {
            'risk_percentage': 73.5,
            'risk_category': 'HIGH',
            'explanation': "⚠️ qSOFA score = 2 (elevated, suggests sepsis risk)\n⚠️ Shock Index = 1.18 (elevated, hemodynamic instability)\n↑ Heart Rate: +53.3% change in window\n↓ Systolic BP: -21.7% change in window\n↑ Respiratory Rate: +62.5% change in window",
            'clinical_scores': {'qSOFA': 2, 'SIRS': 3, 'Shock_Index': 1.18},
            'top_risk_factors': [
                {'factor': 'qSOFA Score', 'value': 2, 'concern': 'Elevated (sepsis risk indicator)'},
                {'factor': 'SIRS Score', 'value': 3, 'concern': 'Systemic inflammatory response'},
                {'factor': 'Shock Index', 'value': 1.18, 'concern': 'Hemodynamic instability'}
            ]
        }
        
        print("\n📋 Sample Output (mock):")
        print(format_prediction_report(mock_result))
    else:
        # Real prediction
        sample_vitals = pd.DataFrame({
            'heart_rate': [75, 80, 88, 95, 105, 115],
            'systolic_bp': [115, 112, 108, 100, 95, 90],
            'diastolic_bp': [75, 72, 70, 65, 60, 55],
            'respiratory_rate': [16, 18, 20, 22, 24, 26],
            'spo2': [98, 97, 96, 94, 93, 91],
            'temperature': [36.8, 37.0, 37.5, 38.0, 38.5, 39.0]
        })
        
        result = predict_deterioration_risk(sample_vitals)
        print("\n📋 Prediction Result:")
        print(format_prediction_report(result))
