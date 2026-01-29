"""
XGBoost Regressor for Clinical Deterioration Risk Score Prediction
Predicts continuous risk score (0-100) instead of binary classification.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error, 
    mean_absolute_error,
    r2_score
)
import json
import os


class ClinicalDeteriorationRegressor:
    """
    XGBoost regressor for continuous clinical deterioration risk prediction.
    
    Outputs a risk score from 0-100 representing deterioration probability.
    """
    
    def __init__(self, model_path=None):
        self.model = None
        self.feature_names = None
        self.model_path = model_path or "models/xgboost_regressor.json"
        self.feature_importance = None
    
    def train(
        self,
        X_train,
        y_train,
        X_val=None,
        y_val=None,
        feature_names=None
    ):
        """
        Train XGBoost regressor.
        
        Args:
            X_train: Training features (embeddings + clinical features)
            y_train: Training labels (continuous risk scores 0-100)
            X_val: Validation features
            y_val: Validation labels
            feature_names: List of feature names for explainability
        """
        self.feature_names = feature_names
        
        # XGBoost parameters optimized for regression
        params = {
            'objective': 'reg:squarederror',
            'eval_metric': ['rmse', 'mae'],
            'max_depth': 6,
            'learning_rate': 0.05,
            'n_estimators': 300,
            'min_child_weight': 3,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': 42,
            'n_jobs': -1
        }
        
        self.model = xgb.XGBRegressor(**params)
        
        # Prepare evaluation set
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
        
        # Train the model
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=True
        )
        
        # Extract feature importance
        self._compute_feature_importance()
        
        return self
    
    def _compute_feature_importance(self):
        """Compute and store feature importance"""
        if self.model is None:
            return
        
        importance = self.model.feature_importances_
        
        if self.feature_names is not None:
            self.feature_importance = dict(zip(self.feature_names, importance))
        else:
            self.feature_importance = {f'feature_{i}': v for i, v in enumerate(importance)}
        
        # Sort by importance
        self.feature_importance = dict(
            sorted(self.feature_importance.items(), key=lambda x: x[1], reverse=True)
        )
    
    def predict(self, X):
        """Predict continuous risk score (0-100)"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        predictions = self.model.predict(X)
        # Clip to valid range
        return np.clip(predictions, 0, 100)
    
    def get_risk_category(self, risk_score):
        """
        Map continuous risk score to category.
        
        Args:
            risk_score: Continuous value 0-100
            
        Returns:
            str: 'LOW', 'MODERATE', or 'HIGH'
        """
        if risk_score < 40:
            return 'LOW'
        elif risk_score < 70:
            return 'MODERATE'
        else:
            return 'HIGH'
    
    def get_top_features(self, n=10):
        """Get top N important features"""
        if self.feature_importance is None:
            return []
        return list(self.feature_importance.items())[:n]
    
    def evaluate(self, X_test, y_test):
        """
        Comprehensive evaluation of the regression model.
        
        Returns:
            dict: Evaluation metrics
        """
        predictions = self.predict(X_test)
        
        # Calculate regression metrics
        metrics = {
            'mse': mean_squared_error(y_test, predictions),
            'rmse': np.sqrt(mean_squared_error(y_test, predictions)),
            'mae': mean_absolute_error(y_test, predictions),
            'r2_score': r2_score(y_test, predictions),
            'mean_error': np.mean(predictions - y_test),
            'std_error': np.std(predictions - y_test)
        }
        
        # Calculate accuracy at different thresholds
        # Within 5 points accuracy
        within_5 = np.mean(np.abs(predictions - y_test) <= 5) * 100
        within_10 = np.mean(np.abs(predictions - y_test) <= 10) * 100
        within_15 = np.mean(np.abs(predictions - y_test) <= 15) * 100
        
        metrics['accuracy_within_5'] = within_5
        metrics['accuracy_within_10'] = within_10
        metrics['accuracy_within_15'] = within_15
        
        # Category accuracy (if we convert to categories)
        pred_categories = [self.get_risk_category(p) for p in predictions]
        true_categories = [self.get_risk_category(t) for t in y_test]
        metrics['category_accuracy'] = np.mean([p == t for p, t in zip(pred_categories, true_categories)]) * 100
        
        return metrics
    
    def save(self, path=None):
        """Save model to file"""
        path = path or self.model_path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # Save XGBoost model
        self.model.save_model(path)
        
        # Save feature names and importance
        meta_path = path.replace('.json', '_meta.json')
        
        feature_imp_native = None
        if self.feature_importance is not None:
            feature_imp_native = {k: float(v) for k, v in self.feature_importance.items()}
        
        meta = {
            'feature_names': self.feature_names,
            'feature_importance': feature_imp_native,
            'model_type': 'regression'
        }
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
        
        print(f"✅ Model saved to: {path}")
        print(f"✅ Metadata saved to: {meta_path}")
    
    def load(self, path=None):
        """Load model from file"""
        path = path or self.model_path
        
        self.model = xgb.XGBRegressor()
        self.model.load_model(path)
        
        # Load metadata
        meta_path = path.replace('.json', '_meta.json')
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            self.feature_names = meta.get('feature_names')
            self.feature_importance = meta.get('feature_importance')
        
        print(f"✅ Model loaded from: {path}")
        return self


def calculate_continuous_risk_score(vitals_dict):
    """
    Calculate continuous risk score (0-100) based on vital signs.
    
    This creates a more nuanced target variable for regression.
    """
    score = 0
    
    # Heart rate contribution (0-20 points)
    hr = vitals_dict.get('heart_rate', 80)
    if hr < 60:
        score += min(10, (60 - hr) / 2)
    elif hr > 100:
        score += min(20, (hr - 100) / 3)
    
    # Blood pressure contribution (0-25 points)
    sbp = vitals_dict.get('systolic_bp', 110)
    if sbp < 90:
        score += min(25, (90 - sbp) / 2)
    elif sbp > 140:
        score += min(15, (sbp - 140) / 3)
    
    # Respiratory rate contribution (0-20 points)
    rr = vitals_dict.get('respiratory_rate', 16)
    if rr < 12:
        score += min(10, (12 - rr) * 2)
    elif rr > 20:
        score += min(20, (rr - 20) * 2)
    
    # SpO2 contribution (0-25 points)
    spo2 = vitals_dict.get('spo2', 98)
    if spo2 < 95:
        score += min(25, (95 - spo2) * 3)
    
    # Temperature contribution (0-10 points)
    temp = vitals_dict.get('temperature', 36.8)
    if temp < 36:
        score += min(5, (36 - temp) * 3)
    elif temp > 38:
        score += min(10, (temp - 38) * 5)
    
    return min(100, max(0, score))


if __name__ == "__main__":
    print("🧪 XGBoost Regressor Test")
    print("=" * 50)
    
    # Generate synthetic test data
    np.random.seed(42)
    n_samples = 500
    n_features = 77
    
    X = np.random.randn(n_samples, n_features)
    
    # Create continuous target (risk score 0-100)
    y = 50 + 10 * X[:, 0] + 5 * X[:, 1] + 3 * X[:, 2]
    y = np.clip(y + np.random.randn(n_samples) * 5, 0, 100)
    
    # Feature names
    embed_names = [f'embed_{i}' for i in range(32)]
    clinical_names = [f'clinical_{i}' for i in range(45)]
    feature_names = embed_names + clinical_names
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    print(f"\n📊 Data:")
    print(f"   Train: {len(X_train)} samples")
    print(f"   Val: {len(X_val)} samples")
    print(f"   Features: {n_features}")
    print(f"   Target range: [{y.min():.1f}, {y.max():.1f}]")
    
    # Train regressor
    reg = ClinicalDeteriorationRegressor()
    reg.train(X_train, y_train, X_val, y_val, feature_names=feature_names)
    
    # Evaluate
    metrics = reg.evaluate(X_val, y_val)
    
    print(f"\n📈 Evaluation:")
    print(f"   RMSE: {metrics['rmse']:.2f}")
    print(f"   MAE: {metrics['mae']:.2f}")
    print(f"   R² Score: {metrics['r2_score']:.3f}")
    print(f"   Accuracy within ±5: {metrics['accuracy_within_5']:.1f}%")
    print(f"   Accuracy within ±10: {metrics['accuracy_within_10']:.1f}%")
    print(f"   Category Accuracy: {metrics['category_accuracy']:.1f}%")
    
    print(f"\n🎯 Top 10 Important Features:")
    for name, importance in reg.get_top_features(10):
        print(f"   {name}: {importance:.4f}")
    
    # Save model
    reg.save("models/xgboost_regressor.json")
