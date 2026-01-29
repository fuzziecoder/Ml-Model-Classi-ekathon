"""
XGBoost Classifier for Clinical Deterioration Prediction
Combines PatchTST embeddings with clinical features for final classification.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    roc_auc_score,
    precision_recall_curve,
    f1_score
)
import json
import os


class ClinicalDeteriorationClassifier:
    """
    XGBoost classifier for clinical deterioration risk prediction.
    
    Optimized for:
    - High recall (catching deteriorating patients)
    - Feature importance for explainability
    - Stable probability outputs
    """
    
    def __init__(self, model_path=None):
        self.model = None
        self.feature_names = None
        self.model_path = model_path or "models/xgboost_model.json"
        self.feature_importance = None
    
    def train(
        self,
        X_train,
        y_train,
        X_val=None,
        y_val=None,
        feature_names=None,
        scale_pos_weight=None
    ):
        """
        Train XGBoost classifier.
        
        Args:
            X_train: Training features (embeddings + clinical features)
            y_train: Training labels (0/1)
            X_val: Validation features
            y_val: Validation labels
            feature_names: List of feature names for explainability
            scale_pos_weight: Weight for positive class (for imbalanced data)
        """
        self.feature_names = feature_names
        
        # Calculate positive class weight if not provided
        if scale_pos_weight is None:
            n_neg = np.sum(y_train == 0)
            n_pos = np.sum(y_train == 1)
            scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
        
        # XGBoost parameters optimized for healthcare
        params = {
            'objective': 'binary:logistic',
            'eval_metric': ['logloss', 'auc', 'aucpr'],
            'max_depth': 5,                    # Prevent overfitting
            'learning_rate': 0.1,
            'n_estimators': 200,
            'min_child_weight': 3,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,                  # L1 regularization
            'reg_lambda': 1.0,                 # L2 regularization
            'scale_pos_weight': scale_pos_weight,
            'random_state': 42,
            'n_jobs': -1
        }
        
        self.model = xgb.XGBClassifier(**params)
        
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
    
    def predict_proba(self, X):
        """Predict probability of deterioration"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        return self.model.predict_proba(X)[:, 1]
    
    def predict(self, X, threshold=0.5):
        """Predict binary labels"""
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)
    
    def get_risk_category(self, probability):
        """
        Map probability to risk category.
        
        Returns:
            str: 'LOW', 'MODERATE', or 'HIGH'
        """
        if probability < 0.4:
            return 'LOW'
        elif probability < 0.7:
            return 'MODERATE'
        else:
            return 'HIGH'
    
    def get_top_features(self, n=10):
        """Get top N important features"""
        if self.feature_importance is None:
            return []
        return list(self.feature_importance.items())[:n]
    
    def evaluate(self, X_test, y_test, threshold=0.5):
        """
        Comprehensive evaluation of the model.
        
        Returns:
            dict: Evaluation metrics
        """
        proba = self.predict_proba(X_test)
        preds = (proba >= threshold).astype(int)
        
        # Calculate metrics
        metrics = {
            'accuracy': np.mean(preds == y_test),
            'auc_roc': roc_auc_score(y_test, proba) if len(np.unique(y_test)) > 1 else 0,
            'f1_score': f1_score(y_test, preds),
        }
        
        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0  # Recall
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['precision'] = tp / (tp + fp) if (tp + fp) > 0 else 0
        metrics['npv'] = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative predictive value
        
        # Confusion matrix values
        metrics['true_positives'] = int(tp)
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)
        
        return metrics
    
    def save(self, path=None):
        """Save model to file"""
        path = path or self.model_path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # Save XGBoost model
        self.model.save_model(path)
        
        # Save feature names and importance (convert numpy types to Python native)
        meta_path = path.replace('.json', '_meta.json')
        
        # Convert feature importance values to native Python floats
        feature_imp_native = None
        if self.feature_importance is not None:
            feature_imp_native = {k: float(v) for k, v in self.feature_importance.items()}
        
        meta = {
            'feature_names': self.feature_names,
            'feature_importance': feature_imp_native
        }
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
        
        print(f"✅ Model saved to: {path}")
        print(f"✅ Metadata saved to: {meta_path}")
    
    def load(self, path=None):
        """Load model from file"""
        path = path or self.model_path
        
        self.model = xgb.XGBClassifier()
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


def patient_wise_split(df, patient_col='patient_id', test_size=0.3, random_state=42):
    """
    Split data by patient to prevent data leakage.
    
    Args:
        df: DataFrame with patient data
        patient_col: Column name for patient ID
        test_size: Fraction of patients for validation
        random_state: Random seed
    
    Returns:
        train_df, val_df
    """
    patients = df[patient_col].unique()
    train_patients, val_patients = train_test_split(
        patients, test_size=test_size, random_state=random_state
    )
    
    train_df = df[df[patient_col].isin(train_patients)]
    val_df = df[df[patient_col].isin(val_patients)]
    
    return train_df, val_df


if __name__ == "__main__":
    print("🧪 XGBoost Classifier Test")
    print("=" * 50)
    
    # Generate synthetic test data
    np.random.seed(42)
    n_samples = 500
    n_features = 47  # 32 embeddings + 15 clinical features
    
    # Simulate features
    X = np.random.randn(n_samples, n_features)
    
    # Create somewhat separable classes
    y = ((X[:, 0] + X[:, 1] + X[:, 2]) > 0.5).astype(int)
    y = np.where(np.random.rand(n_samples) < 0.1, 1 - y, y)  # Add noise
    
    # Feature names
    embed_names = [f'embed_{i}' for i in range(32)]
    clinical_names = [
        'qsofa_score', 'sirs_score', 'shock_index',
        'hr_pct_change', 'sbp_pct_change', 'rr_pct_change',
        'hr_slope', 'sbp_slope', 'rr_slope',
        'hr_variance', 'sbp_variance', 'spo2_variance',
        'hr_zscore', 'sbp_zscore', 'temp_zscore'
    ]
    feature_names = embed_names + clinical_names
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    print(f"\n📊 Data:")
    print(f"   Train: {len(X_train)} samples")
    print(f"   Val: {len(X_val)} samples")
    print(f"   Features: {n_features}")
    print(f"   Positive rate: {np.mean(y):.1%}")
    
    # Train classifier
    clf = ClinicalDeteriorationClassifier()
    clf.train(X_train, y_train, X_val, y_val, feature_names=feature_names)
    
    # Evaluate
    metrics = clf.evaluate(X_val, y_val)
    
    print(f"\n📈 Evaluation:")
    print(f"   AUC-ROC: {metrics['auc_roc']:.3f}")
    print(f"   Sensitivity (Recall): {metrics['sensitivity']:.3f}")
    print(f"   Specificity: {metrics['specificity']:.3f}")
    print(f"   Precision: {metrics['precision']:.3f}")
    print(f"   F1 Score: {metrics['f1_score']:.3f}")
    
    print(f"\n🎯 Top 10 Important Features:")
    for name, importance in clf.get_top_features(10):
        print(f"   {name}: {importance:.4f}")
    
    # Test risk categories
    print(f"\n🚦 Risk Category Examples:")
    for prob in [0.15, 0.45, 0.75, 0.92]:
        cat = clf.get_risk_category(prob)
        print(f"   {prob:.0%} → {cat}")
    
    # Save model
    clf.save("models/xgboost_model.json")
