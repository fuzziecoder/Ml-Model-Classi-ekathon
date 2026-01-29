"""
Feature Engineering Module for Clinical Deterioration Prediction
Computes clinical features from vital sign windows for explainability.
"""

import numpy as np
import pandas as pd
from scipy import stats


# Clinical thresholds
NORMAL_BASELINES = {
    "heart_rate": (70, 10),      # mean, std
    "systolic_bp": (110, 10),
    "diastolic_bp": (70, 8),
    "respiratory_rate": (16, 3),
    "spo2": (98, 1.5),
    "temperature": (36.8, 0.3)
}

VITAL_COLUMNS = ['heart_rate', 'systolic_bp', 'diastolic_bp', 
                 'respiratory_rate', 'spo2', 'temperature']


def calculate_qsofa(hr, sbp, rr, spo2):
    """
    Quick SOFA Score (0-3)
    - RR >= 22: 1 point
    - SBP <= 100: 1 point  
    - Altered mentation (simulated via SpO2 < 92 or HR > 120): 1 point
    """
    score = 0
    if rr >= 22:
        score += 1
    if sbp <= 100:
        score += 1
    if spo2 < 92 or hr > 120:
        score += 1
    return score


def calculate_sirs(hr, rr, temp):
    """
    SIRS Criteria (0-3, without WBC)
    - Temp > 38°C or < 36°C: 1 point
    - HR > 90: 1 point
    - RR > 20: 1 point
    """
    score = 0
    if temp > 38 or temp < 36:
        score += 1
    if hr > 90:
        score += 1
    if rr > 20:
        score += 1
    return score


def calculate_shock_index(hr, sbp):
    """
    Shock Index = HR / SBP
    Normal: 0.5-0.7
    Elevated (>1.0): suggests hemodynamic instability
    """
    return hr / sbp if sbp > 0 else 0


def calculate_percent_change(values):
    """Calculate percentage change from first to last value"""
    if len(values) < 2 or values[0] == 0:
        return 0
    return ((values[-1] - values[0]) / abs(values[0])) * 100


def calculate_slope(values):
    """Calculate linear regression slope (rate of change per hour)"""
    if len(values) < 2:
        return 0
    x = np.arange(len(values))
    slope, _, _, _, _ = stats.linregress(x, values)
    return slope


def calculate_zscore(value, vital_name):
    """Calculate z-score based on normal baseline"""
    if vital_name not in NORMAL_BASELINES:
        return 0
    mean, std = NORMAL_BASELINES[vital_name]
    return (value - mean) / std if std > 0 else 0


def extract_window_features(window_df):
    """
    Extract all clinical features from a time window of vital signs.
    
    Args:
        window_df: DataFrame with vital signs for a time window (e.g., 6 hours)
        
    Returns:
        dict: All computed features
    """
    features = {}
    
    if len(window_df) == 0:
        return features
    
    # Get latest values for clinical score calculation
    latest = window_df.iloc[-1]
    
    # 1. Clinical Scores
    features['qsofa_score'] = calculate_qsofa(
        latest['heart_rate'], 
        latest['systolic_bp'],
        latest['respiratory_rate'],
        latest['spo2']
    )
    
    features['sirs_score'] = calculate_sirs(
        latest['heart_rate'],
        latest['respiratory_rate'],
        latest['temperature']
    )
    
    features['shock_index'] = calculate_shock_index(
        latest['heart_rate'],
        latest['systolic_bp']
    )
    
    # 2. Percentage changes for each vital
    for vital in VITAL_COLUMNS:
        values = window_df[vital].values
        features[f'{vital}_pct_change'] = round(calculate_percent_change(values), 2)
    
    # 3. Rate of change (slope) for each vital
    for vital in VITAL_COLUMNS:
        values = window_df[vital].values
        features[f'{vital}_slope'] = round(calculate_slope(values), 4)
    
    # 4. Variance for each vital  
    for vital in VITAL_COLUMNS:
        values = window_df[vital].values
        features[f'{vital}_variance'] = round(np.var(values), 4)
    
    # 5. Z-scores for latest values
    for vital in VITAL_COLUMNS:
        features[f'{vital}_zscore'] = round(
            calculate_zscore(latest[vital], vital), 2
        )
    
    # 6. Min/Max values in window
    for vital in VITAL_COLUMNS:
        features[f'{vital}_min'] = window_df[vital].min()
        features[f'{vital}_max'] = window_df[vital].max()
    
    # 7. Latest values
    for vital in VITAL_COLUMNS:
        features[f'{vital}_latest'] = latest[vital]
    
    return features


def get_feature_names():
    """Return list of all feature names in order"""
    features = []
    
    # Clinical scores
    features.extend(['qsofa_score', 'sirs_score', 'shock_index'])
    
    # Per-vital features
    for vital in VITAL_COLUMNS:
        features.append(f'{vital}_pct_change')
    for vital in VITAL_COLUMNS:
        features.append(f'{vital}_slope')
    for vital in VITAL_COLUMNS:
        features.append(f'{vital}_variance')
    for vital in VITAL_COLUMNS:
        features.append(f'{vital}_zscore')
    for vital in VITAL_COLUMNS:
        features.append(f'{vital}_min')
    for vital in VITAL_COLUMNS:
        features.append(f'{vital}_max')
    for vital in VITAL_COLUMNS:
        features.append(f'{vital}_latest')
    
    return features


def generate_explanation(features, feature_importances=None):
    """
    Generate human-readable explanation for the risk prediction.
    
    Args:
        features: dict of computed features
        feature_importances: optional dict of feature importance scores
        
    Returns:
        str: Human-readable explanation
    """
    explanations = []
    
    # qSOFA assessment
    qsofa = features.get('qsofa_score', 0)
    if qsofa >= 2:
        explanations.append(f"⚠️ qSOFA score = {qsofa} (elevated, suggests sepsis risk)")
    elif qsofa == 1:
        explanations.append(f"📊 qSOFA score = {qsofa} (borderline)")
    
    # SIRS assessment
    sirs = features.get('sirs_score', 0)
    if sirs >= 2:
        explanations.append(f"⚠️ SIRS score = {sirs} (systemic inflammatory response)")
    
    # Shock Index
    si = features.get('shock_index', 0)
    if si > 1.0:
        explanations.append(f"⚠️ Shock Index = {si:.2f} (elevated, hemodynamic instability)")
    elif si > 0.8:
        explanations.append(f"📊 Shock Index = {si:.2f} (borderline elevated)")
    
    # Significant vital changes
    vital_names = {
        'heart_rate': 'Heart Rate',
        'systolic_bp': 'Systolic BP',
        'diastolic_bp': 'Diastolic BP',
        'respiratory_rate': 'Respiratory Rate',
        'spo2': 'SpO2',
        'temperature': 'Temperature'
    }
    
    for vital, name in vital_names.items():
        pct = features.get(f'{vital}_pct_change', 0)
        if abs(pct) > 15:
            direction = "↑" if pct > 0 else "↓"
            sign = "+" if pct > 0 else ""
            explanations.append(f"{direction} {name}: {sign}{pct:.1f}% change in window")
    
    # Z-score alerts
    for vital, name in vital_names.items():
        zscore = features.get(f'{vital}_zscore', 0)
        if abs(zscore) > 2:
            direction = "high" if zscore > 0 else "low"
            explanations.append(f"📈 {name} significantly {direction} (z={zscore:.1f})")
    
    if not explanations:
        explanations.append("✅ Vital signs within expected ranges")
    
    return "\n".join(explanations)


if __name__ == "__main__":
    # Test with sample data
    sample_data = pd.DataFrame({
        'heart_rate': [75, 80, 88, 95, 105, 115],
        'systolic_bp': [115, 112, 108, 100, 95, 90],
        'diastolic_bp': [75, 72, 70, 65, 60, 55],
        'respiratory_rate': [16, 18, 20, 22, 24, 26],
        'spo2': [98, 97, 96, 94, 93, 91],
        'temperature': [36.8, 37.0, 37.5, 38.0, 38.5, 39.0]
    })
    
    features = extract_window_features(sample_data)
    
    print("🧪 Feature Engineering Test")
    print("=" * 50)
    print("\n📊 Clinical Scores:")
    print(f"   qSOFA: {features['qsofa_score']}")
    print(f"   SIRS: {features['sirs_score']}")
    print(f"   Shock Index: {features['shock_index']:.3f}")
    
    print("\n📈 Vital Changes:")
    for vital in VITAL_COLUMNS:
        pct = features[f'{vital}_pct_change']
        slope = features[f'{vital}_slope']
        print(f"   {vital}: {pct:+.1f}% (slope: {slope:.3f}/hr)")
    
    print("\n📝 Explanation:")
    print(generate_explanation(features))
