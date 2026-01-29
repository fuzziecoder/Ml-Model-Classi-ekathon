"""
Generate Independent Test Dataset and Evaluate Model
Creates new patients with added noise and variations to test generalization.
"""
import numpy as np
import pandas as pd
import random
from datetime import datetime, timedelta
import torch
from feature_engineering import extract_window_features, get_feature_names
from patchtst_encoder import create_encoder, normalize_vitals
from xgboost_classifier import ClinicalDeteriorationClassifier

# Configuration for test data - MORE REALISTIC with added noise
NUM_TEST_PATIENTS = 50
HOURS_PER_PATIENT = 48
WINDOW_SIZE = 6
NOISE_LEVEL = 0.12  # Higher noise than training data

# Normal vital ranges
NORMAL_RANGES = {
    "heart_rate": (60, 100),
    "systolic_bp": (90, 120),
    "diastolic_bp": (60, 80),
    "respiratory_rate": (12, 20),
    "spo2": (95, 100),
    "temperature": (36.1, 37.2)
}


def add_noise(value, noise_pct=NOISE_LEVEL):
    """Add random noise to a value"""
    return value * (1 + random.uniform(-noise_pct, noise_pct))


def generate_normal_vitals():
    """Generate normal vital signs with variation"""
    return {
        "heart_rate": random.uniform(*NORMAL_RANGES["heart_rate"]),
        "systolic_bp": random.uniform(*NORMAL_RANGES["systolic_bp"]),
        "diastolic_bp": random.uniform(*NORMAL_RANGES["diastolic_bp"]),
        "respiratory_rate": random.uniform(*NORMAL_RANGES["respiratory_rate"]),
        "spo2": random.uniform(*NORMAL_RANGES["spo2"]),
        "temperature": random.uniform(*NORMAL_RANGES["temperature"])
    }


def generate_deteriorating_vitals(base_vitals, progression):
    """Generate deteriorating vitals with MORE noise and variation"""
    vitals = base_vitals.copy()
    
    # Add randomness to deterioration pattern
    hr_factor = random.uniform(40, 60)
    sbp_factor = random.uniform(25, 40)
    rr_factor = random.uniform(10, 15)
    spo2_factor = random.uniform(8, 12)
    temp_factor = random.uniform(2, 3)
    
    vitals["heart_rate"] = base_vitals["heart_rate"] + (hr_factor * progression)
    vitals["systolic_bp"] = base_vitals["systolic_bp"] - (sbp_factor * progression)
    vitals["diastolic_bp"] = base_vitals["diastolic_bp"] - (20 * progression)
    vitals["respiratory_rate"] = base_vitals["respiratory_rate"] + (rr_factor * progression)
    vitals["spo2"] = max(82, base_vitals["spo2"] - (spo2_factor * progression))
    vitals["temperature"] = base_vitals["temperature"] + (temp_factor * progression)
    
    # Add higher noise
    for key in vitals:
        vitals[key] = add_noise(vitals[key], NOISE_LEVEL)
    
    return vitals


def generate_patient_data(patient_id, will_deteriorate=False, deterioration_start_hour=None):
    """Generate hourly vital signs for a test patient"""
    records = []
    base_time = datetime(2026, 2, 1, 0, 0, 0) + timedelta(days=patient_id)  # Different date range
    base_vitals = generate_normal_vitals()
    
    for hour in range(HOURS_PER_PATIENT):
        timestamp = base_time + timedelta(hours=hour)
        
        if will_deteriorate and deterioration_start_hour is not None:
            if hour >= deterioration_start_hour:
                hours_into_deterioration = hour - deterioration_start_hour
                # More variable progression rate
                progression_rate = random.uniform(10, 15)
                progression = min(1.0, hours_into_deterioration / progression_rate)
                vitals = generate_deteriorating_vitals(base_vitals, progression)
                label = 1 if hours_into_deterioration >= 3 else 0
            else:
                vitals = {k: add_noise(v, NOISE_LEVEL) for k, v in base_vitals.items()}
                label = 0
        else:
            # Add occasional random spikes for stable patients (realistic noise)
            vitals = {k: add_noise(v, NOISE_LEVEL) for k, v in base_vitals.items()}
            # Random false signals (5% chance)
            if random.random() < 0.05:
                vitals["heart_rate"] *= random.uniform(1.1, 1.2)
            label = 0
        
        record = {
            "patient_id": f"TEST{patient_id:04d}",
            "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "heart_rate": round(vitals["heart_rate"], 1),
            "systolic_bp": round(vitals["systolic_bp"], 1),
            "diastolic_bp": round(vitals["diastolic_bp"], 1),
            "respiratory_rate": round(vitals["respiratory_rate"], 1),
            "spo2": round(vitals["spo2"], 1),
            "temperature": round(vitals["temperature"], 2),
            "label": label
        }
        records.append(record)
    
    return records


def generate_test_dataset():
    """Generate independent test dataset with more noise"""
    all_records = []
    
    # 30% deterioration rate (slightly different from training)
    deterioration_rate = 0.30
    num_deteriorating = int(NUM_TEST_PATIENTS * deterioration_rate)
    deteriorating_patients = set(random.sample(range(NUM_TEST_PATIENTS), num_deteriorating))
    
    print(f"\n📊 Generating TEST Dataset...")
    print(f"   Patients: {NUM_TEST_PATIENTS}")
    print(f"   Deteriorating: {num_deteriorating}")
    print(f"   Stable: {NUM_TEST_PATIENTS - num_deteriorating}")
    print(f"   Noise level: {NOISE_LEVEL*100:.0f}% (higher than training)")
    
    for patient_id in range(NUM_TEST_PATIENTS):
        will_deteriorate = patient_id in deteriorating_patients
        
        if will_deteriorate:
            deterioration_start = random.randint(12, 36)
        else:
            deterioration_start = None
        
        records = generate_patient_data(patient_id, will_deteriorate, deterioration_start)
        all_records.extend(records)
    
    df = pd.DataFrame(all_records)
    df.to_csv("data/test_data.csv", index=False)
    print(f"   ✅ Saved to: data/test_data.csv")
    
    return df


def create_windows(df, window_size=6):
    """Create sliding windows from test data"""
    windows = []
    labels = []
    clinical_features_list = []
    
    vital_cols = ['heart_rate', 'systolic_bp', 'diastolic_bp', 
                  'respiratory_rate', 'spo2', 'temperature']
    
    for patient_id in df['patient_id'].unique():
        patient_df = df[df['patient_id'] == patient_id].sort_values('timestamp')
        
        if len(patient_df) < window_size:
            continue
        
        for i in range(len(patient_df) - window_size + 1):
            window_df = patient_df.iloc[i:i + window_size]
            vitals_array = window_df[vital_cols].values
            normalized = normalize_vitals(vitals_array)
            label = window_df.iloc[-1]['label']
            features = extract_window_features(window_df)
            
            windows.append(normalized)
            labels.append(label)
            clinical_features_list.append(features)
    
    return windows, labels, clinical_features_list


def evaluate_on_test_data():
    """Evaluate model on new test dataset"""
    
    print("=" * 60)
    print("🧪 INDEPENDENT TEST SET EVALUATION")
    print("=" * 60)
    
    # Generate new test data
    test_df = generate_test_dataset()
    
    # Create windows
    print("\n🪟 Creating test windows...")
    windows, labels, clinical_features = create_windows(test_df, WINDOW_SIZE)
    print(f"   Windows created: {len(windows)}")
    print(f"   Positive samples: {sum(labels)} ({sum(labels)/len(labels)*100:.1f}%)")
    
    # Load encoder
    print("\n🧠 Loading PatchTST encoder...")
    encoder = create_encoder()
    encoder.load_state_dict(torch.load('models/patchtst_encoder.pt'))
    encoder.eval()
    
    # Extract embeddings
    print("   Extracting embeddings...")
    embeddings = []
    with torch.no_grad():
        for i in range(0, len(windows), 32):
            batch = windows[i:i+32]
            batch_tensor = torch.tensor(np.array(batch), dtype=torch.float32)
            emb = encoder(batch_tensor)
            embeddings.append(emb.numpy())
    test_embeddings = np.vstack(embeddings)
    
    # Prepare features
    clinical_names = get_feature_names()
    clinical_matrix = [[f.get(name, 0) for name in clinical_names] for f in clinical_features]
    X_test = np.hstack([test_embeddings, np.array(clinical_matrix)])
    y_test = np.array(labels)
    
    # Load classifier and evaluate
    print("\n🌲 Loading XGBoost classifier...")
    clf = ClinicalDeteriorationClassifier()
    clf.load('models/xgboost_model.json')
    
    # Get predictions
    y_pred_proba = clf.predict_proba(X_test)
    y_pred = clf.predict(X_test)
    
    # Calculate metrics
    metrics = clf.evaluate(X_test, y_test)
    
    print("\n" + "=" * 60)
    print("📈 TEST SET RESULTS")
    print("=" * 60)
    
    print(f"\n🎯 ACCURACY: {metrics['accuracy']*100:.1f}%")
    print(f"\n📊 Detailed Metrics:")
    print(f"   • AUC-ROC: {metrics['auc_roc']:.3f}")
    print(f"   • Sensitivity (Recall): {metrics['sensitivity']*100:.1f}%")
    print(f"   • Specificity: {metrics['specificity']*100:.1f}%")
    print(f"   • Precision: {metrics['precision']*100:.1f}%")
    print(f"   • F1 Score: {metrics['f1_score']:.3f}")
    
    print(f"\n📉 Confusion Matrix:")
    print(f"   • True Positives (correct alert): {metrics['true_positives']}")
    print(f"   • True Negatives (correct stable): {metrics['true_negatives']}")
    print(f"   • False Positives (false alarm): {metrics['false_positives']}")
    print(f"   • False Negatives (missed): {metrics['false_negatives']}")
    
    # Risk category distribution
    print(f"\n🚦 Risk Category Distribution:")
    low = sum(1 for p in y_pred_proba if p < 0.4)
    moderate = sum(1 for p in y_pred_proba if 0.4 <= p < 0.7)
    high = sum(1 for p in y_pred_proba if p >= 0.7)
    print(f"   🟢 LOW: {low} ({low/len(y_pred_proba)*100:.1f}%)")
    print(f"   🟡 MODERATE: {moderate} ({moderate/len(y_pred_proba)*100:.1f}%)")
    print(f"   🔴 HIGH: {high} ({high/len(y_pred_proba)*100:.1f}%)")
    
    print("\n" + "=" * 60)
    print("✅ Test Evaluation Complete!")
    print("=" * 60)
    
    return metrics


if __name__ == "__main__":
    random.seed(123)  # Different seed from training
    np.random.seed(123)
    metrics = evaluate_on_test_data()
