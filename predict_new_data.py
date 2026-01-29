"""
Create New Test Dataset, Run Predictions, and Export Results
Generates new patient data and adds model predictions.
"""
import numpy as np
import pandas as pd
import random
from datetime import datetime, timedelta
import torch

from feature_engineering import extract_window_features, get_feature_names
from patchtst_encoder import create_encoder, normalize_vitals
from xgboost_classifier import ClinicalDeteriorationClassifier

# Configuration
NUM_PATIENTS = 30
HOURS_PER_PATIENT = 24
WINDOW_SIZE = 6
NOISE_LEVEL = 0.10

# Set seed for reproducibility
random.seed(999)
np.random.seed(999)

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
    return value * (1 + random.uniform(-noise_pct, noise_pct))


def generate_normal_vitals():
    return {
        "heart_rate": random.uniform(*NORMAL_RANGES["heart_rate"]),
        "systolic_bp": random.uniform(*NORMAL_RANGES["systolic_bp"]),
        "diastolic_bp": random.uniform(*NORMAL_RANGES["diastolic_bp"]),
        "respiratory_rate": random.uniform(*NORMAL_RANGES["respiratory_rate"]),
        "spo2": random.uniform(*NORMAL_RANGES["spo2"]),
        "temperature": random.uniform(*NORMAL_RANGES["temperature"])
    }


def generate_deteriorating_vitals(base_vitals, progression):
    vitals = base_vitals.copy()
    vitals["heart_rate"] = base_vitals["heart_rate"] + (50 * progression)
    vitals["systolic_bp"] = base_vitals["systolic_bp"] - (35 * progression)
    vitals["diastolic_bp"] = base_vitals["diastolic_bp"] - (20 * progression)
    vitals["respiratory_rate"] = base_vitals["respiratory_rate"] + (12 * progression)
    vitals["spo2"] = max(84, base_vitals["spo2"] - (12 * progression))
    vitals["temperature"] = base_vitals["temperature"] + (2.5 * progression)
    
    for key in vitals:
        vitals[key] = add_noise(vitals[key], NOISE_LEVEL)
    return vitals


def generate_patient(patient_id, will_deteriorate, deterioration_start):
    records = []
    base_time = datetime(2026, 3, 1, 0, 0, 0) + timedelta(days=patient_id)
    base_vitals = generate_normal_vitals()
    
    for hour in range(HOURS_PER_PATIENT):
        timestamp = base_time + timedelta(hours=hour)
        
        if will_deteriorate and hour >= deterioration_start:
            hours_into = hour - deterioration_start
            progression = min(1.0, hours_into / 10.0)
            vitals = generate_deteriorating_vitals(base_vitals, progression)
            label = 1 if hours_into >= 3 else 0
        else:
            vitals = {k: add_noise(v, NOISE_LEVEL) for k, v in base_vitals.items()}
            label = 0
        
        records.append({
            "patient_id": f"NEW{patient_id:03d}",
            "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "heart_rate": round(vitals["heart_rate"], 1),
            "systolic_bp": round(vitals["systolic_bp"], 1),
            "diastolic_bp": round(vitals["diastolic_bp"], 1),
            "respiratory_rate": round(vitals["respiratory_rate"], 1),
            "spo2": round(vitals["spo2"], 1),
            "temperature": round(vitals["temperature"], 2),
            "actual_label": label
        })
    return records


def main():
    print("=" * 60)
    print("📊 CREATE NEW DATASET WITH PREDICTIONS")
    print("=" * 60)
    
    # Generate new dataset
    print("\n🏥 Generating new patient data...")
    all_records = []
    
    # 25% will deteriorate
    deteriorating = set(random.sample(range(NUM_PATIENTS), int(NUM_PATIENTS * 0.25)))
    
    for pid in range(NUM_PATIENTS):
        will_det = pid in deteriorating
        det_start = random.randint(8, 18) if will_det else None
        records = generate_patient(pid, will_det, det_start)
        all_records.extend(records)
    
    df = pd.DataFrame(all_records)
    print(f"   Generated {len(df)} records for {NUM_PATIENTS} patients")
    print(f"   Deteriorating patients: {len(deteriorating)}")
    
    # Load models
    print("\n🧠 Loading models...")
    encoder = create_encoder()
    encoder.load_state_dict(torch.load('models/patchtst_encoder.pt'))
    encoder.eval()
    
    clf = ClinicalDeteriorationClassifier()
    clf.load('models/xgboost_model.json')
    
    # Process each patient window and add predictions
    print("\n🔮 Generating predictions...")
    
    vital_cols = ['heart_rate', 'systolic_bp', 'diastolic_bp', 
                  'respiratory_rate', 'spo2', 'temperature']
    
    predictions = []
    
    for pid in df['patient_id'].unique():
        pdata = df[df['patient_id'] == pid].sort_values('timestamp')
        
        for i in range(len(pdata)):
            if i < WINDOW_SIZE - 1:
                # Not enough history for prediction
                predictions.append({
                    'risk_probability': None,
                    'risk_category': 'INSUFFICIENT_DATA',
                    'predicted_label': None
                })
            else:
                # Get window
                window_df = pdata.iloc[i-WINDOW_SIZE+1:i+1]
                vitals_array = window_df[vital_cols].values
                normalized = normalize_vitals(vitals_array)
                
                # Get embedding
                with torch.no_grad():
                    tensor = torch.tensor(normalized, dtype=torch.float32).unsqueeze(0)
                    embedding = encoder(tensor).numpy().flatten()
                
                # Get clinical features
                features = extract_window_features(window_df)
                cnames = get_feature_names()
                clin_vec = [features.get(n, 0) for n in cnames]
                
                # Combine and predict
                X = np.concatenate([embedding, clin_vec]).reshape(1, -1)
                prob = clf.predict_proba(X)[0]
                
                if prob < 0.4:
                    risk_cat = 'LOW'
                elif prob < 0.7:
                    risk_cat = 'MODERATE'
                else:
                    risk_cat = 'HIGH'
                
                predictions.append({
                    'risk_probability': round(prob * 100, 1),
                    'risk_category': risk_cat,
                    'predicted_label': 1 if prob >= 0.5 else 0
                })
    
    # Add predictions to dataframe
    pred_df = pd.DataFrame(predictions)
    result_df = pd.concat([df.reset_index(drop=True), pred_df], axis=1)
    
    # Save results
    output_file = 'data/new_dataset_with_predictions.csv'
    result_df.to_csv(output_file, index=False)
    
    print(f"\n✅ Saved: {output_file}")
    
    # Calculate accuracy on rows with predictions
    valid_preds = result_df[result_df['predicted_label'].notna()]
    correct = sum(valid_preds['actual_label'] == valid_preds['predicted_label'])
    total = len(valid_preds)
    accuracy = correct / total * 100
    
    print(f"\n📈 RESULTS:")
    print(f"   Total records: {len(result_df)}")
    print(f"   Records with predictions: {len(valid_preds)}")
    print(f"   Accuracy: {accuracy:.1f}%")
    
    # Show sample predictions
    print(f"\n📋 Sample predictions (deteriorating patient):")
    det_patient = result_df[result_df['actual_label'] == 1]['patient_id'].iloc[0]
    sample = result_df[result_df['patient_id'] == det_patient].tail(10)
    print(sample[['timestamp', 'heart_rate', 'systolic_bp', 'spo2', 
                  'actual_label', 'risk_probability', 'risk_category', 'predicted_label']].to_string(index=False))
    
    print(f"\n📋 Sample predictions (stable patient):")
    stable_patient = result_df[result_df['actual_label'] == 0]['patient_id'].iloc[0]
    sample2 = result_df[result_df['patient_id'] == stable_patient].tail(10)
    print(sample2[['timestamp', 'heart_rate', 'systolic_bp', 'spo2', 
                   'actual_label', 'risk_probability', 'risk_category', 'predicted_label']].to_string(index=False))
    
    print("\n" + "=" * 60)
    print("✅ Complete! Check: data/new_dataset_with_predictions.csv")
    print("=" * 60)
    
    return result_df


if __name__ == "__main__":
    result = main()
