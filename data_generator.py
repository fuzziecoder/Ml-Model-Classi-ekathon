"""
Data Generator for Clinical Deterioration Prediction
Generates labeled training dataset with deterioration indicators based on clinical rules.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Configuration
NUM_PATIENTS = 100
HOURS_PER_PATIENT = 48  # 2 days of hourly data per patient
OUTPUT_FILE = "data/training_data.csv"
DETERIORATION_RATE = 0.25  # 25% of patients will deteriorate

# Normal vital ranges
NORMAL_RANGES = {
    "heart_rate": (60, 100),
    "systolic_bp": (90, 120),
    "diastolic_bp": (60, 80),
    "respiratory_rate": (12, 20),
    "spo2": (95, 100),
    "temperature": (36.1, 37.2)
}

# Deterioration thresholds (clinical rules)
DETERIORATION_THRESHOLDS = {
    "heart_rate": (40, 130),       # Outside this = abnormal
    "systolic_bp": (90, 180),      # SBP <= 100 is qSOFA criterion
    "diastolic_bp": (50, 110),
    "respiratory_rate": (8, 22),    # RR >= 22 is qSOFA criterion
    "spo2": (92, 100),
    "temperature": (36.0, 38.3)    # SIRS: <36 or >38
}


def calculate_qsofa(row):
    """
    Quick SOFA Score (qSOFA) - max 3 points
    - Respiratory rate >= 22: 1 point
    - Systolic BP <= 100: 1 point
    - Altered mentation: 1 point (we simulate this)
    """
    score = 0
    if row['respiratory_rate'] >= 22:
        score += 1
    if row['systolic_bp'] <= 100:
        score += 1
    # Simulate altered mentation based on other vitals
    if row['spo2'] < 92 or row['heart_rate'] > 120:
        score += 1
    return score


def calculate_sirs(row):
    """
    SIRS Criteria - max 4 points (we use 3 without WBC)
    - Temperature >38°C or <36°C: 1 point
    - Heart rate >90: 1 point
    - Respiratory rate >20: 1 point
    """
    score = 0
    if row['temperature'] > 38 or row['temperature'] < 36:
        score += 1
    if row['heart_rate'] > 90:
        score += 1
    if row['respiratory_rate'] > 20:
        score += 1
    return score


def generate_normal_vitals():
    """Generate a single set of normal vital signs"""
    return {
        "heart_rate": random.uniform(*NORMAL_RANGES["heart_rate"]),
        "systolic_bp": random.uniform(*NORMAL_RANGES["systolic_bp"]),
        "diastolic_bp": random.uniform(*NORMAL_RANGES["diastolic_bp"]),
        "respiratory_rate": random.uniform(*NORMAL_RANGES["respiratory_rate"]),
        "spo2": random.uniform(*NORMAL_RANGES["spo2"]),
        "temperature": random.uniform(*NORMAL_RANGES["temperature"])
    }


def add_noise(value, noise_pct=0.05):
    """Add small random noise to a value"""
    return value * (1 + random.uniform(-noise_pct, noise_pct))


def generate_deteriorating_vitals(base_vitals, progression):
    """
    Generate vitals that show signs of deterioration
    progression: 0.0 (start) to 1.0 (full deterioration)
    """
    vitals = base_vitals.copy()
    
    # Heart rate increases
    vitals["heart_rate"] = base_vitals["heart_rate"] + (50 * progression)
    
    # Blood pressure drops
    vitals["systolic_bp"] = base_vitals["systolic_bp"] - (30 * progression)
    vitals["diastolic_bp"] = base_vitals["diastolic_bp"] - (20 * progression)
    
    # Respiratory rate increases
    vitals["respiratory_rate"] = base_vitals["respiratory_rate"] + (12 * progression)
    
    # SpO2 drops
    vitals["spo2"] = max(85, base_vitals["spo2"] - (10 * progression))
    
    # Temperature rises (fever)
    vitals["temperature"] = base_vitals["temperature"] + (2.5 * progression)
    
    # Add noise
    for key in vitals:
        vitals[key] = add_noise(vitals[key], 0.03)
    
    return vitals


def generate_patient_data(patient_id, will_deteriorate=False, deterioration_start_hour=None):
    """Generate hourly vital signs for a single patient"""
    records = []
    base_time = datetime(2026, 1, 1, 0, 0, 0) + timedelta(days=patient_id)
    base_vitals = generate_normal_vitals()
    
    for hour in range(HOURS_PER_PATIENT):
        timestamp = base_time + timedelta(hours=hour)
        
        if will_deteriorate and deterioration_start_hour is not None:
            if hour >= deterioration_start_hour:
                # Calculate progression (0 to 1 over 12 hours)
                hours_into_deterioration = hour - deterioration_start_hour
                progression = min(1.0, hours_into_deterioration / 12.0)
                vitals = generate_deteriorating_vitals(base_vitals, progression)
                
                # Label = 1 if we're 3+ hours into deterioration (early warning window)
                label = 1 if hours_into_deterioration >= 3 else 0
            else:
                # Still stable
                vitals = {k: add_noise(v, 0.05) for k, v in base_vitals.items()}
                label = 0
        else:
            # Stable patient - just add noise
            vitals = {k: add_noise(v, 0.05) for k, v in base_vitals.items()}
            label = 0
        
        record = {
            "patient_id": f"P{patient_id:04d}",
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


def generate_full_dataset():
    """Generate the complete training dataset"""
    all_records = []
    
    num_deteriorating = int(NUM_PATIENTS * DETERIORATION_RATE)
    deteriorating_patients = set(random.sample(range(NUM_PATIENTS), num_deteriorating))
    
    print(f"🏥 Generating training data for {NUM_PATIENTS} patients...")
    print(f"   Deteriorating patients: {num_deteriorating}")
    print(f"   Stable patients: {NUM_PATIENTS - num_deteriorating}")
    
    for patient_id in range(NUM_PATIENTS):
        will_deteriorate = patient_id in deteriorating_patients
        
        if will_deteriorate:
            # Start deterioration between hour 12 and 36
            deterioration_start = random.randint(12, 36)
        else:
            deterioration_start = None
        
        records = generate_patient_data(patient_id, will_deteriorate, deterioration_start)
        all_records.extend(records)
    
    df = pd.DataFrame(all_records)
    
    # Add clinical scores
    df['qsofa_score'] = df.apply(calculate_qsofa, axis=1)
    df['sirs_score'] = df.apply(calculate_sirs, axis=1)
    df['shock_index'] = round(df['heart_rate'] / df['systolic_bp'], 3)
    
    # Save to CSV
    df.to_csv(OUTPUT_FILE, index=False)
    
    print(f"\n✅ Generated {len(df)} records")
    print(f"📁 Saved to: {OUTPUT_FILE}")
    print(f"\n📊 Label distribution:")
    print(df['label'].value_counts())
    print(f"\n📈 qSOFA distribution:")
    print(df['qsofa_score'].value_counts().sort_index())
    
    return df


if __name__ == "__main__":
    df = generate_full_dataset()
    
    # Show sample deteriorating patient
    print("\n📋 Sample deteriorating patient (last 12 hours):")
    sample = df[df['label'] == 1]['patient_id'].iloc[0]
    sample_df = df[df['patient_id'] == sample].tail(12)
    print(sample_df[['timestamp', 'heart_rate', 'systolic_bp', 'respiratory_rate', 'spo2', 'qsofa_score', 'label']].to_string(index=False))
