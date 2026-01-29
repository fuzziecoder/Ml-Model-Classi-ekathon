"""
Synthetic Patient Vital Signs Data Generator
Generates realistic patient monitoring data with the following columns:
- timestamp, patient_id, HR, SBP, DBP, SpO2, RR, Temp
"""

import csv
import random
from datetime import datetime, timedelta

# Configuration
NUM_PATIENTS = 50
READINGS_PER_PATIENT = 20  # Number of readings per patient
OUTPUT_FILE = "synthetic_patients.csv"

# Vital sign ranges (normal and abnormal for variety)
VITAL_RANGES = {
    # (min_normal, max_normal, min_abnormal_low, max_abnormal_high)
    "HR": (60, 100, 40, 150),       # Heart Rate (bpm)
    "SBP": (90, 120, 70, 180),      # Systolic Blood Pressure (mmHg)
    "DBP": (60, 80, 40, 120),       # Diastolic Blood Pressure (mmHg)
    "SpO2": (95, 100, 85, 100),     # Oxygen Saturation (%)
    "RR": (12, 20, 8, 30),          # Respiratory Rate (breaths/min)
    "Temp": (36.1, 37.2, 35.0, 40.0)  # Temperature (°C)
}

def generate_vital(vital_type, is_critical=False):
    """Generate a vital sign value, occasionally with abnormal readings"""
    min_norm, max_norm, min_low, max_high = VITAL_RANGES[vital_type]
    
    if is_critical:
        # Generate abnormal reading
        if random.random() < 0.5:
            # Low abnormal
            value = random.uniform(min_low, min_norm - 1)
        else:
            # High abnormal
            value = random.uniform(max_norm + 1, max_high)
    else:
        # Normal reading with slight variation
        value = random.uniform(min_norm, max_norm)
    
    # Round appropriately
    if vital_type == "Temp":
        return round(value, 1)
    elif vital_type == "SpO2":
        return min(100, round(value))
    else:
        return round(value)

def generate_patient_data():
    """Generate synthetic patient vital signs data"""
    data = []
    base_time = datetime(2026, 1, 1, 0, 0, 0)
    
    for patient_num in range(1, NUM_PATIENTS + 1):
        patient_id = f"P{patient_num:04d}"
        
        # Determine if this patient has critical episodes (20% chance)
        has_critical_episodes = random.random() < 0.2
        
        # Generate readings for this patient
        for reading_num in range(READINGS_PER_PATIENT):
            # Timestamp: spread readings across days with random intervals
            time_offset = timedelta(
                days=random.randint(0, 30),
                hours=random.randint(0, 23),
                minutes=random.randint(0, 59),
                seconds=random.randint(0, 59)
            )
            timestamp = base_time + time_offset
            
            # Determine if this reading is critical (10% of readings for critical patients)
            is_critical = has_critical_episodes and random.random() < 0.1
            
            # Generate vital signs
            record = {
                "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "patient_id": patient_id,
                "HR": generate_vital("HR", is_critical),
                "SBP": generate_vital("SBP", is_critical),
                "DBP": generate_vital("DBP", is_critical),
                "SpO2": generate_vital("SpO2", is_critical),
                "RR": generate_vital("RR", is_critical),
                "Temp": generate_vital("Temp", is_critical)
            }
            data.append(record)
    
    # Sort by timestamp
    data.sort(key=lambda x: x["timestamp"])
    return data

def save_to_csv(data, filename):
    """Save data to CSV file"""
    fieldnames = ["timestamp", "patient_id", "HR", "SBP", "DBP", "SpO2", "RR", "Temp"]
    
    with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)
    
    print(f"✅ Generated {len(data)} records for {NUM_PATIENTS} patients")
    print(f"📁 Saved to: {filename}")

def main():
    print("🏥 Generating Synthetic Patient Vital Signs Data...")
    print(f"   Patients: {NUM_PATIENTS}")
    print(f"   Readings per patient: {READINGS_PER_PATIENT}")
    print()
    
    data = generate_patient_data()
    save_to_csv(data, OUTPUT_FILE)
    
    # Print sample data
    print("\n📊 Sample data (first 5 records):")
    print("-" * 80)
    print(f"{'timestamp':<20} {'patient_id':<12} {'HR':>5} {'SBP':>5} {'DBP':>5} {'SpO2':>5} {'RR':>5} {'Temp':>6}")
    print("-" * 80)
    for record in data[:5]:
        print(f"{record['timestamp']:<20} {record['patient_id']:<12} {record['HR']:>5} {record['SBP']:>5} {record['DBP']:>5} {record['SpO2']:>5} {record['RR']:>5} {record['Temp']:>6}")

if __name__ == "__main__":
    main()
