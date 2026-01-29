"""
Interactive Demo for Clinical Deterioration Prediction System
Demonstrates the complete inference pipeline with sample patients.
"""

import os
import sys
import pandas as pd
import numpy as np

# Check for models
MODELS_EXIST = os.path.exists("models/patchtst_encoder.pt") and \
               os.path.exists("models/xgboost_model.json")


def create_sample_patients():
    """Create sample patient scenarios for demonstration"""
    
    patients = {}
    
    # Patient 1: Stable patient
    patients['stable'] = {
        'name': 'Patient A - Stable',
        'description': 'Stable vitals, no concerning trends',
        'vitals': pd.DataFrame({
            'heart_rate': [72, 74, 71, 73, 72, 74],
            'systolic_bp': [118, 120, 119, 117, 118, 120],
            'diastolic_bp': [76, 78, 77, 75, 76, 78],
            'respiratory_rate': [14, 15, 14, 15, 14, 15],
            'spo2': [98, 99, 98, 99, 98, 99],
            'temperature': [36.8, 36.7, 36.8, 36.9, 36.8, 36.7]
        })
    }
    
    # Patient 2: Early deterioration (mild)
    patients['early_deterioration'] = {
        'name': 'Patient B - Early Warning Signs',
        'description': 'Subtle changes suggesting early deterioration',
        'vitals': pd.DataFrame({
            'heart_rate': [78, 82, 86, 90, 94, 98],
            'systolic_bp': [115, 112, 110, 108, 105, 102],
            'diastolic_bp': [74, 72, 70, 68, 66, 64],
            'respiratory_rate': [16, 17, 18, 19, 20, 21],
            'spo2': [98, 97, 97, 96, 96, 95],
            'temperature': [36.9, 37.0, 37.2, 37.4, 37.6, 37.8]
        })
    }
    
    # Patient 3: Active deterioration (sepsis-like)
    patients['active_deterioration'] = {
        'name': 'Patient C - Active Deterioration',
        'description': 'Clear signs of clinical deterioration',
        'vitals': pd.DataFrame({
            'heart_rate': [85, 95, 105, 115, 125, 135],
            'systolic_bp': [110, 102, 95, 88, 82, 78],
            'diastolic_bp': [72, 68, 62, 55, 50, 45],
            'respiratory_rate': [18, 20, 22, 25, 28, 32],
            'spo2': [97, 95, 93, 91, 89, 87],
            'temperature': [37.2, 37.8, 38.4, 39.0, 39.4, 39.8]
        })
    }
    
    # Patient 4: Respiratory distress
    patients['respiratory'] = {
        'name': 'Patient D - Respiratory Distress',
        'description': 'Primarily respiratory deterioration',
        'vitals': pd.DataFrame({
            'heart_rate': [80, 88, 96, 104, 110, 118],
            'systolic_bp': [120, 118, 115, 112, 108, 105],
            'diastolic_bp': [78, 76, 74, 72, 70, 68],
            'respiratory_rate': [18, 22, 26, 30, 34, 38],
            'spo2': [97, 95, 92, 89, 86, 83],
            'temperature': [37.0, 37.2, 37.4, 37.6, 37.8, 38.0]
        })
    }
    
    return patients


def run_demo_without_models():
    """Run demo with simulated predictions (when models aren't trained)"""
    
    print("\n" + "=" * 70)
    print("🏥 CLINICAL DETERIORATION PREDICTION SYSTEM - DEMO")
    print("=" * 70)
    print("\n⚠️ Note: Models not trained yet. Showing simulated predictions.")
    print("   Run 'python train_pipeline.py' to train the models.\n")
    
    patients = create_sample_patients()
    
    # Simulated risk levels
    simulated_risks = {
        'stable': {'risk': 12.5, 'category': 'LOW'},
        'early_deterioration': {'risk': 48.3, 'category': 'MODERATE'},
        'active_deterioration': {'risk': 87.2, 'category': 'HIGH'},
        'respiratory': {'risk': 72.6, 'category': 'HIGH'}
    }
    
    for key, patient in patients.items():
        print("-" * 70)
        print(f"\n📋 {patient['name']}")
        print(f"   {patient['description']}")
        
        vitals = patient['vitals']
        sim = simulated_risks[key]
        
        print(f"\n   Latest Vitals (Hour 6):")
        latest = vitals.iloc[-1]
        print(f"   • HR: {latest['heart_rate']} bpm")
        print(f"   • BP: {latest['systolic_bp']}/{latest['diastolic_bp']} mmHg")
        print(f"   • RR: {latest['respiratory_rate']} /min")
        print(f"   • SpO2: {latest['spo2']}%")
        print(f"   • Temp: {latest['temperature']}°C")
        
        # Risk display
        emoji = {'LOW': '🟢', 'MODERATE': '🟡', 'HIGH': '🔴'}
        print(f"\n   {emoji[sim['category']]} Risk Assessment: {sim['risk']}% - {sim['category']}")
        
        # Calculate some clinical scores manually
        qsofa = 0
        if latest['respiratory_rate'] >= 22: qsofa += 1
        if latest['systolic_bp'] <= 100: qsofa += 1
        if latest['spo2'] < 92 or latest['heart_rate'] > 120: qsofa += 1
        
        sirs = 0
        if latest['temperature'] > 38 or latest['temperature'] < 36: sirs += 1
        if latest['heart_rate'] > 90: sirs += 1
        if latest['respiratory_rate'] > 20: sirs += 1
        
        shock_index = latest['heart_rate'] / latest['systolic_bp']
        
        print(f"\n   📊 Clinical Scores:")
        print(f"   • qSOFA: {qsofa}/3")
        print(f"   • SIRS: {sirs}/3")
        print(f"   • Shock Index: {shock_index:.2f}")
        
        # Trend analysis
        hr_change = ((vitals.iloc[-1]['heart_rate'] - vitals.iloc[0]['heart_rate']) / 
                     vitals.iloc[0]['heart_rate']) * 100
        sbp_change = ((vitals.iloc[-1]['systolic_bp'] - vitals.iloc[0]['systolic_bp']) / 
                      vitals.iloc[0]['systolic_bp']) * 100
        
        print(f"\n   📈 6-Hour Trends:")
        print(f"   • HR Change: {hr_change:+.1f}%")
        print(f"   • SBP Change: {sbp_change:+.1f}%")
    
    print("\n" + "=" * 70)
    print("✅ Demo Complete!")
    print("=" * 70)


def run_demo_with_models():
    """Run demo with actual trained models"""
    
    from inference import predict_deterioration_risk, format_prediction_report
    
    print("\n" + "=" * 70)
    print("🏥 CLINICAL DETERIORATION PREDICTION SYSTEM - LIVE DEMO")
    print("=" * 70)
    
    patients = create_sample_patients()
    
    for key, patient in patients.items():
        print("\n" + "-" * 70)
        print(f"\n📋 {patient['name']}")
        print(f"   {patient['description']}")
        
        vitals = patient['vitals']
        
        print(f"\n   Latest Vitals (Hour 6):")
        latest = vitals.iloc[-1]
        print(f"   • HR: {latest['heart_rate']} bpm")
        print(f"   • BP: {latest['systolic_bp']}/{latest['diastolic_bp']} mmHg")
        print(f"   • RR: {latest['respiratory_rate']} /min")
        print(f"   • SpO2: {latest['spo2']}%")
        print(f"   • Temp: {latest['temperature']}°C")
        
        try:
            result = predict_deterioration_risk(vitals)
            print("\n" + format_prediction_report(result))
        except Exception as e:
            print(f"\n   ❌ Prediction failed: {str(e)}")
    
    print("\n" + "=" * 70)
    print("✅ Live Demo Complete!")
    print("=" * 70)


def main():
    """Main demo entry point"""
    print("\n🏥 Clinical Deterioration Prediction System")
    print("   Hybrid PatchTST + XGBoost Model")
    print("   For Hackathon Demo & Clinical Pilot\n")
    
    if MODELS_EXIST:
        print("✅ Trained models found. Running live predictions...\n")
        run_demo_with_models()
    else:
        print("⚠️ No trained models found.")
        print("   To train models: python train_pipeline.py")
        print("\n   Running demo with simulated predictions...\n")
        run_demo_without_models()


if __name__ == "__main__":
    main()
