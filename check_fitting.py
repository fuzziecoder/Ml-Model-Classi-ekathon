"""
Overfitting/Underfitting Diagnostic Script
Compares training vs validation performance to detect fitting issues.
"""
import numpy as np
import pandas as pd
from train_pipeline import create_windows, WINDOW_SIZE
from feature_engineering import get_feature_names
from patchtst_encoder import create_encoder
from xgboost_classifier import ClinicalDeteriorationClassifier
import torch
from sklearn.model_selection import train_test_split

print("=" * 60)
print("🔍 OVERFITTING / UNDERFITTING DIAGNOSTIC")
print("=" * 60)

# Load data
df = pd.read_csv('data/training_data.csv')
windows, labels, patient_ids, clinical_features = create_windows(df, WINDOW_SIZE)

# Patient-wise split (same as training)
unique_patients = list(set(patient_ids))
train_patients, val_patients = train_test_split(unique_patients, test_size=0.3, random_state=42)

train_mask = [p in train_patients for p in patient_ids]
val_mask = [p in val_patients for p in patient_ids]

train_windows = [w for w, m in zip(windows, train_mask) if m]
train_labels = [l for l, m in zip(labels, train_mask) if m]
train_clinical = [f for f, m in zip(clinical_features, train_mask) if m]

val_windows = [w for w, m in zip(windows, val_mask) if m]
val_labels = [l for l, m in zip(labels, val_mask) if m]
val_clinical = [f for f, m in zip(clinical_features, val_mask) if m]

# Load encoder
encoder = create_encoder()
encoder.load_state_dict(torch.load('models/patchtst_encoder.pt'))
encoder.eval()

def extract_embeddings(windows_list):
    embeddings = []
    with torch.no_grad():
        for i in range(0, len(windows_list), 32):
            batch = windows_list[i:i+32]
            batch_tensor = torch.tensor(np.array(batch), dtype=torch.float32)
            emb = encoder(batch_tensor)
            embeddings.append(emb.numpy())
    return np.vstack(embeddings)

# Extract embeddings for both sets
print("\n📊 Extracting embeddings...")
train_embeddings = extract_embeddings(train_windows)
val_embeddings = extract_embeddings(val_windows)

# Prepare features
clinical_names = get_feature_names()
train_clinical_matrix = [[f.get(name, 0) for name in clinical_names] for f in train_clinical]
val_clinical_matrix = [[f.get(name, 0) for name in clinical_names] for f in val_clinical]

X_train = np.hstack([train_embeddings, np.array(train_clinical_matrix)])
X_val = np.hstack([val_embeddings, np.array(val_clinical_matrix)])
y_train = np.array(train_labels)
y_val = np.array(val_labels)

# Load classifier and evaluate on BOTH sets
clf = ClinicalDeteriorationClassifier()
clf.load('models/xgboost_model.json')

train_metrics = clf.evaluate(X_train, y_train)
val_metrics = clf.evaluate(X_val, y_val)

print("\n" + "=" * 60)
print("📈 TRAINING vs VALIDATION COMPARISON")
print("=" * 60)
print(f"\n{'Metric':<25} {'Training':>12} {'Validation':>12} {'Gap':>10}")
print("-" * 60)

metrics_to_compare = ['accuracy', 'auc_roc', 'sensitivity', 'precision', 'f1_score']
gaps = []

for metric in metrics_to_compare:
    train_val = train_metrics[metric]
    val_val = val_metrics[metric]
    gap = train_val - val_val
    gaps.append(gap)
    print(f"{metric:<25} {train_val*100:>11.1f}% {val_val*100:>11.1f}% {gap*100:>+9.1f}%")

print("-" * 60)

# Calculate average gap
avg_gap = np.mean(gaps)

print(f"\n{'Average Gap':<25} {'':<12} {'':<12} {avg_gap*100:>+9.2f}%")

# Diagnosis
print("\n" + "=" * 60)
print("🩺 DIAGNOSIS")
print("=" * 60)

if avg_gap > 0.1:
    print("\n⚠️  OVERFITTING DETECTED")
    print("   The model performs significantly better on training data")
    print("   than on validation data.")
    print("\n   Recommendations:")
    print("   • Increase regularization (reg_alpha, reg_lambda)")
    print("   • Reduce model complexity (max_depth)")
    print("   • Add more training data")
    print("   • Use cross-validation")
elif avg_gap < -0.05:
    print("\n⚠️  POSSIBLE UNDERFITTING")
    print("   The model performs worse on training data than expected.")
    print("\n   Recommendations:")
    print("   • Increase model complexity")
    print("   • Train for more epochs")
    print("   • Add more features")
elif val_metrics['accuracy'] < 0.7:
    print("\n⚠️  UNDERFITTING DETECTED")
    print("   The model has low accuracy on both sets.")
    print("\n   Recommendations:")
    print("   • Increase model complexity")
    print("   • Add more features")
    print("   • Check data quality")
else:
    print("\n✅ GOOD FIT")
    print("   The model generalizes well with minimal gap between")
    print("   training and validation performance.")

# Additional checks
print("\n" + "=" * 60)
print("📋 ADDITIONAL ANALYSIS")
print("=" * 60)

print(f"\n📊 Dataset Statistics:")
print(f"   Training samples: {len(y_train)} ({np.mean(y_train)*100:.1f}% positive)")
print(f"   Validation samples: {len(y_val)} ({np.mean(y_val)*100:.1f}% positive)")
print(f"   Train/Val ratio: {len(y_train)/(len(y_train)+len(y_val))*100:.0f}/{len(y_val)/(len(y_train)+len(y_val))*100:.0f}")

print(f"\n📊 Confusion Matrix Comparison:")
print(f"   Training  - TP: {train_metrics['true_positives']}, TN: {train_metrics['true_negatives']}, FP: {train_metrics['false_positives']}, FN: {train_metrics['false_negatives']}")
print(f"   Validation - TP: {val_metrics['true_positives']}, TN: {val_metrics['true_negatives']}, FP: {val_metrics['false_positives']}, FN: {val_metrics['false_negatives']}")

# Check if perfect scores (suspicious)
if train_metrics['accuracy'] == 1.0 and val_metrics['accuracy'] == 1.0:
    print("\n⚠️  WARNING: Perfect scores on both sets!")
    print("   This likely indicates:")
    print("   1. Synthetic data has very clear patterns (expected for demo)")
    print("   2. The task may be too easy for the model")
    print("   3. For real deployment, retrain with actual clinical data")
