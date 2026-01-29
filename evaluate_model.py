"""Quick script to evaluate model performance"""
import numpy as np
import pandas as pd
from train_pipeline import create_windows, WINDOW_SIZE
from feature_engineering import get_feature_names
from patchtst_encoder import create_encoder
from xgboost_classifier import ClinicalDeteriorationClassifier
import torch
from sklearn.model_selection import train_test_split

# Load data
df = pd.read_csv('data/training_data.csv')
windows, labels, patient_ids, clinical_features = create_windows(df, WINDOW_SIZE)

# Patient-wise split (same as training)
unique_patients = list(set(patient_ids))
train_patients, val_patients = train_test_split(unique_patients, test_size=0.3, random_state=42)

val_mask = [p in val_patients for p in patient_ids]
val_windows = [w for w, m in zip(windows, val_mask) if m]
val_labels = [l for l, m in zip(labels, val_mask) if m]
val_clinical = [f for f, m in zip(clinical_features, val_mask) if m]

# Load encoder and extract embeddings
encoder = create_encoder()
encoder.load_state_dict(torch.load('models/patchtst_encoder.pt'))
encoder.eval()

embeddings = []
with torch.no_grad():
    for i in range(0, len(val_windows), 32):
        batch = val_windows[i:i+32]
        batch_tensor = torch.tensor(np.array(batch), dtype=torch.float32)
        emb = encoder(batch_tensor)
        embeddings.append(emb.numpy())
val_embeddings = np.vstack(embeddings)

# Prepare features
clinical_names = get_feature_names()
clinical_matrix = [[f.get(name, 0) for name in clinical_names] for f in val_clinical]
X_val = np.hstack([val_embeddings, np.array(clinical_matrix)])
y_val = np.array(val_labels)

# Load classifier and evaluate
clf = ClinicalDeteriorationClassifier()
clf.load('models/xgboost_model.json')
metrics = clf.evaluate(X_val, y_val)

print('=' * 50)
print('MODEL PERFORMANCE METRICS')
print('=' * 50)
print(f'\nAccuracy: {metrics["accuracy"]*100:.1f}%')
print(f'\nAUC-ROC: {metrics["auc_roc"]:.3f}')
print(f'\nDetailed Metrics:')
print(f'   Sensitivity (Recall): {metrics["sensitivity"]*100:.1f}%')
print(f'   Specificity: {metrics["specificity"]*100:.1f}%')
print(f'   Precision: {metrics["precision"]*100:.1f}%')
print(f'   F1 Score: {metrics["f1_score"]:.3f}')
print(f'\nConfusion Matrix:')
print(f'   True Positives: {metrics["true_positives"]}')
print(f'   True Negatives: {metrics["true_negatives"]}')
print(f'   False Positives: {metrics["false_positives"]}')
print(f'   False Negatives: {metrics["false_negatives"]}')
print(f'\nValidation Set: {len(y_val)} samples')
print(f'   Positive rate: {np.mean(y_val)*100:.1f}%')
