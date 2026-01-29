"""Test regression model on test dataset"""
import numpy as np
import pandas as pd
from train_regression import create_windows_regression, WINDOW_SIZE
from feature_engineering import get_feature_names
from patchtst_encoder import create_encoder
from xgboost_regressor import ClinicalDeteriorationRegressor
import torch

print('='*60)
print('REGRESSION MODEL EVALUATION')
print('='*60)

# Load test data
df = pd.read_csv('data/test_data.csv')
windows, scores, pids, clinical = create_windows_regression(df, WINDOW_SIZE)

# Load models
encoder = create_encoder()
encoder.load_state_dict(torch.load('models/patchtst_encoder_regression.pt'))
encoder.eval()

reg = ClinicalDeteriorationRegressor()
reg.load('models/xgboost_regressor.json')

# Extract embeddings
embs = []
with torch.no_grad():
    for i in range(0, len(windows), 32):
        batch = torch.tensor(np.array(windows[i:i+32]), dtype=torch.float32)
        embs.append(encoder(batch).numpy())
X_emb = np.vstack(embs)

# Combine features
cnames = get_feature_names()
X_clin = np.array([[f.get(n,0) for n in cnames] for f in clinical])
X = np.hstack([X_emb, X_clin])
y = np.array(scores)

# Evaluate
m = reg.evaluate(X, y)

print()
print(f"RMSE: {m['rmse']:.2f}")
print(f"MAE: {m['mae']:.2f}")
print(f"R2 Score: {m['r2_score']:.3f}")
print()
print(f"Accuracy within ±5: {m['accuracy_within_5']:.1f}%")
print(f"Accuracy within ±10: {m['accuracy_within_10']:.1f}%")
print(f"Accuracy within ±15: {m['accuracy_within_15']:.1f}%")
print(f"Category Accuracy: {m['category_accuracy']:.1f}%")
print()
print(f"Test samples: {len(y)}")
print(f"Score range: [{y.min():.1f}, {y.max():.1f}]")
print(f"Mean predicted: {reg.predict(X).mean():.1f}")
print(f"Mean actual: {y.mean():.1f}")
