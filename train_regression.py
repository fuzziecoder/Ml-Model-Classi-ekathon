"""
Regression Training Pipeline for Clinical Deterioration Prediction
Trains PatchTST encoder and XGBoost REGRESSOR for continuous risk score prediction.
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Import our modules
from data_generator import generate_full_dataset
from feature_engineering import extract_window_features, get_feature_names, VITAL_COLUMNS
from patchtst_encoder import PatchTSTEncoder, create_encoder, normalize_vitals, prepare_input
from xgboost_regressor import ClinicalDeteriorationRegressor, calculate_continuous_risk_score


# Configuration
WINDOW_SIZE = 6
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 0.001
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class VitalsDataset(Dataset):
    """Dataset for vital sign windows"""
    
    def __init__(self, windows, risk_scores):
        self.windows = windows
        self.risk_scores = risk_scores
    
    def __len__(self):
        return len(self.windows)
    
    def __getitem__(self, idx):
        window = torch.tensor(self.windows[idx], dtype=torch.float32)
        score = torch.tensor(self.risk_scores[idx], dtype=torch.float32)
        return window, score


def calculate_window_risk_score(window_df):
    """
    Calculate continuous risk score (0-100) for a window based on vitals.
    Uses weighted combination of current values and trends.
    """
    score = 0
    
    # Get latest vitals
    latest = window_df.iloc[-1]
    first = window_df.iloc[0]
    
    # Current vital contributions
    hr = latest['heart_rate']
    sbp = latest['systolic_bp']
    dbp = latest['diastolic_bp']
    rr = latest['respiratory_rate']
    spo2 = latest['spo2']
    temp = latest['temperature']
    
    # Heart rate (0-20 points)
    if hr < 60:
        score += min(10, (60 - hr) / 2)
    elif hr > 100:
        score += min(20, (hr - 100) / 2.5)
    
    # Blood pressure (0-25 points)
    if sbp < 90:
        score += min(25, (90 - sbp) / 1.5)
    elif sbp > 140:
        score += min(10, (sbp - 140) / 3)
    
    # Respiratory rate (0-20 points)
    if rr < 12:
        score += min(8, (12 - rr) * 2)
    elif rr > 22:
        score += min(20, (rr - 22) * 2)
    
    # SpO2 (0-25 points) - most critical
    if spo2 < 95:
        score += min(25, (95 - spo2) * 2.5)
    
    # Temperature (0-10 points)
    if temp < 36:
        score += min(5, (36 - temp) * 3)
    elif temp > 38:
        score += min(10, (temp - 38) * 4)
    
    # Trend contributions (additional 0-30 points)
    # Check if vitals are trending in wrong direction
    
    hr_change = hr - first['heart_rate']
    if hr_change > 20:
        score += min(10, hr_change / 3)
    
    sbp_change = first['systolic_bp'] - sbp  # Positive = BP dropping
    if sbp_change > 15:
        score += min(10, sbp_change / 2)
    
    spo2_change = first['spo2'] - spo2  # Positive = SpO2 dropping
    if spo2_change > 3:
        score += min(10, spo2_change * 2)
    
    # Shock Index contribution
    shock_index = hr / sbp if sbp > 0 else 1.5
    if shock_index > 1.0:
        score += min(15, (shock_index - 1.0) * 20)
    
    return min(100, max(0, score))


def create_windows_regression(df, window_size=6):
    """
    Create sliding windows with continuous risk scores for regression.
    """
    windows = []
    risk_scores = []
    patient_ids = []
    clinical_features = []
    
    vital_cols = ['heart_rate', 'systolic_bp', 'diastolic_bp', 
                  'respiratory_rate', 'spo2', 'temperature']
    
    for patient_id in df['patient_id'].unique():
        patient_df = df[df['patient_id'] == patient_id].sort_values('timestamp')
        
        if len(patient_df) < window_size:
            continue
        
        for i in range(len(patient_df) - window_size + 1):
            window_df = patient_df.iloc[i:i + window_size]
            
            # Extract vitals array
            vitals_array = window_df[vital_cols].values
            normalized = normalize_vitals(vitals_array)
            
            # Calculate continuous risk score
            risk_score = calculate_window_risk_score(window_df)
            
            # Extract clinical features
            features = extract_window_features(window_df)
            
            windows.append(normalized)
            risk_scores.append(risk_score)
            patient_ids.append(patient_id)
            clinical_features.append(features)
    
    return windows, risk_scores, patient_ids, clinical_features


def train_encoder_regression(encoder, train_loader, val_loader, epochs=25, lr=0.001, device='cpu'):
    """
    Train PatchTST encoder using reconstruction + risk score prediction.
    """
    encoder = encoder.to(device)
    
    # Reconstruction + regression head
    decoder = nn.Sequential(
        nn.Linear(encoder.embed_dim, 64),
        nn.ReLU(),
        nn.Linear(64, WINDOW_SIZE * len(VITAL_COLUMNS))
    ).to(device)
    
    risk_head = nn.Sequential(
        nn.Linear(encoder.embed_dim, 32),
        nn.ReLU(),
        nn.Linear(32, 1)
    ).to(device)
    
    params = list(encoder.parameters()) + list(decoder.parameters()) + list(risk_head.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    recon_criterion = nn.MSELoss()
    risk_criterion = nn.MSELoss()
    
    best_loss = float('inf')
    
    for epoch in range(epochs):
        # Training
        encoder.train()
        decoder.train()
        risk_head.train()
        train_loss = 0
        
        for batch_x, batch_risk in train_loader:
            batch_x = batch_x.to(device)
            batch_risk = batch_risk.to(device).unsqueeze(1)
            target = batch_x.reshape(batch_x.size(0), -1)
            
            optimizer.zero_grad()
            
            embedding = encoder(batch_x)
            reconstruction = decoder(embedding)
            risk_pred = risk_head(embedding)
            
            recon_loss = recon_criterion(reconstruction, target)
            risk_loss = risk_criterion(risk_pred, batch_risk)
            
            # Combined loss
            loss = recon_loss + 0.5 * risk_loss
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        encoder.eval()
        decoder.eval()
        risk_head.eval()
        val_loss = 0
        
        with torch.no_grad():
            for batch_x, batch_risk in val_loader:
                batch_x = batch_x.to(device)
                batch_risk = batch_risk.to(device).unsqueeze(1)
                target = batch_x.reshape(batch_x.size(0), -1)
                
                embedding = encoder(batch_x)
                reconstruction = decoder(embedding)
                risk_pred = risk_head(embedding)
                
                recon_loss = recon_criterion(reconstruction, target)
                risk_loss = risk_criterion(risk_pred, batch_risk)
                
                loss = recon_loss + 0.5 * risk_loss
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        scheduler.step()
        
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(encoder.state_dict(), 'models/patchtst_encoder_regression.pt')
        
        if (epoch + 1) % 5 == 0:
            print(f"   Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
    
    # Load best model
    encoder.load_state_dict(torch.load('models/patchtst_encoder_regression.pt'))
    encoder.eval()
    
    return encoder


def extract_embeddings(encoder, windows, device='cpu'):
    """Extract embeddings from trained encoder"""
    encoder.eval()
    encoder = encoder.to(device)
    
    embeddings = []
    
    with torch.no_grad():
        for i in range(0, len(windows), BATCH_SIZE):
            batch = windows[i:i + BATCH_SIZE]
            batch_tensor = torch.tensor(np.array(batch), dtype=torch.float32).to(device)
            
            emb = encoder(batch_tensor)
            embeddings.append(emb.cpu().numpy())
    
    return np.vstack(embeddings)


def prepare_feature_matrix(embeddings, clinical_features):
    """Combine embeddings with clinical features into feature matrix"""
    
    clinical_names = get_feature_names()
    
    clinical_matrix = []
    for feat_dict in clinical_features:
        row = [feat_dict.get(name, 0) for name in clinical_names]
        clinical_matrix.append(row)
    
    clinical_matrix = np.array(clinical_matrix)
    X = np.hstack([embeddings, clinical_matrix])
    
    embed_names = [f'embed_{i}' for i in range(embeddings.shape[1])]
    feature_names = embed_names + clinical_names
    
    return X, feature_names


def run_regression_pipeline():
    """Run the complete regression training pipeline"""
    
    print("=" * 60)
    print("🏥 Clinical Deterioration Prediction - REGRESSION Pipeline")
    print("=" * 60)
    
    # Step 1: Generate or load data
    print("\n📊 Step 1: Loading/Generating Data...")
    
    data_path = "data/training_data.csv"
    if os.path.exists(data_path):
        print(f"   Loading existing data from {data_path}")
        df = pd.read_csv(data_path)
    else:
        print("   Generating new training data...")
        df = generate_full_dataset()
    
    print(f"   Total records: {len(df)}")
    print(f"   Unique patients: {df['patient_id'].nunique()}")
    
    # Step 2: Create windows with continuous risk scores
    print("\n🪟 Step 2: Creating Time Windows with Risk Scores...")
    windows, risk_scores, patient_ids, clinical_features = create_windows_regression(df, WINDOW_SIZE)
    
    risk_scores = np.array(risk_scores)
    print(f"   Created {len(windows)} windows")
    print(f"   Risk score range: [{risk_scores.min():.1f}, {risk_scores.max():.1f}]")
    print(f"   Risk score mean: {risk_scores.mean():.1f}")
    print(f"   Risk score std: {risk_scores.std():.1f}")
    
    # Step 3: Patient-wise split
    print("\n✂️ Step 3: Patient-wise Data Split...")
    unique_patients = list(set(patient_ids))
    train_patients, val_patients = train_test_split(
        unique_patients, test_size=0.3, random_state=42
    )
    
    train_mask = [p in train_patients for p in patient_ids]
    val_mask = [p in val_patients for p in patient_ids]
    
    train_windows = [w for w, m in zip(windows, train_mask) if m]
    train_scores = [s for s, m in zip(risk_scores, train_mask) if m]
    train_clinical = [f for f, m in zip(clinical_features, train_mask) if m]
    
    val_windows = [w for w, m in zip(windows, val_mask) if m]
    val_scores = [s for s, m in zip(risk_scores, val_mask) if m]
    val_clinical = [f for f, m in zip(clinical_features, val_mask) if m]
    
    print(f"   Train: {len(train_windows)} windows from {len(train_patients)} patients")
    print(f"   Val: {len(val_windows)} windows from {len(val_patients)} patients")
    
    # Step 4: Train PatchTST Encoder
    print("\n🧠 Step 4: Training PatchTST Encoder (Regression-optimized)...")
    
    train_dataset = VitalsDataset(train_windows, train_scores)
    val_dataset = VitalsDataset(val_windows, val_scores)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    
    encoder = create_encoder()
    encoder = train_encoder_regression(encoder, train_loader, val_loader, epochs=EPOCHS, device=DEVICE)
    
    print(f"   ✅ Encoder trained and saved to models/patchtst_encoder_regression.pt")
    
    # Step 5: Extract embeddings
    print("\n🔮 Step 5: Extracting Embeddings...")
    train_embeddings = extract_embeddings(encoder, train_windows, DEVICE)
    val_embeddings = extract_embeddings(encoder, val_windows, DEVICE)
    
    print(f"   Embedding dimension: {train_embeddings.shape[1]}")
    
    # Step 6: Prepare feature matrix
    print("\n🔧 Step 6: Preparing Feature Matrix...")
    X_train, feature_names = prepare_feature_matrix(train_embeddings, train_clinical)
    X_val, _ = prepare_feature_matrix(val_embeddings, val_clinical)
    
    y_train = np.array(train_scores)
    y_val = np.array(val_scores)
    
    print(f"   Feature dimension: {X_train.shape[1]}")
    
    # Step 7: Train XGBoost Regressor
    print("\n🌲 Step 7: Training XGBoost Regressor...")
    
    regressor = ClinicalDeteriorationRegressor()
    regressor.train(X_train, y_train, X_val, y_val, feature_names=feature_names)
    
    # Step 8: Evaluate
    print("\n📈 Step 8: Evaluation...")
    metrics = regressor.evaluate(X_val, y_val)
    
    print(f"\n   📊 Validation Metrics:")
    print(f"   ├─ RMSE: {metrics['rmse']:.2f}")
    print(f"   ├─ MAE: {metrics['mae']:.2f}")
    print(f"   ├─ R² Score: {metrics['r2_score']:.3f}")
    print(f"   ├─ Accuracy (±5): {metrics['accuracy_within_5']:.1f}%")
    print(f"   ├─ Accuracy (±10): {metrics['accuracy_within_10']:.1f}%")
    print(f"   ├─ Accuracy (±15): {metrics['accuracy_within_15']:.1f}%")
    print(f"   └─ Category Accuracy: {metrics['category_accuracy']:.1f}%")
    
    # Step 9: Save model
    print("\n💾 Step 9: Saving Models...")
    regressor.save("models/xgboost_regressor.json")
    
    # Save feature names
    import json
    with open("models/feature_schema_regression.json", 'w') as f:
        json.dump({
            'feature_names': feature_names,
            'embedding_dim': int(train_embeddings.shape[1]),
            'clinical_feature_count': int(len(get_feature_names())),
            'window_size': int(WINDOW_SIZE),
            'vital_columns': list(VITAL_COLUMNS),
            'model_type': 'regression',
            'risk_score_range': [0, 100]
        }, f, indent=2)
    
    print(f"   ✅ Feature schema saved to models/feature_schema_regression.json")
    
    # Top features
    print("\n🎯 Top 15 Important Features:")
    for i, (name, importance) in enumerate(regressor.get_top_features(15), 1):
        print(f"   {i:2d}. {name}: {importance:.4f}")
    
    print("\n" + "=" * 60)
    print("✅ Regression Training Pipeline Complete!")
    print("=" * 60)
    
    return encoder, regressor, feature_names


if __name__ == "__main__":
    encoder, regressor, feature_names = run_regression_pipeline()
