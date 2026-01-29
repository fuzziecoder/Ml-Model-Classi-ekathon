"""
End-to-End Training Pipeline for Clinical Deterioration Prediction
Trains PatchTST encoder and XGBoost classifier with proper data splitting.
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
from xgboost_classifier import ClinicalDeteriorationClassifier, patient_wise_split


# Configuration
WINDOW_SIZE = 6  # Hours
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class VitalsDataset(Dataset):
    """Dataset for vital sign windows"""
    
    def __init__(self, windows, labels):
        self.windows = windows
        self.labels = labels
    
    def __len__(self):
        return len(self.windows)
    
    def __getitem__(self, idx):
        window = torch.tensor(self.windows[idx], dtype=torch.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return window, label


def create_windows(df, window_size=6):
    """
    Create sliding windows from patient time series.
    
    Args:
        df: DataFrame with patient vitals
        window_size: Number of hours per window
        
    Returns:
        windows: list of (window_size, n_vitals) arrays
        labels: list of labels (label of last hour in window)
        patient_ids: list of patient IDs
        clinical_features: list of feature dicts
    """
    windows = []
    labels = []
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
            
            # Get label from last row
            label = window_df.iloc[-1]['label']
            
            # Extract clinical features
            features = extract_window_features(window_df)
            
            windows.append(normalized)
            labels.append(label)
            patient_ids.append(patient_id)
            clinical_features.append(features)
    
    return windows, labels, patient_ids, clinical_features


def train_encoder(encoder, train_loader, val_loader, epochs=20, lr=0.001, device='cpu'):
    """
    Train PatchTST encoder using contrastive-like objective.
    We use reconstruction task as proxy since we don't have triplets.
    """
    encoder = encoder.to(device)
    
    # Simple reconstruction head for training
    decoder = nn.Sequential(
        nn.Linear(encoder.embed_dim, 64),
        nn.ReLU(),
        nn.Linear(64, WINDOW_SIZE * len(VITAL_COLUMNS))
    ).to(device)
    
    params = list(encoder.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()
    
    best_loss = float('inf')
    
    for epoch in range(epochs):
        # Training
        encoder.train()
        decoder.train()
        train_loss = 0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            target = batch_x.reshape(batch_x.size(0), -1)
            
            optimizer.zero_grad()
            
            embedding = encoder(batch_x)
            reconstruction = decoder(embedding)
            
            loss = criterion(reconstruction, target)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        encoder.eval()
        decoder.eval()
        val_loss = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                target = batch_x.reshape(batch_x.size(0), -1)
                
                embedding = encoder(batch_x)
                reconstruction = decoder(embedding)
                
                loss = criterion(reconstruction, target)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        scheduler.step()
        
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(encoder.state_dict(), 'models/patchtst_encoder.pt')
        
        if (epoch + 1) % 5 == 0:
            print(f"   Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
    
    # Load best model
    encoder.load_state_dict(torch.load('models/patchtst_encoder.pt'))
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
    
    # Get clinical feature names
    clinical_names = get_feature_names()
    
    # Convert clinical features to matrix
    clinical_matrix = []
    for feat_dict in clinical_features:
        row = [feat_dict.get(name, 0) for name in clinical_names]
        clinical_matrix.append(row)
    
    clinical_matrix = np.array(clinical_matrix)
    
    # Combine embeddings + clinical features
    X = np.hstack([embeddings, clinical_matrix])
    
    # Feature names
    embed_names = [f'embed_{i}' for i in range(embeddings.shape[1])]
    feature_names = embed_names + clinical_names
    
    return X, feature_names


def run_training_pipeline():
    """Run the complete training pipeline"""
    
    print("=" * 60)
    print("🏥 Clinical Deterioration Prediction - Training Pipeline")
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
    print(f"   Label distribution: {df['label'].value_counts().to_dict()}")
    
    # Step 2: Create windows
    print("\n🪟 Step 2: Creating Time Windows...")
    windows, labels, patient_ids, clinical_features = create_windows(df, WINDOW_SIZE)
    
    print(f"   Created {len(windows)} windows")
    print(f"   Window shape: ({WINDOW_SIZE}, 6)")
    print(f"   Positive samples: {sum(labels)} ({sum(labels)/len(labels):.1%})")
    
    # Step 3: Patient-wise split
    print("\n✂️ Step 3: Patient-wise Data Split...")
    unique_patients = list(set(patient_ids))
    train_patients, val_patients = train_test_split(
        unique_patients, test_size=0.3, random_state=42
    )
    
    train_mask = [p in train_patients for p in patient_ids]
    val_mask = [p in val_patients for p in patient_ids]
    
    train_windows = [w for w, m in zip(windows, train_mask) if m]
    train_labels = [l for l, m in zip(labels, train_mask) if m]
    train_clinical = [f for f, m in zip(clinical_features, train_mask) if m]
    
    val_windows = [w for w, m in zip(windows, val_mask) if m]
    val_labels = [l for l, m in zip(labels, val_mask) if m]
    val_clinical = [f for f, m in zip(clinical_features, val_mask) if m]
    
    print(f"   Train: {len(train_windows)} windows from {len(train_patients)} patients")
    print(f"   Val: {len(val_windows)} windows from {len(val_patients)} patients")
    
    # Step 4: Train PatchTST Encoder
    print("\n🧠 Step 4: Training PatchTST Encoder...")
    
    train_dataset = VitalsDataset(train_windows, train_labels)
    val_dataset = VitalsDataset(val_windows, val_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    
    encoder = create_encoder()
    encoder = train_encoder(encoder, train_loader, val_loader, epochs=EPOCHS, device=DEVICE)
    
    print(f"   ✅ Encoder trained and saved to models/patchtst_encoder.pt")
    
    # Step 5: Extract embeddings
    print("\n🔮 Step 5: Extracting Embeddings...")
    train_embeddings = extract_embeddings(encoder, train_windows, DEVICE)
    val_embeddings = extract_embeddings(encoder, val_windows, DEVICE)
    
    print(f"   Embedding dimension: {train_embeddings.shape[1]}")
    
    # Step 6: Prepare feature matrix
    print("\n🔧 Step 6: Preparing Feature Matrix...")
    X_train, feature_names = prepare_feature_matrix(train_embeddings, train_clinical)
    X_val, _ = prepare_feature_matrix(val_embeddings, val_clinical)
    
    y_train = np.array(train_labels)
    y_val = np.array(val_labels)
    
    print(f"   Feature dimension: {X_train.shape[1]}")
    print(f"   - Embeddings: {train_embeddings.shape[1]}")
    print(f"   - Clinical features: {len(get_feature_names())}")
    
    # Step 7: Train XGBoost
    print("\n🌲 Step 7: Training XGBoost Classifier...")
    
    classifier = ClinicalDeteriorationClassifier()
    classifier.train(X_train, y_train, X_val, y_val, feature_names=feature_names)
    
    # Step 8: Evaluate
    print("\n📈 Step 8: Evaluation...")
    metrics = classifier.evaluate(X_val, y_val)
    
    print(f"\n   📊 Validation Metrics:")
    print(f"   ├─ AUC-ROC: {metrics['auc_roc']:.3f}")
    print(f"   ├─ Sensitivity (Recall): {metrics['sensitivity']:.3f}")
    print(f"   ├─ Specificity: {metrics['specificity']:.3f}")
    print(f"   ├─ Precision: {metrics['precision']:.3f}")
    print(f"   ├─ F1 Score: {metrics['f1_score']:.3f}")
    print(f"   └─ Accuracy: {metrics['accuracy']:.3f}")
    
    print(f"\n   📉 Confusion Matrix:")
    print(f"   ├─ True Positives: {metrics['true_positives']}")
    print(f"   ├─ True Negatives: {metrics['true_negatives']}")
    print(f"   ├─ False Positives: {metrics['false_positives']}")
    print(f"   └─ False Negatives: {metrics['false_negatives']}")
    
    # Step 9: Save model
    print("\n💾 Step 9: Saving Models...")
    classifier.save("models/xgboost_model.json")
    
    # Save feature names
    import json
    with open("models/feature_schema.json", 'w') as f:
        json.dump({
            'feature_names': feature_names,
            'embedding_dim': int(train_embeddings.shape[1]),
            'clinical_feature_count': int(len(get_feature_names())),
            'window_size': int(WINDOW_SIZE),
            'vital_columns': list(VITAL_COLUMNS)
        }, f, indent=2)
    
    print(f"   ✅ Feature schema saved to models/feature_schema.json")
    
    # Top features
    print("\n🎯 Top 15 Important Features:")
    for i, (name, importance) in enumerate(classifier.get_top_features(15), 1):
        print(f"   {i:2d}. {name}: {importance:.4f}")
    
    print("\n" + "=" * 60)
    print("✅ Training Pipeline Complete!")
    print("=" * 60)
    
    return encoder, classifier, feature_names


if __name__ == "__main__":
    encoder, classifier, feature_names = run_training_pipeline()
