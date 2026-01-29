"""
Visualization Script for Training vs Test Data and Model Performance
Creates comparison plots for model evaluation.
"""
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.decomposition import PCA

from feature_engineering import extract_window_features, get_feature_names
from patchtst_encoder import create_encoder, normalize_vitals
from xgboost_classifier import ClinicalDeteriorationClassifier
from sklearn.model_selection import train_test_split

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['font.size'] = 10

WINDOW_SIZE = 6


def load_and_prepare_data(csv_path, encoder, limit_patients=None):
    """Load data and prepare features"""
    df = pd.read_csv(csv_path)
    
    vital_cols = ['heart_rate', 'systolic_bp', 'diastolic_bp', 
                  'respiratory_rate', 'spo2', 'temperature']
    
    windows, labels, clinical_features = [], [], []
    patients = df['patient_id'].unique()
    
    if limit_patients:
        patients = patients[:limit_patients]
    
    for pid in patients:
        pdata = df[df['patient_id'] == pid].sort_values('timestamp')
        for i in range(len(pdata) - WINDOW_SIZE + 1):
            w = pdata.iloc[i:i + WINDOW_SIZE]
            windows.append(normalize_vitals(w[vital_cols].values))
            labels.append(w.iloc[-1]['label'])
            clinical_features.append(extract_window_features(w))
    
    # Extract embeddings
    embeddings = []
    encoder.eval()
    with torch.no_grad():
        for i in range(0, len(windows), 32):
            batch = torch.tensor(np.array(windows[i:i+32]), dtype=torch.float32)
            embs = encoder(batch).numpy()
            embeddings.append(embs)
    X_emb = np.vstack(embeddings)
    
    # Combine with clinical features
    cnames = get_feature_names()
    X_clin = np.array([[f.get(n, 0) for n in cnames] for f in clinical_features])
    X = np.hstack([X_emb, X_clin])
    y = np.array(labels)
    
    return X, y, X_emb


def main():
    print("=" * 60)
    print("📊 VISUALIZATION: Training vs Test Data")
    print("=" * 60)
    
    # Load encoder
    print("\n🧠 Loading models...")
    encoder = create_encoder()
    encoder.load_state_dict(torch.load('models/patchtst_encoder.pt'))
    encoder.eval()
    
    clf = ClinicalDeteriorationClassifier()
    clf.load('models/xgboost_model.json')
    
    # Load training data
    print("\n📊 Loading training data...")
    X_train, y_train, emb_train = load_and_prepare_data('data/training_data.csv', encoder)
    train_proba = clf.predict_proba(X_train)
    
    # Load test data
    print("📊 Loading test data...")
    X_test, y_test, emb_test = load_and_prepare_data('data/test_data.csv', encoder)
    test_proba = clf.predict_proba(X_test)
    
    print(f"\n   Training samples: {len(y_train)}")
    print(f"   Test samples: {len(y_test)}")
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 12))
    
    # 1. ROC Curves Comparison
    ax1 = fig.add_subplot(2, 3, 1)
    
    fpr_train, tpr_train, _ = roc_curve(y_train, train_proba)
    roc_auc_train = auc(fpr_train, tpr_train)
    ax1.plot(fpr_train, tpr_train, 'b-', linewidth=2, label=f'Training (AUC = {roc_auc_train:.3f})')
    
    fpr_test, tpr_test, _ = roc_curve(y_test, test_proba)
    roc_auc_test = auc(fpr_test, tpr_test)
    ax1.plot(fpr_test, tpr_test, 'r-', linewidth=2, label=f'Test (AUC = {roc_auc_test:.3f})')
    
    ax1.plot([0, 1], [0, 1], 'k--', linewidth=1)
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title('ROC Curves: Training vs Test')
    ax1.legend(loc='lower right')
    ax1.set_xlim([0, 1])
    ax1.set_ylim([0, 1])
    
    # 2. Precision-Recall Curves
    ax2 = fig.add_subplot(2, 3, 2)
    
    prec_train, rec_train, _ = precision_recall_curve(y_train, train_proba)
    ax2.plot(rec_train, prec_train, 'b-', linewidth=2, label='Training')
    
    prec_test, rec_test, _ = precision_recall_curve(y_test, test_proba)
    ax2.plot(rec_test, prec_test, 'r-', linewidth=2, label='Test')
    
    ax2.set_xlabel('Recall')
    ax2.set_ylabel('Precision')
    ax2.set_title('Precision-Recall Curves')
    ax2.legend(loc='lower left')
    
    # 3. Probability Distribution - Training
    ax3 = fig.add_subplot(2, 3, 3)
    
    ax3.hist(train_proba[y_train == 0], bins=30, alpha=0.7, color='green', 
             label='Stable (Train)', density=True)
    ax3.hist(train_proba[y_train == 1], bins=30, alpha=0.7, color='red', 
             label='Deteriorating (Train)', density=True)
    ax3.axvline(x=0.4, color='orange', linestyle='--', label='Moderate threshold')
    ax3.axvline(x=0.7, color='darkred', linestyle='--', label='High threshold')
    ax3.set_xlabel('Predicted Probability')
    ax3.set_ylabel('Density')
    ax3.set_title('Training Data: Probability Distribution')
    ax3.legend()
    
    # 4. Probability Distribution - Test
    ax4 = fig.add_subplot(2, 3, 4)
    
    ax4.hist(test_proba[y_test == 0], bins=30, alpha=0.7, color='green', 
             label='Stable (Test)', density=True)
    ax4.hist(test_proba[y_test == 1], bins=30, alpha=0.7, color='red', 
             label='Deteriorating (Test)', density=True)
    ax4.axvline(x=0.4, color='orange', linestyle='--', label='Moderate threshold')
    ax4.axvline(x=0.7, color='darkred', linestyle='--', label='High threshold')
    ax4.set_xlabel('Predicted Probability')
    ax4.set_ylabel('Density')
    ax4.set_title('Test Data: Probability Distribution')
    ax4.legend()
    
    # 5. PCA of Embeddings - Training
    ax5 = fig.add_subplot(2, 3, 5)
    
    pca = PCA(n_components=2)
    emb_train_2d = pca.fit_transform(emb_train)
    
    scatter1 = ax5.scatter(emb_train_2d[y_train == 0, 0], emb_train_2d[y_train == 0, 1], 
                           c='green', alpha=0.5, s=10, label='Stable')
    scatter2 = ax5.scatter(emb_train_2d[y_train == 1, 0], emb_train_2d[y_train == 1, 1], 
                           c='red', alpha=0.5, s=10, label='Deteriorating')
    ax5.set_xlabel('PCA Component 1')
    ax5.set_ylabel('PCA Component 2')
    ax5.set_title('Training: PatchTST Embeddings (PCA)')
    ax5.legend()
    
    # 6. PCA of Embeddings - Test
    ax6 = fig.add_subplot(2, 3, 6)
    
    emb_test_2d = pca.transform(emb_test)  # Use same PCA transform
    
    ax6.scatter(emb_test_2d[y_test == 0, 0], emb_test_2d[y_test == 0, 1], 
                c='green', alpha=0.5, s=10, label='Stable')
    ax6.scatter(emb_test_2d[y_test == 1, 0], emb_test_2d[y_test == 1, 1], 
                c='red', alpha=0.5, s=10, label='Deteriorating')
    ax6.set_xlabel('PCA Component 1')
    ax6.set_ylabel('PCA Component 2')
    ax6.set_title('Test: PatchTST Embeddings (PCA)')
    ax6.legend()
    
    plt.tight_layout()
    plt.savefig('plots/train_test_comparison.png', dpi=150, bbox_inches='tight')
    print(f"\n✅ Saved: plots/train_test_comparison.png")
    
    # Create second figure for additional plots
    fig2 = plt.figure(figsize=(14, 5))
    
    # 7. Confusion Matrix Comparison (as bar chart)
    ax7 = fig2.add_subplot(1, 3, 1)
    
    train_metrics = clf.evaluate(X_train, y_train)
    test_metrics = clf.evaluate(X_test, y_test)
    
    metrics_names = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision']
    train_vals = [train_metrics['accuracy'], train_metrics['sensitivity'], 
                  train_metrics['specificity'], train_metrics['precision']]
    test_vals = [test_metrics['accuracy'], test_metrics['sensitivity'], 
                 test_metrics['specificity'], test_metrics['precision']]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    bars1 = ax7.bar(x - width/2, [v*100 for v in train_vals], width, label='Training', color='steelblue')
    bars2 = ax7.bar(x + width/2, [v*100 for v in test_vals], width, label='Test', color='coral')
    
    ax7.set_ylabel('Percentage (%)')
    ax7.set_title('Metrics Comparison: Training vs Test')
    ax7.set_xticks(x)
    ax7.set_xticklabels(metrics_names)
    ax7.legend()
    ax7.set_ylim([0, 105])
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax7.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        height = bar.get_height()
        ax7.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
    
    # 8. Risk Category Distribution
    ax8 = fig2.add_subplot(1, 3, 2)
    
    train_low = sum(1 for p in train_proba if p < 0.4) / len(train_proba) * 100
    train_mod = sum(1 for p in train_proba if 0.4 <= p < 0.7) / len(train_proba) * 100
    train_high = sum(1 for p in train_proba if p >= 0.7) / len(train_proba) * 100
    
    test_low = sum(1 for p in test_proba if p < 0.4) / len(test_proba) * 100
    test_mod = sum(1 for p in test_proba if 0.4 <= p < 0.7) / len(test_proba) * 100
    test_high = sum(1 for p in test_proba if p >= 0.7) / len(test_proba) * 100
    
    categories = ['LOW', 'MODERATE', 'HIGH']
    train_cats = [train_low, train_mod, train_high]
    test_cats = [test_low, test_mod, test_high]
    
    x = np.arange(len(categories))
    bars3 = ax8.bar(x - width/2, train_cats, width, label='Training', color=['forestgreen', 'gold', 'crimson'][0])
    bars4 = ax8.bar(x + width/2, test_cats, width, label='Test', color='lightcoral')
    
    # Color bars individually
    bars3[0].set_color('forestgreen')
    bars3[1].set_color('gold')
    bars3[2].set_color('crimson')
    bars4[0].set_color('lightgreen')
    bars4[1].set_color('khaki')
    bars4[2].set_color('lightcoral')
    
    ax8.set_ylabel('Percentage (%)')
    ax8.set_title('Risk Category Distribution')
    ax8.set_xticks(x)
    ax8.set_xticklabels(['🟢 LOW', '🟡 MODERATE', '🔴 HIGH'])
    
    # 9. Class Balance
    ax9 = fig2.add_subplot(1, 3, 3)
    
    train_pos = np.mean(y_train) * 100
    train_neg = (1 - np.mean(y_train)) * 100
    test_pos = np.mean(y_test) * 100
    test_neg = (1 - np.mean(y_test)) * 100
    
    x = np.arange(2)
    width = 0.35
    
    ax9.bar(x - width/2, [train_neg, train_pos], width, label='Training', color='steelblue')
    ax9.bar(x + width/2, [test_neg, test_pos], width, label='Test', color='coral')
    
    ax9.set_ylabel('Percentage (%)')
    ax9.set_title('Class Distribution')
    ax9.set_xticks(x)
    ax9.set_xticklabels(['Stable (0)', 'Deteriorating (1)'])
    ax9.legend()
    
    plt.tight_layout()
    plt.savefig('plots/metrics_comparison.png', dpi=150, bbox_inches='tight')
    print(f"✅ Saved: plots/metrics_comparison.png")
    
    print("\n" + "=" * 60)
    print("📊 All plots saved to plots/ directory")
    print("=" * 60)
    
    # Plots saved, no interactive display needed
    # plt.show()


if __name__ == "__main__":
    import os
    os.makedirs('plots', exist_ok=True)
    main()
