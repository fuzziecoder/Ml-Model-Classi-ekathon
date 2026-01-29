# Clinical Deterioration Prediction - Hybrid ML Model

A **PatchTST + XGBoost** hybrid machine learning model for early clinical deterioration risk prediction.

## 🎯 Overview

This project implements a hybrid deep learning + gradient boosting approach to predict patient deterioration from vital signs. It's designed for clinical pilot deployment and hackathon demonstrations.

## 🏗️ Architecture

```
[ 6-Hour Vital Window ]
         ↓
[ PatchTST Encoder (32-dim embeddings) ]
         ↓
[ Clinical Feature Engineering (45 features) ]
         ↓
[ Feature Concatenation (77 total) ]
         ↓
[ XGBoost Classifier ]
         ↓
[ Risk % + Category + Explanation ]
```

## 📊 Features

- **PatchTST Encoder**: Lightweight transformer for temporal pattern learning
- **Clinical Scores**: qSOFA, SIRS, Shock Index
- **Feature Engineering**: Trend analysis, variance, z-scores
- **Explainable**: Human-readable risk explanations
- **Risk Categories**: LOW (🟢), MODERATE (🟡), HIGH (🔴)

## 🚀 Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Training

```bash
python train_pipeline.py
```

### Run Demo

```bash
python demo.py
```

### Inference

```python
from inference import predict_deterioration_risk
import pandas as pd

vitals = pd.DataFrame({
    'heart_rate': [85, 95, 105, 115, 125, 135],
    'systolic_bp': [110, 102, 95, 88, 82, 78],
    'diastolic_bp': [72, 68, 62, 55, 50, 45],
    'respiratory_rate': [18, 20, 22, 25, 28, 32],
    'spo2': [97, 95, 93, 91, 89, 87],
    'temperature': [37.2, 37.8, 38.4, 39.0, 39.4, 39.8]
})

result = predict_deterioration_risk(vitals)
print(f"Risk: {result['risk_percentage']}% - {result['risk_category']}")
```

## 📁 Project Structure

```
├── data_generator.py       # Synthetic data generation
├── feature_engineering.py  # Clinical feature extraction
├── patchtst_encoder.py     # PatchTST transformer encoder
├── xgboost_classifier.py   # XGBoost classifier
├── train_pipeline.py       # End-to-end training
├── inference.py            # Prediction API
├── demo.py                 # Interactive demo
├── plot_comparison.py      # Visualization
├── models/                 # Trained models
│   ├── patchtst_encoder.pt
│   ├── xgboost_model.json
│   └── feature_schema.json
├── data/                   # Datasets
├── plots/                  # Generated visualizations
└── docs/                   # Documentation
```

## 📈 Performance

| Metric | Training | Test |
|--------|----------|------|
| Accuracy | 100% | 95-98% |
| AUC-ROC | 1.000 | 0.996 |
| Sensitivity | 100% | 98.7% |
| Specificity | 100% | 94.4% |

## ⚕️ Disclaimer

This is a **risk prioritization tool**, NOT a diagnostic system. Clinical judgment should always be applied.

## 📝 License

MIT License
