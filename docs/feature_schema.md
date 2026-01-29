# Feature Schema Documentation

## Overview
This document describes all features used in the Clinical Deterioration Prediction model.

---

## Feature Categories

### 1. PatchTST Embeddings (32 features)
| Feature | Type | Description |
|---------|------|-------------|
| `embed_0` to `embed_31` | float | Learned temporal representations from 6-hour vital sign windows |

---

### 2. Clinical Scores (3 features)

| Feature | Range | Description | Clinical Significance |
|---------|-------|-------------|----------------------|
| `qsofa_score` | 0-3 | Quick SOFA score | ≥2 suggests sepsis risk |
| `sirs_score` | 0-3 | SIRS criteria | ≥2 indicates systemic inflammation |
| `shock_index` | 0.5-2.0+ | HR / SBP ratio | >1.0 indicates hemodynamic instability |

**qSOFA Criteria:**
- Respiratory Rate ≥ 22: +1
- Systolic BP ≤ 100: +1
- Altered Mentation (simulated via SpO2 < 92 or HR > 120): +1

**SIRS Criteria:**
- Temperature > 38°C or < 36°C: +1
- Heart Rate > 90: +1
- Respiratory Rate > 20: +1

---

### 3. Percentage Change Features (6 features)
| Feature | Description |
|---------|-------------|
| `heart_rate_pct_change` | HR change from first to last hour (%) |
| `systolic_bp_pct_change` | SBP change from first to last hour (%) |
| `diastolic_bp_pct_change` | DBP change from first to last hour (%) |
| `respiratory_rate_pct_change` | RR change from first to last hour (%) |
| `spo2_pct_change` | SpO2 change from first to last hour (%) |
| `temperature_pct_change` | Temp change from first to last hour (%) |

---

### 4. Slope Features (6 features)
| Feature | Description |
|---------|-------------|
| `heart_rate_slope` | HR rate of change per hour |
| `systolic_bp_slope` | SBP rate of change per hour |
| `diastolic_bp_slope` | DBP rate of change per hour |
| `respiratory_rate_slope` | RR rate of change per hour |
| `spo2_slope` | SpO2 rate of change per hour |
| `temperature_slope` | Temp rate of change per hour |

---

### 5. Variance Features (6 features)
| Feature | Description |
|---------|-------------|
| `heart_rate_variance` | HR variability in window |
| `systolic_bp_variance` | SBP variability in window |
| `diastolic_bp_variance` | DBP variability in window |
| `respiratory_rate_variance` | RR variability in window |
| `spo2_variance` | SpO2 variability in window |
| `temperature_variance` | Temp variability in window |

---

### 6. Z-Score Features (6 features)
| Feature | Baseline (mean, std) | Description |
|---------|---------------------|-------------|
| `heart_rate_zscore` | (70, 10) | Deviation from normal HR |
| `systolic_bp_zscore` | (110, 10) | Deviation from normal SBP |
| `diastolic_bp_zscore` | (70, 8) | Deviation from normal DBP |
| `respiratory_rate_zscore` | (16, 3) | Deviation from normal RR |
| `spo2_zscore` | (98, 1.5) | Deviation from normal SpO2 |
| `temperature_zscore` | (36.8, 0.3) | Deviation from normal temp |

---

### 7. Min/Max Features (12 features)
| Feature | Description |
|---------|-------------|
| `{vital}_min` | Minimum value in 6-hour window |
| `{vital}_max` | Maximum value in 6-hour window |

---

### 8. Latest Values (6 features)
| Feature | Description |
|---------|-------------|
| `{vital}_latest` | Most recent vital sign value |

---

## Total Feature Count
- **PatchTST Embeddings**: 32
- **Clinical Scores**: 3
- **Percentage Change**: 6
- **Slopes**: 6
- **Variance**: 6
- **Z-Scores**: 6
- **Min/Max**: 12
- **Latest Values**: 6

**Total: 77 features**

---

## Risk Mapping

| Probability Range | Category | Color | Interpretation |
|------------------|----------|-------|----------------|
| 0% - 39% | LOW | 🟢 | Patient stable, routine monitoring |
| 40% - 69% | MODERATE | 🟡 | Increased vigilance recommended |
| 70% - 100% | HIGH | 🔴 | Immediate clinical review needed |

---

## Input Requirements

### Vital Signs DataFrame
```python
vitals_df = pd.DataFrame({
    'heart_rate': [...],        # bpm, 6 hourly readings
    'systolic_bp': [...],       # mmHg
    'diastolic_bp': [...],      # mmHg
    'respiratory_rate': [...],  # /min
    'spo2': [...],              # %
    'temperature': [...]        # °C
})
```

### Output Format
```python
{
    'risk_percentage': 73.5,
    'risk_category': 'HIGH',
    'explanation': 'Risk elevated due to...',
    'clinical_scores': {'qSOFA': 2, 'SIRS': 3, 'Shock_Index': 1.18},
    'top_risk_factors': [...]
}
```
