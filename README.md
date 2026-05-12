# Data Science Project: Iron Deficiency Anemia (IDA) Detection

## Overview
This project uses machine learning to classify types of anemia based on clinical blood test data. The dataset contains 1,000 patient records with features like Hemoglobin, RDW, MCV, Age, and Gender.

## Classification Target
- **Normal** — No anemia
- **ID** — Iron Deficiency (without anemia)
- **IDA** — Iron Deficiency Anemia

## Pipeline
1. **Data Ingestion & EDA** — Load data, explore distributions, correlation analysis
2. **Data Preprocessing** — Label encoding, KNN imputation, IQR outlier removal
3. **Data Splitting & Resampling** — 50/50 train-test split, StandardScaler, SMOTE
4. **Modeling** — Logistic Regression (baseline) + XGBoost with GridSearchCV
5. **Evaluation & Explainability** — Accuracy, Classification Report, Confusion Matrix, SHAP values

## Results
| Model | Accuracy |
|-------|----------|
| Logistic Regression (Baseline) | 97.80% |
| XGBoost (Tuned) | 99.20% |

## Files
- `anemia_analysis_fixed.ipynb` — Main notebook (cleaned & fixed version)
- `IDA_dataset.csv` — Clinical dataset (1,000 records)

## Tech Stack
- Python, Pandas, NumPy, Scikit-learn, XGBoost, SHAP, Seaborn, Matplotlib