# Cancer Diagnosis Prediction

This project predicts whether a tumor is **malignant** or **benign** using the Breast Cancer dataset. It demonstrates a full machine learning workflow including data preprocessing, model training, evaluation, and explainability.

## Dataset
- File: `data/Cancer_Data.csv`  
- Source: Kaggle / UCI Breast Cancer dataset  
- Features: 30 numeric features (radius, texture, perimeter, area, smoothness, etc.)  
- Target: `diagnosis` (B = Benign, M = Malignant)

## Model
- **Random Forest Classifier** with hyperparameter tuning  
- Handles missing values using an **imputer**  
- **SHAP** used for feature importance and explainability

## Results
- **Accuracy:** 97%  
- **ROC-AUC:** 0.99  

**Classification Report:**

| Class      | Precision | Recall | F1-Score |
|------------|-----------|--------|----------|
| Benign     | 0.96      | 1.0    | 0.98     |
| Malignant  | 1.0       | 0.93   | 0.96     |

- **Key Features (SHAP):** `radius_worst`, `perimeter_worst`, `concave points_mean`, etc.

![SHAP Feature Importance](saved_models/shap_feature_importance.png)

## How to Run
```bash
cd src
python main.py
