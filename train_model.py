import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(BASE_DIR, 'cardio_train.csv')

# 1. Load dataset
df_raw = pd.read_csv(csv_path, sep=';')
raw_count = len(df_raw)

# 2. Preprocessing & Cleaning
df = df_raw.drop(columns=['id']).copy()
df['age_years'] = (df['age'] / 365.25).round().astype(int)

df = df[
    (df['ap_hi'] >= 70) & (df['ap_hi'] <= 240) &
    (df['ap_lo'] >= 40) & (df['ap_lo'] <= 160) &
    (df['ap_hi'] > df['ap_lo']) &
    (df['height'] >= 120) & (df['height'] <= 220) &
    (df['weight'] >= 30) & (df['weight'] <= 200)
].copy()

df['bmi'] = (df['weight'] / ((df['height'] / 100) ** 2)).round(2)
clean_count = len(df)

features = [
    'age_years', 'gender', 'height', 'weight', 'bmi',
    'ap_hi', 'ap_lo', 'cholesterol', 'gluc', 'smoke', 'alco', 'active'
]
X = df[features]
y = df['cardio']

# 3. Split Data (15.000 latih, 5.000 uji)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=15000, test_size=5000, random_state=42, stratify=y
)

# 4. Pipeline StandardScaler + SVC RBF
model_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42))
])

print("Sedang melatih model SVM...")
model_pipeline.fit(X_train, y_train)

# 5. Evaluasi Lengkap
y_pred = model_pipeline.predict(X_test)
y_proba = model_pipeline.predict_proba(X_test)[:, 1]

fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

svm_step = model_pipeline.named_steps['svm']
scaler_step = model_pipeline.named_steps['scaler']

artifacts = {
    'raw_count': raw_count,
    'clean_count': clean_count,
    'train_size': len(X_train),
    'test_size': len(X_test),
    'features': features,
    'accuracy': accuracy_score(y_test, y_pred),
    'precision': precision_score(y_test, y_pred),
    'recall': recall_score(y_test, y_pred),
    'f1': f1_score(y_test, y_pred),
    'roc_auc': roc_auc,
    'fpr': fpr,
    'tpr': tpr,
    'confusion_matrix': confusion_matrix(y_test, y_pred),
    'classification_report': classification_report(y_test, y_pred, output_dict=True),
    'svm_params': {
        'kernel': svm_step.kernel,
        'C': svm_step.C,
        'gamma_mode': svm_step.gamma,
        'gamma_actual': float(svm_step._gamma),
        'n_support_class_0': int(svm_step.n_support_[0]),
        'n_support_class_1': int(svm_step.n_support_[1]),
        'total_support_vectors': int(sum(svm_step.n_support_)),
        'intercept_b': float(svm_step.intercept_[0])
    },
    'scaler_stats': pd.DataFrame({
        'Fitur': features,
        'Mean (μ)': scaler_step.mean_.round(3),
        'Std Dev (σ)': scaler_step.scale_.round(3)
    })
}

# 6. Simpan model & artifacts
joblib.dump(model_pipeline, os.path.join(BASE_DIR, 'model_svm_cardio.pkl'))
joblib.dump(artifacts, os.path.join(BASE_DIR, 'model_artifacts.pkl'))

print(f"Selesai! Akurasi Uji: {artifacts['accuracy']*100:.2f}% | AUC: {roc_auc:.3f}")
print("File 'model_svm_cardio.pkl' dan 'model_artifacts.pkl' berhasil disimpan.")