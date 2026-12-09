import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="EDA, Preprocessing & Evaluasi SVM",
    page_icon="📊",
    layout="wide"
)

# Naik satu level dari folder 'pages' ke folder utama proyek
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@st.cache_data
def load_datasets():
    df_raw = pd.read_csv(os.path.join(BASE_DIR, 'cardio_train.csv'), sep=';')
    df_clean = df_raw.drop(columns=['id']).copy()
    df_clean['age_years'] = (df_clean['age'] / 365.25).round().astype(int)
    df_clean = df_clean[
        (df_clean['ap_hi'] >= 70) & (df_clean['ap_hi'] <= 240) &
        (df_clean['ap_lo'] >= 40) & (df_clean['ap_lo'] <= 160) &
        (df_clean['ap_hi'] > df_clean['ap_lo']) &
        (df_clean['height'] >= 120) & (df_clean['height'] <= 220) &
        (df_clean['weight'] >= 30) & (df_clean['weight'] <= 200)
    ].copy()
    df_clean['bmi'] = (df_clean['weight'] / ((df_clean['height'] / 100) ** 2)).round(2)
    return df_raw, df_clean

@st.cache_resource
def load_artifacts():
    return joblib.load(os.path.join(BASE_DIR, 'model_artifacts.pkl'))

df_raw, df_clean = load_datasets()
artifacts = load_artifacts()

st.title("📊 Eksplorasi Data, Preprocessing & Evaluasi Model SVM")
st.markdown("Dokumentasi lengkap tahapan eksperimen Machine Learning pada dataset **Cardiovascular Disease**.")

tab_eda, tab_prep, tab_eval = st.tabs([
    "1️⃣ Exploratory Data Analysis (EDA)",
    "2️⃣ Data Preprocessing",
    "3️⃣ Evaluasi Model SVM"
])

# ==================== TAB 1: EDA ====================
with tab_eda:
    st.subheader("Ringkasan Dataset")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Baris Awal", f"{len(df_raw):,}")
    c2.metric("Jumlah Fitur Awal", f"{df_raw.shape[1]} kolom")
    c3.metric("Missing Values", f"{df_raw.isnull().sum().sum()}")
    c4.metric("Data Duplikat", f"{df_raw.duplicated().sum()}")

    st.markdown("**Sampel Data Mentah (5 Baris Pertama)**")
    st.dataframe(df_raw.head(), use_container_width=True)

    col_eda1, col_eda2 = st.columns(2)

    with col_eda1:
        st.markdown("**Distribusi Target (`cardio`)**")
        fig1, ax1 = plt.subplots(figsize=(5, 3.8))
        counts = df_clean['cardio'].value_counts().sort_index()
        bars = ax1.bar(['Tidak Berisiko (0)', 'Berisiko (1)'], counts.values, color=['#2ecc71', '#e74c3c'])
        ax1.set_ylabel("Jumlah Pasien")
        ax1.set_title("Proporsi Kelas Target Setelah Cleaning")
        for bar in bars:
            yval = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, yval + 400, f"{yval:,}", ha='center', fontweight='bold')
        st.pyplot(fig1)
        plt.close(fig1)

    with col_eda2:
        st.markdown("**Distribusi Usia & Tekanan Darah terhadap Risiko**")
        fitur_pilih = st.selectbox("Pilih Fitur untuk Dilihat Distribusinya:", ['age_years', 'ap_hi', 'ap_lo', 'bmi', 'weight'])
        fig2, ax2 = plt.subplots(figsize=(5, 3.3))
        sns.boxplot(data=df_clean, x='cardio', y=fitur_pilih, palette=['#2ecc71', '#e74c3c'], ax=ax2)
        ax2.set_xticklabels(['Tidak Berisiko (0)', 'Berisiko (1)'])
        ax2.set_title(f"Sebaran {fitur_pilih} Berdasarkan Kelas Target")
        st.pyplot(fig2)
        plt.close(fig2)

    st.markdown("**Matriks Korelasi Antar Fitur (Heatmap)**")
    fig_corr, ax_corr = plt.subplots(figsize=(10, 5))
    corr_cols = ['age_years', 'gender', 'height', 'weight', 'bmi', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc', 'smoke', 'alco', 'active', 'cardio']
    sns.heatmap(df_clean[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5, ax=ax_corr)
    st.pyplot(fig_corr)
    plt.close(fig_corr)

# ==================== TAB 2: DATA PREPROCESSING ====================
with tab_prep:
    st.subheader("Tahapan Pembersihan & Transformasi Data")

    dropped = artifacts['raw_count'] - artifacts['clean_count']
    p1, p2, p3 = st.columns(3)
    p1.metric("Data Sebelum Cleaning", f"{artifacts['raw_count']:,} baris")
    p2.metric("Outlier Dihapus", f"-{dropped:,} baris", f"{(dropped/artifacts['raw_count']*100):.2f}% data anomali", delta_color="inverse")
    p3.metric("Data Bersih Siap Latih", f"{artifacts['clean_count']:,} baris")

    st.markdown("""
    **5 Langkah Preprocessing yang Diterapkan:**
    1. **Penghapusan Kolom `id`:** Kolom ID bersifat unik acak sehingga tidak memiliki informasi prediktif.
    2. **Konversi Satuan Usia (`age` $\\rightarrow$ `age_years`):** Mengubah usia dari satuan hari menjadi tahun (`age / 365.25`).
    3. **Filtering Outlier Klinis:** Menghapus nilai tidak masuk akal seperti tekanan darah negatif atau belasan ribu (`ap_hi` dibatasi `70–240 mmHg`, `ap_lo` `40–160 mmHg`, syarat `ap_hi > ap_lo`, tinggi `120–220 cm`, berat `30–200 kg`).
    4. **Feature Engineering (`bmi`):** Menambahkan fitur Indeks Massa Tubuh dari rasio berat dan tinggi badan.
    5. **Feature Scaling (`StandardScaler`):** Menyamakan skala seluruh fitur ke rata-rata $\\mu = 0$ dan standar deviasi $\\sigma = 1$ karena SVM menghitung jarak Euclidean pada kernel RBF.
    """)

    col_b, col_a = st.columns(2)
    with col_b:
        st.markdown("**Statistik Data Mentah (Terdapat Outlier Ekstrem)**")
        st.dataframe(df_raw[['age', 'height', 'weight', 'ap_hi', 'ap_lo']].describe().round(2), use_container_width=True)
    with col_a:
        st.markdown("**Statistik Data Setelah Cleaning & Feature Engineering**")
        st.dataframe(df_clean[['age_years', 'height', 'weight', 'bmi', 'ap_hi', 'ap_lo']].describe().round(2), use_container_width=True)

# ==================== TAB 3: EVALUASI MODEL ====================
with tab_eval:
    st.subheader("Performa Model SVM pada Data Uji (5.000 Sampel)")

    e1, e2, e3, e4, e5 = st.columns(5)
    e1.metric("Accuracy", f"{artifacts['accuracy']*100:.2f}%")
    e2.metric("Precision", f"{artifacts['precision']*100:.2f}%")
    e3.metric("Recall", f"{artifacts['recall']*100:.2f}%")
    e4.metric("F1-Score", f"{artifacts['f1']*100:.2f}%")
    e5.metric("ROC-AUC", f"{artifacts['roc_auc']:.3f}")

    col_cm, col_roc = st.columns(2)

    with col_cm:
        st.markdown("**Confusion Matrix**")
        cm = artifacts['confusion_matrix']
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Prediksi Sehat (0)', 'Prediksi Berisiko (1)'],
            yticklabels=['Aktual Sehat (0)', 'Aktual Berisiko (1)'],
            ax=ax_cm
        )
        ax_cm.set_xlabel("Label Prediksi")
        ax_cm.set_ylabel("Label Aktual")
        ax_cm.set_title("Confusion Matrix SVM (Kernel RBF)")
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    with col_roc:
        st.markdown("**Kurva ROC (Receiver Operating Characteristic)**")
        fig_roc, ax_roc = plt.subplots(figsize=(5, 4))
        ax_roc.plot(artifacts['fpr'], artifacts['tpr'], color='#e74c3c', lw=2, label=f"SVM RBF (AUC = {artifacts['roc_auc']:.3f})")
        ax_roc.plot([0, 1], [0, 1], color='gray', linestyle='--', label="Random Classifier (AUC = 0.500)")
        ax_roc.set_xlabel("False Positive Rate (FPR)")
        ax_roc.set_ylabel("True Positive Rate (TPR)")
        ax_roc.set_title("Kurva ROC Model SVM")
        ax_roc.legend(loc="lower right")
        st.pyplot(fig_roc)
        plt.close(fig_roc)

    st.markdown("**Classification Report Detail**")
    report_df = pd.DataFrame(artifacts['classification_report']).transpose().round(3)
    st.dataframe(report_df, use_container_width=True)