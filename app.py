import os
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Prediksi Kardiovaskular (SVM)",
    page_icon="❤️",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_assets():
    model = joblib.load(os.path.join(BASE_DIR, 'model_svm_cardio.pkl'))
    artifacts = joblib.load(os.path.join(BASE_DIR, 'model_artifacts.pkl'))
    return model, artifacts

model, artifacts = load_assets()

st.title("❤️ Prediksi Risiko Penyakit Kardiovaskular")
st.markdown("Implementasi **Support Vector Machine (SVM)** dengan **Kernel RBF** dan **StandardScaler Pipeline**.")
st.divider()

# ================= BAGIAN 1: FORM PREDIKSI =================
st.subheader("1. Simulasi Prediksi Pasien")
col1, col2 = st.columns(2)

with col1:
    st.markdown("**Data Fisik & Demografi**")
    age_years = st.number_input("Usia (Tahun)", min_value=18, max_value=100, value=45)
    gender_label = st.selectbox("Jenis Kelamin", ["Perempuan", "Laki-laki"])
    gender = 1 if gender_label == "Perempuan" else 2

    height = st.number_input("Tinggi Badan (cm)", min_value=120, max_value=220, value=165)
    weight = st.number_input("Berat Badan (kg)", min_value=30.0, max_value=200.0, value=70.0, step=0.5)

    bmi = round(weight / ((height / 100) ** 2), 2)
    st.info(f"Indeks Massa Tubuh (BMI) otomatis: **{bmi} kg/m²**")

with col2:
    st.markdown("**Data Klinis & Gaya Hidup**")
    ap_hi = st.number_input("Tekanan Darah Sistolik / Atas (mmHg)", min_value=70, max_value=240, value=120)
    ap_lo = st.number_input("Tekanan Darah Diastolik / Bawah (mmHg)", min_value=40, max_value=160, value=80)

    chol_map = {"Normal": 1, "Di atas normal": 2, "Jauh di atas normal": 3}
    cholesterol = chol_map[st.selectbox("Kadar Kolesterol", list(chol_map.keys()))]

    gluc_map = {"Normal": 1, "Di atas normal": 2, "Jauh di atas normal": 3}
    gluc = gluc_map[st.selectbox("Kadar Glukosa (Gula Darah)", list(gluc_map.keys()))]

    c_rad1, c_rad2, c_rad3 = st.columns(3)
    with c_rad1:
        smoke = 1 if st.radio("Merokok?", ["Tidak", "Ya"], horizontal=True) == "Ya" else 0
    with c_rad2:
        alco = 1 if st.radio("Alkohol?", ["Tidak", "Ya"], horizontal=True) == "Ya" else 0
    with c_rad3:
        active = 1 if st.radio("Olahraga?", ["Ya", "Tidak"], horizontal=True) == "Ya" else 0

if st.button("🔍 Prediksi Risiko Sekarang", use_container_width=True, type="primary"):
    if ap_hi <= ap_lo:
        st.error("Kesalahan Input: Tekanan darah Sistolik (atas) harus lebih tinggi dari Diastolik (bawah).")
    else:
        input_data = pd.DataFrame([{
            'age_years': age_years, 'gender': gender, 'height': height,
            'weight': weight, 'bmi': bmi, 'ap_hi': ap_hi, 'ap_lo': ap_lo,
            'cholesterol': cholesterol, 'gluc': gluc, 'smoke': smoke,
            'alco': alco, 'active': active
        }])

        prediksi = model.predict(input_data)[0]
        probabilitas = model.predict_proba(input_data)[0]
        prob_risiko = probabilitas[1] * 100

        if prediksi == 1:
            st.error(f"⚠️ **BERISIKO TINGGI** Penyakit Kardiovaskular (Probabilitas: **{prob_risiko:.1f}%**)")
        else:
            st.success(f"✅ **RISIKO RENDAH** Penyakit Kardiovaskular (Probabilitas Risiko: **{prob_risiko:.1f}%**)")
        st.progress(int(prob_risiko))

st.divider()

# ================= BAGIAN 2: TAMPILAN MODEL SVM =================
st.subheader("2. Arsitektur & Spesifikasi Model SVM")
st.markdown("Ringkasan parameter internal model yang telah dilatih (buka halaman **EDA & Evaluasi** di sidebar kiri untuk analisis lengkap).")

params = artifacts['svm_params']

# Kartu Metrik Spesifikasi Model
m1, m2, m3, m4 = st.columns(4)
m1.metric("Kernel Fungsi", params['kernel'].upper(), f"C = {params['C']}")
m2.metric("Nilai Gamma (γ)", f"{params['gamma_actual']:.4f}", f"Mode: {params['gamma_mode']}")
m3.metric("Total Support Vectors", f"{params['total_support_vectors']:,}", f"Dari {artifacts['train_size']:,} data latih")
m4.metric("Akurasi Data Uji", f"{artifacts['accuracy']*100:.2f}%", f"ROC-AUC: {artifacts['roc_auc']:.3f}")

# Detail Arsitektur Pipeline & Support Vectors
col_arch1, col_arch2 = st.columns([1.1, 1])

with col_arch1:
    st.markdown("**Alur Pemrosesan (Scikit-Learn Pipeline)**")
    st.code(
        "Input Data (12 Fitur Klinis)\n"
        "       │\n"
        "       ▼\n"
        "[1] StandardScaler()  --> Z = (x - μ) / σ\n"
        "       │\n"
        "       ▼\n"
        "[2] SVC(kernel='rbf', C=1.0, gamma='scale')\n"
        "       │  • K(x_i, x_j) = exp(-γ ||x_i - x_j||²)\n"
        f"       │  • SV Kelas 0 (Sehat)   : {params['n_support_class_0']} titik\n"
        f"       │  • SV Kelas 1 (Berisiko): {params['n_support_class_1']} titik\n"
        f"       │  • Bias (intercept b)   : {params['intercept_b']:.4f}\n"
        "       ▼\n"
        "Output: Prediksi Kelas (0 / 1) & Probabilitas (Platt Scaling)",
        language="text"
    )

with col_arch2:
    st.markdown("**Parameter Normalisasi Fitur (`StandardScaler`)**")
    st.dataframe(artifacts['scaler_stats'], use_container_width=True, height=260, hide_index=True)