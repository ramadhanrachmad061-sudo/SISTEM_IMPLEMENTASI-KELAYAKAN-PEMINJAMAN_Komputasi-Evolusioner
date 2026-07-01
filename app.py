import streamlit as st
import pandas as pd
import joblib

# =========================
# Konfigurasi halaman
# =========================
st.set_page_config(
    page_title="Prediksi Kelayakan Kredit GA",
    page_icon="💳",
    layout="wide"
)

# =========================
# Load model
# =========================
@st.cache_resource
def load_model():
    return joblib.load("model_ga_loan_approval.pkl")

model_package = load_model()

model = model_package["model"]
scaler = model_package["scaler"]
feature_encoders = model_package["feature_encoders"]
target_encoder = model_package["target_encoder"]
feature_names = model_package["feature_names"]
selected_features = model_package["selected_features"]
selected_indices = model_package["selected_indices"]
baseline_metrics = model_package["baseline_metrics"]
ga_metrics = model_package["ga_metrics"]

# =========================
# Judul aplikasi
# =========================
st.title("Sistem Prediksi Kelayakan Kredit")
st.subheader("Menggunakan Genetic Algorithm untuk Seleksi Fitur")

st.write("""
Aplikasi ini digunakan untuk memprediksi status kelayakan kredit berdasarkan data pemohon pinjaman.
Metode **Genetic Algorithm (GA)** digunakan untuk memilih fitur terbaik dari dataset loan approval,
kemudian model prediksi digunakan untuk menentukan apakah pengajuan pinjaman **Approved** atau **Rejected**.
""")

# =========================
# Sidebar
# =========================
st.sidebar.title("Informasi Sistem")
st.sidebar.write("Metode Seleksi Fitur: **Genetic Algorithm**")
st.sidebar.write("Model Prediksi: **K-Nearest Neighbor (KNN)**")
st.sidebar.write("Jumlah fitur awal:", len(feature_names))
st.sidebar.write("Jumlah fitur hasil GA:", len(selected_features))

st.sidebar.write("Fitur terbaik hasil GA:")
for fitur in selected_features:
    st.sidebar.write("-", fitur)

# =========================
# Tab aplikasi
# =========================
tab1, tab2, tab3 = st.tabs(["Prediksi", "Evaluasi Model", "Tentang Sistem"])

# =========================
# TAB 1 - Prediksi
# =========================
with tab1:
    st.header("Form Input Data Pemohon Kredit")

    col1, col2 = st.columns(2)

    with col1:
        no_of_dependents = st.number_input(
            "Jumlah Tanggungan",
            min_value=0,
            max_value=10,
            value=2
        )

        education = st.selectbox(
            "Pendidikan",
            ["Graduate", "Not Graduate"]
        )

        self_employed = st.selectbox(
            "Status Wirausaha",
            ["No", "Yes"]
        )

        income_annum = st.number_input(
            "Pendapatan Tahunan",
            min_value=0,
            value=5000000
        )

        loan_amount = st.number_input(
            "Jumlah Pinjaman",
            min_value=0,
            value=10000000
        )

        loan_term = st.number_input(
            "Jangka Waktu Pinjaman",
            min_value=1,
            max_value=30,
            value=10
        )

    with col2:
        cibil_score = st.number_input(
            "CIBIL Score",
            min_value=300,
            max_value=900,
            value=700
        )

        residential_assets_value = st.number_input(
            "Nilai Aset Residensial",
            min_value=0,
            value=5000000
        )

        commercial_assets_value = st.number_input(
            "Nilai Aset Komersial",
            min_value=0,
            value=3000000
        )

        luxury_assets_value = st.number_input(
            "Nilai Aset Mewah",
            min_value=0,
            value=2000000
        )

        bank_asset_value = st.number_input(
            "Nilai Aset di Bank",
            min_value=0,
            value=4000000
        )

    input_data = {
        "no_of_dependents": no_of_dependents,
        "education": education,
        "self_employed": self_employed,
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score,
        "residential_assets_value": residential_assets_value,
        "commercial_assets_value": commercial_assets_value,
        "luxury_assets_value": luxury_assets_value,
        "bank_asset_value": bank_asset_value
    }

    input_df = pd.DataFrame([input_data])

    st.subheader("Data yang Diinputkan")
    st.dataframe(input_df)

    if st.button("Prediksi Kelayakan Kredit"):
        processed_input = input_df.copy()

        # Encoding data kategorikal sesuai hasil training di Colab
        for col in processed_input.columns:
            if col in feature_encoders:
                processed_input[col] = feature_encoders[col].transform(processed_input[col])

        # Pastikan urutan kolom sama dengan data training
        processed_input = processed_input[feature_names]

        # Normalisasi input
        input_scaled = scaler.transform(processed_input)

        # Ambil fitur yang dipilih oleh GA
        input_selected = input_scaled[:, selected_indices]

        # Prediksi
        prediction = model.predict(input_selected)
        prediction_label = target_encoder.inverse_transform(prediction)[0]

        st.subheader("Hasil Prediksi")

        if prediction_label == "Approved":
            st.success(f"Pengajuan Kredit: {prediction_label}")
        else:
            st.error(f"Pengajuan Kredit: {prediction_label}")

        st.write("""
        Hasil prediksi ini diperoleh dari model yang telah dilatih menggunakan fitur terbaik hasil seleksi Genetic Algorithm.
        """)

# =========================
# TAB 2 - Evaluasi Model
# =========================
with tab2:
    st.header("Evaluasi Model")

    st.write("""
    Bagian ini menampilkan perbandingan performa model sebelum dan sesudah dilakukan seleksi fitur menggunakan Genetic Algorithm.
    """)

    comparison = pd.DataFrame({
        "Model": ["Tanpa GA", "Dengan GA"],
        "Jumlah Fitur": [len(feature_names), len(selected_features)],
        "Akurasi": [baseline_metrics["accuracy"], ga_metrics["accuracy"]],
        "Precision": [baseline_metrics["precision"], ga_metrics["precision"]],
        "Recall": [baseline_metrics["recall"], ga_metrics["recall"]],
        "F1-Score": [baseline_metrics["f1_score"], ga_metrics["f1_score"]]
    })

    st.subheader("Tabel Perbandingan")
    st.dataframe(comparison)

    st.subheader("Fitur Terbaik Hasil Genetic Algorithm")

    selected_feature_df = pd.DataFrame({
        "No": range(1, len(selected_features) + 1),
        "Nama Fitur": selected_features
    })

    st.dataframe(selected_feature_df)

    st.subheader("Ringkasan Metrik Model dengan GA")

    col_a, col_b, col_c, col_d = st.columns(4)

    col_a.metric("Akurasi", f"{ga_metrics['accuracy']:.4f}")
    col_b.metric("Precision", f"{ga_metrics['precision']:.4f}")
    col_c.metric("Recall", f"{ga_metrics['recall']:.4f}")
    col_d.metric("F1-Score", f"{ga_metrics['f1_score']:.4f}")

# =========================
# TAB 3 - Tentang Sistem
# =========================
with tab3:
    st.header("Tentang Sistem")

    st.write("""
    Sistem ini dibuat sebagai implementasi proyek EAS mata kuliah Komputasi Evolusioner.
    Studi kasus yang digunakan adalah prediksi kelayakan kredit menggunakan dataset loan approval.
    """)

    st.subheader("Alur Sistem")

    st.write("""
    1. Dataset loan approval dibaca melalui Google Colab.
    2. Data dilakukan preprocessing, encoding, dan normalisasi.
    3. Model awal diuji menggunakan seluruh fitur sebagai baseline.
    4. Genetic Algorithm digunakan untuk memilih fitur terbaik.
    5. Model dilatih ulang menggunakan fitur hasil GA.
    6. Model disimpan dalam bentuk file `.pkl`.
    7. Web Streamlit digunakan sebagai antarmuka prediksi.
    """)

    st.subheader("Peran Genetic Algorithm")

    st.write("""
    Genetic Algorithm digunakan untuk mencari kombinasi fitur terbaik.
    Setiap kromosom merepresentasikan fitur dalam bentuk biner:
    
    - Nilai 1 berarti fitur dipilih.
    - Nilai 0 berarti fitur tidak dipilih.
    
    Fitness dihitung berdasarkan akurasi model dan efisiensi jumlah fitur.
    Dengan demikian, GA membantu memilih fitur yang relevan agar model lebih efisien.
    """)