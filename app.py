
import streamlit as st
import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
import os

st.set_page_config(
    page_title="Loan Prediction System",
    page_icon="🏦",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_model():
    return joblib.load(
        os.path.join(BASE_DIR, "loan_prediction_model.pkl")
    )

@st.cache_data
def load_data():
    return pd.read_csv(
        os.path.join(BASE_DIR, "loan_train.csv")
    )

with open(os.path.join(BASE_DIR, "metadata.json")) as f:
    metadata = json.load(f)

model = load_model()
df = load_data()

st.sidebar.title("🏦 Loan Prediction")
st.sidebar.caption("Machine Learning Application")

menu = st.sidebar.radio(
    "Navigasi",
    ["Dashboard", "EDA", "Prediksi Pinjaman"]
)

st.sidebar.divider()
st.sidebar.caption(
    "Loan Prediction System | Machine Learning"
)

# DASHBOARD
if menu == "Dashboard":

    st.title("🏦 Loan Prediction Dashboard")
    st.write(
        "Sistem prediksi kelayakan pengajuan pinjaman "
        "menggunakan Machine Learning."
    )

    total = len(df)
    disetujui = (df["Loan_Status"] == "Y").sum()
    ditolak = (df["Loan_Status"] == "N").sum()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Pengajuan", total)
    c2.metric("Disetujui", disetujui)
    c3.metric("Ditolak", ditolak)
    c4.metric(
        "Persetujuan",
        f"{disetujui / total * 100:.1f}%"
    )

    st.subheader("Distribusi Status Pinjaman")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.countplot(
        data=df,
        x="Loan_Status",
        hue="Loan_Status",
        palette="Set2",
        order=["N", "Y"],
        legend=False,
        ax=ax
    )
    ax.set_xticks(
        [0, 1],
        ["Ditolak", "Disetujui"]
    )
    ax.set_xlabel("Status")
    ax.set_ylabel("Jumlah")
    st.pyplot(fig)

    st.subheader("Performa Model Final")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model", metadata["selected_model"])
    c2.metric("Accuracy", f'{metadata["accuracy"]:.3f}')
    c3.metric("F1-Score", f'{metadata["f1_score"]:.3f}')
    c4.metric("ROC-AUC", f'{metadata["roc_auc"]:.3f}')

    st.info(
        "Model ini merupakan prototipe akademik "
        "dan bukan sistem keputusan kredit resmi."
    )

# EDA
elif menu == "EDA":

    st.title("📊 Exploratory Data Analysis")

    st.subheader("Preview Dataset")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Informasi Dataset")

    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah Baris", df.shape[0])
    c2.metric("Jumlah Kolom", df.shape[1])
    c3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    st.subheader("Distribusi Status Pinjaman")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.countplot(
        data=df,
        x="Loan_Status",
        order=["N", "Y"],
        hue="Loan_Status",
        palette="Set2",
        legend=False,
        ax=ax
    )
    ax.set_xticks([0, 1], ["Ditolak", "Disetujui"])
    st.pyplot(fig)

    st.subheader("Distribusi Pendapatan")

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.histplot(
        df["ApplicantIncome"],
        bins=30,
        kde=True,
        ax=ax
    )
    st.pyplot(fig)

    st.subheader("Jumlah Pinjaman Berdasarkan Status")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(
        data=df,
        x="Loan_Status",
        y="LoanAmount",
        hue="Loan_Status",
        palette="Set2",
        legend=False,
        ax=ax
    )
    st.pyplot(fig)

    st.subheader("Riwayat Kredit")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.countplot(
        data=df,
        x="Credit_History",
        hue="Loan_Status",
        palette="Set2",
        ax=ax
    )
    st.pyplot(fig)

    st.subheader("Missing Values")
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(
        ascending=False
    )

    st.bar_chart(missing)

# PREDIKSI
elif menu == "Prediksi Pinjaman":

    st.title("🔍 Prediksi Kelayakan Pinjaman")

    st.write(
        "Masukkan informasi pemohon untuk melakukan "
        "prediksi menggunakan model Machine Learning."
    )

    with st.form("loan_form"):

        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox(
                "Gender", ["Male", "Female"]
            )
            married = st.selectbox(
                "Status Pernikahan", ["Yes", "No"]
            )
            dependents = st.selectbox(
                "Jumlah Tanggungan",
                ["0", "1", "2", "3+"]
            )
            education = st.selectbox(
                "Pendidikan",
                ["Graduate", "Not Graduate"]
            )
            self_employed = st.selectbox(
                "Pekerjaan Mandiri", ["No", "Yes"]
            )
            applicant_income = st.number_input(
                "Pendapatan Pemohon",
                min_value=0,
                value=5000
            )

        with col2:
            coapplicant_income = st.number_input(
                "Pendapatan Pasangan",
                min_value=0,
                value=0
            )
            loan_amount = st.number_input(
                "Jumlah Pinjaman",
                min_value=1,
                value=120
            )
            loan_term = st.selectbox(
                "Jangka Waktu Pinjaman (bulan)",
                [360.0, 180.0, 120.0, 240.0,
                 300.0, 60.0, 36.0, 12.0]
            )
            credit_history = st.selectbox(
                "Riwayat Kredit",
                [1.0, 0.0]
            )
            property_area = st.selectbox(
                "Wilayah Properti",
                ["Urban", "Rural", "Semiurban"]
            )

        submit = st.form_submit_button(
            "Prediksi Sekarang",
            use_container_width=True
        )

    if submit:

        input_data = pd.DataFrame([{
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_term,
            "Credit_History": credit_history,
            "Property_Area": property_area
        }])

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0]

        st.divider()
        st.subheader("Hasil Prediksi")

        if prediction == 1:
            st.success("Prediksi Model: Disetujui (Y)")
        else:
            st.error("Prediksi Model: Ditolak (N)")

        c1, c2 = st.columns(2)

        c1.metric(
            "Probabilitas Disetujui",
            f"{probability[1] * 100:.2f}%"
        )

        c2.metric(
            "Probabilitas Ditolak",
            f"{probability[0] * 100:.2f}%"
        )

        st.progress(float(probability[1]))

        st.warning(
            "Hasil ini merupakan prediksi model akademik, "
            "bukan keputusan persetujuan pinjaman sebenarnya."
        )
