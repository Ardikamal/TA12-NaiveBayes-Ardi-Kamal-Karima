import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score

# ======================================================
# PAGE CONFIG
# ======================================================
st.set_page_config(
    page_title="Gaussian Naive Bayes Classifier",
    page_icon="🤖",
    layout="wide"
)

# ======================================================
# CUSTOM CSS FOR PROFESSIONAL UI
# ======================================================
st.markdown("""
<style>

    body {background-color: #f7f7f8;}

    .metric-card {
        background: linear-gradient(135deg, #ffffff, #f2f2f2);
        padding: 15px;
        border-radius: 14px;
        border: 1px solid #e2e2e2;
        box-shadow: 0px 4px 8px rgba(0,0,0,0.06);
        text-align: center;
        transition: 0.3s;
    }

    .metric-card:hover {
        transform: scale(1.03);
        box-shadow: 0px 8px 20px rgba(0,0,0,0.15);
    }

    .popup-box {
        background: #ffffff;
        padding: 22px;
        border-radius: 14px;
        box-shadow: 0px 6px 18px rgba(0,0,0,0.12);
        border: 1px solid #d9d9d9;
    }

    .explain-btn {
        background: #0984e3;
        padding: 7px 12px;
        border-radius: 8px;
        color: white;
        border: none;
        cursor: pointer;
        font-size: 14px;
        transition: 0.2s;
    }

    .explain-btn:hover {
        background: #74b9ff;
        transform: scale(1.05);
    }

</style>
""", unsafe_allow_html=True)

# ======================================================
# TITLE
# ======================================================
st.title("🚀 Gaussian Naive Bayes — Modern Predictive Dashboard")
st.write("Analisis prediktif profesional menggunakan **Gaussian Naive Bayes (GNB)** pada dataset *Social Network Ads*.")

# ======================================================
# UPLOAD CSV
# ======================================================
uploaded = st.file_uploader("📂 Upload Dataset CSV", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded)

    st.subheader("📘 Dataset Overview")
    st.dataframe(df.head(), height=160)

    # ==========================
    # METRIC CARDS
    # ==========================
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"<div class='metric-card'><h3>Total Rows</h3><h2>{len(df)}</h2></div>", unsafe_allow_html=True)
    with c2:
        st.markdown(f"<div class='metric-card'><h3>Total Features</h3><h2>{len(df.columns)}</h2></div>", unsafe_allow_html=True)
    with c3:
        st.markdown(f"<div class='metric-card'><h3>Missing Values</h3><h2>{df.isnull().sum().sum()}</h2></div>", unsafe_allow_html=True)

    # ======================================================
    # PREPROCESSING
    # ======================================================
    le_gender = LabelEncoder()
    df["Gender"] = le_gender.fit_transform(df["Gender"])

    le_purchase = LabelEncoder()
    df["Purchased"] = le_purchase.fit_transform(df["Purchased"])

    scaler = StandardScaler()
    df[["Age","EstimatedSalary"]] = scaler.fit_transform(df[["Age","EstimatedSalary"]])

    # ======================================================
    # KDE PLOT
    # ======================================================
    st.subheader("📊 Distribusi Fitur (KDE Plot)")
    
    fig, ax = plt.subplots(1,2, figsize=(14,5))
    sns.kdeplot(df['Age'], fill=True, color="#0984e3", ax=ax[0])
    ax[0].set_title("Age Distribution")

    sns.kdeplot(df['EstimatedSalary'], fill=True, color="#00cec9", ax=ax[1])
    ax[1].set_title("Salary Distribution")

    st.pyplot(fig)

    if st.button("📌 Penjelasan KDE Plot", key="kde_popup"):
        st.markdown("""
        <div class='popup-box'>
        <h3>📘 Penjelasan KDE Plot</h3>
        KDE (Kernel Density Estimate) digunakan untuk melihat apakah data mendekati distribusi normal.  
        GaussianNB bekerja lebih baik ketika data ~ normal.
        </div>
        """, unsafe_allow_html=True)

    # ======================================================
    # HISTOGRAM
    # ======================================================
    st.subheader("📊 Histogram Visual")

    fig2 = df[['Age','EstimatedSalary']].hist(
        figsize=(12,4), bins=20, color="#81ecec", edgecolor="black"
    )
    st.pyplot(plt.gcf())

    # ======================================================
    # MODEL TRAINING
    # ======================================================
    st.subheader("🤖 Model Training")

    X = df[["Age","EstimatedSalary","Gender"]]
    y = df["Purchased"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = GaussianNB()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    st.success(f"🎉 Model Trained Successfully — Accuracy: **{acc:.4f}**")

    # ======================================================
    # CONFUSION MATRIX
    # ======================================================
    st.subheader("🧩 Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)
    fig_cm, ax_cm = plt.subplots(figsize=(5,4))
    sns.heatmap(cm, annot=True, cmap="Blues", fmt="d", ax=ax_cm)
    st.pyplot(fig_cm)

    # POPUP
    if st.button("📌 Penjelasan Confusion Matrix"):
        st.markdown("""
        <div class='popup-box'>
        <h3>🧩 Penjelasan Confusion Matrix</h3>
        - **True Positive (TP)**: Model benar memprediksi beli  
        - **True Negative (TN)**: Model benar memprediksi tidak beli  
        - **False Positive (FP)**: Salah prediksi beli  
        - **False Negative (FN)**: Salah prediksi tidak beli  
        </div>
        """, unsafe_allow_html=True)

    # ======================================================
    # PREDICTION UI
    # ======================================================
    st.subheader("🔮 Prediksi User Baru")

    colA, colB, colC = st.columns(3)
    with colA:
        age = st.number_input("Age", 1, 100, 25)
    with colB:
        salary = st.number_input("Estimated Salary", 1000, 200000, 50000)
    with colC:
        gender = st.selectbox("Gender", ["Male","Female"])

    if st.button("Predict Result"):

        g = le_gender.transform([gender])[0]
        user = np.array([[age, salary, g]])
        user[:, :2] = scaler.transform(user[:, :2])

        pred = model.predict(user)[0]
        prob = model.predict_proba(user)[0]

        st.success(f"📌 Prediction: **{le_purchase.inverse_transform([pred])[0]}**")

        # BAR CHART PROBABILITY
        fig_p, ax_p = plt.subplots(figsize=(5,5))
        ax_p.bar(["Not Buy", "Buy"], prob, color=["#0984e3", "#00b894"])
        ax_p.set_title("Prediction Probability")
        st.pyplot(fig_p)

        st.markdown("""
        <div class='popup-box'>
        <h3>📘 Penjelasan Probabilitas</h3>
        Probabilitas menunjukkan seberapa yakin model terhadap keputusan:  
        - Jika *Buy* tinggi → user kemungkinan besar akan membeli.  
        - Jika *Not Buy* tinggi → user kecil kemungkinan membeli.
        </div>
        """, unsafe_allow_html=True)

else:
    st.info("Upload dataset CSV untuk memulai analisis.")
