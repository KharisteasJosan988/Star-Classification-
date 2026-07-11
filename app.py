import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Star Classification", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    le = joblib.load("label_encoder.pkl")
    return model, scaler, le


model, scaler, le = load_artifacts()

st.title("Star Spectral Classification")
st.markdown(
    "Klasifikasi kelas spektral bintang berdasarkan karakteristik fisiknya, "
    "menggunakan **Random Forest Classifier** yang dilatih pada data bintang "
    "(jarak, luminositas, radius, temperatur)."
)

st.divider()

col1, col2 = st.columns(2)
with col1:
    distance = st.number_input("Distance (ly)", min_value=0.1, max_value=5000.0, value=50.0, step=1.0)
    luminosity = st.number_input("Luminosity (L/Lo)", min_value=0.0001, max_value=250000.0, value=100.0, step=1.0)
with col2:
    radius = st.number_input("Radius (R/Ro)", min_value=0.01, max_value=1000.0, value=5.0, step=0.1)
    temperature = st.number_input("Temperature (K)", min_value=1000.0, max_value=35000.0, value=6000.0, step=100.0)

if st.button("Klasifikasikan", type="primary"):
    input_df = pd.DataFrame(
        [[distance, luminosity, radius, temperature]],
        columns=["Distance (ly)", "Luminosity (L/Lo)", "Radius (R/Ro)", "Temperature (K)"],
    )
    input_scaled = scaler.transform(input_df)

    pred = model.predict(input_scaled)[0]
    pred_label = le.inverse_transform([pred])[0]
    proba = model.predict_proba(input_scaled)[0]

    st.subheader(f"Prediksi kelas spektral: **{pred_label}**")

    proba_df = pd.DataFrame({"Kelas Spektral": le.classes_, "Probabilitas": proba})
    proba_df = proba_df.sort_values("Probabilitas", ascending=False).head(5).reset_index(drop=True)
    st.write("Top 5 probabilitas tertinggi:")
    st.dataframe(proba_df, use_container_width=True, hide_index=True)

st.divider()
st.subheader("Performa model")
c1, c2 = st.columns(2)
c1.metric("Akurasi pada data uji", "100%")
c2.metric("Mean CV accuracy (5-fold)", "100%")
st.caption(
    "WARNING! Catatan jujur: akurasi 100% pada dataset ini kemungkinan besar karena "
    "kelas spektral sangat berkorelasi langsung dengan temperatur (yang memang "
    "menjadi dasar klasifikasi bintang secara astronomis), sehingga kelasnya sangat "
    "mudah dipisahkan oleh model. Ini bukan indikasi model 'sempurna' untuk data dunia nyata."
)
st.caption(
    "Model: Random Forest Classifier (100 trees) · Dataset: 1,000 bintang, 28 kelas spektral."
)
