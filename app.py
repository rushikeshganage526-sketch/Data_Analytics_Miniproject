import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="AgriSmart - Crop Recommendation", layout="wide")

@st.cache_resource
def load_artifacts():
    model = joblib.load("models/best_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    le = joblib.load("models/label_encoder.pkl")
    model_name = joblib.load("models/model_meta.pkl")
    results_df = pd.read_csv("models/model_results.csv")
    return model, scaler, le, model_name, results_df

model, scaler, le, model_name, results_df = load_artifacts()

st.title("🌾 Crop Yield Prediction & Crop Recommendation System")
st.caption(f"T.Y. B.Tech IT Data Analytics Mini Project | Rushikesh Ganage (IT3153) | Active Model: **{model_name}**")

tab1, tab2, tab3 = st.tabs(["Single Prediction", "Batch CSV Upload", "Model Analytics & EDA"])

with tab1:
    st.subheader("Enter Soil & Weather Parameters")
    col1, col2, col3 = st.columns(3)
    with col1:
        n = st.number_input("Nitrogen (N) ratio", 0, 300, 90)
        p = st.number_input("Phosphorus (P) ratio", 0, 300, 42)
        k = st.number_input("Potassium (K) ratio", 0, 300
                            , 43)
    with col2:
        temp = st.number_input("Temperature (°C)", 5.0, 50.0, 24.5)
        humidity = st.number_input("Humidity (%)", 10.0, 100.0, 82.0)
    with col3:
        ph = st.number_input("Soil pH", 3.0, 10.0, 6.5)
        rainfall = st.number_input("Rainfall (mm)", 10.0, 350.0, 202.9)

    if st.button("Recommend Best Crop", type="primary"):
        npk_total = n + p + k
        thi = temp * (humidity / 100.0)
        input_df = pd.DataFrame([[n, p, k, temp, humidity, ph, rainfall, npk_total, thi]],
                                columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "NPK_Total", "Temp_Humidity_Index"])

        use_scaling = model_name in ["Logistic Regression", "KNN", "SVM"]
        X_in = scaler.transform(input_df) if use_scaling else input_df
        pred = model.predict(X_in)[0]
        crop = le.inverse_transform([pred])[0]

        st.success(f"### Recommended Crop: **{crop.upper()}**")

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_in)[0]
            top3_idx = np.argsort(probs)[-3:][::-1]
            st.write("**Top 3 Suitable Crops:**")
            for i in top3_idx:
                st.progress(float(probs[i]), text=f"{le.inverse_transform([i])[0].title()} — {probs[i]*100:.1f}%")

        st.info(
            "**Actionable Soil Advisory:**\n"
            f"- **pH Status:** {'Acidic (consider lime)' if ph < 5.5 else 'Alkaline (consider sulfur/gypsum)' if ph > 7.5 else 'Optimal (neutral range)'}\n"
            f"- **NPK Total:** {npk_total} — {'Low fertility; add balanced NPK fertilizer' if npk_total < 100 else 'Adequate nutrient profile'}"
        )

with tab2:
    st.subheader("Upload Soil Test CSV for Bulk Predictions")
    uploaded_file = st.file_uploader("Upload CSV (columns: N, P, K, temperature, humidity, ph, rainfall)", type=["csv"])
    if uploaded_file:
        batch_df = pd.read_csv(uploaded_file)
        req_cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
        if all(c in batch_df.columns for c in req_cols):
            proc_df = batch_df[req_cols].copy()
            proc_df["NPK_Total"] = proc_df["N"] + proc_df["P"] + proc_df["K"]
            proc_df["Temp_Humidity_Index"] = proc_df["temperature"] * (proc_df["humidity"] / 100.0)
            use_scaling = model_name in ["Logistic Regression", "KNN", "SVM"]
            X_b = scaler.transform(proc_df) if use_scaling else proc_df
            batch_df["Recommended_Crop"] = le.inverse_transform(model.predict(X_b))
            st.dataframe(batch_df.head(20))
            st.download_button("Download Predictions CSV", batch_df.to_csv(index=False), "crop_predictions.csv", "text/csv")
        else:
            st.error(f"CSV must contain columns: {req_cols}")

with tab3:
    st.subheader("Model Performance Comparison")
    st.dataframe(results_df, use_container_width=True)
    col_a, col_b = st.columns(2)
    with col_a:
        st.image("plots/model_comparison.png", caption="Algorithm Accuracy Comparison")
    with col_b:
        st.image("plots/correlation_heatmap.png", caption="Feature Correlation Matrix")
