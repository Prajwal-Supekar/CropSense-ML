import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ==============================================================================
# 1. PAGE SETUP & DESIGN THEME
# ==============================================================================
st.set_page_config(
    page_title="Smart AgTech Dashboard", page_icon="🌱", layout="wide"
)

st.markdown(
    """
    <style>
    .main { background-color: #f7f9fc; }
    .stButton>button { background-color: #2e7d32; color: white; border-radius: 8px; }
    .predict-box { padding: 22px; border-radius: 12px; margin-top: 15px; text-align: center; }
    </style>
""",
    unsafe_allow_html=True,
)

st.title("🌱 Live AI Automated Irrigation Control")
st.markdown(
    "Adjust sensor variables below to feed data directly into your trained **Random Forest** model."
)

# ==============================================================================
# 2. LOAD TRAINED MODEL FILES
# ==============================================================================


@st.cache_resource
def load_ml_assets():
    try:
        model = joblib.load("best_rf_model.pkl")
        preprocessor = joblib.load("preprocessor.pkl")
        return model, preprocessor
    except FileNotFoundError:
        st.error(
            "❌ Missing model files! Ensure 'best_rf_model.pkl' and 'preprocessor.pkl' are in the same folder."
        )
        return None, None


model, preprocessor = load_ml_assets()

# ==============================================================================
# 3. APPLICATION LAYOUT - INPUTS
# ==============================================================================
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📊 Live Sensor Telemetry")

    soil_type = st.selectbox(
        "Soil Profile Type", ["Black Soil", "Red Soil", "Clay Soil", "Sandy Soil"]
    )
    seedling_stage = st.selectbox(
        "Crop Growth Stage",
        ["Germination", "Vegetative", "Flowering", "Maturity"],
    )

    st.markdown("---")

    moi = st.slider(
        "MOI (Moisture Index Value)", min_value=10, max_value=90, value=35
    )
    temp = st.slider(
        "Ambient Temperature (°C)", min_value=15, max_value=45, value=30
    )
    humidity = st.slider(
        "Relative Humidity (%)", min_value=30.0, max_value=95.0, value=60.0, step=0.5
    )

    st.markdown("### ⚡ AI Model Verdict")

    if model is not None and preprocessor is not None:
        # Create a single-row DataFrame out of user input
        input_data = pd.DataFrame(
            [
                {
                    "soil_type": soil_type,
                    "Seedling Stage": seedling_stage,
                    "MOI": moi,
                    "temp": temp,
                    "humidity": humidity,
                }
            ]
        )

        # Pass it through your actual training preprocessing pipeline
        processed_input = preprocessor.transform(input_data)

        # Make prediction and get exact probability confidence
        prediction = model.predict(processed_input)[0]
        prob = model.predict_proba(processed_input)[0][1]
        confidence = prob * 100 if prediction == 1 else (1 - prob) * 100

        if prediction == 1:
            st.markdown(
                f"""
                <div class="predict-box" style="background-color: #ffebee; border: 2px solid #ef5350;">
                    <h2 style="color: #c62828; margin:0;">⚠️ IRRIGATION REQUIRED</h2>
                    <p style="color: #c62828; margin:5px 0 0 0;">Model Confidence: <b>{confidence:.2f}%</b></p>
                </div>
            """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="predict-box" style="background-color: #e8f5e9; border: 2px solid #66bb6a;">
                    <h2 style="color: #2e7d32; margin:0;">✅ MOISTURE SUFFICIENT</h2>
                    <p style="color: #2e7d32; margin:5px 0 0 0;">Model Confidence: <b>{confidence:.2f}%</b></p>
                </div>
            """,
                unsafe_allow_html=True,
            )
    else:
        st.warning("Awaiting proper loading of machine learning configuration.")

# ==============================================================================
# 4. INTERACTIVE 3D DATA SPACE VISUALIZATION
# ==============================================================================
with col2:
    st.subheader("📦 Interactive 3D Field Environmental Matrix")

    # Load background data context using your real CSV file if it exists
    if os.path.exists("crop_data.csv"):
        df_csv = pd.read_csv("crop_data.csv").sample(
            n=400, random_state=42, replace=True
        )
        df_cloud = pd.DataFrame(
            {
                "MOI": df_csv["MOI"],
                "Temperature": df_csv["temp"],
                "Humidity": df_csv["humidity"],
                "Status": df_csv["result"].map(
                    {1: "Needs Water", 0: "Optimal Status"}
                ),
            }
        )
    else:
        # Fallback to random cluster data if CSV is detached
        np.random.seed(10)
        mock_moi = np.random.randint(10, 90, 400)
        mock_temp = np.random.randint(15, 45, 400)
        mock_hum = np.random.uniform(30, 95, 400)
        mock_results = [
            "Needs Water" if (80 - m + t * 1.5 - h * 0.5) > 35 else "Optimal Status"
            for m, t, h in zip(mock_moi, mock_temp, mock_hum)
        ]
        df_cloud = pd.DataFrame(
            {
                "MOI": mock_moi,
                "Temperature": mock_temp,
                "Humidity": mock_hum,
                "Status": mock_results,
            }
        )

    # Inject the active slider coordinate as the moving node
    user_status = "📍 CURRENT LIVE SENSOR"
    df_user = pd.DataFrame(
        {
            "MOI": [moi],
            "Temperature": [temp],
            "Humidity": [humidity],
            "Status": [user_status],
        }
    )
    df_combined = pd.concat([df_cloud, df_user], ignore_index=True)

    fig = px.scatter_3d(
        df_combined,
        x="MOI",
        y="Temperature",
        z="Humidity",
        color="Status",
        color_discrete_map={
            "Optimal Status": "#a5d6a7",
            "Needs Water": "#ef9a9a",
            "📍 CURRENT LIVE SENSOR": "#0d47a1",
        },
        size=[
            6 if s != "📍 CURRENT LIVE SENSOR" else 30
            for s in df_combined["Status"]
        ],
        opacity=0.75,
        height=680,
    )

    fig.update_layout(
        margin=dict(l=0, r=0, b=0, t=0),
        scene=dict(
            xaxis_title="Soil Moisture (MOI)",
            yaxis_title="Temperature (°C)",
            zaxis_title="Humidity (%)",
            bgcolor="rgb(248, 250, 253)",  # <--- Fixed!
        ),
        legend=dict(yanchor="top", y=0.95, xanchor="left", x=0.05),
    )

    st.plotly_chart(fig, use_container_width=True)