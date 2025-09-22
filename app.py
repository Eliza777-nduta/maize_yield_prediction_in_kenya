import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

# =====================
# LOAD MODEL & DATA
# =====================
@st.cache_resource
def load_model():
    return joblib.load(open("maize_yield_model.pkl", "rb"))

@st.cache_data
def load_data():
    return pd.read_csv("kenyan_maize.csv")

model = load_model()
df = load_data()

# =====================
# APP CONFIG
# =====================
st.set_page_config(
    page_title="🌽 Maize Yield Prediction",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================
# HEADER
# =====================
st.markdown(
    """
    <style>
        .main-title {
            font-size:36px !important;
            color:#2E7D32;
            text-align:center;
            font-weight:700;
        }
        .sub-title {
            font-size:18px !important;
            text-align:center;
            color: #424242;
        }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown('<p class="main-title">🌽 Maize Yield Prediction App</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Predict maize yield based on rainfall, pesticide use, and other inputs</p>', unsafe_allow_html=True)

st.markdown("---")

# =====================
# INPUT FORM
# =====================
st.sidebar.header("⚙️ Input Parameters")

rainfall = st.sidebar.number_input("🌦️ Average Rainfall (mm/year)", 200, 3000, 1200)
pesticides = st.sidebar.number_input("🧪 Pesticides (tonnes)", 0, 1000, 50)
avg_temp = st.sidebar.slider("🌡️ Avg Temperature (°C)", 10, 40, 25)
area = st.sidebar.text_input("🌍 Area", "Kenya")

input_data = pd.DataFrame({
    "Item": ["Maize"],                        # placeholder / default value
    "Year": [2025],                           # current year or default
    "average_rain_fall_mm_per_year": [rainfall],
    "pesticides_tonnes": [pesticides],
    "avg_temp": [avg_temp],
    "Area": [area]
})


# =====================
# PREDICTION
# =====================
if st.sidebar.button("🔮 Predict Yield"):
    prediction = model.predict(input_data)[0]
    st.success(f"🌱 Estimated Maize Yield: **{prediction:.2f} hg/ha**")

# =====================
# DATA INSIGHTS
# =====================
st.markdown("## 📊 Data Insights")

col1, col2 = st.columns(2)

with col1:
    fig1 = px.scatter(
        df,
        x="average_rain_fall_mm_per_year",
        y="hg/ha_yield",
        color="Area",
        size="pesticides_tonnes",
        title="🌦️ Rainfall vs Yield"
    )
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    fig2 = px.box(
        df,
        x="Area",
        y="hg/ha_yield",
        color="Area",
        title="📦 Yield Distribution by Area"
    )
    st.plotly_chart(fig2, use_container_width=True)

# =====================
# FOOTER
# =====================
st.markdown("---")
st.markdown(
    """
    <div style="text-align:center; color:grey; font-size:14px;">
        Built with ❤️ using Streamlit & Plotly | Maize Yield Predictor 2025
    </div>
    """,
    unsafe_allow_html=True
)
