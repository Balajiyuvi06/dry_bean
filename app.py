import streamlit as st
import pickle
import numpy as np

# ------------------ PAGE CONFIG ------------------

st.set_page_config(
    page_title="Dry Bean Classification",
    page_icon="🌱",
    layout="wide"
)

# ------------------ LOAD MODEL ------------------

with open("model.pkl", "rb") as file:
    model = pickle.load(file)

# ------------------ CSS ------------------

st.markdown("""
<style>

.stApp{
    background: linear-gradient(135deg,#edf4ff,#ffffff);
}

.title{
    font-size:42px;
    font-weight:bold;
    color:#1f2937;
    text-align:center;
}

.subtitle{
    text-align:center;
    color:#6b7280;
    font-size:18px;
    margin-bottom:25px;
}

div[data-testid="stForm"]{
    background:white;
    padding:25px;
    border-radius:15px;
    box-shadow:0px 5px 20px rgba(0,0,0,0.08);
}

.stButton>button{
    width:100%;
    background:#2563eb;
    color:white;
    font-size:18px;
    font-weight:bold;
    border:none;
    border-radius:10px;
    padding:12px;
}

.stButton>button:hover{
    background:#1d4ed8;
    color:white;
}

.result{
    background:#d1fae5;
    padding:20px;
    border-radius:10px;
    text-align:center;
    font-size:24px;
    font-weight:bold;
    color:#065f46;
}

.footer{
    text-align:center;
    color:gray;
    margin-top:30px;
}

</style>
""", unsafe_allow_html=True)

# ------------------ TITLE ------------------

st.markdown("<div class='title'>🌱 Dry Bean Classification System</div>", unsafe_allow_html=True)

st.markdown("<div class='subtitle'>Machine Learning Prediction using Logistic Regression</div>", unsafe_allow_html=True)

# ------------------ SIDEBAR ------------------

st.sidebar.title("📋 About")

st.sidebar.info("""
This application predicts the
**Dry Bean Class**
based on 16 physical features.

Model Used:
- Logistic Regression
""")

# ------------------ FEATURE NAMES ------------------

feature_names = [
    "Area",
    "Perimeter",
    "MajorAxisLength",
    "MinorAxisLength",
    "AspectRatio",
    "Eccentricity",
    "ConvexArea",
    "EquivDiameter",
    "Extent",
    "Solidity",
    "Roundness",
    "Compactness",
    "ShapeFactor1",
    "ShapeFactor2",
    "ShapeFactor3",
    "ShapeFactor4"
]

# ------------------ INPUT FORM ------------------

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    inputs = []

    for i, feature in enumerate(feature_names):

        with col1 if i % 2 == 0 else col2:

            value = st.number_input(
                feature,
                min_value=0.0,
                value=0.0,
                format="%.4f"
            )

            inputs.append(value)

    submit = st.form_submit_button("Predict Bean Class")

# ------------------ PREDICTION ------------------

if submit:

    data = np.array(inputs).reshape(1, -1)

    prediction = model.predict(data)[0]

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        f"<div class='result'>🌾 Predicted Bean Class<br><br>{prediction}</div>",
        unsafe_allow_html=True
    )

    # Probability (if available)
    if hasattr(model, "predict_proba"):

        probability = np.max(model.predict_proba(data)) * 100

        st.metric(
            label="Prediction Confidence",
            value=f"{probability:.2f}%"
        )

        st.progress(probability / 100)

# ------------------ FOOTER ------------------

st.markdown(
    "<div class='footer'>Developed using Streamlit • Logistic Regression • Dry Bean Dataset</div>",
    unsafe_allow_html=True
)