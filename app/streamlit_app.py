import streamlit as st
import pandas as pd
import joblib
import os
import warnings
from PIL import Image

warnings.filterwarnings("ignore")
base_path = os.path.dirname(__file__)

st.set_page_config(page_title="Loan Prediction AI", layout="wide")

# --- LOAD MODEL ---
model_path = os.path.join(base_path, "..", "notebook", "loan_model.pkl")
model = joblib.load(model_path)

# --- HEADER ---
st.title("🏦 Loan Repayment Predictor")
st.markdown("### AI-powered risk assessment for smarter lending decisions")

# --- SIDEBAR ---
with st.sidebar:
    image_path = os.path.join(base_path, "loan.jpg")
    try:
        img = Image.open(image_path)
        st.image(img, use_container_width=True)
    except:
        st.warning("Image not found.")

    st.markdown("## 💰 Financial Awareness")

    st.error("📢 **CAUTION**\n\nLoan repayment risk is influenced by income stability, credit score, and debt-to-income ratio. Higher risk may lead to default.")

    st.info(" **Pro Tip:** Keep Debt-to-Income ratio below 36%.")

    st.divider()

# --- INPUT SECTION ---
st.markdown("## 📝 Applicant Information")
st.markdown("---")

col1, col2 = st.columns(2)

# --- PERSONAL INFO ---
with col1:
    st.subheader("👤 Personal Information")
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital Status", ["Single", "Divorced"])
    education_level = st.selectbox("Education", ["High School", "Bachelor", "Master", "PhD"])
    employment_status = st.selectbox("Employment", ["Employed", "Unemployed", "Self-Employed"])
    loan_purpose = st.selectbox("Loan Purpose", ["Debt Consolidation", "Home Improvement", "Major Purchase", "Small Business", "Other"])

# --- FINANCIAL INFO ---
with col2:
    st.subheader("💰 Financial Information")
    grade_subgrade = st.text_input("Grade/Subgrade (e.g., A1, B2)", "B1")
    annual_income = st.number_input("Annual Income ($)", min_value=0, value=50000)
    loan_amount = st.number_input("Loan Amount ($)", min_value=0, value=10000)
    interest_rate = st.slider("Interest Rate (%)", 1.0, 30.0, 10.0)
    debt_to_income_ratio = st.slider("Debt-to-Income Ratio", 0.0, 1.0, 0.2)
    credit_score = st.number_input("Credit Score", 300, 850, 700)

st.divider()

# --- DATAFRAME ---
input_data = {
    "annual_income": [annual_income],
    "debt_to_income_ratio": [debt_to_income_ratio],
    "credit_score": [credit_score],
    "loan_amount": [loan_amount],
    "interest_rate": [interest_rate],
    "gender": [gender],
    "marital_status": [marital_status],
    "education_level": [education_level],
    "employment_status": [employment_status],
    "loan_purpose": [loan_purpose],
    "grade_subgrade": [grade_subgrade]
}

input_df = pd.DataFrame(input_data)

# --- CENTERED BUTTON ---
col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
with col_btn2:
    predict_btn = st.button("🔍 Analyze Loan Risk", use_container_width=True)

# --- PREDICTION ---
if predict_btn:

    prediction = model.predict(input_df)[0]

    try:
        probability = model.predict_proba(input_df)[0][1]
    except:
        probability = None

    st.markdown("## 📊 Risk Analysis Result")
    st.markdown("---")

    if probability is not None:
        score = probability * 100

        # --- RISK DISPLAY ---
        if score >= 70:
            st.success(f"✅ **Low Risk Borrower**\n\nConfidence: {score:.2f}%")
        elif score >= 40:
            st.warning(f"⚠️ **Medium Risk Borrower**\n\nConfidence: {score:.2f}%")
        else:
            st.error(f"❌ **High Risk Borrower**\n\nConfidence: {score:.2f}%")

        # --- PROGRESS BAR ---
        st.progress(int(score))

        # --- INTERPRETATION ---
        st.markdown("### 💡 Interpretation")

        if score < 40:
            st.write("This applicant shows **high financial risk**. Loan approval should be carefully reconsidered.")
        elif score < 70:
            st.write("This applicant has **moderate stability**, but some risk factors exist. Proceed with caution.")
        else:
            st.write("This applicant has a **strong financial profile** with a high likelihood of repayment.")

    else:
        # fallback
        if prediction == 1:
            st.success("✅ Loan Likely to be Paid Back")
        else:
            st.error("❌ High Risk of Default")