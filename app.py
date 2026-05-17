import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# --- To run this app ---
# Open Terminal and type: streamlit run app.py
# -----------------------

st.set_page_config(
    page_title="OJT Performance Evaluator",
    page_icon="📊",
    layout="wide"
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
    :root {
        --bg-color: #0f172a;
        --card-bg: #1e293b;
        --accent: #3b82f6;
        --text-main: #f8fafc;
        --text-muted: #94a3b8;
    }
    .stApp {
        background-color: var(--bg-color);
        color: var(--text-main);
        font-family: 'Inter', sans-serif;
    }
    h1, h2, h3 {
        color: var(--text-main);
        font-weight: 600;
    }
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
        background: -webkit-linear-gradient(45deg, #60a5fa, #3b82f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .sub-header {
        font-size: 1.1rem;
        color: var(--text-muted);
        margin-bottom: 2rem;
    }
    .score-card {
        background: var(--card-bg);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 2.5rem;
        text-align: center;
        margin-top: 2rem;
        box-shadow: 0 10px 25px rgba(0,0,0,0.3);
    }
    .score-value {
        font-size: 4.5rem;
        font-weight: 700;
        color: #34d399;
        line-height: 1.2;
    }
    .score-label {
        font-size: 1.2rem;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 1.5px;
    }
    .stButton>button {
        width: 100%;
        background-color: var(--accent);
        color: white;
        padding: 0.75rem;
        border-radius: 8px;
        border: none;
        font-weight: 600;
        font-size: 1.1rem;
        margin-top: 1.5rem;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #2563eb;
        transform: translateY(-2px);
    }
</style>
""", unsafe_allow_html=True)

# ── Load Model ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = 'ojt_performance_model.pkl'
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

model = load_model()

# Exact features expected by the model
FEATURE_NAMES = [
    'age', 'gpa', 'attendance_rate', 'hours_rendered', 'tasks_completed',
    'mentor_rating', 'peer_rating', 'punctuality_score', 'communication_score',
    'technical_skills_score', 'adaptability_score', 'initiative_score',
    'ojt_duration_weeks', 'completion_rate', 'gender_Male', 'company_type_NGO',
    'company_type_Private', 'industry_Education', 'industry_Engineering',
    'industry_Environmental', 'industry_Finance', 'industry_Healthcare',
    'industry_IT', 'industry_Manufacturing', 'industry_Marketing',
    'industry_Social Work', 'region_Region I', 'region_Region II',
    'region_Region III', 'region_Region IV-A', 'region_Region IV-B',
    'region_Region IX', 'region_Region V', 'region_Region VI',
    'region_Region VII', 'region_Region VIII', 'region_Region X',
    'region_Region XI', 'region_Region XII'
]

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">OJT Performance Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Evaluate student internship outcomes based on comprehensive field metrics.</div>', unsafe_allow_html=True)

if model is None:
    st.error("Model file 'ojt_performance_model.pkl' not found. Please place it in the same directory.")
    st.stop()

# ── Input Form ───────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3, gap="large")

with col1:
    st.markdown("### Demographics & Placement")
    age = st.number_input("Age", min_value=16, max_value=60, value=21)
    gender = st.selectbox("Gender", ["Female", "Male"])
    gpa = st.number_input("GPA", min_value=1.0, max_value=5.0, value=1.5, step=0.1)
    company_type = st.selectbox("Company Type", ["Government", "NGO", "Private"])
    industry = st.selectbox("Industry", [
        "Agriculture", "Education", "Engineering", "Environmental", "Finance", 
        "Healthcare", "IT", "Manufacturing", "Marketing", "Social Work"
    ])
    region = st.selectbox("Region", [
        "NCR", "CAR", "Region I", "Region II", "Region III", "Region IV-A", 
        "Region IV-B", "Region V", "Region VI", "Region VII", "Region VIII", 
        "Region IX", "Region X", "Region XI", "Region XII"
    ])

with col2:
    st.markdown("### Core Metrics")
    ojt_duration_weeks = st.number_input("OJT Duration (Weeks)", min_value=1, max_value=52, value=10)
    hours_rendered = st.number_input("Hours Rendered", min_value=0, max_value=1000, value=480)
    tasks_completed = st.number_input("Tasks Completed", min_value=0, max_value=200, value=45)
    attendance_rate = st.slider("Attendance Rate (%)", 0.0, 100.0, 95.0)
    completion_rate = st.slider("Program Completion Rate (%)", 0.0, 100.0, 90.0)

with col3:
    st.markdown("### Soft & Technical Skills")
    mentor_rating = st.slider("Mentor Rating (1-5)", 1.0, 5.0, 4.2, step=0.1)
    peer_rating = st.slider("Peer Rating (1-5)", 1.0, 5.0, 4.0, step=0.1)
    punctuality_score = st.slider("Punctuality Score", 0, 100, 85)
    communication_score = st.slider("Communication Score", 0, 100, 80)
    technical_skills_score = st.slider("Technical Skills Score", 0, 100, 82)
    adaptability_score = st.slider("Adaptability Score", 0, 100, 85)
    initiative_score = st.slider("Initiative Score", 0, 100, 80)

# ── Prediction Logic ─────────────────────────────────────────────────────────
if st.button("Calculate Predicted Performance Score"):
    # Initialize a dataframe with zeros for all exactly matched features
    input_df = pd.DataFrame(columns=FEATURE_NAMES)
    input_df.loc[0] = 0.0
    
    # 1. Populate Numeric Features
    input_df.at[0, 'age'] = age
    input_df.at[0, 'gpa'] = gpa
    input_df.at[0, 'attendance_rate'] = attendance_rate
    input_df.at[0, 'hours_rendered'] = hours_rendered
    input_df.at[0, 'tasks_completed'] = tasks_completed
    input_df.at[0, 'mentor_rating'] = mentor_rating
    input_df.at[0, 'peer_rating'] = peer_rating
    input_df.at[0, 'punctuality_score'] = punctuality_score
    input_df.at[0, 'communication_score'] = communication_score
    input_df.at[0, 'technical_skills_score'] = technical_skills_score
    input_df.at[0, 'adaptability_score'] = adaptability_score
    input_df.at[0, 'initiative_score'] = initiative_score
    input_df.at[0, 'ojt_duration_weeks'] = ojt_duration_weeks
    input_df.at[0, 'completion_rate'] = completion_rate
    
    # 2. Populate Categorical / Dummy Features
    if gender == 'Male':
        input_df.at[0, 'gender_Male'] = 1.0
        
    if company_type == 'NGO':
        input_df.at[0, 'company_type_NGO'] = 1.0
    elif company_type == 'Private':
        input_df.at[0, 'company_type_Private'] = 1.0
        
    ind_col = f"industry_{industry}"
    if ind_col in input_df.columns:
        input_df.at[0, ind_col] = 1.0
        
    reg_col = f"region_{region}"
    if reg_col in input_df.columns:
        input_df.at[0, reg_col] = 1.0

    # 3. Predict
    prediction = model.predict(input_df)[0]
    
    # Color logic based on score performance
    score_color = "#34d399" if prediction >= 85 else ("#fbbf24" if prediction >= 75 else "#ef4444")
    
    st.markdown(f"""
    <div class="score-card">
        <div class="score-label">Predicted Final Performance Score</div>
        <div class="score-value" style="color: {score_color};">{prediction:.1f}</div>
    </div>
    """, unsafe_allow_html=True)