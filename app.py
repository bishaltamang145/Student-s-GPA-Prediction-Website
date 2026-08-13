import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO

# ----------------------------------------------------------------------------
# Page Config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="GPA Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------------------------------
# Custom CSS Styling
# ----------------------------------------------------------------------------
st.markdown("""
<style>
    .main-header {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(90deg, #6a11cb 0%, #2575fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding-bottom: 0;
        margin-bottom: 0;
    }
    .sub-header {
        text-align: center;
        color: #6b7280;
        font-size: 1.05rem;
        margin-top: 0;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 16px;
        text-align: center;
        color: white;
        box-shadow: 0 4px 15px rgba(0,0,0,0.15);
    }
    .metric-card h1 {
        font-size: 3rem;
        margin: 0.2rem 0;
    }
    .metric-card p {
        margin: 0;
        font-size: 1rem;
        opacity: 0.9;
    }
    .grade-badge {
        display: inline-block;
        padding: 0.4rem 1.2rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 1.1rem;
        margin-top: 0.5rem;
    }
    .stButton>button {
        background: linear-gradient(90deg, #6a11cb 0%, #2575fc 100%);
        color: white;
        font-weight: 600;
        border-radius: 10px;
        padding: 0.6rem 1.5rem;
        border: none;
        width: 100%;
    }
    .stButton>button:hover {
        opacity: 0.9;
        color: white;
    }
    section[data-testid="stSidebar"] {
        background-color: #f8f9fc;
    }
    .footer-note {
        text-align: center;
        color: #9ca3af;
        font-size: 0.85rem;
        margin-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Load Model + Feature Columns
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    with open('gpa_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('feature_columns.pkl', 'rb') as f:
        feature_cols = pickle.load(f)
    return model, feature_cols

try:
    model, feature_cols = load_model()
except FileNotFoundError:
    st.error("⚠️ Model files not found. Make sure `gpa_model.pkl` and `feature_columns.pkl` "
             "are in the same folder as this app.")
    st.stop()

# ----------------------------------------------------------------------------
# Helper: GPA -> Letter Grade + Color
# ----------------------------------------------------------------------------
def gpa_to_grade(gpa):
    if gpa >= 3.5:
        return "A", "#22c55e"
    elif gpa >= 3.0:
        return "B", "#84cc16"
    elif gpa >= 2.5:
        return "C", "#eab308"
    elif gpa >= 2.0:
        return "D", "#f97316"
    else:
        return "F", "#ef4444"

def gpa_gauge(gpa):
    """Small horizontal gauge chart for GPA (0-4 scale)."""
    fig, ax = plt.subplots(figsize=(6, 0.9))
    ax.barh([0], [4], color="#e5e7eb", height=0.5)
    color = gpa_to_grade(gpa)[1]
    ax.barh([0], [gpa], color=color, height=0.5)
    ax.set_xlim(0, 4)
    ax.set_yticks([])
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.spines[['top', 'right', 'left']].set_visible(False)
    fig.tight_layout()
    return fig

# ----------------------------------------------------------------------------
# Sidebar Navigation
# ----------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/color/96/graduation-cap.png", width=70)
    st.title("GPA Predictor")
    st.caption("Machine Learning powered student GPA estimation")
    st.markdown("---")
    mode = st.radio("Choose input mode:", ["📝 Manual Entry", "📁 Upload CSV"])
    st.markdown("---")
    st.markdown("### 📊 Model Info")
    st.markdown(f"""
    - **Algorithm:** Linear Regression
    - **Test R² Score:** 0.953
    - **Features used:** {len(feature_cols)}
    """)
    st.markdown("---")
    st.markdown(
        "<div class='footer-note'>Built with Streamlit 🚀<br>Portfolio project</div>",
        unsafe_allow_html=True
    )

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown("<div class='main-header'>🎓 Student GPA Predictor</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='sub-header'>Predict a student's GPA from study habits, attendance, "
    "and support factors using a trained regression model</div>",
    unsafe_allow_html=True
)

# ============================================================================
# MODE 1: MANUAL ENTRY
# ============================================================================
if mode == "📝 Manual Entry":

    st.markdown("### Enter Student Details")
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.slider("Age", 15, 18, 16)
        gender = st.selectbox("Gender", options=[0, 1], format_func=lambda x: "Male" if x == 0 else "Female")
        ethnicity = st.selectbox(
            "Ethnicity", options=[0, 1, 2, 3],
            format_func=lambda x: {0: "Group A", 1: "Group B", 2: "Group C", 3: "Group D"}[x]
        )
        parental_education = st.selectbox(
            "Parental Education", options=[0, 1, 2, 3, 4],
            format_func=lambda x: {
                0: "None", 1: "High School", 2: "Some College",
                3: "Bachelor's", 4: "Higher"
            }[x]
        )

    with col2:
        study_time = st.slider("Study Time (hrs/week)", 0.0, 25.0, 10.0, step=0.5)
        absences = st.slider("Absences (per term)", 0, 30, 5)
        tutoring = st.selectbox("Tutoring", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
        parental_support = st.selectbox(
            "Parental Support", options=[0, 1, 2, 3, 4],
            format_func=lambda x: {0: "None", 1: "Low", 2: "Moderate", 3: "High", 4: "Very High"}[x]
        )

    with col3:
        extracurricular = st.selectbox("Extracurricular", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
        sports = st.selectbox("Sports", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
        music = st.selectbox("Music", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
        volunteering = st.selectbox("Volunteering", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("🔮 Predict GPA")

    if predict_btn:
        input_dict = {
            'Age': age, 'Gender': gender, 'Ethnicity': ethnicity,
            'ParentalEducation': parental_education, 'StudyTimeWeekly': study_time,
            'Absences': absences, 'Tutoring': tutoring, 'ParentalSupport': parental_support,
            'Extracurricular': extracurricular, 'Sports': sports, 'Music': music,
            'Volunteering': volunteering
        }
        input_df = pd.DataFrame([input_dict])[feature_cols]
        pred_gpa = float(np.clip(model.predict(input_df)[0], 0, 4))
        grade, color = gpa_to_grade(pred_gpa)

        st.markdown("---")
        st.markdown("### 📈 Prediction Result")

        rcol1, rcol2 = st.columns([1, 2])
        with rcol1:
            st.markdown(f"""
            <div class="metric-card">
                <p>Predicted GPA</p>
                <h1>{pred_gpa:.2f}</h1>
                <span class="grade-badge" style="background-color:{color}; color:white;">
                    Grade {grade}
                </span>
            </div>
            """, unsafe_allow_html=True)

        with rcol2:
            st.markdown("**GPA Scale (0 - 4.0)**")
            st.pyplot(gpa_gauge(pred_gpa))
            if pred_gpa >= 3.5:
                st.success("Excellent predicted performance! Keep up the great study habits.")
            elif pred_gpa >= 2.5:
                st.info("Solid performance. Increasing study time or reducing absences could boost this further.")
            else:
                st.warning("At-risk prediction. Consider tutoring support and improving attendance.")

# ============================================================================
# MODE 2: CSV UPLOAD (BATCH)
# ============================================================================
else:
    st.markdown("### Upload a CSV file")
    st.caption(f"CSV must include these columns: `{', '.join(feature_cols)}`")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)
            missing = [c for c in feature_cols if c not in data.columns]

            if missing:
                st.error(f"❌ Missing required columns: {', '.join(missing)}")
            else:
                X = data[feature_cols]
                preds = np.clip(model.predict(X), 0, 4)
                data['Predicted_GPA'] = preds.round(3)
                data['Predicted_Grade'] = [gpa_to_grade(g)[0] for g in preds]

                st.success(f"✅ Predicted GPA for {len(data)} students.")
                st.dataframe(data, use_container_width=True)

                # Summary metrics
                m1, m2, m3 = st.columns(3)
                m1.metric("Average Predicted GPA", f"{data['Predicted_GPA'].mean():.2f}")
                m2.metric("Highest Predicted GPA", f"{data['Predicted_GPA'].max():.2f}")
                m3.metric("Lowest Predicted GPA", f"{data['Predicted_GPA'].min():.2f}")

                # Distribution chart
                st.markdown("#### Distribution of Predicted GPA")
                fig, ax = plt.subplots(figsize=(8, 4))
                sns.histplot(data['Predicted_GPA'], bins=20, kde=True, color="#6a11cb", ax=ax)
                ax.set_xlabel("Predicted GPA")
                st.pyplot(fig)

                # Download button
                csv_buffer = BytesIO()
                data.to_csv(csv_buffer, index=False)
                st.download_button(
                    label="⬇️ Download Predictions as CSV",
                    data=csv_buffer.getvalue(),
                    file_name="gpa_predictions.csv",
                    mime="text/csv"
                )
        except Exception as e:
            st.error(f"Error processing file: {e}")
    else:
        st.info("👆 Upload a CSV file to get batch GPA predictions.")

# ----------------------------------------------------------------------------
# Footer
# ----------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    "<div class='footer-note'>Model trained on student performance data | "
    "Linear Regression (R² = 0.953) | For educational/portfolio purposes only</div>",
    unsafe_allow_html=True
)
