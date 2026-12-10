"""Streamlit app: Student Performance Predictor.

Loads the trained RandomForestClassifier from Student_performance_project.pkl
and predicts whether a student will pass (Yes) or not (No).
"""

from pathlib import Path
import pickle

import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "Student_performance_project.pkl"

FEATURES = [
    "gender",
    "age",
    "study_hours_per_week",
    "attendance_rate",
    "parent_education",
    "internet_access",
    "extracurricular",
    "previous_score",
    "final_score",
]

GENDER = {"Female": 0, "Male": 1}
YES_NO = {"No": 0, "Yes": 1}
PARENT_EDU = {
    "No formal education": 0,
    "High school": 1,
    "Diploma / Some college": 2,
    "Bachelor's degree": 3,
    "Master's or higher": 4,
}

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


st.title("🎓 Student Performance Predictor")
st.markdown("##### 👨‍💻 Created by **Saurabh Dahake**")
st.write("Enter a student's details to predict whether they are likely to **pass**.")

try:
    model = load_model()
except FileNotFoundError:
    st.error(f"Model file not found: `{MODEL_PATH.name}`. Put it in the same folder as `app.py`.")
    st.stop()
except Exception as exc:  # e.g. scikit-learn version mismatch
    st.error(
        "Could not load the model. This is usually a scikit-learn version mismatch. "
        "The model was trained with scikit-learn 1.10.0, so use the pinned version "
        "in requirements.txt."
    )
    st.exception(exc)
    st.stop()

with st.form("student_form"):
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", list(GENDER))
        age = st.number_input("Age", min_value=10, max_value=30, value=17, step=1)
        study_hours = st.slider("Study hours per week", 0.0, 40.0, 10.0, 0.5)
        attendance = st.slider("Attendance rate (%)", 0.0, 100.0, 80.0, 0.5)
        parent_edu = st.selectbox("Parent education", list(PARENT_EDU), index=1)

    with col2:
        internet = st.selectbox("Internet access at home", list(YES_NO), index=1)
        extra = st.selectbox("Extracurricular activities", list(YES_NO), index=1)
        previous = st.slider("Previous score", 0.0, 100.0, 65.0, 0.5)
        final = st.slider("Final score", 0.0, 100.0, 60.0, 0.5)

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    row = {
        "gender": GENDER[gender],
        "age": age,
        "study_hours_per_week": study_hours,
        "attendance_rate": attendance,
        "parent_education": PARENT_EDU[parent_edu],
        "internet_access": YES_NO[internet],
        "extracurricular": YES_NO[extra],
        "previous_score": previous,
        "final_score": final,
    }
    X = pd.DataFrame([row])[FEATURES]

    prediction = model.predict(X)[0]
    proba = dict(zip(model.classes_, model.predict_proba(X)[0]))
    p_yes = float(proba.get("Yes", 0.0))

    st.divider()
    if prediction == "Yes":
        st.success("✅ Prediction: **Likely to PASS**")
    else:
        st.error("⚠️ Prediction: **At risk of NOT passing**")

    st.metric("Probability of passing", f"{p_yes:.1%}")
    st.progress(min(max(p_yes, 0.0), 1.0))

    with st.expander("See input data sent to the model"):
        st.dataframe(X, hide_index=True)

st.caption("Built by Saurabh Dahake using Streamlit and scikit-learn.")
