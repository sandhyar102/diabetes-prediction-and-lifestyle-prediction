
import os
import pickle
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load model
with open(os.path.join(BASE_DIR, "model.pkl"), "rb") as file:
    model_data = pickle.load(file)

model = model_data["model"]
features = model_data["features"]
encoders = model_data["encoders"]

st.title("🩺 Diabetes Prediction & Lifestyle Advisor")
st.write("Enter patient details below:")

# Get actual categories from training dataset
gender_options = list(encoders["gender"].classes_)
smoking_options = list(encoders["smoking_history"].classes_)

# Input fields
gender = st.selectbox("Gender", gender_options)

age = st.number_input(
    "Age", min_value=1, max_value=120, value=25
)

hypertension = st.selectbox("Hypertension", [0, 1])

heart_disease = st.selectbox("Heart Disease", [0, 1])

smoking_history = st.selectbox(
    "Smoking History", smoking_options
)

bmi = st.number_input(
    "BMI", min_value=10.0, max_value=60.0, value=25.0
)

hba1c = st.number_input(
    "HbA1c Level", min_value=3.0, max_value=15.0, value=5.0
)

glucose = st.number_input(
    "Blood Glucose Level", min_value=50, max_value=300, value=120
)

# Prediction
if st.button("Predict"):

    gender_val = encoders["gender"].transform([gender])[0]

    smoking_val = encoders["smoking_history"].transform(
        [smoking_history]
    )[0]

    input_values = {
        "gender": gender_val,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "smoking_history": smoking_val,
        "bmi": bmi,
        "HbA1c_level": hba1c,
        "blood_glucose_level": glucose
    }

    input_data = pd.DataFrame(
        [[input_values[col] for col in features]],
        columns=features
    )

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.progress(int(probability * 100))
    st.write(f"Risk Probability: {probability * 100:.1f}%")

    if glucose > 150 or hba1c > 6.5:
        st.warning(
            "Clinical indicators suggest elevated diabetes risk."
        )

    if probability >= 0.5:

        st.error("⚠️ High predicted risk of Diabetes")

        st.subheader("🍏 Suggested Diet & Lifestyle")

        st.markdown("""
        **Recommended Foods**
        - Whole grains
        - Leafy vegetables
        - Low-GI fruits
        - Lean proteins

        **Foods to Limit**
        - Sugary drinks
        - Refined carbohydrates
        - Fried foods
        - Processed snacks

        **Lifestyle Suggestions**
        - Regular physical activity
        - Healthy weight management
        - Stress management
        - Regular glucose monitoring
        """)

    elif probability >= 0.4:

        st.warning("⚠️ Moderate predicted risk of Diabetes")
        st.info("Consider healthy lifestyle habits and medical screening.")

    else:

        st.success("✅ Low predicted risk of Diabetes")
        st.info("Maintain a healthy lifestyle and routine health checkups.")

    st.caption(
        "Educational prediction only. This application does not "
        "provide a medical diagnosis. Consult a healthcare professional."
    )
