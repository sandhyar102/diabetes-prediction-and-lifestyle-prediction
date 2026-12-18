# diabetes-prediction-and-lifestyle-prediction
Writing  A Machine Learning-based Diabetes Prediction System that predicts the risk of diabetes and provides personalized lifestyle recommendations to promote healthier living.

# Diabetes Prediction and Lifestyle Recommendation System

## Project Overview
The Diabetes Prediction and Lifestyle Recommendation System is a Machine Learning-based application developed using Python. It predicts the likelihood of diabetes based on user-provided health parameters and provides lifestyle recommendations to encourage healthier living.

## Objectives
- Predict the likelihood of diabetes using Machine Learning.
- Analyze important health parameters.
- Display predicted diabetes risk.
- Provide diet and lifestyle recommendations.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Pickle

## Machine Learning Algorithm
**Logistic Regression** is used to train the model and predict diabetes risk.

## Dataset Attributes
The dataset includes:
- Gender
- Age
- Hypertension
- Heart Disease
- Smoking History
- BMI
- HbA1c Level
- Blood Glucose Level

**Target Variable:** Diabetes

## Project Structure
```text
Diabetes-Prediction/
├── app.py
├── train_model.py
├── diabetes.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run the Project

### 1. Clone the Repository
```bash
git clone https://github.com/sandhyar102/diabetes-prediction-and-lifestyle-prediction.git
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the Model
```bash
python train_model.py
```
This generates the `model.pkl` file.

### 4. Run the Application
```bash
streamlit run app.py
```

## Application Features
- User-friendly interface.
- Health parameter input.
- Diabetes risk prediction.
- Risk probability display.
- Low, moderate and high-risk categories.
- Diet and lifestyle recommendations.

## Disclaimer
This project is developed for educational purposes only. It does not provide a medical diagnosis. Please consult a qualified healthcare professional for medical advice.

## Developed As
M.Sc. Data Science Project
