
import os
import pickle
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

print("Loading dataset...")

data = pd.read_csv(os.path.join(BASE_DIR, "diabetes.csv"))

# Clean categorical values
data["gender"] = data["gender"].astype(str).str.strip()
data["smoking_history"] = data["smoking_history"].astype(str).str.strip()

# Create and save encoders
encoders = {}

for col in ["gender", "smoking_history"]:
    encoder = LabelEncoder()
    data[col] = encoder.fit_transform(data[col])
    encoders[col] = encoder

print("Detected categories:")
for col, encoder in encoders.items():
    print(col, list(encoder.classes_))

# Features and target
X = data.drop("diabetes", axis=1)
y = data["diabetes"]

feature_names = X.columns.tolist()

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training Logistic Regression...")

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

# Save model and encoders
model_data = {
    "model": model,
    "features": feature_names,
    "encoders": encoders
}

with open(os.path.join(BASE_DIR, "model.pkl"), "wb") as file:
    pickle.dump(model_data, file)

print("Model and encoders saved successfully!")
