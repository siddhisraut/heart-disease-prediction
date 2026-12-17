
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load Dataset
df = pd.read_csv("heart.csv")

# Remove Missing Values
df = df.dropna()

# Select Input Features
X = df[
    [
        "age",
        "sex",
        "chol",
        "fbs",
        "restecg",
        "exang",
        "slope",
        "ca",
        "thal",
        "thalach",
        "oldpeak"
    ]
]

# Target Variable
y = df["target"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train Model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Model Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("Heart Disease Prediction Model")
print("--------------------------------")
print("Training Data:", len(X_train))
print("Testing Data:", len(X_test))
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save Model
with open("heart_model(4).pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel Saved Successfully!")
print("File Name: heart_model(4).pkl")

print("\nModel Features:")
print(model.feature_names_in_)

print("\nModel Classes:")
print(model.classes_)
