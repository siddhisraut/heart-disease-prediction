
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pickle
import pandas as pd

# Initialize API
app = FastAPI(
    title="❤️ Heart Disease Prediction API",
    description="Machine Learning Based Heart Disease Analysis",
    version="2.0"
)

# Load Random Forest Model
with open("heart_model(4).pkl", "rb") as file:
    model = pickle.load(file)


# Patient Input Schema
class HeartPatient(BaseModel):

    age: int = Field(ge=1, le=120)
    sex: int = Field(ge=0, le=1)
    chol: int = Field(ge=0)
    fbs: int = Field(ge=0, le=1)
    restecg: int = Field(ge=0, le=2)
    exang: int = Field(ge=0, le=1)
    slope: int = Field(ge=0, le=2)
    ca: int = Field(ge=0, le=4)
    thal: int = Field(ge=0, le=3)
    thalach: int = Field(ge=0)
    oldpeak: float = Field(ge=0)


# Home Endpoint
@app.get("/")
def home():

    return {
        "application": "Heart Disease Prediction System",
        "message": "Welcome to Heart Health Analytics",
        "version": "2.0",
        "status": "Running"
    }


# API Status
@app.get("/health")
def health_status():

    return {
        "system": "Heart Disease Prediction API",
        "model": "Random Forest Classifier",
        "status": "Active"
    }


# Model Information
@app.get("/model-info")
def model_information():

    return {
        "algorithm": "Random Forest Classifier",
        "input_features": list(model.feature_names_in_),
        "output_classes": [int(value) for value in model.classes_]
    }


# Heart Disease Prediction
@app.post("/predict-heart-disease")
def predict_heart_disease(patient: HeartPatient):

    try:

        # Prepare Patient Data
        patient_data = pd.DataFrame([{
            "age": patient.age,
            "sex": patient.sex,
            "chol": patient.chol,
            "fbs": patient.fbs,
            "restecg": patient.restecg,
            "exang": patient.exang,
            "slope": patient.slope,
            "ca": patient.ca,
            "thal": patient.thal,
            "thalach": patient.thalach,
            "oldpeak": patient.oldpeak
        }])

        # Model Prediction
        prediction = model.predict(patient_data)[0]

        # Prediction Probability
        probabilities = model.predict_proba(patient_data)[0]

        probability_data = dict(
            zip(model.classes_, probabilities)
        )

        # Convert Prediction
        prediction = int(prediction)

        if prediction == 1:

            result = "Heart Disease Detected"

        elif prediction == 0:

            result = "No Heart Disease Detected"

        else:

            raise HTTPException(
                status_code=500,
                detail="Unexpected model prediction class"
            )

        # Response
        return {
            "patient": {
                "age": patient.age,
                "sex": patient.sex,
                "cholesterol": patient.chol,
                "fasting_blood_sugar": patient.fbs,
                "resting_ecg": patient.restecg,
                "exercise_angina": patient.exang,
                "slope": patient.slope,
                "major_vessels": patient.ca,
                "thal": patient.thal,
                "maximum_heart_rate": patient.thalach,
                "oldpeak": patient.oldpeak
            },

            "prediction_result": {
                "prediction": prediction,
                "status": result
            },

            "probability": {
                "no_heart_disease": round(
                    float(probability_data.get(0, 0)) * 100, 2
                ),

                "heart_disease": round(
                    float(probability_data.get(1, 0)) * 100, 2
                )
            },

            "model": "Random Forest Classifier",
            "api_status": "Success"
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
