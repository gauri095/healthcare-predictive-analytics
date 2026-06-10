import joblib
import numpy as np

model = joblib.load("models/disease_model.pkl")
scaler = joblib.load("models/scaler.pkl")


def predict_disease(data):

    data = np.array(data).reshape(1, -1)

    scaled_data = scaler.transform(data)

    prediction = model.predict(scaled_data)[0]

    probability = model.predict_proba(
        scaled_data
    )[0][1]

    return prediction, probability


if __name__ == "__main__":

    sample_patient = [
        6,      # Pregnancies
        148,    # Glucose
        72,     # BloodPressure
        35,     # SkinThickness
        0,      # Insulin
        33.6,   # BMI
        0.627,  # DiabetesPedigreeFunction
        50      # Age
    ]

    pred, prob = predict_disease(sample_patient)

    print("Prediction:", pred)
    print("Risk Probability:", round(prob, 2))