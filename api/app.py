from flask import Flask, request, jsonify
import pickle
import pandas as pd
import numpy as np
import os
import sys

app = Flask(__name__)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from custom_modules.custom_transformers import (
    RatioTransformer,
    CompositeRiskFeaturesTransformer,
    BinAgeTransformer,
    BinBmiTransformer,
    BinAvgGlucoseLevelTransformer,
    label_encoding_function,
    label_encoding_wrapper,
)
 
model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'optimized_model.pkl'))
with open(model_path, 'rb') as file:
    optimized_model = pickle.load(file)

model = optimized_model['model']
threshold = optimized_model['threshold']

@app.route("/")
def home():
    return "Model API is running!"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    features = data.get('features')

    if not features:
        return jsonify({'error': 'Missing "features" in request'}), 400

    validation_errors = validate_input(features)
    if validation_errors:
        return jsonify({'errors': validation_errors}), 400

    feature_values = {key: [features[key]] for key in features}
    input_df = pd.DataFrame(feature_values)

    raw_prediction = model.predict_proba(input_df)[0][1] 
    
    optimized_prediction = 1 if raw_prediction >= threshold else 0
    
    return jsonify({'prediction': optimized_prediction, 'probability': float(raw_prediction)})


    
expected_schema = {
    'gender': {'type': str, 'values': ['Male', 'Female', 'Other']},
    'age': {'type': (int, float), 'range': (0, 130)},
    'hypertension': {'type': str, 'values': ['Yes', 'No']},
    'heart_disease': {'type': str, 'values': ['Yes', 'No']},
    'ever_married': {'type': str, 'values': ['Yes', 'No']},
    'work_type': {'type': str, 'values': ['Private', 'Self-employed', 'Govt_job', 'Never_worked']},
    'Residence_type': {'type': str, 'values': ['Urban', 'Rural']},
    'avg_glucose_level': {'type': (int, float), 'range': (10, 350)}, 
    'bmi': {'type': (int, float), 'range': (10, 100)}, 
    'smoking_status': {'type': str, 'values': ['formerly smoked', 'never smoked', 'smokes', 'Unknown']}
}

def validate_input(features):
    errors = []
    for key, rules in expected_schema.items():
        value = features.get(key)

        if value is None:
            errors.append(f"Missing feature: {key}")
            continue

        if not isinstance(value, rules['type']):
            errors.append(f"Feature '{key}' must be of type {rules['type']}, got {type(value)}")
            continue

        if 'values' in rules and value not in rules['values']:
            errors.append(f"Invalid value for '{key}': {value}. Expected one of {rules['values']}")

        if 'range' in rules:
            low, high = rules['range']
            if not (low <= value <= high):
                errors.append(f"Value of '{key}' should be in range [{low}, {high}], got {value}")

    return errors


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
