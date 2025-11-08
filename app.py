from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
app = Flask(__name__)
# Configure CORS to allow requests from your frontend
CORS(app, origins=["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:5500", "http://127.0.0.1:5500"])

# Load model and scaler
try:
    model = joblib.load('model/logistic_model.pkl')
    scaler = joblib.load('model/scaler.pkl')
    print("Model and scaler loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    scaler = None
# Feature names (must match training)
FEATURE_NAMES = [
    'age', 'length_of_stay', 'num_previous_admissions', 
    'comorbidity_score', 'emergency_admission', 
    'chronic_conditions', 'medication_count',
    'lab_result_1', 'lab_result_2'
]    

# Feature descriptions for interpretation
FEATURE_DESCRIPTIONS = {
    'age': 'Patient Age',
    'length_of_stay': 'Current Hospital Stay Length (days)',
    'num_previous_admissions': 'Number of Previous Admissions (last year)',
    'comorbidity_score': 'Number of Co-existing Conditions',
    'emergency_admission': 'Emergency Admission (1=Yes, 0=No)',
    'chronic_conditions': 'Number of Chronic Conditions',
    'medication_count': 'Number of Medications Prescribed',
    'lab_result_1': 'Lab Result 1 (Standardized)',
    'lab_result_2': 'Lab Result 2 (Standardized)'
}


# @app.route('/')
# def index():
#     return render_template('index.html')
@app.route('/')
def home():
    return jsonify({
        "message": "Patient Readmission Prediction API",
        "status": "running",
        "endpoints": {
            "predict": "POST /predict",
            "model_info": "GET /model_info",
            "health": "GET /health"
        }
    })

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None
    })

@app.route('/predict', methods=['POST','OPTIONS'])
def predict():
    # if model is None or scaler is None:
    #     return jsonify({'error': 'Model not loaded'}), 500

     # Handle preflight OPTIONS request
    if request.method == 'OPTIONS':
        return _build_cors_preflight_response()
    
    if model is None or scaler is None:
        return _corsify_response(jsonify({'error': 'Model not loaded'}), 500)
    
    try:
         # Get data from request
        data = request.get_json()

        if not data:
            return _corsify_response(jsonify({'error': 'No JSON data provided'}), 400)
        
          # Extract features in correct order
        features = []
        for feature in FEATURE_NAMES:
            value = data.get(feature)
            if value is None:
                return _corsify_response(jsonify({'error': f'Missing feature: {feature}'}), 400)
            try:
                features.append(float(value))
            except (ValueError, TypeError):
                return _corsify_response(jsonify({'error': f'Invalid value for {feature}: {value}'}), 400)
            
        # Extract features in correct order
        # features = [data.get(feature, 0) for feature in FEATURE_NAMES]
        
        # Convert to numpy array and reshape
        features_array = np.array(features).reshape(1, -1)

         # Scale features
        features_scaled = scaler.transform(features_array)
        
        # Make prediction
        prediction_proba = model.predict_proba(features_scaled)[0]
        prediction = model.predict(features_scaled)[0]
        
        # Get feature contributions for interpretation
        feature_contributions = get_feature_contributions(features_scaled[0])

        # Calculate risk score (0-100)
        risk_score = int(prediction_proba[1] * 100)

       # Determine risk level
        if risk_score < 30:
            risk_level = "Low"
            recommendation = "Routine follow-up care"
        elif risk_score < 70:
            risk_level = "Medium"
            recommendation = "Schedule follow-up appointment"     
        else:
            risk_level = "High"
            recommendation = "Immediate care coordination needed"

        return jsonify({
            'prediction': int(prediction),
            'risk_score': risk_score,
            'risk_level': risk_level,
            'probability': float(prediction_proba[1]),
            'recommendation': recommendation,
            'feature_contributions': feature_contributions,
            'interpretation': get_model_interpretation(feature_contributions)
        })        
    except Exception as e:
        # return jsonify({'error': str(e)}), 400
        logger.error(f"Prediction error: {str(e)}")
        return _corsify_response(jsonify({'error': str(e)}), 400)
    
def get_feature_contributions(scaled_features):
    """Calculate contribution of each feature to the prediction"""
    if model is None:
        return {}
    
    contributions = {}
    coefficients = model.coef_[0]
    intercept = model.intercept_[0]

    for i, feature in enumerate(FEATURE_NAMES):
        # Contribution is feature value * coefficient
        contribution = scaled_features[i] * coefficients[i]
        contributions[feature] = {
            'contribution': float(contribution),
            'coefficient': float(coefficients[i]),
            'scaled_value': float(scaled_features[i]),
            'description': FEATURE_DESCRIPTIONS[feature]
        }
    
    return contributions

def get_model_interpretation(contributions):
    """Generate human-readable interpretation of the prediction"""
    if not contributions:
        return "Unable to generate interpretation"
        # Sort features by absolute contribution
    sorted_contributions = sorted(
        contributions.items(), 
        key=lambda x: abs(x[1]['contribution']), 
        reverse=True
    )
    interpretation = "Key factors influencing this prediction:\n"

    for feature, info in sorted_contributions[:3]:  # Top 3 factors
        direction = "increases" if info['contribution'] > 0 else "decreases"
        interpretation += f"• {info['description']} {direction} risk\n"
    
    return interpretation

@app.route('/model_info', methods=['GET'])
def get_model_info():
    """Return model metadata and feature information"""
    if model is None:
        return _corsify_response(jsonify({'error': 'Model not loaded'}), 500)
        # return jsonify({'error': 'Model not loaded'}), 500
    # return jsonify({
    #     'model_type': 'Logistic Regression',
    #     'features': FEATURE_NAMES,
    #     'feature_descriptions': FEATURE_DESCRIPTIONS,
    #     'num_features': len(FEATURE_NAMES),
    #     'intercept': float(model.intercept_[0]) if model is not None else 0
    # })
    return _corsify_response(jsonify({
        'model_type': 'Logistic Regression',
        'features': FEATURE_NAMES,
        'feature_descriptions': FEATURE_DESCRIPTIONS,
        'num_features': len(FEATURE_NAMES),
        'intercept': float(model.intercept_[0]) if model is not None else 0
       }))

def _build_cors_preflight_response():
    response = jsonify({'status': 'preflight'})
    response.headers.add("Access-Control-Allow-Origin", "*")
    response.headers.add("Access-Control-Allow-Headers", "*")
    response.headers.add("Access-Control-Allow-Methods", "*")
    return response

def _corsify_response(response, status_code=200):
    response.status_code = status_code
    response.headers.add("Access-Control-Allow-Origin", "*")
    return response

if __name__ == '__main__':
    # Train model if it doesn't exist
    if not os.path.exists('model/logistic_model.pkl'):
        print("Training model...")
        from model.train_model import train_logistic_model
        train_logistic_model()

    logger.info("Starting Flask server on http://localhost:5000")
    app.run(debug=True, port=5000)   