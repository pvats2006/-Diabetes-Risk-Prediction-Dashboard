from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
import pandas as pd
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from inference.predictor import DiabetesPredictor

app = Flask(__name__)
CORS(app)

# Initialize predictor
predictor = DiabetesPredictor()

@app.route('/')
def index():
    with open('src/models/diabetes_app.html', 'r') as f:
        return f.read()

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Create DataFrame with expected columns
        df = pd.DataFrame([{
            'id': 1,
            'gender': data['gender'],
            'age': data['age'],
            'hypertension': data['hypertension'],
            'heart_disease': data['heart_disease'],
            'smoking_history': data['smoking_history'],
            'bmi': data['bmi'],
            'HbA1c_level': data['hba1c_level'],
            'blood_glucose_level': data['blood_glucose_level']
        }])
        
        # Get prediction
        prob = predictor.predict_proba(df)[0]
        
        return jsonify({
            'probability': float(prob),
            'percentage': round(prob * 100, 1)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)