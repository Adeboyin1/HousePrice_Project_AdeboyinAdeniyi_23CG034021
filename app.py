from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the trained model, scaler, and label encoder
model = joblib.load('model/house_price_model.pkl')
scaler = joblib.load('model/scaler.pkl')
label_encoder = joblib.load('model/label_encoder.pkl')

# Get neighborhood classes
neighborhoods = list(label_encoder.classes_)

@app.route('/')
def home():
    return render_template('index.html', neighborhoods=neighborhoods)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input data from form
        overall_qual = int(request.form['overall_qual'])
        gr_liv_area = float(request.form['gr_liv_area'])
        total_bsmt_sf = float(request.form['total_bsmt_sf'])
        garage_cars = float(request.form['garage_cars'])
        year_built = int(request.form['year_built'])
        neighborhood = request.form['neighborhood']
        
        # Encode neighborhood
        neighborhood_encoded = label_encoder.transform([neighborhood])[0]
        
        # Create feature array
        features = np.array([[
            overall_qual,
            gr_liv_area,
            total_bsmt_sf,
            garage_cars,
            year_built,
            neighborhood_encoded
        ]])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        
        # Format prediction
        predicted_price = f"${prediction:,.2f}"
        
        return render_template('index.html', 
                             neighborhoods=neighborhoods,
                             prediction=predicted_price,
                             input_data={
                                 'overall_qual': overall_qual,
                                 'gr_liv_area': gr_liv_area,
                                 'total_bsmt_sf': total_bsmt_sf,
                                 'garage_cars': garage_cars,
                                 'year_built': year_built,
                                 'neighborhood': neighborhood
                             })
    
    except Exception as e:
        error_message = f"Error: {str(e)}"
        return render_template('index.html', 
                             neighborhoods=neighborhoods,
                             error=error_message)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    try:
        data = request.get_json()
        
        # Encode neighborhood
        neighborhood_encoded = label_encoder.transform([data['neighborhood']])[0]
        
        # Create feature array
        features = np.array([[
            data['overall_qual'],
            data['gr_liv_area'],
            data['total_bsmt_sf'],
            data['garage_cars'],
            data['year_built'],
            neighborhood_encoded
        ]])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        
        return jsonify({
            'success': True,
            'predicted_price': float(prediction),
            'formatted_price': f"${prediction:,.2f}"
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

if __name__ == '__main__':
    app.run(debug=True)