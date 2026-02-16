"""
Flask Application for IDS - Intrusion Detection System
Features:
- Login authentication
- Dashboard with model predictions
- Real-time anomaly detection API
"""

from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
import pandas as pd
import numpy as np
import pickle
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = 'ids_secret_key_2024'  # Change this in production

# Configuration
MODEL_DIR = Path("results")
DEFAULT_MODEL_PATTERN = "best_model_*.pkl"
DEFAULT_SCALER_PATTERN = "scaler_*.pkl"
DEFAULT_ENCODERS_PATTERN = "label_encoders_*.pkl"

# Global variables for model, scaler, and encoders
model = None
scaler = None
label_encoders = None
feature_names = None

def load_model_artifacts():
    """Load the trained model, scaler, and label encoders"""
    global model, scaler, label_encoders, feature_names
    
    # Find the latest model files
    model_files = sorted(MODEL_DIR.glob(DEFAULT_MODEL_PATTERN))
    scaler_files = sorted(MODEL_DIR.glob(DEFAULT_SCALER_PATTERN))
    encoder_files = sorted(MODEL_DIR.glob(DEFAULT_ENCODERS_PATTERN))
    feature_files = sorted(MODEL_DIR.glob("feature_names_*.txt"))
    
    if not model_files:
        return False, "No trained model found. Please train the model first."
    
    # Load the latest artifacts
    latest_model = model_files[-1]
    latest_scaler = scaler_files[-1] if scaler_files else None
    latest_encoder = encoder_files[-1] if encoder_files else None
    latest_features = feature_files[-1] if feature_files else None
    
    print(f"Loading model: {latest_model.name}")
    with open(latest_model, 'rb') as f:
        model = pickle.load(f)
    
    if latest_scaler:
        print(f"Loading scaler: {latest_scaler.name}")
        with open(latest_scaler, 'rb') as f:
            scaler = pickle.load(f)
    
    if latest_encoder:
        print(f"Loading encoders: {latest_encoder.name}")
        with open(latest_encoder, 'rb') as f:
            label_encoders = pickle.load(f)
    
    if latest_features:
        print(f"Loading features: {latest_features.name}")
        with open(latest_features, 'r') as f:
            feature_names = [line.strip() for line in f.readlines()]
    
    return True, "Model loaded successfully"

# Try to load model on startup
print("Loading model artifacts...")
load_model_artifacts()

# ============================================================================
# ROUTES
# ============================================================================

@app.route("/")
def home():
    """Home page - redirect to login or dashboard"""
    if 'logged_in' in session and session['logged_in']:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route("/login", methods=['GET', 'POST'])
def login():
    """Login page"""
    error = None
    
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        
        # Simple authentication (in production, use proper hashing and database)
        if username == 'admin' and password == 'admin123':
            session['logged_in'] = True
            session['username'] = username
            flash('Successfully logged in!', 'success')
            return redirect(url_for('dashboard'))
        else:
            error = 'Invalid username or password'
    
    return render_template('login.html', error=error)

@app.route("/logout")
def logout():
    """Logout - clear session"""
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

@app.route("/dashboard")
def dashboard():
    """Dashboard page - requires login"""
    if 'logged_in' not in session or not session['logged_in']:
        flash('Please login first.', 'warning')
        return redirect(url_for('login'))
    
    return render_template('dashboard.html', 
                           username=session.get('username', 'User'),
                           model_loaded=model is not None)

@app.route("/predict", methods=['POST'])
def predict():
    """API endpoint for making predictions"""
    if 'logged_in' not in session or not session['logged_in']:
        return jsonify({'error': 'Unauthorized'}), 401
    
    if model is None:
        return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500
    
    try:
        # Get input data from request
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Convert input to DataFrame
        input_df = pd.DataFrame([data])
        
        # Ensure all required features are present
        if feature_names:
            for col in feature_names:
                if col not in input_df.columns:
                    input_df[col] = 0  # Default value for missing features
            input_df = input_df[feature_names]  # Reorder columns
        
        # Encode categorical columns
        if label_encoders:
            categorical_cols = ["protocol_type", "service", "flag"]
            for col in categorical_cols:
                if col in input_df.columns:
                    try:
                        input_df[col] = label_encoders[col].transform(input_df[col].astype(str))
                    except:
                        # Handle unseen categories
                        input_df[col] = 0
        
        # Scale features
        if scaler:
            input_scaled = scaler.transform(input_df)
        else:
            input_scaled = input_df.values
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        prediction_proba = model.predict_proba(input_scaled)[0]
        
        # Interpret prediction
        result = 'Normal' if prediction == 0 else 'Anomaly'
        confidence = float(max(prediction_proba)) * 100
        
        return jsonify({
            'prediction': result,
            'confidence': f"{confidence:.2f}%",
            'probabilities': {
                'normal': f"{prediction_proba[0]*100:.2f}%",
                'anomaly': f"{prediction_proba[1]*100:.2f}%"
            }
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route("/batch_predict", methods=['POST'])
def batch_predict():
    """API endpoint for batch predictions"""
    if 'logged_in' not in session or not session['logged_in']:
        return jsonify({'error': 'Unauthorized'}), 401
    
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.get_json()
        
        if not data or 'samples' not in data:
            return jsonify({'error': 'No samples provided'}), 400
        
        samples = data['samples']
        input_df = pd.DataFrame(samples)
        
        # Ensure all required features are present
        if feature_names:
            for col in feature_names:
                if col not in input_df.columns:
                    input_df[col] = 0
            input_df = input_df[feature_names]
        
        # Encode categorical columns
        if label_encoders:
            categorical_cols = ["protocol_type", "service", "flag"]
            for col in categorical_cols:
                if col in input_df.columns:
                    try:
                        input_df[col] = label_encoders[col].transform(input_df[col].astype(str))
                    except:
                        input_df[col] = 0
        
        # Scale and predict
        if scaler:
            input_scaled = scaler.transform(input_df)
        else:
            input_scaled = input_df.values
        
        predictions = model.predict(input_scaled)
        probabilities = model.predict_proba(input_scaled)
        
        results = []
        for pred, prob in zip(predictions, probabilities):
            results.append({
                'prediction': 'Normal' if pred == 0 else 'Anomaly',
                'confidence': f"{max(prob)*100:.2f}%"
            })
        
        return jsonify({'results': results})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route("/model_info")
def model_info():
    """Get information about the loaded model"""
    if model is None:
        return jsonify({'error': 'No model loaded'}), 404
    
    info = {
        'model_type': type(model).__name__,
        'features_count': len(feature_names) if feature_names else 'Unknown',
        'features': feature_names if feature_names else []
    }
    
    return jsonify(info)

@app.route("/train_model")
def train_model_redirect():
    """Redirect to training (placeholder)"""
    if 'logged_in' not in session or not session['logged_in']:
        flash('Please login first.', 'warning')
        return redirect(url_for('login'))
    
    flash('Please run the training script: python src/models/advanced_model_training.py', 'info')
    return redirect(url_for('dashboard'))

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    return render_template('error.html', error='Page not found'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('error.html', error='Internal server error'), 500

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("="*60)
    print("Starting IDS Flask Application...")
    print("="*60)
    print("\nLogin Credentials:")
    print("  Username: admin")
    print("  Password: admin123")
    print("\nOpen http://127.0.0.1:5000 in your browser")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
