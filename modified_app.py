from flask import Flask, request, render_template_string, jsonify
import pandas as pd
import joblib
import json
import os
from datetime import datetime
import numpy as np

app = Flask(__name__)

# Load your saved model pipeline (which does NOT include Wind_Speed and Soil_Quality in features)
model = joblib.load('crop_yield_best_model2.pkl')

HISTORY_FILE = 'prediction_history.json'

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r') as f:
            return json.load(f)
    return []

def save_history(history):
    with open(HISTORY_FILE, 'w') as f:
        json.dump(history, f, indent=2)

# HTML template updated to remove Wind_Speed & Soil_Quality inputs but otherwise unchanged
form_template = '''
<!doctype html>
<html lang="en">
<head>
  ... [same head and style as before] ...
</head>
<body>
  <div class="header-bar">
    ... [same header UI] ...
  </div>
  <div id="predict-section" class="main-container">
    <div class="card">
      <div class="card-header">
        <div class="card-icon">🌱</div>
        <div class="card-title">
          <h2>Soil & Crop Features</h2>
          <p>Enter your soil & crop data</p>
        </div>
      </div>
      <form method="POST">
        <div class="form-group">
          <label for="Soil_pH">Soil pH</label>
          <input id="Soil_pH" name="Soil_pH" type="number" step="any" placeholder="6.5" required />
        </div>
        <div class="form-group">
          <label for="Temperature">Temperature</label>
          <input id="Temperature" name="Temperature" type="number" step="any" placeholder="15.2" required />
        </div>
        <div class="form-group">
          <label for="Humidity">Humidity</label>
          <input id="Humidity" name="Humidity" type="number" step="any" placeholder="80" required />
        </div>
        <div class="grid-3">
          <div class="form-group">
            <label for="N">Nitrogen (N)</label>
            <input id="N" name="N" type="number" step="any" placeholder="63" required />
          </div>
          <div class="form-group">
            <label for="P">Phosphorus (P)</label>
            <input id="P" name="P" type="number" step="any" placeholder="60" required />
          </div>
          <div class="form-group">
            <label for="K">Potassium (K)</label>
            <input id="K" name="K" type="number" step="any" placeholder="55" required />
          </div>
        </div>
        <div class="form-group">
          <label for="Crop_Type">Crop Type</label>
          <input id="Crop_Type" name="Crop_Type" type="text" placeholder="Soybean" required autocomplete="off" />
        </div>
        <button type="submit" class="submit-btn">
          <span>📊</span> Predict Yield
        </button>
      </form>
    </div>
    <div class="card">
      <div class="card-header">
        <div class="card-icon">📊</div>
        <div class="card-title">
          <h2>Prediction Results</h2>
          <p>AI-powered yield forecast</p>
        </div>
      </div>
      {% if prediction is not none %}
        <div class="result-box">
          <div class="result-label">Predicted Yield</div>
          <div class="result-value">{{ prediction }}</div>
          <div class="result-unit">kg/ha</div>
        </div>
      {% elif error %}
        <div class="error-box">{{ error }}</div>
      {% else %}
        <div class="empty-state">
          <div class="empty-state-icon">📈</div>
          <p>Enter soil and crop data to get yield prediction</p>
        </div>
      {% endif %}
    </div>
  </div>
  ... [history and script unchanged] ...
</body>
</html>
'''

@app.route('/', methods=['GET', 'POST'])
def predict():
    prediction = None
    error = None
    if request.method == 'POST':
        try:
            input_dict = {
                'Soil_pH': float(request.form['Soil_pH']),
                'Temperature': float(request.form['Temperature']),
                'Humidity': float(request.form['Humidity']),
                'N': float(request.form['N']),
                'P': float(request.form['P']),
                'K': float(request.form['K']),
                'Crop_Type': request.form['Crop_Type'].strip()
            }
            input_df = pd.DataFrame([input_dict])
            prediction_value = model.predict(input_df)[0]
            prediction = round(prediction_value, 2)

            history = load_history()
            record = input_dict.copy()
            record['yield'] = prediction
            record['date'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            history.insert(0, record)
            save_history(history)
        except Exception as e:
            error = f"Invalid input or error during prediction: {e}"

    return render_template_string(form_template, prediction=prediction, error=error)

@app.route('/api/history')
def get_history():
    return jsonify(load_history())

if __name__ == '__main__':
    app.run(debug=True)
