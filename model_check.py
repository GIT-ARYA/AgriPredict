from flask import Flask, request, render_template_string, jsonify
import pandas as pd
import joblib
import json
import os
from datetime import datetime
import numpy as np

app = Flask(__name__)

# Update to use your new model (no scaler or encoder unless needed)
model = joblib.load('crop_yield_model.pkl')

HISTORY_FILE = 'prediction_history.json'

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r') as f:
            return json.load(f)
    return []

def save_history(history):
    with open(HISTORY_FILE, 'w') as f:
        json.dump(history, f, indent=2)

form_template = '''
<!-- (Put your full HTML template here, unchanged, just change the input names/labels as shown below) -->
<!doctype html>
<html lang="en">
<head>
  <!-- ... same as before ... -->
</head>
<body>
  <div class="header-bar">
    <!-- ... -->
  </div>

  <div id="predict-section" class="main-container">
    <div class="card">
      <div class="card-header">
        <div class="card-icon">🌱</div>
        <div class="card-title">
          <h2>Soil & Crop Analysis</h2>
          <p>Enter your soil and crop parameters</p>
        </div>
      </div>
      <form method="POST">
        <div class="form-group">
          <label for="soil_quality_index">Soil Quality Index</label>
          <input id="soil_quality_index" name="soil_quality_index" type="number" step="any" required />
        </div>
        <div class="form-group">
          <label for="temperature">Temperature (°C)</label>
          <input id="temperature" name="temperature" type="number" step="any" required />
        </div>
        <div class="form-group">
          <label for="humidity">Humidity (%)</label>
          <input id="humidity" name="humidity" type="number" step="any" required />
        </div>
        <div class="form-group">
          <label for="fertility_index">Fertility Index</label>
          <input id="fertility_index" name="fertility_index" type="number" step="any" required />
        </div>
        <div class="form-group">
          <label for="crop_code">Crop Numeric Code</label>
          <input id="crop_code" name="crop_code" type="number" step="any" required />
        </div>
        <button type="submit" class="submit-btn">
          <span>📊</span>
          Predict Yield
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
          <p>Enter soil & crop data to get yield prediction</p>
        </div>
      {% endif %}
    </div>
  </div>
  <!-- ... rest unchanged (history, script, styles, etc) ... -->
</body>
</html>
'''

@app.route('/', methods=['GET', 'POST'])
def predict():
    prediction = None
    error = None
    if request.method == 'POST':
        try:
            soil_quality_index = float(request.form['soil_quality_index'])
            temperature = float(request.form['temperature'])
            humidity = float(request.form['humidity'])
            fertility_index = float(request.form['fertility_index'])
            crop_code = float(request.form['crop_code'])

            features = np.array([[soil_quality_index, temperature, humidity, fertility_index, crop_code]])
            prediction_value = model.predict(features)[0]
            prediction = round(prediction_value, 2)

            history = load_history()
            history.insert(0, {
                'soil_quality_index': soil_quality_index,
                'temperature': temperature,
                'humidity': humidity,
                'fertility_index': fertility_index,
                'crop_code': crop_code,
                'yield': prediction,
                'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            })
            save_history(history)
        except Exception:
            error = "Invalid input. Please check your entries."
    return render_template_string(form_template, prediction=prediction, error=error)

@app.route('/api/history')
def get_history():
    history = load_history()
    return jsonify(history)

if __name__ == '__main__':
    app.run(debug=True)
