import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import warnings

# Load your dataset
df = pd.read_csv('crop_yield_dataset.csv')  # Change filename as needed

# Drop date column (not useful for this regression)
df = df.drop(columns=['Date'], errors='ignore')

# Handle missing values (drop rows with missing target, fill inputs with median or mode)
df = df.dropna(subset=['Crop_Yield', 'Crop_Type'])  # Target & must-have label
for col in ['Soil_pH', 'Temperature', 'Humidity', 'Wind_Speed', 'N', 'P', 'K', 'Soil_Quality']:
    if col in df:
        df[col] = df[col].fillna(df[col].median())

# Specify features and target
num_features = ['Soil_pH', 'Temperature', 'Humidity', 'Wind_Speed', 'N', 'P', 'K', 'Soil_Quality']
cat_features = ['Crop_Type']  # Add 'Soil_Type' if you want: ['Crop_Type', 'Soil_Type']
target = 'Crop_Yield'

# Split dataset
X = df[num_features + cat_features]
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build a column transformer for pre-processing
ct = ColumnTransformer([
    ('num', StandardScaler(), num_features),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
])

# Build full pipeline with a high-accuracy model
rf = RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)

pipe = Pipeline([
    ('preprocess', ct),
    ('regressor', rf)
])

# Optionally, tune RandomForest hyperparameters here with GridSearchCV for max accuracy

print("Training model ...")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    pipe.fit(X_train, y_train)

# Evaluate
y_pred = pipe.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"RandomForest MAE: {mae:.1f}, R2: {r2:.3f}")

# Save the trained model (pipeline includes preprocessors)
joblib.dump(pipe, 'crop_yield_best_model.pkl')
print(" Model and preprocessors saved as crop_yield_best_model.pkl")

# Test prediction
sample = X_test.iloc[:1]
print("Sample prediction, input:", sample.to_dict(orient='records')[0])
print("Predicted:", pipe.predict(sample)[0], "Actual:", y_test.iloc[0])
