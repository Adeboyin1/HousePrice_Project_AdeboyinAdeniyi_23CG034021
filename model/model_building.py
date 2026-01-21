# House Price Prediction - Model Development
# Part A: Model Development

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# 1. Load the dataset
print("Loading dataset...")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(SCRIPT_DIR, 'train.csv')

# Use the variable here!
df = pd.read_csv(csv_path)
print(f"Dataset shape: {df.shape}")

# 2. Data Preprocessing

# Select 6 features from the recommended 9
# Chosen features: OverallQual, GrLivArea, TotalBsmtSF, GarageCars, YearBuilt, Neighborhood
selected_features = ['OverallQual', 'GrLivArea', 'TotalBsmtSF', 'GarageCars', 'YearBuilt', 'Neighborhood']
target = 'SalePrice'

# Create working dataframe
df_model = df[selected_features + [target]].copy()

print("\nDataset Info:")
print(df_model.info())
print("\nMissing Values:")
print(df_model.isnull().sum())

# a. Handling missing values
# Fill numerical missing values with median
for col in ['TotalBsmtSF', 'GarageCars']:
    if df_model[col].isnull().sum() > 0:
        df_model[col].fillna(df_model[col].median(), inplace=True)

# Fill categorical missing values with mode
if df_model['Neighborhood'].isnull().sum() > 0:
    df_model['Neighborhood'].fillna(df_model['Neighborhood'].mode()[0], inplace=True)

print("\nMissing values after handling:")
print(df_model.isnull().sum())

# c. Encoding categorical variables
le = LabelEncoder()
df_model['Neighborhood_Encoded'] = le.fit_transform(df_model['Neighborhood'])

# Save label encoder for later use
joblib.dump(le, 'model/label_encoder.pkl')
print(f"\nNeighborhood classes: {list(le.classes_)}")

# Prepare features and target
X = df_model[['OverallQual', 'GrLivArea', 'TotalBsmtSF', 'GarageCars', 'YearBuilt', 'Neighborhood_Encoded']]
y = df_model[target]

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# d. Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler for later use
joblib.dump(scaler, 'model/scaler.pkl')

# 3. Implement Random Forest Regressor
print("\n" + "="*50)
print("Training Random Forest Regressor...")
print("="*50)

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

# 4. Train the model
model.fit(X_train_scaled, y_train)
print("Model training completed!")

# 5. Evaluate the model
print("\n" + "="*50)
print("Model Evaluation")
print("="*50)

# Predictions
y_train_pred = model.predict(X_train_scaled)
y_test_pred = model.predict(X_test_scaled)

# Training metrics
train_mae = mean_absolute_error(y_train, y_train_pred)
train_mse = mean_squared_error(y_train, y_train_pred)
train_rmse = np.sqrt(train_mse)
train_r2 = r2_score(y_train, y_train_pred)

print("\nTraining Set Metrics:")
print(f"MAE:  ${train_mae:,.2f}")
print(f"MSE:  ${train_mse:,.2f}")
print(f"RMSE: ${train_rmse:,.2f}")
print(f"R²:   {train_r2:.4f}")

# Test metrics
test_mae = mean_absolute_error(y_test, y_test_pred)
test_mse = mean_squared_error(y_test, y_test_pred)
test_rmse = np.sqrt(test_mse)
test_r2 = r2_score(y_test, y_test_pred)

print("\nTest Set Metrics:")
print(f"MAE:  ${test_mae:,.2f}")
print(f"MSE:  ${test_mse:,.2f}")
print(f"RMSE: ${test_rmse:,.2f}")
print(f"R²:   {test_r2:.4f}")

# Feature importance
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nFeature Importance:")
print(feature_importance)

# 6. Save the trained model
print("\n" + "="*50)
print("Saving Model...")
print("="*50)

joblib.dump(model, 'model/house_price_model.pkl')
print("Model saved successfully as 'house_price_model.pkl'")

# 7. Test model reloading
print("\n" + "="*50)
print("Testing Model Reload...")
print("="*50)

loaded_model = joblib.load('model/house_price_model.pkl')
loaded_scaler = joblib.load('model/scaler.pkl')
loaded_encoder = joblib.load('model/label_encoder.pkl')

# Make a test prediction
sample_input = X_test.iloc[0:1]
sample_scaled = loaded_scaler.transform(sample_input)
prediction = loaded_model.predict(sample_scaled)

print(f"Sample Input:\n{sample_input}")
print(f"\nPredicted Price: ${prediction[0]:,.2f}")
print(f"Actual Price: ${y_test.iloc[0]:,.2f}")
print("\nModel successfully reloaded and tested!")

print("\n" + "="*50)
print("Model Development Complete!")
print("="*50)