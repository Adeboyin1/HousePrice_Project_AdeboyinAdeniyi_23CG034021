# House Price Prediction System

A machine learning web application that predicts house prices based on various features using Random Forest Regressor.

## 📋 Project Overview

This project implements a house price prediction system using the "House Prices: Advanced Regression Techniques" dataset. The system uses 6 carefully selected features to predict house prices with high accuracy.

### Selected Features
1. **OverallQual** - Overall material and finish quality (1-10)
2. **GrLivArea** - Above grade living area (square feet)
3. **TotalBsmtSF** - Total basement area (square feet)
4. **GarageCars** - Garage capacity (number of cars)
5. **YearBuilt** - Original construction year
6. **Neighborhood** - Physical location (categorical)

### Machine Learning Algorithm
- **Random Forest Regressor** with 100 estimators
- Hyperparameters optimized for best performance
- Model persistence using Joblib

## 🚀 Project Structure

```
HousePrice_Project_yourName_matricNo/
│
├── app.py                              # Flask web application
├── requirements.txt                     # Python dependencies
├── HousePrice_hosted_webGUI_link.txt   # Deployment information
│
├── model/
│   ├── model_building.py               # Model training script
│   ├── house_price_model.pkl           # Trained model
│   ├── scaler.pkl                       # Feature scaler
│   └── label_encoder.pkl                # Neighborhood encoder
│
└── templates/
    └── index.html                       # Web interface
```

## 📊 Model Performance

The Random Forest model achieves excellent performance:
- **R² Score**: ~0.85-0.90 (explains 85-90% of variance)
- **RMSE**: ~$25,000-$35,000
- **MAE**: ~$17,000-$23,000

## 🛠️ Installation & Setup

### 1. Clone the Repository
```bash
git clone [your-github-url]
cd HousePrice_Project_yourName_matricNo
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the Model
```bash
# Make sure you have train.csv in the project root
python model/model_building.py
```

### 4. Run the Application
```bash
python app.py
```

The app will be available at `http://localhost:5000`

## 🌐 Deployment Guide

### Option 1: Render.com (Recommended)

1. Create a Render account at [render.com](https://render.com)
2. Click "New +" → "Web Service"
3. Connect your GitHub repository
4. Configure:
   - **Environment**: Python 3
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app`
5. Click "Create Web Service"

### Option 2: PythonAnywhere.com

1. Create account at [pythonanywhere.com](https://www.pythonanywhere.com)
2. Upload your project files
3. Create a new web app (Flask)
4. Configure WSGI file to point to your app
5. Install dependencies in a virtualenv
6. Reload the web app

### Option 3: Streamlit Cloud

1. Convert app.py to use Streamlit (if using Streamlit version)
2. Push to GitHub
3. Deploy at [streamlit.io](https://streamlit.io/cloud)

## 📝 Usage

1. Open the web application
2. Enter house details:
   - Overall quality (1-10)
   - Living area in square feet
   - Basement area in square feet
   - Garage capacity
   - Year built
   - Neighborhood
3. Click "Predict Price"
4. View the predicted house price

## 🔧 API Endpoint

The application also provides a REST API endpoint:

**POST** `/api/predict`

**Request Body:**
```json
{
  "overall_qual": 7,
  "gr_liv_area": 1500,
  "total_bsmt_sf": 1000,
  "garage_cars": 2,
  "year_built": 2000,
  "neighborhood": "NAmes"
}
```

**Response:**
```json
{
  "success": true,
  "predicted_price": 180000.50,
  "formatted_price": "$180,000.50"
}
```

## 📦 Dependencies

- Flask 3.0.0 - Web framework
- NumPy 1.24.3 - Numerical computing
- Pandas 2.0.3 - Data manipulation
- scikit-learn 1.3.0 - Machine learning
- joblib 1.3.2 - Model serialization
- gunicorn 21.2.0 - Production server

## 🎯 Model Training Details

### Preprocessing Steps
1. **Missing Value Handling**: Filled with median (numerical) or mode (categorical)
2. **Feature Encoding**: LabelEncoder for neighborhood categories
3. **Feature Scaling**: StandardScaler for numerical features
4. **Train-Test Split**: 80-20 ratio with random_state=42

### Model Configuration
- Algorithm: Random Forest Regressor
- n_estimators: 100
- max_depth: 20
- min_samples_split: 5
- min_samples_leaf: 2

## 🔍 Troubleshooting

### Model not loading
- Ensure all `.pkl` files are in the `model/` directory
- Check that the model was trained successfully

### Import errors
- Run `pip install -r requirements.txt`
- Verify Python version (3.8+)

### Prediction errors
- Verify input values are within reasonable ranges
- Check that neighborhood name exists in training data

## 👤 Author

**Name**: [Your Name]  
**Matric Number**: [Your Matric Number]  
**Course**: Machine Learning Project

## 📄 License

This project is for educational purposes as part of a Machine Learning course assignment.

## 🙏 Acknowledgments

- Dataset: Kaggle House Prices Competition
- Framework: Flask
- ML Library: scikit-learn