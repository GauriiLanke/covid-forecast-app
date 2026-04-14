# 🧫 COVID-19 Forecasting Platform

> [!NOTE]
> This is a complete end-to-end Applied Data Science project for Time-Series forecasting of COVID-19 cases in India, featuring a robust Machine Learning pipeline, a decoupled Flask REST API, and a beautiful interactive Streamlit dashboard.

## 📖 Project Description
This repository contains a full-stack data science application designed to accurately forecast daily COVID-19 cases. 
It ingests historical data to algorithmically abstract temporal features (Time Lags and Rolling Means) and feeds them into a Supervised `RandomForestRegressor` Machine Learning algorithm to forecast future sequences. The application strongly adheres to structural best practices by strictly decoupling into a backend microservice (Flask) and a frontend analytics interface (Streamlit).

## 🚀 Key Features
- **Data Engineering:** Automated chronologic sorting, missing value abstraction, and daily differential calculations.
- **Advanced Feature Engineering:** Dynamic generation of `lag1`, `lag2`, `lag7`, and 7-day `rolling_mean`.
- **High-Performance ML:** Utilizes a custom-trained scikit-learn algorithm preserving timeline integrity (no cross-validation data leakage).
- **Backend Infrastructure:** A dedicated `flask` microservice offering headless `/predict` access allowing web, mobile, or enterprise platforms to query future predictions externally.
- **Dynamic Streamlit UI:** A fully interactive frontend featuring Light/Dark modes, hover animations, Plotly graph manipulation, and automated CSV dataset compiling.

## 🔗 Dataset
- **Source:** [COVID-19 India Dataset on Kaggle](https://www.kaggle.com/datasets/dhamur/covid19-india-dataset)
- **File Used:** `case_time_series.csv` (Extracted for training the Time-Series forecasting models).
- **Details:** The dataset contains the daily case time-series chronologically filtered specifically targeting cases originating natively in India.

## 📁 Project Structure
```text
covid-forecast-app/
├── data/                  # Contains covid_data.csv 
├── models/                # Holds the compiled covid_model.joblib
├── notebooks/             # Reserved for EDA / Exploratory scripts
├── src/                   # Machine Learning Core Logic
│   ├── preprocess.py      
│   ├── feature_engineering.py
│   └── train_model.py     # Executes full systemic training pipeline
├── app/
│   └── streamlit_app.py   # Frontend Analytics Interface
├── api/
│   └── flask_api.py       # Backend REST microservice
├── requirements.txt       # Environment operational dependencies
└── README.md
```

## ⚙️ Steps to Run Locally

> [!IMPORTANT]  
> Make sure you have python installed and navigate to the project's root directory before running these instructions.

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Retrain the AI Engine (Optional)
If you wish to re-train the model directly on newly appended data:
```bash
cd src
python train_model.py
```

### 3. Start the Backend API (Terminal 1)
This initializes the backend microservice simulation:
```bash
cd api
python flask_api.py
```
*The API will start listening safely on `http://127.0.0.1:5000`*

### 4. Start the Visual Dashboard (Terminal 2)
This launches the beautiful interactive interface:
```bash
cd app
python -m streamlit run streamlit_app.py
```

## 🔌 API Usage (Headless Access)
You can directly ask the model to predict an upcoming sequence without ever using the UI! Because the API accepts standard cross-platform `application/json` bodies, you can securely ping it using PowerShell, cURL, or Python from anywhere.

**Example Request:** `POST /predict`
```powershell
# PowerShell testing simulation mimicking a mobile app data payload
Invoke-RestMethod -Uri "http://127.0.0.1:5000/predict" -Method POST -ContentType "application/json" -Body '{{"lag1": 15000, "lag2": 14500, "lag7": 13000, "rolling_mean": 14000}}'
```

---
*Built as a professional portfolio demonstration of strict Applied Machine Learning deployment fundamentals.*
