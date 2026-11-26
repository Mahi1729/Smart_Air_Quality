# 🌍 SmartAir — Explainable Air Quality Prediction & Pollution Insights

An interactive Machine Learning application that predicts **Carbon Monoxide (CO) concentration** using historical environmental and pollutant measurements.

SmartAir demonstrates the complete machine learning workflow, from data preprocessing and model training to evaluation and deployment through an interactive Streamlit web application.

---

## 📌 Project Overview

Air pollution is one of the major environmental challenges affecting human health and the ecosystem. Monitoring pollutant concentrations and understanding their relationship with environmental conditions is essential for studying air quality.

SmartAir uses historical air-quality data to learn relationships between environmental parameters, pollutant sensor readings, and carbon monoxide concentration.

The trained ML model accepts environmental measurements as input and predicts the expected `CO(GT)` concentration.

The project provides an interactive interface where users can enter environmental values and obtain a prediction without needing to run the model manually.

> **Note:** SmartAir is an educational ML research prototype. It predicts the dataset's CO(GT) measurement and is not an official Air Quality Index (AQI) calculator.

---

## 🎯 Objectives

- Analyze real-world air-quality data.
- Perform data cleaning and preprocessing.
- Understand the relationship between environmental parameters and pollutant concentrations.
- Train and evaluate machine learning regression models.
- Predict carbon monoxide concentration using environmental measurements.
- Develop an interactive web application using Streamlit.
- Demonstrate the complete ML lifecycle, including model training, evaluation, and deployment.

---

## 📊 Dataset

**Dataset:** UCI Air Quality Dataset

**Source:** [UCI Machine Learning Repository – Air Quality](https://archive.ics.uci.edu/dataset/360/air+quality)

The dataset contains hourly measurements of air pollutants and environmental variables collected using an air-quality monitoring system.

It includes:

- Gas sensor responses
- Ground-truth pollutant concentrations
- Temperature
- Relative humidity
- Absolute humidity
- Time-related information

The dataset contains missing values and sensor-related measurements, making it suitable for demonstrating real-world data preprocessing techniques.

### Prediction Target

`CO(GT)` — Ground-truth carbon monoxide concentration.

The model performs a **regression task**, as the target is a continuous numerical value.

---

## 🧠 Machine Learning Workflow

SmartAir follows a structured machine learning pipeline:

1. **Data Collection** – Obtain historical air-quality data from the UCI repository.
2. **Data Preprocessing** – Clean the dataset and handle missing values.
3. **Feature Preparation** – Select environmental and pollutant measurements as input features.
4. **Train-Test Split** – Divide the dataset into training and testing subsets.
5. **Model Training** – Train a regression model using the prepared data.
6. **Model Evaluation** – Evaluate predictions using appropriate regression metrics.
7. **Model Persistence** – Save the trained model for reuse.
8. **Deployment** – Integrate the trained model into a Streamlit application.

---

## 🌡️ Input Parameters

The SmartAir application accepts the following environmental and pollutant measurements:

| Parameter | Description |
|---|---|
| `T` | Temperature |
| `RH` | Relative Humidity |
| `AH` | Absolute Humidity |
| `hour` | Hour of measurement |
| `month` | Month of measurement |
| `day_of_week` | Day of the week |
| `PT08.S2(NMHC)` | Metal-oxide sensor response associated with NMHC |
| `PT08.S3(NOx)` | Metal-oxide sensor response associated with NOx |
| `PT08.S4(NO2)` | Metal-oxide sensor response associated with NO2 |
| `PT08.S5(O3)` | Metal-oxide sensor response associated with O3 |
| `NOx(GT)` | Ground-truth nitrogen oxides concentration |
| `NO2(GT)` | Ground-truth nitrogen dioxide concentration |
| `C6H6(GT)` | Ground-truth benzene concentration |

These features provide information about environmental conditions and pollutant levels that may help the model estimate CO concentration.

---

## ⚙️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning model training and evaluation |
| Joblib | Saving and loading the trained model |
| Streamlit | Interactive web application |
| Git & GitHub | Version control and project hosting |
| Streamlit Community Cloud | Application deployment |

---

## 🖥️ Application Features

- Interactive environmental measurement inputs
- Carbon monoxide concentration prediction
- Model performance section
- About and methodology section
- User-friendly web interface
- Deployed application accessible through a public URL

---

## 🚀 Run SmartAir Locally

Follow these steps to run the project on your computer.

### 1. Clone the Repository

```bash
git clone https://github.com/Mahi1729/Smart_Air_Quality.git
```

### 2. Navigate to the Project Directory

```bash
cd Smart_Air_Quality
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Train the Model

```bash
python train_model.py
```

This script prepares the dataset, trains the machine learning model, evaluates it, and saves the trained model according to the implementation.

### 7. Launch the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

---

## 📈 Model Evaluation

The model is evaluated using regression metrics to understand the difference between actual and predicted CO concentrations.

Common regression evaluation metrics include:

- **MAE (Mean Absolute Error):** Average absolute difference between actual and predicted values.
- **MSE (Mean Squared Error):** Average squared prediction error.
- **RMSE (Root Mean Squared Error):** Square root of MSE, expressed in the target's scale.
- **R² Score:** Measures how well the model explains variation in the target variable.

Actual evaluation values should be taken from the model training and evaluation output.

---

## 🔍 Limitations

- Predictions depend on the quality and distribution of historical dataset measurements.
- The model may not generalize perfectly to different locations or environmental conditions.
- Sensor measurements may contain noise or uncertainty.
- Predictions are estimates and should not replace professional air-quality monitoring systems.
- The application currently focuses on CO(GT) prediction rather than complete AQI calculation.

---

## 🔮 Future Scope

SmartAir can be extended through:

- Prediction of additional air pollutants
- Integration with live environmental sensors
- Real-time air-quality monitoring
- Comparison of additional regression algorithms
- Explainability techniques such as SHAP
- Time-series forecasting of pollutant concentrations
- Location-based pollution insights
- Improved model generalization and robustness

---

## 📚 References

1. UCI Machine Learning Repository — [Air Quality Dataset](https://archive.ics.uci.edu/dataset/360/air+quality)
2. Scikit-learn Documentation — [Machine Learning in Python](https://scikit-learn.org/stable/)
3. Streamlit Documentation — [Build Data Apps](https://docs.streamlit.io/)

---
---

⭐ If you find this project interesting, feel free to explore the repository and try the live application!
