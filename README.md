# SmartAir — Explainable Air Quality Prediction

A classroom machine-learning project that compares regression models to estimate the **CO(GT)** measurement in the UCI Air Quality dataset and provides an interactive Streamlit interface.

> This is an educational research prototype, not an official AQI service or health warning system.

## Project structure
```
SmartAir_ML_Project/
├── app.py
├── train_model.py
├── requirements.txt
├── src/
│   ├── data.py
│   └── model.py
├── artifacts/            # generated after training
└── data/                 # dataset downloaded automatically
```
## Dataset
UCI Machine Learning Repository — Air Quality:
https://archive.ics.uci.edu/dataset/360/air+quality

## Methods
- Chronological 80/20 train/test split to avoid randomly mixing later observations into training.
- Models: Linear Regression, Decision Tree, Random Forest, SVR, KNN.
- RandomizedSearchCV with TimeSeriesSplit for Random Forest tuning.
- Metrics: MAE, RMSE, R².
- Feature input excludes CO(GT) and PT08.S1(CO) to reduce direct target leakage.


