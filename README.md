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

## Run on Windows (VS Code)

1. Install Python 3.10 or 3.11 and Git.
2. Open this folder in VS Code.
3. Open Terminal → New Terminal.
4. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks activation, use:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
5. Install libraries:
   ```powershell
   python -m pip install -r requirements.txt
   ```
6. Train and compare models:
   ```powershell
   python train_model.py
   ```
   The script downloads the public UCI dataset, cleans it, trains models, performs randomized hyperparameter search using time-series cross-validation, and saves evaluation artifacts.
7. Launch the app:
   ```powershell
   streamlit run app.py
   ```
   Your browser will open a local app address, usually `http://localhost:8501`.

## Dataset
UCI Machine Learning Repository — Air Quality:
https://archive.ics.uci.edu/dataset/360/air+quality

The original dataset uses semicolon-separated columns, decimal commas, and `-200` as a missing-value marker. These are handled in `src/data.py`.

## Methods
- Chronological 80/20 train/test split to avoid randomly mixing later observations into training.
- Models: Linear Regression, Decision Tree, Random Forest, SVR, KNN.
- RandomizedSearchCV with TimeSeriesSplit for Random Forest tuning.
- Metrics: MAE, RMSE, R².
- Feature input excludes CO(GT) and PT08.S1(CO) to reduce direct target leakage.

## Reproducibility & research honesty
- Do not report results before running `python train_model.py`.
- Use the generated `artifacts/model_comparison.csv` in your report.
- The dataset is historical and geographically limited; it is not live city-level data.
- The app estimates CO(GT), not AQI. Do not present it as an official pollution/health alert.

## Deploy publicly
Push this repository to GitHub, then go to https://share.streamlit.io, sign in with GitHub, select **Create app**, choose your repository, branch `main`, and entrypoint `app.py`. Streamlit Community Cloud installs packages from `requirements.txt` and gives you a shareable `*.streamlit.app` URL.
