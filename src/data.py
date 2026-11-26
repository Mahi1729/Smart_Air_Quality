from pathlib import Path
import zipfile, urllib.request
import pandas as pd

DATA_DIR = Path("data")
RAW_PATH = DATA_DIR / "AirQualityUCI.csv"
ZIP_PATH = DATA_DIR / "air_quality.zip"
UCI_URL = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"

def download_dataset():
    DATA_DIR.mkdir(exist_ok=True)
    if RAW_PATH.exists():
        return RAW_PATH
    print("Downloading the UCI Air Quality dataset...")
    urllib.request.urlretrieve(UCI_URL, ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH) as z:
        csvs = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if not csvs:
            raise FileNotFoundError("The UCI archive did not contain a CSV file.")
        # AirQualityUCI.csv is the main file; extract it to our data folder.
        chosen = next((n for n in csvs if "airqualityuci" in n.lower()), csvs[0])
        with z.open(chosen) as src, open(RAW_PATH, "wb") as dst:
            dst.write(src.read())
    return RAW_PATH

def load_air_quality():
    path = download_dataset()
    # UCI's original file uses semicolon separators and decimal commas.
    df = pd.read_csv(path, sep=";", decimal=",", encoding="latin1")
    df = df.dropna(axis=1, how="all")
    df.columns = [c.strip() for c in df.columns]
    if "Date" in df.columns and "Time" in df.columns:
        df["datetime"] = pd.to_datetime(
            df["Date"].astype(str) + " " + df["Time"].astype(str),
            dayfirst=True, errors="coerce"
        )
        df = df.drop(columns=["Date", "Time"])
    if "datetime" in df.columns:
        df["hour"] = df["datetime"].dt.hour
        df["month"] = df["datetime"].dt.month
        df["day_of_week"] = df["datetime"].dt.dayofweek
        df = df.drop(columns=["datetime"])
    # UCI represents missing sensor readings as -200.
    df = df.replace(-200, float("nan"))
    df = df.dropna(subset=["CO(GT)"])
    # Exclude target and CO-specific sensor PT08.S1 to reduce target leakage.
    features = ["T", "RH", "AH", "hour", "month", "day_of_week",
                "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)",
                "PT08.S5(O3)", "NOx(GT)", "NO2(GT)", "C6H6(GT)"]
    
    features = [f for f in features if f in df.columns]

    # Keep only the selected input features and target
    df = df[features + ["CO(GT)"]].copy()

    # Convert columns to numeric values where possible
    for column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Remove rows only when the target value is missing.
    # Missing input features will be handled by SimpleImputer.
    df = df.dropna(subset=["CO(GT)"])

    # Reset row indexes after cleaning
    df = df.reset_index(drop=True)

    print("Dataset shape after cleaning:", df.shape)
    print("Missing values in input features:")
    print(df[features].isna().sum())

    return df, features, "CO(GT)"

