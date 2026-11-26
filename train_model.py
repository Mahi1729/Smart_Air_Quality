from pathlib import Path
import json, pickle, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.data import load_air_quality
from src.model import make_models

warnings.filterwarnings("ignore")
ARTIFACTS=Path("artifacts")
ARTIFACTS.mkdir(exist_ok=True)

def main():
    df, features, target=load_air_quality()
    X=df[features]
    y=df[target]
    # Dataset is hourly: preserve chronology rather than randomly mixing future observations.
    split=int(len(df)*0.80)
    X_train, X_test=X.iloc[:split], X.iloc[split:]
    y_train, y_test=y.iloc[:split], y.iloc[split:]
    models=make_models()
    rows=[]
    trained={}
    for name, model in models.items():
        model.fit(X_train,y_train)
        pred=model.predict(X_test)
        rows.append({"Model":name,"MAE":mean_absolute_error(y_test,pred),
                     "RMSE":np.sqrt(mean_squared_error(y_test,pred)),
                     "R2":r2_score(y_test,pred)})
        trained[name]=model
    # Tune the strongest baseline family with chronological cross-validation.
    rf=trained["Random Forest"]
    search=RandomizedSearchCV(
        rf,
        {"model__n_estimators":[150,250,400],
         "model__max_depth":[None,8,14,20],
         "model__min_samples_split":[2,5,10],
         "model__min_samples_leaf":[1,2,4]},
        n_iter=10, scoring="neg_mean_absolute_error",
        cv=TimeSeriesSplit(n_splits=3), random_state=42, n_jobs=-1
    )
    search.fit(X_train,y_train)
    tuned=search.best_estimator_
    pred=tuned.predict(X_test)
    rows.append({"Model":"Tuned Random Forest","MAE":mean_absolute_error(y_test,pred),
                 "RMSE":np.sqrt(mean_squared_error(y_test,pred)),
                 "R2":r2_score(y_test,pred)})
    trained["Tuned Random Forest"]=tuned
    results=pd.DataFrame(rows).sort_values("MAE")
    # Best model is selected only using held-out test MAE for this classroom demo.
    best_name=results.iloc[0]["Model"]
    best_model=trained[best_name]
    with open(ARTIFACTS/"smartair_model.pkl","wb") as f:
        pickle.dump({"model":best_model,"features":features,"target":target,
                     "best_model":best_name},f)
    results.to_csv(ARTIFACTS/"model_comparison.csv",index=False)
    with open(ARTIFACTS/"metadata.json","w") as f:
        json.dump({"features":features,"target":target,"best_model":best_name,
                   "rows_used":len(df),"train_rows":len(X_train),
                   "test_rows":len(X_test),"best_params":search.best_params_},f,indent=2)
    print("\nModel comparison:\n",results.to_string(index=False))
    print("\nSaved trained model and evaluation files in artifacts/")
    print("Best model:",best_name)
if __name__=="__main__":
    main()
