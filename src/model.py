from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

def make_models(random_state=42):
    def pipe(estimator, scale=False):
        steps=[("imputer", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        steps.append(("model", estimator))
        return Pipeline(steps)
    return {
        "Linear Regression": pipe(LinearRegression(), True),
        "Decision Tree": pipe(DecisionTreeRegressor(random_state=random_state)),
        "Random Forest": pipe(RandomForestRegressor(n_estimators=250, random_state=random_state, n_jobs=-1)),
        "Support Vector Regression": pipe(SVR(), True),
        "K-Nearest Neighbors": pipe(KNeighborsRegressor(n_neighbors=7), True)
    }
