"""Unit II: Patsy, statsmodels OLS diagnostics and scikit-learn validation."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.stattools import durbin_watson
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

CHANNELS = ["tv_spend", "search_spend", "social_spend", "display_spend"]

def fit_marketing_models(data):
    """Fit an interpretable OLS model and a leak-safe sklearn pipeline."""
    model_data = data.copy()
    formula = (
        "sales ~ bs(tv_adstock, df=3) + bs(search_adstock, df=3)"
        " + bs(social_adstock, df=3) + bs(display_adstock, df=3)"
        " + tv_adstock:search_adstock + C(region)"
    )
    ols_model = smf.ols(formula=formula, data=model_data).fit()
    dw_stat = float(durbin_watson(ols_model.resid))

    feature_cols = CHANNELS + ["region"]
    X = model_data[feature_cols]
    y = model_data["sales"]
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_transformer, CHANNELS),
        ("categorical", categorical_transformer, ["region"])
    ])
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(n_estimators=150, random_state=42))
    ])

    # Small demo data: use a reproducible holdout, with a fallback for tiny datasets.
    if len(model_data) >= 8:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        mae = float(mean_absolute_error(y_test, predictions))
        r2 = float(r2_score(y_test, predictions))
    else:
        pipeline.fit(X, y)
        predictions = pipeline.predict(X)
        mae = float(mean_absolute_error(y, predictions))
        r2 = float(r2_score(y, predictions))

    return ols_model, pipeline, {"durbin_watson": dw_stat, "mae": mae, "r2": r2}
