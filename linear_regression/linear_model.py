"""
linear_regression/linear_model.py - Linear regression traffic -> pollution
==========================================================================
Part: data preparation and linear regression (BENZETTA Sami)

Equation: y = b0 + b1*traffic + b2*temperature + ... + e
- y (dependent variable): NO2 or PM2.5
- explanatory variables: traffic volume (+ control variables)
Two models per pollutant:
  (A) simple   : y = b0 + b1*traffic
  (B) multiple : y = b0 + b1*traffic + weather + calendar
Model (B) isolates the effect of traffic better, "all else being equal".

Inference: statsmodels OLS with HAC (Newey-West) standard errors, because the
residuals of an hourly series are autocorrelated; ordinary standard errors
would overstate significance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression

SIMPLE_FEATURES = ["traffic_k"]
MULTI_FEATURES = ["traffic_k", "temp_c", "rain_1h", "snow_1h", "clouds_all",
                  "is_weekend", "is_holiday"]


def fit_ols(train: pd.DataFrame, target: str, features: list[str], hac_lags: int = 24):
    d = train[[target] + features].dropna()
    X = sm.add_constant(d[features])
    res = sm.OLS(d[target], X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    table = pd.DataFrame({"coef": res.params, "std_err": res.bse, "p_value": res.pvalues,
                          "ci_low": res.conf_int()[0], "ci_high": res.conf_int()[1]})
    return res, table


def fit_sklearn(train: pd.DataFrame, target: str, features: list[str]) -> LinearRegression:
    d = train[[target] + features].dropna()
    return LinearRegression().fit(d[features], d[target])


def predict(model: LinearRegression, df: pd.DataFrame, features: list[str]):
    d = df[features].dropna()
    return d.index, np.clip(model.predict(d), 0, None)
