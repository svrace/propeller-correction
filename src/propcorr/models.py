"""Baselines B0-B4 and the hybrid model, all with fit(train) / predict(test).

Every model predicts the thrust and power coefficients; efficiency is derived as J*CT/CP.
Hyperparameters are tuned inside the training data only, with propeller-grouped folds, and every tuned
model gets the same budget: a random search over N_ITER candidate settings (equal-budget comparison).
After fit(), each model's `selected` dict holds what it chose or fitted on that split, per target, so the
evaluation script can log every split's choice (in nested CV each outer split may choose differently).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn import config_context
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import make_scorer
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import SEED

FLOW = ["J", "J_rel", "RPM", "log_Re75", "Mach_tip"]
CATALOG = ["D_in", "P_in", "PD"]
SHAPE = ["c_R_25", "c_R_50", "c_R_75", "beta_25", "beta_50", "beta_75", "tc_75", "solidity_75",
         "activity_factor"]
NO_APC = FLOW + CATALOG + SHAPE            # numeric features available without APC's table
CATEGORICAL = ["family"]
INNER_CV = GroupKFold(n_splits=3)
N_ITER = int(os.environ.get("PROPCORR_N_ITER", 20))     # candidate settings per tuned model (equal budget)
N_JOBS = int(os.environ.get("PROPCORR_JOBS", 2))        # parallel inner fits


def _distribution(spec):
    """Search-space entry -> what RandomizedSearchCV samples from."""
    kind = spec[0]
    if kind == "loguniform":
        return loguniform(spec[1], spec[2])
    if kind == "int":
        return randint(spec[1], spec[2] + 1)                 # inclusive upper bound
    if kind == "choice":
        return list(spec[1])
    raise ValueError(f"unknown search-space kind {kind!r}")


def describe_space(space: dict) -> dict[str, str]:
    """Readable search space for MLflow, e.g. {'learning_rate': 'loguniform(0.02, 0.3)'}."""
    out = {}
    for k, spec in space.items():
        name = k.split("__")[-1]
        out[name] = f"one of {list(spec[1])}" if spec[0] == "choice" else f"{spec[0]}({spec[1]}, {spec[2]})"
    return out


def mean_prop_nrmse(y_true, y_pred, prop, scale):
    """Inner tuning score: mean over the validation propellers of RMSE / mean |measured C|.

    Each propeller counts once and on the scale of the outer metric (per-propeller NRMSE), so propellers
    with more points or larger coefficients do not dominate the choice of hyperparameters. `scale` is each
    point's propeller mean |C| of the measured coefficient (also for residual models, whose error in dC
    equals their error in C).
    """
    d = pd.DataFrame({"p": np.asarray(prop), "e2": (np.asarray(y_pred) - np.asarray(y_true)) ** 2,
                      "s": np.asarray(scale)})
    g = d.groupby("p")
    return float((np.sqrt(g["e2"].mean()) / g["s"].first()).mean())


def _tuned(estimator, space, X, y, df, target):
    """Random search with propeller-grouped inner folds.

    Returns the refitted best estimator and a dict with the chosen setting and its inner score.
    The same N_ITER candidates are drawn on every split (fixed random_state), so selections are comparable.
    """
    prop = df["prop_id"].to_numpy()
    scale = df[target].abs().groupby(df["prop_id"]).transform("mean").to_numpy()
    with config_context(enable_metadata_routing=True):
        scorer = make_scorer(mean_prop_nrmse, greater_is_better=False).set_score_request(prop=True, scale=True)
        rs = RandomizedSearchCV(estimator, {k: _distribution(v) for k, v in space.items()}, n_iter=N_ITER,
                                cv=INNER_CV, scoring=scorer, n_jobs=N_JOBS, random_state=SEED)
        rs.fit(X, y, groups=prop, prop=prop, scale=scale)
    chosen = {k.split("__")[-1]: (str(v) if isinstance(v, tuple) else v) for k, v in rs.best_params_.items()}
    return rs.best_estimator_, chosen | {"inner_nrmse": float(-rs.best_score_)}


class APCAsPublished:
    """B0: APC's table interpolated to the measured RPM and J."""
    name = "B0_APC"

    def fit(self, df):
        return self

    def predict(self, df):
        return {"CT": df["CT_apc"].to_numpy(), "CP": df["CP_apc"].to_numpy()}


class GlobalLinear:
    """B1: C = a + b * C_APC, one line per coefficient."""
    name = "B1_linear"

    def fit(self, df):
        self.m = {t: LinearRegression().fit(df[[f"{t}_apc"]], df[t]) for t in ("CT", "CP")}
        self.selected = {t: {"intercept": float(m.intercept_), "slope": float(m.coef_[0])} for t, m in self.m.items()}
        return self

    def predict(self, df):
        return {t: self.m[t].predict(df[[f"{t}_apc"]]) for t in ("CT", "CP")}


class ReynoldsRidge:
    """B2: ridge regression of the residual dC on (C_APC, log Re75, J); prediction = C_APC + dC."""
    name = "B2_re_ridge"
    space = {"ridge__alpha": ("loguniform", 1e-3, 1e3)}

    def fit(self, df):
        self.m, self.selected = {}, {}
        for t in ("CT", "CP"):
            cols = [f"{t}_apc", "log_Re75", "J"]
            pipe = Pipeline([("scale", StandardScaler()), ("ridge", Ridge())])
            self.m[t], self.selected[t] = _tuned(pipe, self.space, df[cols], df[t] - df[f"{t}_apc"], df, t)
        return self

    def predict(self, df):
        return {t: df[f"{t}_apc"].to_numpy() + self.m[t].predict(df[[f"{t}_apc", "log_Re75", "J"]])
                for t in ("CT", "CP")}


def _preprocessor():
    return ColumnTransformer([("num", StandardScaler(), NO_APC),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])


class DataDrivenHGB:
    """B3a: histogram gradient boosting on flow and geometry features, without any APC input."""
    name = "B3_hgb"
    space = {"learning_rate": ("loguniform", 0.02, 0.3), "max_iter": ("int", 100, 600),
             "max_leaf_nodes": ("int", 8, 48), "min_samples_leaf": ("int", 5, 80),
             "l2_regularization": ("loguniform", 1e-4, 10.0)}
    features = NO_APC + CATEGORICAL

    def _X(self, df):
        X = df[self.features].copy()
        X["family"] = X["family"].astype("category")
        return X

    def _target(self, df, t):
        return df[t]

    def _back(self, df, t, yhat):
        return yhat

    def fit(self, df):
        self.m, self.selected = {}, {}
        for t in ("CT", "CP"):
            # early_stopping=False: scikit-learn's early stopping holds out a random 10 % of *points*, so its
            # validation set would contain the training propellers; max_iter is tuned with grouped folds instead
            base = HistGradientBoostingRegressor(random_state=SEED, early_stopping=False,
                                                 categorical_features="from_dtype")
            self.m[t], self.selected[t] = _tuned(base, self.space, self._X(df), self._target(df, t), df, t)
        return self

    def predict(self, df):
        return {t: self._back(df, t, self.m[t].predict(self._X(df))) for t in ("CT", "CP")}


class DataDrivenMLP:
    """B3b: multilayer perceptron on the same features (standardized inputs and target)."""
    name = "B3_mlp"
    space = {"regressor__mlp__hidden_layer_sizes": ("choice", [(32, 32), (64, 64), (128, 64), (128, 128), (64, 64, 64)]),
             "regressor__mlp__alpha": ("loguniform", 1e-6, 1e-1),
             "regressor__mlp__learning_rate_init": ("loguniform", 3e-4, 3e-3),
             "regressor__mlp__batch_size": ("choice", [64, 128, 256]),
             # training stops when the training loss improves by less than tol for 10 epochs; tuning tol with
             # grouped folds sets the training length (the default 1e-4 stopped after ~25 epochs, under-trained)
             "regressor__mlp__tol": ("loguniform", 1e-5, 1e-3)}

    def fit(self, df):
        self.m, self.selected = {}, {}
        for t in ("CT", "CP"):
            pipe = Pipeline([("prep", _preprocessor()),
                             ("mlp", MLPRegressor(max_iter=600, early_stopping=False, random_state=SEED))])
            model = TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())
            self.m[t], self.selected[t] = _tuned(model, self.space, df[NO_APC + CATEGORICAL], df[t], df, t)
        return self

    def predict(self, df):
        return {t: self.m[t].predict(df[NO_APC + CATEGORICAL]) for t in ("CT", "CP")}


class HybridHGB(DataDrivenHGB):
    """Hybrid: gradient boosting learns dC = C - C_APC from all features incl. APC's values.

    Same model class, search space and budget as B3 gradient boosting, so the comparison isolates the
    value of starting from APC's table.
    """
    name = "H_hgb"
    features = NO_APC + ["CT_apc", "CP_apc", "eta_apc"] + CATEGORICAL

    def _target(self, df, t):
        return df[t] - df[f"{t}_apc"]

    def _back(self, df, t, yhat):
        return df[f"{t}_apc"].to_numpy() + yhat


# ------------------------------------------------------------------ B4
def _thrust_params(b2, b1, b0):
    """Characteristic parameters (CT0, CTmax, JmT, J0T) of a fitted quadratic CT(J)."""
    roots = np.roots([b2, b1, b0])
    pos = [r.real for r in roots if abs(r.imag) < 1e-9 and r.real > 0]
    if b2 >= 0 or not pos:
        return None
    J0 = min(pos)
    k = b1 + b0 / J0                                     # dCT(J) = b2 J^2 + k J
    Jm = -k / (2 * b2)
    return {"CT0": b0, "J0T": J0, "JmT": Jm, "CTmax": b2 * Jm ** 2 + k * Jm}


def _power_params(c3, c2, c1, c0):
    """Characteristic parameters (CP0, CPmax, JmP, J0P) of a fitted cubic CP(J)."""
    roots = np.roots([c3, c2, c1, c0])
    pos = [r.real for r in roots if abs(r.imag) < 1e-9 and 0 < r.real < 4]
    if not pos:
        return None
    J0 = min(pos)
    grid = np.linspace(0, J0, 400)
    d = np.polyval([c3, c2, c1, c0], grid) - c0 * (1 - grid / J0)
    i = int(np.argmax(d))
    return {"CP0": c0, "J0P": J0, "JmP": grid[i], "CPmax": d[i]}


def _thrust_poly(CT0, CTmax, JmT, J0T):
    return np.array([-CTmax / JmT ** 2, 2 * CTmax / JmT - CT0 / J0T, CT0])   # Eq. (10)


def _power_poly(CP0, CPmax, JmP, J0P):
    A = np.array([[J0P ** 3, J0P ** 2, J0P, 1.0],
                  [JmP ** 3, JmP ** 2, JmP, 0.0],
                  [3 * JmP ** 2, 2 * JmP, 1.0, 0.0],
                  [0.0, 0.0, 0.0, 1.0]])
    b = np.array([0.0, CPmax - CP0 / J0P * JmP, -CP0 / J0P, CP0])
    return np.linalg.solve(A, b)                                              # Eq. (12)


class KedarisettyManathara:
    """B4: empirical model of Kedarisetty & Manathara (2023), refitted on each training fold.

    Per training propeller, CT(J) is fitted as a quadratic and CP(J) as a cubic; their characteristic
    parameters are regressed on pitch ratio beta = p/R (linear, or quadratic for CT0 and CP0, as in the
    paper). Model A uses the propeller's measured static CT0 and CP0; model B predicts them from beta.
    Their published coefficients are not used because they were fitted on UIUC propellers that may be
    in our test folds.
    """
    QUAD = {"CT0", "CP0"}

    def __init__(self, variant="B"):
        self.variant = variant
        self.name = f"B4_km_{variant}"

    def fit(self, df):
        rows = []
        for pid, g in df.groupby("prop_id"):
            if g["J"].nunique() < 5:
                continue
            tp = _thrust_params(*np.polyfit(g["J"], g["CT"], 2))
            pp = _power_params(*np.polyfit(g["J"], g["CP"], 3))
            if tp and pp:
                rows.append({"beta": 2 * g["PD"].iloc[0], **tp, **pp})
        P = pd.DataFrame(rows)
        self.coef = {}
        for col in ["CT0", "CTmax", "JmT", "J0T", "CP0", "CPmax", "JmP", "J0P"]:
            q = P[col].quantile([0.02, 0.98])
            ok = P[col].between(q.iloc[0], q.iloc[1])                     # drop unstable fits
            deg = 2 if col in self.QUAD else 1
            self.coef[col] = np.polyfit(P.loc[ok, "beta"], P.loc[ok, col], deg)
        self.selected = {"both": {"n_train_props_used": int(len(P))}}
        return self

    def predict(self, df):
        CT, CP = np.full(len(df), np.nan), np.full(len(df), np.nan)
        for pid, idx in df.groupby("prop_id").indices.items():
            g = df.iloc[idx]
            beta = 2 * g["PD"].iloc[0]
            p = {k: float(np.polyval(c, beta)) for k, c in self.coef.items()}
            if self.variant == "A":
                p["CT0"], p["CP0"] = float(g["CT0_med"].iloc[0]), float(g["CP0_med"].iloc[0])
            CT[idx] = np.polyval(_thrust_poly(p["CT0"], p["CTmax"], p["JmT"], p["J0T"]), g["J"])
            CP[idx] = np.polyval(_power_poly(p["CP0"], p["CPmax"], p["JmP"], p["J0P"]), g["J"])
        return {"CT": CT, "CP": CP}
