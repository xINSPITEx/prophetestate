"""ProphetEstate ML pipeline: Ridge vs Lasso vs Random Forest on California housing,
log target, 60/20/20 train/calibration/test split, split-conformal 90% interval."""
import json, math
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
NUM = ["latitude", "longitude", "median_income", "housing_median_age",
       "rooms_per_household", "bedrooms_per_household", "population_per_household"]
CAT = ["ocean_proximity"]

df = pd.read_csv(ROOT / "data" / "housing.csv")
df = df[df["median_house_value"] < 500001].copy()          # drop censored target
df["rooms_per_household"] = df.total_rooms / df.households
df["bedrooms_per_household"] = df.total_bedrooms / df.households
df["population_per_household"] = df.population / df.households
df = df[(df.rooms_per_household < 20) & (df.population_per_household < 20)]
X, y = df[NUM + CAT], df["median_house_value"]

X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, random_state=42)
X_cal, X_te, y_cal, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=42)

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
candidates = {
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.0005, max_iter=20000),
    "RandomForest": RandomForestRegressor(n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=42),
}
y_tr_log = np.log1p(y_tr)
scores = {}
for name, est in candidates.items():
    pipe = Pipeline([("pre", pre), ("m", est)])
    scores[name] = float(-cross_val_score(pipe, X_tr, y_tr_log, cv=3,
                                          scoring="neg_root_mean_squared_error").mean())
    print(f"{name:13s} CV RMSE (log) = {scores[name]:.4f}")
best = min(scores, key=scores.get)
print("Selected:", best)
model = Pipeline([("pre", pre), ("m", candidates[best])]).fit(X_tr, y_tr_log)
pred = lambda d: np.expm1(model.predict(d))

# split conformal, nominal 90%
res = np.abs(y_cal.values - pred(X_cal))
n = len(res)
q = float(np.sort(res)[min(n - 1, math.ceil((n + 1) * 0.9) - 1)])
p_te = pred(X_te)
lo, hi = np.maximum(p_te - q, 0), p_te + q
cov = float(np.mean((y_te.values >= lo) & (y_te.values <= hi)))
meta = {
    "selected_model": best, "cv_rmse_log": scores, "conformal_half_width": q,
    "test": {"r2": float(r2_score(y_te, p_te)),
             "rmse": float(np.sqrt(mean_squared_error(y_te, p_te))),
             "mae": float(mean_absolute_error(y_te, p_te)),
             "empirical_coverage_90": cov},
    "n_train": len(X_tr), "n_cal": len(X_cal), "n_test": len(X_te),
}
print(json.dumps(meta, indent=2))
(ROOT / "artifacts").mkdir(exist_ok=True)
joblib.dump(model, ROOT / "artifacts" / "model.joblib")
(ROOT / "artifacts" / "metadata.json").write_text(json.dumps(meta, indent=2))
