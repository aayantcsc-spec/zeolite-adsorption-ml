"""
Machine Learning-Assisted Prediction of Zeolite Crystal Properties and
Adsorption Behavior from Synthesis Parameters
==========================================================================
REPRODUCIBLE ANALYSIS SCRIPT - reproduces Table 1 and runs diagnostic
("reviewer") checks: learning curve, partial dependence, multicollinearity.

Dataset: Li et al. 2023, "Machine learning-assisted crystal engineering of
a zeolite", Nature Communications 14, 3152.
https://doi.org/10.1038/s41467-023-38738-5
Data: PARADIM Data Collective, https://doi.org/10.4863/zgzj-r136

HOW TO RUN:
  python3 zeolite_analysis_reproducible.py
  Requires: Combined_Machine_Learning-Results.xlsx in the same directory,
  or pass its path as the first command-line argument.

REPRODUCIBILITY NOTE (read this before citing a package version anywhere):
  This script prints the EXACT versions of every ML library it used, AT
  THE MOMENT IT RAN, to both the console and a timestamped text file
  (versions_<timestamp>.txt). That file - not a number typed from memory
  or copied from a draft - is the only legitimate source for a "Software"
  or "Methods" statement in the paper. Package versions drift: re-running
  `pip install` on two different days can legitimately produce two
  different version numbers for the same library, even with no code
  changes. A version number that cannot be tied to an actual run's output
  should not appear in a publication.
"""

import sys
import platform
import datetime
import json

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split, GridSearchCV, KFold, learning_curve, ShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import PartialDependenceDisplay
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
import sklearn
import warnings
warnings.filterwarnings("ignore")
plt.rcParams.update({"font.size": 11, "figure.dpi": 150})

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
    XGB_VERSION = xgb.__version__
except ImportError:
    XGB_AVAILABLE = False
    XGB_VERSION = "NOT INSTALLED in this run"

# ==========================================================================
# 0. RECORD THE ACTUAL RUNTIME ENVIRONMENT (do this FIRST, unconditionally)
# ==========================================================================
RUN_TIMESTAMP = datetime.datetime.now().isoformat(timespec="seconds")
env_record = {
    "run_timestamp": RUN_TIMESTAMP,
    "python_version": sys.version,
    "platform": platform.platform(),
    "scikit_learn": sklearn.__version__,
    "pandas": pd.__version__,
    "numpy": np.__version__,
    "matplotlib": plt.matplotlib.__version__,
    "xgboost": XGB_VERSION,
}

print("=" * 75)
print("RUNTIME ENVIRONMENT (recorded at execution time - cite THIS, not memory)")
print("=" * 75)
for k, v in env_record.items():
    print(f"  {k}: {v}")

version_file = f"versions_{RUN_TIMESTAMP.replace(':', '-')}.txt"
with open(version_file, "w") as f:
    json.dump(env_record, f, indent=2)
print(f"\nSaved to: {version_file}  <-- attach or quote this file, not a typed-in number\n")

# ==========================================================================
# 1. LOAD REAL DATA
# ==========================================================================
DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else "Combined_Machine_Learning-Results.xlsx"

TARGET = "uptake value \nat p/p0=0.01"
NUM_COLS = ["SiO2", "Na2O", "H2O_initial", "H2O_final", "Cryst. Temp. (C)", "Cryst. Time (Day)"]
CAT_COLS = ["Si source", "Al source", "Type of oven"]
# Al2O3 is excluded: it is constant (=1.0) across every sample in this
# dataset (the normalization basis for the other gel-composition ratios)
# and therefore carries zero predictive information.

df = pd.read_excel(DATA_PATH, sheet_name="Sheet 8. Uptake_Ratio", header=0, skiprows=[1])
df = df[df["Type"].isin(["training ", "validation"])].copy()
df = df.dropna(subset=[TARGET])

df["Na2O_SiO2_ratio"] = df["Na2O"] / df["SiO2"]
df["H2O_change_ratio"] = df["H2O_final"] / df["H2O_initial"]
NUM_COLS_V2 = NUM_COLS + ["Na2O_SiO2_ratio", "H2O_change_ratio"]

X = pd.concat([
    df[NUM_COLS_V2].reset_index(drop=True),
    pd.get_dummies(df[CAT_COLS].reset_index(drop=True))
], axis=1)
y = df[TARGET].reset_index(drop=True)

print("=" * 75)
print(f"DATASET: {len(df)} real zeolite synthesis experiments (Li et al. 2023)")
print(f"Features ({X.shape[1]}): {list(X.columns)}")
print("=" * 75)


# ==========================================================================
# 2. TABLE 1 - MODEL COMPARISON (repeated random 80/20 splits, n=10)
# ==========================================================================
def evaluate_repeated(model, X, y, n_splits=10):
    r2s, maes = [], []
    for seed in range(n_splits):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        r2s.append(r2_score(y_test, pred))
        maes.append(mean_absolute_error(y_test, pred))
    return np.mean(r2s), np.std(r2s), np.mean(maes)

table1_rows = []

# -- Random Forest, untuned baseline --
# IMPORTANT: this row uses ONLY the 6 raw synthesis-parameter columns, with
# NO engineered ratio features - matching the paper's reported 0.190
# baseline exactly. The engineered ratios (Na2O/SiO2, H2O_change_ratio)
# are introduced starting with the tuned-RF row below, same as in the
# paper. Using X (which includes the ratios) here was an error caught by
# re-running this script and diffing against the submitted Table 1 - it
# gave R2=0.215 instead of 0.190. Do not repeat that mistake.
X_raw_only = pd.concat([
    df[NUM_COLS].reset_index(drop=True),
    pd.get_dummies(df[CAT_COLS].reset_index(drop=True))
], axis=1)
rf_base = RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=3, random_state=42)
r2m, r2s, maem = evaluate_repeated(rf_base, X_raw_only, y)
table1_rows.append(["Random Forest (baseline, untuned, raw features only)", r2m, r2s, maem])

# -- Random Forest, GridSearchCV-tuned --
X_train_gs, _, y_train_gs, _ = train_test_split(X, y, test_size=0.2, random_state=0)
param_grid = {"n_estimators": [200, 300], "max_depth": [3, 4, 6, None], "min_samples_leaf": [2, 3, 5]}
grid = GridSearchCV(RandomForestRegressor(random_state=42), param_grid,
                     cv=KFold(n_splits=5, shuffle=True, random_state=42), scoring="r2", n_jobs=1)
grid.fit(X_train_gs, y_train_gs)
rf_tuned = RandomForestRegressor(**grid.best_params_, random_state=42)
r2m, r2s, maem = evaluate_repeated(rf_tuned, X, y)
table1_rows.append([f"Random Forest (GridSearchCV-tuned: {grid.best_params_})", r2m, r2s, maem])

# -- Gradient Boosting --
gb = GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.03, subsample=0.8, random_state=42)
r2m, r2s, maem = evaluate_repeated(gb, X, y)
table1_rows.append(["Gradient Boosting (regularized)", r2m, r2s, maem])

# -- XGBoost --
if XGB_AVAILABLE:
    xgb_model = xgb.XGBRegressor(n_estimators=150, max_depth=2, learning_rate=0.05,
                                   subsample=0.7, colsample_bytree=0.7, reg_lambda=2.0, random_state=42)
    r2m, r2s, maem = evaluate_repeated(xgb_model, X, y)
    table1_rows.append(["XGBoost (regularized)", r2m, r2s, maem])
else:
    table1_rows.append(["XGBoost (regularized)", float("nan"), float("nan"), float("nan")])

# -- SVR (best performer) --
svr_pipe = Pipeline([("scale", StandardScaler()), ("svr", SVR(kernel="rbf", C=10, gamma="scale"))])
r2m, r2s, maem = evaluate_repeated(svr_pipe, X, y)
table1_rows.append(["Support Vector Regression (RBF, C=10)", r2m, r2s, maem])

# -- Published benchmark (Li et al. 2023's own predictions, not re-derived here) --
bench_col = df["Center"].reset_index(drop=True)
bench_mask = bench_col.notna()
bench_r2 = r2_score(y[bench_mask], bench_col[bench_mask])
bench_mae = mean_absolute_error(y[bench_mask], bench_col[bench_mask])
table1_rows.append(["Published benchmark (Li et al. 2023, manifold learning)", bench_r2, np.nan, bench_mae])

table1 = pd.DataFrame(table1_rows, columns=["Model", "R2_mean", "R2_std", "MAE"])
print("\n" + "=" * 75)
print("TABLE 1 - MODEL PERFORMANCE COMPARISON")
print("=" * 75)
print(table1.round(3).to_string(index=False))
table1.round(4).to_csv("table1_reproduced.csv", index=False)
print("\nSaved: table1_reproduced.csv")


# ==========================================================================
# 3. FEATURE IMPORTANCE
# ==========================================================================
final_rf = RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=3, random_state=42)
final_rf.fit(X, y)
importances = pd.Series(final_rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\n" + "=" * 75)
print("FEATURE IMPORTANCE (Random Forest, trained on full dataset)")
print("=" * 75)
print(importances.head(6).to_string())


# ==========================================================================
# 4. REVIEWER DIAGNOSTIC 1 - LEARNING CURVE (does more data help?)
# ==========================================================================
print("\n" + "=" * 75)
print("REVIEWER CHECK 1: LEARNING CURVE")
print("=" * 75)
train_sizes, train_scores, test_scores = learning_curve(
    rf_tuned, X, y, train_sizes=np.linspace(0.2, 0.9, 8),
    cv=ShuffleSplit(n_splits=15, test_size=0.2, random_state=42), scoring="r2"
)
for n, tr, te in zip(train_sizes, train_scores.mean(axis=1), test_scores.mean(axis=1)):
    print(f"  n_train={n:5.1f}   train_R2={tr:.3f}   test_R2={te:.3f}")

fig, ax = plt.subplots(figsize=(7, 5.5))
ax.plot(train_sizes, train_scores.mean(axis=1), "o-", color="#2f5496", label="Training score")
ax.plot(train_sizes, test_scores.mean(axis=1), "o-", color="#c0504d", label="Validation score")
ax.set_xlabel("Number of Training Samples"); ax.set_ylabel("R² Score")
ax.set_title("Learning Curve"); ax.legend(); ax.axhline(0, color="gray", linewidth=0.7, linestyle=":")
fig.tight_layout(); fig.savefig("reviewer_learning_curve.png"); plt.close(fig)


# ==========================================================================
# 5. REVIEWER DIAGNOSTIC 2 - MULTICOLLINEARITY (Na2O vs temperature)
# ==========================================================================
print("\n" + "=" * 75)
print("REVIEWER CHECK 2: MULTICOLLINEARITY (raw correlations)")
print("=" * 75)
corr = df[NUM_COLS_V2 + [TARGET]].corr()
na2o_temp_corr = corr.loc["Na2O", "Cryst. Temp. (C)"]
print(f"  Correlation(Na2O, Cryst. Temp.) = {na2o_temp_corr:.3f}")
print(f"  Correlation(Na2O, target)       = {corr.loc['Na2O', TARGET]:.3f}")
print(f"  Correlation(Cryst. Temp., target) = {corr.loc['Cryst. Temp. (C)', TARGET]:.3f}")
corr.round(3).to_csv("reviewer_correlation_matrix.csv")
print("  Saved: reviewer_correlation_matrix.csv")


# ==========================================================================
# 6. REVIEWER DIAGNOSTIC 3 - PARTIAL DEPENDENCE (direction of effects)
# ==========================================================================
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
PartialDependenceDisplay.from_estimator(final_rf, X, features=["Na2O", "Cryst. Temp. (C)"],
                                          ax=axes, line_kw={"color": "#2f5496", "linewidth": 2})
fig.suptitle("Partial Dependence", y=1.05)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig("reviewer_partial_dependence.png"); plt.close(fig)
print("\nSaved: reviewer_learning_curve.png, reviewer_partial_dependence.png")

print("\n" + "=" * 75)
print("DONE. Cross-check table1_reproduced.csv against the paper's Table 1")
print(f"before submission. Runtime environment is recorded in {version_file}.")
print("=" * 75)
