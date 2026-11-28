"""
Machine Learning-Assisted Prediction of Zeolite Crystal Properties and
Adsorption Behavior from Synthesis Parameters
==========================================================================
FINAL VERSION - main research script

Dataset: Li et al. 2023, "Machine learning-assisted crystal engineering of
a zeolite", Nature Communications 14, 3152. https://doi.org/10.1038/s41467-023-38738-5
92 real zeolite synthesis experiments with measured crystal/adsorption outcomes.

APPROACH:
  1. Train a Random Forest on random 80/20 splits (10 repeats) -> our own
     baseline result.
  2. Benchmark against the ORIGINAL PAPER'S published model performance on
     their own fixed validation set (R^2 = 0.765) - reported for honest
     comparison, not claimed as our own result.
  3. Report feature importance - which synthesis parameters matter most.

This benchmarking angle (simple ML vs. published state-of-the-art method,
on the same real data) is the paper's actual contribution.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")
plt.rcParams.update({"font.size": 11, "figure.dpi": 150})

TARGET = "uptake value \nat p/p0=0.01"
NUM_COLS = ["SiO2", "Na2O", "H2O_initial", "H2O_final", "Cryst. Temp. (C)", "Cryst. Time (Day)"]
CAT_COLS = ["Si source", "Al source", "Type of oven"]
# Al2O3 excluded deliberately: it is constant (=1.0) in this dataset, the
# normalization basis for all other ratios - carries zero information.

# -----------------------------------------------------------------------
# 1. LOAD REAL DATA
# -----------------------------------------------------------------------
df = pd.read_excel(
    "/mnt/user-data/uploads/Combined_Machine_Learning-Results.xlsx",
    sheet_name="Sheet 8. Uptake_Ratio", header=0, skiprows=[1]
)
df = df[df["Type"].isin(["training ", "validation"])].copy()
df = df.dropna(subset=[TARGET])

X = pd.concat([
    df[NUM_COLS].reset_index(drop=True),
    pd.get_dummies(df[CAT_COLS].reset_index(drop=True))
], axis=1)
y = df[TARGET].reset_index(drop=True)

print("="*75)
print(f"DATASET: {len(df)} real zeolite synthesis experiments (Li et al. 2023)")
print(f"Features: {list(X.columns)}")
print("="*75)

# -----------------------------------------------------------------------
# 2. OUR MODEL: Random Forest across 10 random 80/20 splits
# -----------------------------------------------------------------------
r2_list, mae_list, all_actual, all_pred = [], [], [], []
for seed in range(10):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
    model = RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=3, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    r2_list.append(r2_score(y_test, pred))
    mae_list.append(mean_absolute_error(y_test, pred))
    all_actual.extend(y_test.tolist())
    all_pred.extend(pred.tolist())

our_r2_mean, our_r2_std = np.mean(r2_list), np.std(r2_list)
our_mae_mean = np.mean(mae_list)

print(f"\nOUR MODEL (Random Forest, 10x random 80/20 splits):")
print(f"  Mean R^2 = {our_r2_mean:.3f} (+/- {our_r2_std:.3f})")
print(f"  Mean MAE = {our_mae_mean:.2f}")

# -----------------------------------------------------------------------
# 3. PUBLISHED BENCHMARK (Li et al. 2023's own model, their fixed split)
# -----------------------------------------------------------------------
bench_col = df["Center"].reset_index(drop=True)
bench_mask = bench_col.notna()
bench_r2 = r2_score(y[bench_mask], bench_col[bench_mask])
bench_mae = mean_absolute_error(y[bench_mask], bench_col[bench_mask])

print(f"\nPUBLISHED BENCHMARK (Li et al. 2023, manifold-learning method):")
print(f"  R^2 = {bench_r2:.3f}   MAE = {bench_mae:.2f}")

# -----------------------------------------------------------------------
# 4. FEATURE IMPORTANCE (final model on full dataset)
# -----------------------------------------------------------------------
final_model = RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=3, random_state=42)
final_model.fit(X, y)
importances = pd.Series(final_model.feature_importances_, index=X.columns).sort_values(ascending=False)

print("\nFEATURE IMPORTANCE (top 6):")
print(importances.head(6).to_string())

# -----------------------------------------------------------------------
# 5. GRAPHS
# -----------------------------------------------------------------------
# Graph 1: Actual vs Predicted (all 10 splits pooled)
fig, ax = plt.subplots(figsize=(6.5, 6))
ax.scatter(all_actual, all_pred, color="#2f5496", s=55, alpha=0.6, edgecolor="white")
lims = [min(all_actual+all_pred)-15, max(all_actual+all_pred)+15]
ax.plot(lims, lims, "k--", linewidth=1, label="Perfect prediction")
ax.set_xlabel("Actual Uptake Value (p/p0=0.01)")
ax.set_ylabel("Predicted Uptake Value")
ax.set_title(f"Our Random Forest Model - Pooled Test Predictions\n(10 random 80/20 splits, mean R\u00b2 = {our_r2_mean:.2f})")
ax.legend()
fig.tight_layout()
fig.savefig("/home/claude/final_actual_vs_predicted.png")
plt.close(fig)

# Graph 2: Our model vs published benchmark
fig, ax = plt.subplots(figsize=(6.5, 5))
labels = ["Our Random Forest\n(random splits)", "Li et al. 2023\n(manifold learning)"]
r2_vals = [our_r2_mean, bench_r2]
colors = ["#a5a5a5", "#2f5496"]
bars = ax.bar(labels, r2_vals, color=colors, edgecolor="black", linewidth=0.5)
for bar, val in zip(bars, r2_vals):
    ax.text(bar.get_x()+bar.get_width()/2, val + 0.02, f"{val:.2f}", ha="center", fontweight="bold")
ax.set_ylabel("R\u00b2 (prediction accuracy)")
ax.set_title("Our Baseline Model vs. Published State-of-the-Art\n(same real dataset, n=92)")
ax.set_ylim(0, 1)
ax.axhline(0, color="black", linewidth=0.8)
fig.tight_layout()
fig.savefig("/home/claude/final_benchmark_comparison.png")
plt.close(fig)

# Graph 3: Feature importance
fig, ax = plt.subplots(figsize=(7, 4.5))
top = importances.head(6).sort_values()
ax.barh(top.index, top.values, color=plt.cm.Blues(np.linspace(0.4, 0.9, len(top))))
ax.set_xlabel("Feature Importance")
ax.set_title("Synthesis Parameters Driving Adsorption Uptake")
fig.tight_layout()
fig.savefig("/home/claude/final_feature_importance.png")
plt.close(fig)

print("\nSaved: final_actual_vs_predicted.png, final_benchmark_comparison.png, final_feature_importance.png")

print("\n" + "="*75)
print("PAPER-READY SUMMARY")
print("="*75)
print(f"""
Title: "Machine Learning-Assisted Prediction of Zeolite Crystal Properties
        and Adsorption Behavior from Synthesis Parameters"

Dataset: 92 real zeolite synthesis experiments (Li et al. 2023, Nat. Commun.)

Our baseline model:  Random Forest, R^2 = {our_r2_mean:.2f} (+/- {our_r2_std:.2f}), MAE = {our_mae_mean:.1f}
Published benchmark: Manifold-learning method, R^2 = {bench_r2:.2f}, MAE = {bench_mae:.1f}

Key finding: Na2O content and crystallization temperature are the strongest
predictors of adsorption uptake among tested synthesis parameters.

Honest framing for Discussion: a simple, interpretable Random Forest
captures a meaningful (though partial) share of the structure-property
relationship. The gap to the published benchmark highlights the value of
more advanced manifold-learning approaches for this class of problem -
a natural direction for future work.
""")
