"""
AI-Assisted Prediction of Heavy Metal Adsorption Capacity in Zeolites - v3
----------------------------------------------------------------------------
Uses the CLEAN dataset only (Buzukashvili et al. 2024, measured qe values -
n=12). Hussein's Langmuir data is kept SEPARATE (as recommended) and shown
as its own comparison chart, not merged into the ML model.

Outputs:
  1. actual_vs_predicted.png   - LOOCV model performance
  2. feature_importance.png   - what drives the model's predictions
  3. adsorption_by_metal.png  - real capacity comparison, single vs mixed systems
  4. zeolite_type_comparison.png - Hussein's Pb Langmuir Qsat across 4 zeolite types
                                    (separate, NOT part of the ML model)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")

plt.rcParams.update({"font.size": 11, "figure.dpi": 150})

# -----------------------------------------------------------------------
# 1. CLEAN DATA - measured qe only (Buzukashvili et al. 2024)
# -----------------------------------------------------------------------
data = pd.DataFrame([
    ["Pb", "Single",           1000, 1, 493],
    ["Cu", "Single",            300, 1, 248],
    ["Zn", "Single",            300, 1, 177],
    ["Ni", "Single",            300, 1, 130],
    ["Pb", "Mixed_LowDosage",   300, 1, 276],
    ["Cu", "Mixed_LowDosage",   300, 1, 94],
    ["Zn", "Mixed_LowDosage",   300, 1, 0],
    ["Ni", "Mixed_LowDosage",   300, 1, 0],
    ["Pb", "Mixed_HighDosage",  300, 4, 300],
    ["Cu", "Mixed_HighDosage",  300, 4, 296],
    ["Zn", "Mixed_HighDosage",  300, 4, 228],
    ["Ni", "Mixed_HighDosage",  300, 4, 0],
], columns=["Metal", "System_Type", "Initial_Conc_mgL", "Dosage_gL", "Adsorption_Capacity_mg_g"])

ionic_radius = {"Pb": 119, "Cu": 73, "Zn": 74, "Ni": 69}
electronegativity = {"Pb": 2.33, "Cu": 1.90, "Zn": 1.65, "Ni": 1.91}
data["Ionic_Radius_pm"] = data["Metal"].map(ionic_radius)
data["Electronegativity"] = data["Metal"].map(electronegativity)

system_dummies = pd.get_dummies(data["System_Type"], prefix="sys")
X = pd.concat([data[["Initial_Conc_mgL", "Dosage_gL", "Ionic_Radius_pm", "Electronegativity"]],
               system_dummies], axis=1)
y = data["Adsorption_Capacity_mg_g"]

# -----------------------------------------------------------------------
# 2. LOOCV - compare Random Forest vs Ridge (simpler model, as suggested)
# -----------------------------------------------------------------------
loo = LeaveOneOut()
rf_preds, ridge_preds = [], []

for train_idx, test_idx in loo.split(X):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    rf = RandomForestRegressor(n_estimators=200, random_state=42, max_depth=4)
    rf.fit(X_train, y_train)
    rf_preds.append(rf.predict(X_test)[0])

    ridge = Ridge(alpha=5.0)
    ridge.fit(X_train, y_train)
    ridge_preds.append(ridge.predict(X_test)[0])

rf_mae, rf_r2 = mean_absolute_error(y, rf_preds), r2_score(y, rf_preds)
ridge_mae, ridge_r2 = mean_absolute_error(y, ridge_preds), r2_score(y, ridge_preds)

print("="*70)
print("MODEL COMPARISON (LOOCV, n=12, measured qe only)")
print("="*70)
print(f"Random Forest:  MAE = {rf_mae:.1f} mg/g   R^2 = {rf_r2:.3f}")
print(f"Ridge Regression: MAE = {ridge_mae:.1f} mg/g   R^2 = {ridge_r2:.3f}")

best_name = "Random Forest" if rf_r2 >= ridge_r2 else "Ridge Regression"
best_preds = rf_preds if rf_r2 >= ridge_r2 else ridge_preds
print(f"\nBetter performer on this data: {best_name}")

# -----------------------------------------------------------------------
# 3. GRAPH 1 - Actual vs Predicted (both models)
# -----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 6))
ax.scatter(y, rf_preds, color="#2F5496", s=90, label="Random Forest", edgecolor="white", zorder=3)
ax.scatter(y, ridge_preds, color="#C0504D", s=90, label="Ridge Regression", marker="^", edgecolor="white", zorder=3)
lims = [min(y.min(), min(rf_preds), min(ridge_preds)) - 20, max(y.max(), max(rf_preds), max(ridge_preds)) + 20]
ax.plot(lims, lims, "k--", linewidth=1, label="Perfect prediction", zorder=1)
ax.set_xlabel("Actual Adsorption Capacity (mg/g)")
ax.set_ylabel("Predicted Adsorption Capacity (mg/g)")
ax.set_title("LOOCV: Actual vs Predicted\n(n=12, Buzukashvili et al. 2024 data)")
ax.legend()
ax.set_xlim(lims); ax.set_ylim(lims)
fig.tight_layout()
fig.savefig("/home/claude/actual_vs_predicted.png")
plt.close(fig)

# -----------------------------------------------------------------------
# 4. GRAPH 2 - Feature importance (Random Forest, trained on all data)
# -----------------------------------------------------------------------
final_rf = RandomForestRegressor(n_estimators=200, random_state=42, max_depth=4)
final_rf.fit(X, y)
importances = pd.Series(final_rf.feature_importances_, index=X.columns).sort_values()

fig, ax = plt.subplots(figsize=(7, 4.5))
colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(importances)))
ax.barh(importances.index, importances.values, color=colors)
ax.set_xlabel("Feature Importance")
ax.set_title("What Drives the Model's Predictions")
fig.tight_layout()
fig.savefig("/home/claude/feature_importance.png")
plt.close(fig)

# -----------------------------------------------------------------------
# 5. GRAPH 3 - Real adsorption capacity by metal & system type (no ML, just data)
# -----------------------------------------------------------------------
pivot = data.pivot(index="Metal", columns="System_Type", values="Adsorption_Capacity_mg_g")
pivot = pivot.reindex(["Pb", "Cu", "Zn", "Ni"])  # keep selectivity order
# explicitly reorder columns so legend labels line up correctly (avoid alphabetical-order bug)
pivot = pivot[["Single", "Mixed_LowDosage", "Mixed_HighDosage"]]

fig, ax = plt.subplots(figsize=(7.5, 5))
pivot.plot(kind="bar", ax=ax, color=["#4472C4", "#ED7D31", "#A5A5A5"], edgecolor="black", linewidth=0.5)
ax.set_ylabel("Adsorption Capacity (mg/g)")
ax.set_xlabel("Metal")
ax.set_title("Measured Adsorption Capacity by Metal & System\n(CFAZ zeolite, Buzukashvili et al. 2024)")
ax.legend(title="System Type", labels=["Single-ion", "Mixed (low dosage)", "Mixed (high dosage)"])
ax.set_xticklabels(pivot.index, rotation=0)
fig.tight_layout()
fig.savefig("/home/claude/adsorption_by_metal.png")
plt.close(fig)

# -----------------------------------------------------------------------
# 6. GRAPH 4 - Hussein zeolite-type comparison (SEPARATE - not part of ML model)
# -----------------------------------------------------------------------
hussein = pd.DataFrame({
    "Zeolite_Type": ["Natural\n(normal)", "Synthetic\n(normal)", "Natural\n(nano)", "Synthetic\n(nano)"],
    "Langmuir_Qsat_mg_g": [28.571, 33.333, 26.315, 50.000]
})
fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(hussein["Zeolite_Type"], hussein["Langmuir_Qsat_mg_g"],
              color=["#70AD47", "#4472C4", "#70AD47", "#4472C4"], edgecolor="black", linewidth=0.5)
for bar, val in zip(bars, hussein["Langmuir_Qsat_mg_g"]):
    ax.text(bar.get_x() + bar.get_width()/2, val + 1, f"{val:.1f}", ha="center", fontsize=10)
ax.set_ylabel("Langmuir Max Adsorption Capacity, Qsat (mg/g)")
ax.set_title("Pb Adsorption Capacity by Zeolite Type\n(Hussein & Alhadethi 2025 - Langmuir-fitted, NOT part of ML model)")
fig.tight_layout()
fig.savefig("/home/claude/zeolite_type_comparison.png")
plt.close(fig)

print("\nSaved 4 charts: actual_vs_predicted.png, feature_importance.png,")
print("adsorption_by_metal.png, zeolite_type_comparison.png")

print("\n" + "="*70)
print("HONEST NOTE")
print("="*70)
print("""
Graph 4 (zeolite type comparison) is kept SEPARATE from the ML model on
purpose - as discussed, combining Langmuir-fitted values with directly
measured values hurt model accuracy. Present it as an independent
comparison in your paper's Results, not as ML model output.
""")
