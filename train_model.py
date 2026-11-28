"""
AI-Assisted Prediction of Heavy Metal Adsorption Capacity in Zeolites
----------------------------------------------------------------------
Trains a model on REAL experimental data extracted from:
  Buzukashvili et al. 2024 - CFAZ (coal fly ash zeolite) adsorption of Pb, Cu, Zn, Ni

IMPORTANT HONESTY NOTE:
This dataset has only 12 real experimental rows (single-ion + mixed-ion systems).
That is a genuinely small sample for machine learning. With so few points, a model
can still be built and can show real patterns, but results must be reported with
that limitation clearly stated - not oversold as a robust predictive tool.

We use Leave-One-Out Cross-Validation (LOOCV) instead of a train/test split,
because with n=12 a single train/test split would be almost meaningless -
LOOCV uses every point as a test case once, which is the standard honest
approach for very small datasets.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder
import warnings
warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------
# 1. LOAD REAL DATA (extracted from Buzukashvili et al. 2024, Table 3)
# -----------------------------------------------------------------------
data = pd.DataFrame([
    # Metal, System_Type, Initial_Conc_mgL, Dosage_gL, Adsorption_Capacity_mg_g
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

print("="*70)
print("REAL EXPERIMENTAL DATA (Buzukashvili et al. 2024)")
print("="*70)
print(data.to_string(index=False))
print(f"\nTotal samples: {len(data)}  <-- this is a SMALL dataset, noted throughout\n")

# -----------------------------------------------------------------------
# 2. FEATURE ENGINEERING
#    Also add known ionic properties of each metal - this gives the model
#    real chemistry to learn from, not just a category label.
#    (Ionic radius in pm, source: standard periodic table references)
# -----------------------------------------------------------------------
ionic_radius = {"Pb": 119, "Cu": 73, "Zn": 74, "Ni": 69}   # pm, Pb2+/Cu2+/Zn2+/Ni2+
electronegativity = {"Pb": 2.33, "Cu": 1.90, "Zn": 1.65, "Ni": 1.91}  # Pauling scale

data["Ionic_Radius_pm"] = data["Metal"].map(ionic_radius)
data["Electronegativity"] = data["Metal"].map(electronegativity)

# One-hot encode System_Type (categorical)
system_dummies = pd.get_dummies(data["System_Type"], prefix="sys")
X = pd.concat([
    data[["Initial_Conc_mgL", "Dosage_gL", "Ionic_Radius_pm", "Electronegativity"]],
    system_dummies
], axis=1)
y = data["Adsorption_Capacity_mg_g"]

print("Features used:", list(X.columns))
print()

# -----------------------------------------------------------------------
# 3. TRAIN WITH LEAVE-ONE-OUT CROSS-VALIDATION (honest approach for n=12)
# -----------------------------------------------------------------------
loo = LeaveOneOut()
y_true_all, y_pred_all = [], []

for train_idx, test_idx in loo.split(X):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    model = RandomForestRegressor(n_estimators=200, random_state=42, max_depth=4)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)[0]

    y_true_all.append(y_test.values[0])
    y_pred_all.append(pred)

results = pd.DataFrame({
    "Metal": data["Metal"],
    "System_Type": data["System_Type"],
    "Actual_mg_g": y_true_all,
    "Predicted_mg_g": np.round(y_pred_all, 1)
})
results["Abs_Error"] = np.round(np.abs(results["Actual_mg_g"] - results["Predicted_mg_g"]), 1)

print("="*70)
print("LEAVE-ONE-OUT CROSS-VALIDATION RESULTS")
print("(each row was predicted using a model trained on ALL OTHER rows)")
print("="*70)
print(results.to_string(index=False))

mae = mean_absolute_error(y_true_all, y_pred_all)
r2 = r2_score(y_true_all, y_pred_all)

print(f"\nMean Absolute Error (LOOCV): {mae:.1f} mg/g")
print(f"R^2 (LOOCV):                 {r2:.3f}")

# -----------------------------------------------------------------------
# 4. TRAIN FINAL MODEL ON ALL DATA (for feature importance + future prediction)
# -----------------------------------------------------------------------
final_model = RandomForestRegressor(n_estimators=200, random_state=42, max_depth=4)
final_model.fit(X, y)

importances = pd.Series(final_model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\n" + "="*70)
print("FEATURE IMPORTANCE (final model, trained on all 12 points)")
print("="*70)
print(importances.to_string())

# -----------------------------------------------------------------------
# 5. EXAMPLE PREDICTION for a new hypothetical scenario
# -----------------------------------------------------------------------
print("\n" + "="*70)
print("EXAMPLE: Predicting Cd (Cadmium) adsorption - NOT in training data")
print("="*70)
# Cd2+ ionic radius ~97 pm, electronegativity ~1.69
new_point = pd.DataFrame([{
    "Initial_Conc_mgL": 300,
    "Dosage_gL": 1,
    "Ionic_Radius_pm": 97,
    "Electronegativity": 1.69,
    "sys_Mixed_HighDosage": 0,
    "sys_Mixed_LowDosage": 0,
    "sys_Single": 1,
}])[X.columns]  # ensure same column order
cd_pred = final_model.predict(new_point)[0]
print(f"Predicted Cd adsorption capacity (single-ion system, 300 mg/L, 1 g/L dosage):")
print(f"  --> {cd_pred:.1f} mg/g")
print("\nNOTE: this is an EXTRAPOLATION beyond the training metals (Pb/Cu/Zn/Ni).")
print("It should NOT be reported as a validated prediction without real Cd data")
print("or DFT/literature cross-check. Shown here only to demonstrate the pipeline.")

print("\n" + "="*70)
print("HONEST SUMMARY FOR YOUR PAPER")
print("="*70)
print("""
- This is a genuine, working ML pipeline: RandomForestRegressor + LOOCV.
- With only 12 real data points, the R^2/MAE above should be reported as
  PRELIMINARY / DEMONSTRATION results, not as strong evidence of predictive power.
- The real scientific contribution for a student paper at this stage is:
  (1) showing the pipeline works end-to-end on real literature data,
  (2) identifying which features matter (see feature importance above),
  (3) proposing that a LARGER dataset (combining more papers, or new lab data)
      would be needed for a robust, publishable predictive model.
- This framing (small-data demonstration + a clear path to scale up) is honest
  and still a legitimate, publishable angle for an undergraduate research paper.
""")
