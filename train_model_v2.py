"""
AI-Assisted Prediction of Heavy Metal Adsorption Capacity in Zeolites - v2
----------------------------------------------------------------------------
EXPANDED dataset: combines two real sources.

Source A: Buzukashvili et al. 2024 - CFAZ (coal fly ash zeolite)
          Directly MEASURED equilibrium adsorption capacities (qe) for
          Pb, Cu, Zn, Ni - single-ion and mixed-ion systems.

Source B: Hussein & Alhadethi 2025 - 4 zeolite types (natural, synthetic,
          natural-nano, synthetic-nano), Pb only.
          These are Langmuir-FITTED theoretical maximum capacities (Qsat),
          extrapolated from an isotherm curve (concentrations 25-500 mg/L),
          NOT single directly-measured points like Source A.

HONESTY FLAG: mixing directly-measured qe values with Langmuir-extrapolated
Qsat values is a real methodological limitation. Both represent "how much
this material can adsorb" but they are not measured the same way. This is
noted in the dataset (see 'Data_Type' column) and must be disclosed in any
paper using this combined set.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------
# 1. COMBINED REAL DATA
# -----------------------------------------------------------------------
data = pd.DataFrame([
    # Metal, Zeolite_Type, System_Type, Initial_Conc_mgL, Dosage_gL, Capacity_mg_g, Data_Type
    ["Pb", "CFAZ", "Single",            1000, 1,   493, "Measured_qe"],
    ["Cu", "CFAZ", "Single",             300, 1,   248, "Measured_qe"],
    ["Zn", "CFAZ", "Single",             300, 1,   177, "Measured_qe"],
    ["Ni", "CFAZ", "Single",             300, 1,   130, "Measured_qe"],
    ["Pb", "CFAZ", "Mixed_LowDosage",    300, 1,   276, "Measured_qe"],
    ["Cu", "CFAZ", "Mixed_LowDosage",    300, 1,    94, "Measured_qe"],
    ["Zn", "CFAZ", "Mixed_LowDosage",    300, 1,     0, "Measured_qe"],
    ["Ni", "CFAZ", "Mixed_LowDosage",    300, 1,     0, "Measured_qe"],
    ["Pb", "CFAZ", "Mixed_HighDosage",   300, 4,   300, "Measured_qe"],
    ["Cu", "CFAZ", "Mixed_HighDosage",   300, 4,   296, "Measured_qe"],
    ["Zn", "CFAZ", "Mixed_HighDosage",   300, 4,   228, "Measured_qe"],
    ["Ni", "CFAZ", "Mixed_HighDosage",   300, 4,     0, "Measured_qe"],
    # Hussein & Alhadethi 2025 - Langmuir Qsat (mg/kg -> mg/g), Pb only, dosage ~2 g/L (0.1g/50mL)
    ["Pb", "Natural_normal",   "Single", 500, 2, 28.571, "Langmuir_Qsat"],
    ["Pb", "Synthetic_normal", "Single", 500, 2, 33.333, "Langmuir_Qsat"],
    ["Pb", "Natural_nano",     "Single", 500, 2, 26.315, "Langmuir_Qsat"],
    ["Pb", "Synthetic_nano",   "Single", 500, 2, 50.000, "Langmuir_Qsat"],
], columns=["Metal", "Zeolite_Type", "System_Type", "Initial_Conc_mgL",
            "Dosage_gL", "Adsorption_Capacity_mg_g", "Data_Type"])

print("="*80)
print("COMBINED REAL DATA (n=16)")
print("="*80)
print(data.to_string(index=False))
print(f"\nMeasured_qe points: {(data.Data_Type=='Measured_qe').sum()}   "
      f"Langmuir_Qsat points: {(data.Data_Type=='Langmuir_Qsat').sum()}")
print("NOTE: these two groups are not measured the same way (see script docstring).\n")

# -----------------------------------------------------------------------
# 2. FEATURES
# -----------------------------------------------------------------------
ionic_radius = {"Pb": 119, "Cu": 73, "Zn": 74, "Ni": 69}
electronegativity = {"Pb": 2.33, "Cu": 1.90, "Zn": 1.65, "Ni": 1.91}
data["Ionic_Radius_pm"] = data["Metal"].map(ionic_radius)
data["Electronegativity"] = data["Metal"].map(electronegativity)

system_dummies = pd.get_dummies(data["System_Type"], prefix="sys")
zeolite_dummies = pd.get_dummies(data["Zeolite_Type"], prefix="zeo")
data_type_dummy = pd.get_dummies(data["Data_Type"], prefix="dtype", drop_first=True)  # flag which regime

X = pd.concat([
    data[["Initial_Conc_mgL", "Dosage_gL", "Ionic_Radius_pm", "Electronegativity"]],
    system_dummies, zeolite_dummies, data_type_dummy
], axis=1)
y = data["Adsorption_Capacity_mg_g"]

print("Features used:", list(X.columns))
print()

# -----------------------------------------------------------------------
# 3. LOOCV (still the right call at n=16)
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
    "Zeolite_Type": data["Zeolite_Type"],
    "Data_Type": data["Data_Type"],
    "Actual_mg_g": y_true_all,
    "Predicted_mg_g": np.round(y_pred_all, 1)
})
results["Abs_Error"] = np.round(np.abs(results["Actual_mg_g"] - results["Predicted_mg_g"]), 1)

print("="*80)
print("LEAVE-ONE-OUT CROSS-VALIDATION RESULTS (n=16)")
print("="*80)
print(results.to_string(index=False))

mae = mean_absolute_error(y_true_all, y_pred_all)
r2 = r2_score(y_true_all, y_pred_all)
print(f"\nMean Absolute Error (LOOCV): {mae:.1f} mg/g")
print(f"R^2 (LOOCV):                 {r2:.3f}")

# Split MAE by data type to see if mixing hurt/helped
results_meas = results[results.Data_Type == "Measured_qe"]
results_lang = results[results.Data_Type == "Langmuir_Qsat"]
print(f"\nMAE on Measured_qe subset only:   {mean_absolute_error(results_meas.Actual_mg_g, results_meas.Predicted_mg_g):.1f} mg/g")
print(f"MAE on Langmuir_Qsat subset only: {mean_absolute_error(results_lang.Actual_mg_g, results_lang.Predicted_mg_g):.1f} mg/g")

# -----------------------------------------------------------------------
# 4. FEATURE IMPORTANCE (final model on all data)
# -----------------------------------------------------------------------
final_model = RandomForestRegressor(n_estimators=200, random_state=42, max_depth=4)
final_model.fit(X, y)
importances = pd.Series(final_model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\n" + "="*80)
print("FEATURE IMPORTANCE (final model, n=16)")
print("="*80)
print(importances.to_string())

print("\n" + "="*80)
print("HONEST SUMMARY - WHAT CHANGED FROM v1 (n=12) TO v2 (n=16)")
print("="*80)
print("""
- Added 4 real Pb data points across different zeolite types (natural/synthetic/nano).
- This lets the model see Zeolite_Type as a feature for the first time, not just Metal.
- BUT: mixing measured qe with Langmuir-extrapolated Qsat is a genuine limitation.
  The Langmuir subset MAE (printed above) shows whether this hurt accuracy on that
  subset specifically - report this split honestly if R^2 changed only marginally.
- This is still a small-data demonstration. The right next step for a stronger paper
  is either (a) finding more directly-measured qe values in other papers for Cu/Zn/Ni
  across multiple zeolite types, or (b) running your own adsorption experiments in the
  college lab to add real, consistent measurements.
""")
