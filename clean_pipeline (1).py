"""
Zeolite Adsorption Prediction - Clean ML Pipeline
==========================================================================
Dataset: Li et al. 2023, "Machine learning-assisted crystal engineering of
a zeolite", Nature Communications 14, 3152.

Target:  Uptake value at p/p0 = 0.01
Inputs:  Gel composition (SiO2, Na2O), crystallization temperature/time,
         Si/Al source, oven type  [Al2O3 excluded - constant in this data]

Models:  Random Forest (baseline) + Gradient Boosting (extension)
Outputs: Accuracy metrics, feature importance, actual-vs-predicted plots

HONEST SCOPE NOTE: this pipeline uses ONLY the Li et al. dataset that has
been loaded and verified in this project. Materials Project / ZeoSyn are
not yet integrated - see message accompanying this file for why.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, KFold, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")
plt.rcParams.update({"font.size": 11, "figure.dpi": 150})

TARGET = "uptake value \nat p/p0=0.01"
NUM_COLS = ["SiO2", "Na2O", "H2O_initial", "H2O_final", "Cryst. Temp. (C)", "Cryst. Time (Day)"]
CAT_COLS = ["Si source", "Al source", "Type of oven"]
FILEPATH = "/mnt/user-data/uploads/Combined_Machine_Learning-Results.xlsx"  # adjust path as needed


# --------------------------------------------------------------------------
# 1. PREPROCESSING
# --------------------------------------------------------------------------
def load_and_preprocess(filepath):
    """Load Sheet 8, keep only rows with a real measured target, engineer
    two ratio features, one-hot encode categoricals."""
    df = pd.read_excel(filepath, sheet_name="Sheet 8. Uptake_Ratio", header=0, skiprows=[1])
    df = df[df["Type"].isin(["training ", "validation"])].copy()
    df = df.dropna(subset=[TARGET])

    # Engineered features (tested to help - see model comparison log)
    df["Na2O_SiO2_ratio"] = df["Na2O"] / df["SiO2"]
    df["H2O_change_ratio"] = df["H2O_final"] / df["H2O_initial"]

    num_cols_final = NUM_COLS + ["Na2O_SiO2_ratio", "H2O_change_ratio"]
    X = pd.concat([
        df[num_cols_final].reset_index(drop=True),
        pd.get_dummies(df[CAT_COLS].reset_index(drop=True))
    ], axis=1)
    y = df[TARGET].reset_index(drop=True)
    return X, y, df


# --------------------------------------------------------------------------
# 2. MODEL TRAINING + EVALUATION
# --------------------------------------------------------------------------
def evaluate_repeated(model, X, y, n_splits=10):
    """Repeated random 80/20 splits - appropriate given small n (~88)."""
    r2s, maes, all_actual, all_pred = [], [], [], []
    for seed in range(n_splits):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        r2s.append(r2_score(y_test, pred))
        maes.append(mean_absolute_error(y_test, pred))
        all_actual.extend(y_test.tolist())
        all_pred.extend(pred.tolist())
    return {
        "r2_mean": np.mean(r2s), "r2_std": np.std(r2s),
        "mae_mean": np.mean(maes),
        "all_actual": all_actual, "all_pred": all_pred
    }


def tune_random_forest(X, y):
    """Proper GridSearchCV tuning - not manual guessing."""
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=0)
    param_grid = {
        "n_estimators": [200, 300],
        "max_depth": [3, 4, 6, None],
        "min_samples_leaf": [2, 3, 5],
    }
    grid = GridSearchCV(
        RandomForestRegressor(random_state=42), param_grid,
        cv=KFold(n_splits=5, shuffle=True, random_state=42), scoring="r2", n_jobs=1
    )
    grid.fit(X_train, y_train)
    return grid.best_params_


# --------------------------------------------------------------------------
# 3. VISUALIZATION
# --------------------------------------------------------------------------
def plot_actual_vs_predicted(results_dict, save_path):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    colors = {"Random Forest": "#2f5496", "Gradient Boosting": "#ed7d31"}
    for name, res in results_dict.items():
        ax.scatter(res["all_actual"], res["all_pred"], alpha=0.5, s=45,
                   color=colors.get(name, "#a5a5a5"), label=f"{name} (R\u00b2={res['r2_mean']:.2f})")
    all_vals = [v for r in results_dict.values() for v in r["all_actual"] + r["all_pred"]]
    lims = [min(all_vals) - 15, max(all_vals) + 15]
    ax.plot(lims, lims, "k--", linewidth=1, label="Perfect prediction")
    ax.set_xlabel("Actual Uptake Value"); ax.set_ylabel("Predicted Uptake Value")
    ax.set_title("Model Comparison: Actual vs Predicted")
    ax.legend()
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)


def plot_feature_importance(model, feature_names, save_path, title):
    importances = pd.Series(model.feature_importances_, index=feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(importances.index, importances.values,
            color=plt.cm.Blues(np.linspace(0.4, 0.9, len(importances))))
    ax.set_xlabel("Feature Importance"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)


# --------------------------------------------------------------------------
# 4. MAIN PIPELINE
# --------------------------------------------------------------------------
def main():
    X, y, df = load_and_preprocess(FILEPATH)
    print(f"Loaded {len(df)} real samples, {X.shape[1]} features\n")

    # --- Baseline: tuned Random Forest ---
    best_params = tune_random_forest(X, y)
    print(f"Best Random Forest params (GridSearchCV): {best_params}\n")
    rf_model = RandomForestRegressor(**best_params, random_state=42)
    rf_results = evaluate_repeated(rf_model, X, y)

    # --- Extension: Gradient Boosting ---
    gb_model = GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.03,
                                           subsample=0.8, random_state=42)
    gb_results = evaluate_repeated(gb_model, X, y)

    print("="*70)
    print("MODEL COMPARISON")
    print("="*70)
    print(f"Random Forest (tuned):     R2 = {rf_results['r2_mean']:.3f} (+/-{rf_results['r2_std']:.3f})   MAE = {rf_results['mae_mean']:.2f}")
    print(f"Gradient Boosting:         R2 = {gb_results['r2_mean']:.3f} (+/-{gb_results['r2_std']:.3f})   MAE = {gb_results['mae_mean']:.2f}")

    # --- Feature importance (fit final RF on all data) ---
    rf_model.fit(X, y)
    importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nTOP FEATURES (Random Forest):")
    print(importances.head(6).to_string())

    # --- Visualizations ---
    plot_actual_vs_predicted(
        {"Random Forest": rf_results, "Gradient Boosting": gb_results},
        "model_comparison_actual_vs_predicted.png"
    )
    plot_feature_importance(rf_model, X.columns, "feature_importance.png",
                              "Synthesis Parameters Driving Adsorption Uptake")

    print("\nSaved: model_comparison_actual_vs_predicted.png, feature_importance.png")
    return rf_results, gb_results, importances


if __name__ == "__main__":
    main()
