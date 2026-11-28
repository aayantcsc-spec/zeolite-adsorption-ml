"""
Additional Analytical Perspectives on Zeolite Uptake Prediction
==========================================================================
Three new POVs, each answering a different question:

1. LEARNING CURVE      - "Would more data actually help?" (ties directly
                          to the earlier "data expansion" finding)
2. PARTIAL DEPENDENCE  - "How does uptake change as Na2O/temp vary?"
                          (a materials-design insight, not just a number)
3. CORRELATION HEATMAP - "What does the raw data show, before any ML?"
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import PartialDependenceDisplay
from sklearn.model_selection import train_test_split, learning_curve, ShuffleSplit
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings("ignore")
plt.rcParams.update({"font.size": 11, "figure.dpi": 150})

TARGET = "uptake value \nat p/p0=0.01"
NUM_COLS = ["SiO2", "Na2O", "H2O_initial", "H2O_final", "Cryst. Temp. (C)", "Cryst. Time (Day)"]
CAT_COLS = ["Si source", "Al source", "Type of oven"]
FILEPATH = "/mnt/user-data/uploads/Combined_Machine_Learning-Results.xlsx"

df = pd.read_excel(FILEPATH, sheet_name="Sheet 8. Uptake_Ratio", header=0, skiprows=[1])
df = df[df["Type"].isin(["training ", "validation"])].copy()
df = df.dropna(subset=[TARGET])
df["Na2O_SiO2_ratio"] = df["Na2O"] / df["SiO2"]
df["H2O_change_ratio"] = df["H2O_final"] / df["H2O_initial"]
num_cols_final = NUM_COLS + ["Na2O_SiO2_ratio", "H2O_change_ratio"]

X = pd.concat([df[num_cols_final].reset_index(drop=True),
               pd.get_dummies(df[CAT_COLS].reset_index(drop=True))], axis=1)
y = df[TARGET].reset_index(drop=True)

model = RandomForestRegressor(n_estimators=200, max_depth=4, min_samples_leaf=5, random_state=42)

# --------------------------------------------------------------------------
# POV 1: LEARNING CURVE - does more data actually help?
# --------------------------------------------------------------------------
print("="*70)
print("POV 1: LEARNING CURVE")
print("="*70)

train_sizes, train_scores, test_scores = learning_curve(
    model, X, y,
    train_sizes=np.linspace(0.2, 0.9, 8),
    cv=ShuffleSplit(n_splits=15, test_size=0.2, random_state=42),
    scoring="r2"
)
train_mean, train_std = train_scores.mean(axis=1), train_scores.std(axis=1)
test_mean, test_std = test_scores.mean(axis=1), test_scores.std(axis=1)

for n, tr, te in zip(train_sizes, train_mean, test_mean):
    print(f"  n_train={n:5.1f}   train_R2={tr:.3f}   test_R2={te:.3f}")

fig, ax = plt.subplots(figsize=(7, 5.5))
ax.plot(train_sizes, train_mean, "o-", color="#2f5496", label="Training score")
ax.fill_between(train_sizes, train_mean-train_std, train_mean+train_std, alpha=0.15, color="#2f5496")
ax.plot(train_sizes, test_mean, "o-", color="#c0504d", label="Validation score")
ax.fill_between(train_sizes, test_mean-test_std, test_mean+test_std, alpha=0.15, color="#c0504d")
ax.set_xlabel("Number of Training Samples")
ax.set_ylabel("R\u00b2 Score")
ax.set_title("Learning Curve: Does More Data Help?\n(gap between lines = room to improve with more samples)")
ax.legend()
ax.axhline(0, color="gray", linewidth=0.7, linestyle=":")
fig.tight_layout()
fig.savefig("/home/claude/pov1_learning_curve.png")
plt.close(fig)

print("""
INTERPRETATION: if the validation score (red) is still rising at the
right edge of the graph and hasn't flattened, that's real evidence more
data WOULD help - directly supporting the earlier "data expansion" task
finding, but now shown visually rather than just stated.
""")

# --------------------------------------------------------------------------
# POV 2: PARTIAL DEPENDENCE - the actual chemistry relationship
# --------------------------------------------------------------------------
print("="*70)
print("POV 2: PARTIAL DEPENDENCE (Na2O and Crystallization Temperature)")
print("="*70)

model.fit(X, y)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
PartialDependenceDisplay.from_estimator(
    model, X, features=["Na2O", "Cryst. Temp. (C)"],
    ax=axes, line_kw={"color": "#2f5496", "linewidth": 2}
)
axes[0].set_title("Effect of Na2O Content")
axes[1].set_title("Effect of Crystallization Temperature")
fig.suptitle("Partial Dependence: What Happens to Uptake as Each Parameter Changes?", y=1.05)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig("/home/claude/pov2_partial_dependence.png")
plt.close(fig)

print("Saved partial dependence plot - shows the DIRECTION of the effect,")
print("not just that it matters (which feature importance alone can't show).\n")

# --------------------------------------------------------------------------
# POV 3: CORRELATION HEATMAP - raw data view, before any ML
# --------------------------------------------------------------------------
print("="*70)
print("POV 3: RAW CORRELATION HEATMAP (before any model)")
print("="*70)

corr_df = df[num_cols_final + [TARGET]].copy()
corr_df.columns = [c.replace("\n", " ") for c in corr_df.columns]
corr = corr_df.corr()

fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr.columns))); ax.set_xticklabels(corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr.columns))); ax.set_yticklabels(corr.columns)
for i in range(len(corr.columns)):
    for j in range(len(corr.columns)):
        ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center",
                color="white" if abs(corr.iloc[i,j]) > 0.5 else "black", fontsize=8)
fig.colorbar(im, ax=ax, label="Pearson correlation")
ax.set_title("Raw Correlation: Synthesis Parameters vs Uptake\n(before any machine learning)")
fig.tight_layout()
fig.savefig("/home/claude/pov3_correlation_heatmap.png")
plt.close(fig)

target_corr = corr[TARGET.replace(chr(10), " ")].drop(TARGET.replace(chr(10), " ")).sort_values(ascending=False)
print("Raw correlation with uptake value (no model involved):")
print(target_corr.to_string())

print("\nSaved: pov1_learning_curve.png, pov2_partial_dependence.png, pov3_correlation_heatmap.png")
