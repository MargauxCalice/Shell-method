"""
Reproduces Figures 6 and 8 for the Shell method.
"""
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from itertools import combinations

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
import statsmodels.api as sm

from scipy.stats import ttest_ind, linregress
from statsmodels.stats.multitest import multipletests

fig, ax = plt.subplots(figsize=(8, 6))
fig1, ax1 = plt.subplots(2, 2, figsize=(12, 8))

ax1 = ax1.flatten()

factor = "0.025"
cutoff = 1e-6

X_list = [50, 100, 200, 400]
colors = ["blue", "green", "orange", "cyan"]

PATH_BF = Path(str(ROOT_DIR)+"/outputs/connections/brute_force/L23_V1/exc_to_in/metrics")
PATH_SHELL = Path(str(ROOT_DIR)+"/outputs/connections/shell/L23_V1/exc_to_in")


#Brute force
file_bf = PATH_BF / f"generation_metrics_factor_{factor}.csv"
df_bf = pd.read_csv(file_bf)
if "n_conn" in df_bf.columns:
    df_bf = df_bf.rename(columns={"n_conn": "n_connections"})

bf_conn = df_bf["n_connections"].mean()

print(f"Brute Force mean number of connections: {bf_conn:.2f}")



#Shell
df_list = []

for i, (X, c) in enumerate(zip(X_list, colors)):

    file_shell = (PATH_SHELL / f"factor_{factor}" / f"X{X}" / f"cutoff_{cutoff:g}" / "metrics" / "generation_metrics.csv")

    if not file_shell.exists():
        print(f"File not found: {file_shell}")
        continue

    df_XY = pd.read_csv(file_shell)
    if "n_conn" in df_XY.columns:
        df_XY = df_XY.rename(columns={"n_conn": "n_connections"})
        
    if "X" not in df_XY.columns:
        df_XY["X"] = X

    df_list.append(df_XY)

    # Mean and standard deviation for each Y
    df_stats_XY = (df_XY.groupby("Y")["n_connections"].agg(["mean", "std"]).reset_index())

    # Relative error compared with Brute force
    mean_rel_error = (100 * (df_stats_XY["mean"] - bf_conn) / bf_conn)
    ax.plot(df_stats_XY["Y"], mean_rel_error, color=c)
    ax.scatter(df_stats_XY["Y"], mean_rel_error, color=c)

    ax1[i].plot(df_stats_XY["Y"], mean_rel_error, color=c)
    ax1[i].scatter(df_stats_XY["Y"], mean_rel_error, color=c)

    ax1[i].axvline(X, color="red")
    ax1[i].axhline(0, color="black", linewidth=0.8)

    ax1[i].set_xscale("log")
    ax1[i].tick_params(axis="both", labelsize=13)
    ax1[i].set_title(f"X = {X}")

    if i == 0 or i == 2:
        ax1[i].set_ylabel("Relative error (%)", fontsize=13)

    if i == 2 or i == 3:
        ax1[i].set_xlabel("Y [log]", fontsize=13)


ax.axhline(0, color="black", linewidth=0.8)
ax.set_xscale("log")
ax.tick_params(axis="both", labelsize=13)
ax.set_ylabel("Relative error (%)", fontsize=13)
ax.set_xlabel("Y [log]", fontsize=13)

fig.tight_layout()
fig1.tight_layout()
#fig.savefig(ROOT_DIR / "outputs" / "figures"/"figure_6" / "relative_error_XY_Fig6.png",dpi=300, bbox_inches="tight")
#fig1.savefig(ROOT_DIR / "outputs" / "figures"/"figure_8" / "relative_error_XY_subplots_Fig8.png",dpi=300, bbox_inches="tight")

plt.show()



#Statistical analyses

#two-way ANOVA
df_final = pd.concat(df_list, ignore_index=True)

df_final["relative_error"] = (100 * (df_final["n_connections"] - bf_conn) / bf_conn)

model = smf.ols("relative_error ~ C(Y) * C(X)",data=df_final).fit()

anova_results = sm.stats.anova_lm(model, typ=2)

print("\nTwo-way ANOVA:")
print(anova_results)



#Post-hoc pairwise t-tests with Holm correction

results_X = []

for y in sorted(df_final["Y"].unique()):

    subset = df_final[df_final["Y"] == y]

    for x1, x2 in combinations(sorted(subset["X"].unique()), 2):

        group1 = subset[subset["X"] == x1]["relative_error"]
        group2 = subset[subset["X"] == x2]["relative_error"]

        if len(group1) < 2 or len(group2) < 2:
            continue

        stat, p = ttest_ind(group1,group2,equal_var=False)

        results_X.append({
            "Y": y,
            "X1": x1,
            "X2": x2,
            "mean_X1": group1.mean(),
            "mean_X2": group2.mean(),
            "difference": group2.mean() - group1.mean(),
            "p_value": p
        })


results_X = pd.DataFrame(results_X)

if not results_X.empty:

    results_X["p_adjusted"] = multipletests(results_X["p_value"],method="holm")[1]

    results_X["significant"] = results_X["p_adjusted"] < 0.05

    falses = results_X[results_X["significant"] == False]

    print("\nPairs without significant differences after Holm correction:")
    print(falses)



# linear relationship between Y and relative error, for Y <= X and Y > X
for X in X_list:

    d_X = df_final[df_final["X"] == X]

    d_below = d_X[d_X["Y"] <= X]
    d_above = d_X[d_X["Y"] > X]

    # Y <= X
    if len(d_below) >= 3 and d_below["Y"].nunique() >= 2:

        result_below = linregress(d_below["Y"], d_below["relative_error"])

        below_text = (
            f"R²={result_below.rvalue**2:.4f}, "
            f"p-value={result_below.pvalue:.4e}")

    else:
        below_text = "Not enough data"

    # Y > X
    if len(d_above) >= 3 and d_above["Y"].nunique() >= 2:

        result_above = linregress(d_above["Y"],d_above["relative_error"])

        above_text = (
            f"R²={result_above.rvalue**2:.4f}, "
            f"p-value={result_above.pvalue:.4e}"
        )

    else:
        above_text = "Not enough data"

    print(
        f"\nFor X={X}: "
        f"Y <= X: {below_text}; "
        f"Y > X: {above_text}"
    )
