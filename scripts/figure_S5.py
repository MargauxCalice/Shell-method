"""
It reproduces supplementary figure 5 from the Shell Method Report
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
import statsmodels.api as sm
from itertools import combinations
from scipy.stats import ttest_ind, linregress 
from statsmodels.stats.multitest import multipletests


path_bf = (ROOT_DIR / "outputs/connections/brute_force/L23_V1/exc_to_in/metrics")
path_shell = (ROOT_DIR / "outputs/connections/shell/L23_V1/exc_to_in")

factors = [0.025, 0.05, 0.075, 0.1, 0.125,0.175, 0.2, 0.3, 0.4]
X_list = [50, 100, 200, 400]
cutoff = 1e-6
colors=["blue","green","orange","lime","cyan","red","pink","purple","brown"]

fig, axes = plt.subplots(2, 2)#,sharex=False,sharey=False)
axes = axes.flatten()


for idx, X in enumerate(X_list):

    ax = axes[idx]
    print(f"X = {X}")
    df_list = []

    for factor in factors:

        p_bf = (path_bf / f"generation_metrics_factor_{factor}.csv")

        if not p_bf.exists():
            print(f"Missing BF file: {p_bf}")
            continue

        df_bf = pd.read_csv(p_bf)
        bf_conn = df_bf["n_connections"].mean()
        if not np.isfinite(bf_conn) or bf_conn == 0:
            print(f"Invalid BF reference for factor={factor}")
            continue

        p_shell = (path_shell / f"factor_{factor}" / f"X{X}" / f"cutoff_{cutoff:g}" / "metrics" / "generation_metrics.csv")
        if not p_shell.exists():
            print(f"Missing Shell file: {p_shell}")
            continue

        df_shell = pd.read_csv(p_shell)
        if "n_conn" in df_shell.columns and "n_connections" not in df_shell.columns:
            df_shell = df_shell.rename(columns={"n_conn": "n_connections"})

        required_columns = {"Y", "n_connections"}
        if not required_columns.issubset(df_shell.columns):
            print(
                f"Missing columns in {p_shell}: "
                f"{required_columns - set(df_shell.columns)}")
            continue

        df_shell["relative_error"] = ((df_shell["n_connections"] - bf_conn)/ bf_conn* 100)
        df_shell["factor"] = float(factor)
        df_list.append(
            df_shell[ ["Y", "relative_error", "n_connections", "factor"]].copy())


    if not df_list:
        ax.set_title(f"X = {X} (no data)")
        ax.set_axis_off()
        continue

    df_results = pd.concat(df_list, ignore_index=True)

    available_factors = sorted(df_results["factor"].unique())

    Y_by_factor = [set(df_results.loc[df_results["factor"] == factor, "Y"].unique()) for factor in available_factors]

    common_Y = set.intersection(*Y_by_factor)
    df_results = df_results[df_results["Y"].isin(common_Y)].copy()
    df_results = df_results.sort_values( ["factor", "Y"])

    print(f"Available factors: {available_factors}")
    print(f"Common Y values used: {sorted(common_Y)}")

    if df_results.empty:
        ax.set_title(f"X = {X} (no common Y)")
        ax.set_axis_off()
        continue

    for j, factor in enumerate(available_factors):

        subset = (df_results[df_results["factor"] == factor].groupby("Y")["relative_error"].mean().reset_index().sort_values("Y"))
        ax.plot(subset["Y"],subset["relative_error"],marker="o",linestyle="-",color=colors[factors.index(factor)])

    ax.axhline(0,color="black")
    ax.set_title(f"X = {X}")
    if idx==0 or idx==2:
        ax.set_ylabel("Relative error (%)")
    if idx==2 or idx==3:
        ax.set_xlabel("Y")
    

    #anova
    if (df_results["Y"].nunique() > 1 and df_results["factor"].nunique() > 1):
        model = smf.ols("relative_error ~ C(Y) * C(factor)",data=df_results).fit()
        anova_results = sm.stats.anova_lm(model,typ=2)

        print("\nANOVA:")
        print(anova_results)


    #t-tests between factors for each Y
    results = []
    for y, subset in df_results.groupby("Y"):
        for f1, f2 in combinations(available_factors, 2):
            group1 = subset.loc[subset["factor"] == f1,"relative_error" ].dropna()
            group2 = subset.loc[subset["factor"] == f2, "relative_error"].dropna()

            if len(group1) < 2 or len(group2) < 2:
                continue

            stat, p_value = ttest_ind(group1, group2,equal_var=False)
            results.append({"Y": y,"factor_1": f1,"factor_2": f2,"p_value": p_value})
    results_X = pd.DataFrame(results)
    
    if not results_X.empty:
        results_X["p_adjusted"] = multipletests(results_X["p_value"],method="holm")[1]

        results_X["significant"] = (results_X["p_adjusted"] < 0.05)

        print("\nt-test comparisons:")
        print(results_X)


    # Range of mean relative error across factors for each Y
    summary = (df_results.groupby(["Y", "factor"])["relative_error"].mean().reset_index())
    variation_by_Y = (summary.groupby("Y")["relative_error"].agg(["min", "max"]))
    variation_by_Y["range"] = (variation_by_Y["max"] - variation_by_Y["min"])
    print("\nRange of relative error across factors:")
    print(variation_by_Y)


fig.tight_layout()
#plt.savefig(str(ROOT_DIR)+f"/outputs/figures/figure_s5/relative_error_figureS5.png",dpi=300,bbox_inches="tight")
plt.show()


