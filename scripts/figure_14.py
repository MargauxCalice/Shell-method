"""
It reproduces figure 14 from the Shell Method Report
Comparison of execution times as a function of the number of neurons.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from itertools import combinations

factors = [0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175,0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1]

X_list = [50, 100, 200, 400]

Y_list = [1, 10, 50, 100, 200, 250, 400, 600]

#for each 2X > Y > X configuration
Y_extra = {50: 75,100: 150,200: 300,400: 500}

colors = ["blue", "green", "orange", "purple","lime", "yellow", "brown", "pink"]

fig, ax = plt.subplots(2, 2, figsize=(12, 9))
ax = ax.flatten()


path_bf=Path(str(ROOT_DIR)+f"/outputs/connections/brute_force/L23_V1/exc_to_in/metrics")

path_kd=Path(str(ROOT_DIR)+f"/outputs/connections/kdtree/L23_V1/exc_to_in/metrics")

path_shell=Path(str(ROOT_DIR)+f"/outputs/connections/shell/L23_V1/exc_to_in")

cutoff = 1e-6

# Brute force
mean_t_bf = []
std_t_bf = []
n_neurons = []

for i in factors:

    p_bf = path_bf / f"generation_metrics_factor_{str(i)}.csv"
    df_bf = pd.read_csv(p_bf)

    mean_t_bf.append(df_bf["execution_time"].mean())
    std_t_bf.append(df_bf["execution_time"].std(ddof=1))
    n_neurons.append(df_bf["n_neurons"].mean())

n_neurons = np.array(n_neurons)
mean_t_bf = np.array(mean_t_bf)
std_t_bf = np.array(std_t_bf)


# KD-tree : cutoff = 1e-6
mean_t_kd = []
std_t_kd = []

for i in factors:

    p_kd = path_kd / f"generation_metrics_factor_{str(i)}.csv"
    df_kd = pd.read_csv(p_kd)

    df_kd2 = df_kd[
        (df_kd["density_factor"] == i) &
        (np.isclose(df_kd["probability_cutoff"], cutoff))
    ]

    mean_t_kd.append(df_kd2["execution_time"].mean())
    std_t_kd.append(df_kd2["execution_time"].std(ddof=1))

mean_t_kd = np.array(mean_t_kd)
std_t_kd = np.array(std_t_kd)

#Estimation of the last three KD-tree data points (for density factors 0.6, 0.8, and 1)
n_missing = 3
valid = ~np.isnan(mean_t_kd)
a, b = np.polyfit(n_neurons[valid],mean_t_kd[valid],1)
mean_t_kd_estimated = mean_t_kd.copy()
mean_t_kd_estimated[-n_missing:] = (a * n_neurons[-n_missing:] + b)


for k, X in enumerate(X_list):

    Y_to_plot = Y_list + [Y_extra[X]]

    dict_mean = {Y: [] for Y in Y_to_plot}
    dict_std = {Y: [] for Y in Y_to_plot}
    # Mann-Whitney U tests between each pair of Y curves
    results = []

    for Y1, Y2 in combinations(Y_to_plot, 2):

        # Retrieve execution times for each Y across all density factors
        data1 = []
        data2 = []

        for i in factors:

            path_shell2 = (
                path_shell / f"factor_{str(i)}" / f"X{X}"
                / f"cutoff_{cutoff}" / "metrics" / "generation_metrics.csv"
            )

            df_shell = pd.read_csv(path_shell2)

            data1.extend(
                df_shell.loc[df_shell["Y"] == Y1, "execution_time"].dropna().tolist()
            )

            data2.extend(
                df_shell.loc[df_shell["Y"] == Y2, "execution_time"].dropna().tolist()
            )

        if len(data1) >= 2 and len(data2) >= 2:

            U_stat, p_value = mannwhitneyu(
                data1,
                data2,
                alternative="two-sided"
            )

            results.append({
                "X": X,
                "Y1": Y1,
                "Y2": Y2,
                "U_statistic": U_stat,
                "p_value": p_value
            })

    # Multiple-comparison correction (Holm) within each X
    if results:

        p_values = [res["p_value"] for res in results]

        reject, p_adjusted, _, _ = multipletests(
            p_values,
            method="holm"
        )

        for res, p_adj, significant in zip(results, p_adjusted, reject):
            res["p_adjusted"] = p_adj
            res["significant"] = significant

        df_stats = pd.DataFrame(results)

        print(f"Mann-Whitney U tests: X = {X}")
        #df_significant = df_stats[df_stats["significant"] == True]
        #print(df_significant.to_string(index=False))
        print(df_stats.to_string(index=False,formatters={"p_value": "{:.4e}".format,"p_adjusted": "{:.4e}".format}))
    for i in factors:

        path_shell2 = (path_shell / f"factor_{str(i)}" / f"X{X}" / f"cutoff_{cutoff}" / "metrics" / "generation_metrics.csv")
        df_shell = pd.read_csv(path_shell2)

        for Y in Y_to_plot:

            df_shellbis = df_shell[df_shell["Y"] == Y]
            dict_mean[Y].append(df_shellbis["execution_time"].mean())
            dict_std[Y].append(df_shellbis["execution_time"].std(ddof=1))


    for j, Y in enumerate(Y_to_plot):

        is_extra = Y == Y_extra[X]
        color = "cyan" if is_extra else colors[j % len(colors)]
        linewidth =1.2
        ax[k].errorbar(n_neurons,dict_mean[Y], yerr=dict_std[Y],fmt="o-", capsize=3,color=color,linewidth=linewidth)

    ax[k].errorbar(n_neurons,mean_t_bf,yerr=std_t_bf,fmt="o-",capsize=3,color="red")

    ax[k].errorbar(n_neurons[:-n_missing],mean_t_kd[:-n_missing],yerr=std_t_kd[:-n_missing],fmt="o-",capsize=3,color="black")

    ax[k].plot(n_neurons[-n_missing-1:],mean_t_kd_estimated[-n_missing-1:],"o--",color="black")

    ax[k].set_yscale("log")
    ax[k].set_xscale("log")
    ax[k].set_title(f"X = {X}")
    ax[k].tick_params(axis="both",labelsize=10)
    if k in [0, 2]:
        ax[k].set_ylabel("Execution time (s)", fontsize=13)
    if k in [2,3]:
        ax[k].set_xlabel("Number of neurons", fontsize=13)
        

plt.tight_layout()

#fig.savefig(str(ROOT_DIR) +"/outputs/figures/figure_14/pop_size_vs_execution_time_figure14.png",dpi=300,bbox_inches="tight")

plt.show()
