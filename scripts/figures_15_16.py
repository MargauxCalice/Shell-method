"""
It reproduces figure 16 and 17 from the Shell Method Report
"""
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


factor = 0.025 #0.5

cutoffs = [1e-6, 1e-4, 1e-2, 1e-1, 0.2, 0.5]

X_list = [50, 100, 200, 400]

Y_list = [1, 10, 50, 100, 200, 250, 400, 600]

Y_extra = {50: 75,100: 150,200: 300,400: 500}

colors = ["blue", "green", "orange", "purple","lime", "yellow", "brown", "pink"]

path_kd = Path(str(ROOT_DIR)+f"/outputs/connections/kdtree/L23_V1/exc_to_in/metrics")

path_shell = Path(str(ROOT_DIR)+f"/outputs/connections/shell/L23_V1/exc_to_in")

path_bf=Path(str(ROOT_DIR)+f"/outputs/connections/brute_force/L23_V1/exc_to_in/metrics")

p_bf = path_bf / f"generation_metrics_factor_{factor}.csv"
df_bf = pd.read_csv(p_bf)
mean_t_bf=np.mean(df_bf["execution_time"])

#KD-tree
mean_t_kd = []
std_t_kd = []

p_kd = path_kd / f"generation_metrics_factor_{factor}.csv"
df_kd = pd.read_csv(p_kd)

for cutoff in cutoffs:

    df_kd_cutoff = df_kd[np.isclose(df_kd["probability_cutoff"], cutoff)]
    mean_t_kd.append(df_kd_cutoff["execution_time"].mean())
    std_t_kd.append(df_kd_cutoff["execution_time"].std(ddof=1))

mean_t_kd = np.array(mean_t_kd)
std_t_kd = np.array(std_t_kd)


fig, ax = plt.subplots(2, 2, figsize=(13, 9))
ax = ax.flatten()

for k, X in enumerate(X_list):


    Y_to_plot = Y_list + [Y_extra[X]]
    dict_mean = {Y: [] for Y in Y_to_plot}
    dict_std = {Y: [] for Y in Y_to_plot}


    for cutoff in cutoffs:
        cutoff_str = f"{cutoff:g}"
        path_shell2 = (path_shell / f"factor_{factor}" / f"X{X}" / f"cutoff_{cutoff_str}" / "metrics" / "generation_metrics.csv")
        df_shell = pd.read_csv(path_shell2)
        for Y in Y_to_plot:
            df_Y = df_shell[df_shell["Y"] == Y]
            dict_mean[Y].append(df_Y["execution_time"].mean())
            dict_std[Y].append(df_Y["execution_time"].std(ddof=1))

    for j, Y in enumerate(Y_to_plot):

        color = "cyan" if Y == Y_extra[X] else colors[j % len(colors)]

        ax[k].errorbar(range(len(cutoffs)),dict_mean[Y],yerr=dict_std[Y],fmt="o-",capsize=3,color=color,linewidth=1.2,)

    ax[k].errorbar(range(len(cutoffs)),mean_t_kd,yerr=std_t_kd,fmt="s--",capsize=3,color="black",linewidth=2)

    ax[k].axhline(mean_t_bf,c="red")
    ax[k].set_xticks(range(len(cutoffs)))
    ax[k].set_xticklabels(["1e-6", "1e-4", "1e-2", "1e-1", "0.2", "0.5"])
    ax[k].set_yscale("log")
    ax[k].set_title(f"X = {X}", fontsize=13)
    ax[k].tick_params(axis="both", labelsize=10)


ax[2].set_xlabel("Probability cutoff", fontsize=13)
ax[3].set_xlabel("Probability cutoff", fontsize=13)
ax[0].set_ylabel("Execution time (s)", fontsize=13)
ax[2].set_ylabel("Execution time (s)", fontsize=13)
plt.tight_layout()

#fig.savefig(str(ROOT_DIR) + "/outputs/figures/figures_15_and_16/cutoff_vs_execution_time_figure15.png",dpi=300,bbox_inches="tight")

plt.show()
