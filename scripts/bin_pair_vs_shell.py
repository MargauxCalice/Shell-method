import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

path_bf = (ROOT_DIR /"outputs/connections/brute_force/L23_V1/exc_to_in/metrics")

path_shell = (ROOT_DIR /"outputs/connections/shell/L23_V1/exc_to_in")

path_bin_pair=(ROOT_DIR / "outputs/connections/bin-pair/L23_V1/exc_to_in")

factors = [0.025, 0.05, 0.075, 0.1, 0.125, 0.15,0.175, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1]

Y_list = [1, 10, 50, 100, 200, 250, 400, 600]

X_list=[50,100,200,400]

fig1, ax1 = plt.subplots(2,2,figsize=(10, 6))
ax1 = ax1.flatten()

fig, ax = plt.subplots(2,2,figsize=(11, 7))
ax = ax.flatten()

cutoff = 1e-6

for k,X in enumerate(X_list):

    bf_t_mean = []
    bf_t_std = []
    bf_conn_mean = []
    bf_conn_std = []
    n_neurons = []

    shell_t_mean = []
    shell_t_std = []
    shell_conn_mean = []
    shell_conn_std = []

    # One list per Y
    shell_XY_t_mean = {Y: [] for Y in Y_list}
    shell_XY_t_std = {Y: [] for Y in Y_list}
    shell_XY_conn_mean = {Y: [] for Y in Y_list}
    shell_XY_conn_std = {Y: [] for Y in Y_list}

    for factor in factors:

        df_bf = pd.read_csv(path_bf / f"generation_metrics_factor_{factor}.csv")

        bf_t_mean.append(df_bf["execution_time"].mean())
        bf_t_std.append(df_bf["execution_time"].std(ddof=1))

        bf_conn_mean.append(df_bf["n_connections"].mean())
        bf_conn_std.append(df_bf["n_connections"].std(ddof=1))

        n_neurons.append(df_bf["n_neurons"].mean())


        df_shell = pd.read_csv(path_bin_pair /f"factor_{factor}" /f"X{X}" /f"cutoff_{cutoff}" /"metrics" /"generation_metrics.csv")

        shell_t_mean.append(df_shell["execution_time"].mean())
        shell_t_std.append(df_shell["execution_time"].std(ddof=1))

        shell_conn_mean.append(df_shell["n_connections"].mean())
        shell_conn_std.append(df_shell["n_connections"].std(ddof=1))


        df_shell_XY = pd.read_csv(path_shell /f"factor_{factor}" /f"X{X}" /f"cutoff_{cutoff}" /"metrics" /"generation_metrics.csv")

        for Y in Y_list:

            df_Y = df_shell_XY[df_shell_XY["Y"] == Y]

            if df_Y.empty:
                shell_XY_t_mean[Y].append(np.nan)
                shell_XY_t_std[Y].append(np.nan)

                shell_XY_conn_mean[Y].append(np.nan)
                shell_XY_conn_std[Y].append(np.nan)

                continue

            shell_XY_t_mean[Y].append(df_Y["execution_time"].mean())

            shell_XY_t_std[Y].append(df_Y["execution_time"].std(ddof=1))

            shell_XY_conn_mean[Y].append(df_Y["n_connections"].mean())

            shell_XY_conn_std[Y].append(df_Y["n_connections"].std(ddof=1))


    
    ax[k].errorbar(n_neurons,bf_t_mean,yerr=bf_t_std,fmt="o-",capsize=3,color="red")

    ax[k].errorbar(n_neurons,shell_t_mean,yerr=shell_t_std,fmt="o-",capsize=3,color="green")
    
    colors=["blue","orange","purple","brown","gray","black","cyan","lime","pink","yellow"]
    for Y,color in zip(Y_list,colors):

        ax[k].errorbar(n_neurons,shell_XY_t_mean[Y],yerr=shell_XY_t_std[Y],fmt="o-",color=color,capsize=3)
        print(f"Y={Y}: {shell_XY_t_mean[Y]}")

    if k in [2,3]:
        ax[k].set_xlabel("Number of neurons")
    if k in [0,2]:
        ax[k].set_ylabel("Execution time (s)")
    ax[k].set_title(f"X = {X}")
    #ax[k].set_xscale("log")
    #ax[k].set_yscale("log")

    #accuracy
    bf_conn_mean = np.array(bf_conn_mean)

    shell_conn_mean = np.array(shell_conn_mean)

    rel_err_shell = ((shell_conn_mean - bf_conn_mean) / bf_conn_mean * 100)

    #print(f"Mean relative error: {np.nanmean(rel_err_shell):.3f}%")
    #print(f"Standard deviation: {np.nanstd(rel_err_shell, ddof=1):.3f}%")

    rel_err_shell_XY = {}

    for Y in Y_list:

        conn_mean = np.array(shell_XY_conn_mean[Y])

        rel_err = (
            (conn_mean - bf_conn_mean) /
            bf_conn_mean * 100
        )

        rel_err_shell_XY[Y] = rel_err

        #print(f"\nY = {Y}:")
        #print(f"Mean relative error: {np.nanmean(rel_err):.3f}%")
        #print(f"Standard deviation: {np.nanstd(rel_err, ddof=1):.3f}%")


    bf_conn_mean = np.array(bf_conn_mean)

    rel_errors = {}

    rel_errors["bin-pair"] = (np.abs((np.array(shell_conn_mean) - bf_conn_mean) / bf_conn_mean) * 100)

    for Y in Y_list:

        rel_errors[f"Y={Y}"] = (np.abs((np.array(shell_XY_conn_mean[Y]) - bf_conn_mean) / bf_conn_mean) * 100)


    labels = list(rel_errors.keys())

    means = [np.nanmean(rel_errors[label]) for label in labels]

    stds = [np.nanstd(rel_errors[label], ddof=1) for label in labels]

    order = np.argsort(means)

    labels_sorted = np.array(labels)[order]
    means_sorted = np.array(means)[order]
    stds_sorted = np.array(stds)[order]

    x = np.arange(len(labels_sorted))
    
    colors = ["red" if "bin-pair" in label.lower() else "C0" for label in labels_sorted]

    ax1[k].bar(x,means_sorted,yerr=stds_sorted,capsize=4,alpha=0.8,color=colors)
    ax1[k].set_xticks(x)
    ax1[k].set_xticklabels(labels_sorted, rotation=45, ha="right")
    
    if k in [0,2]:
        ax1[k].set_ylabel("Absolute relative error (%)")
    if k in [2,3]:
        ax1[k].set_xlabel("Method configuration")

    ax1[k].set_title(f"X = {X}")
    
    for label, mean, std in zip(labels, means, stds):
        print(f"{label}: {mean:.3f} ± {std:.3f}%")

fig1.tight_layout()
fig.tight_layout()
#fig1.savefig(str(ROOT_DIR)+"/outputs/figures/bin_pair_vs_shell/accuracy.png")
#fig.savefig(str(ROOT_DIR)+"/outputs/figures/bin_pair_vs_shell/execution_time.png")
plt.show()



