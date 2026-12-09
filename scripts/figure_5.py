"""
This script reproduces Figure 5 from the Shell Method Report, i.e., the in-degree and out-degree distributions for the brute-force and KD-tree methods (using different probability cutoffs), along with the associated statistics, for a density factor of 0.05.
"""
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from lib.utils import in_out_degree_histo_bis, ks_statistic
import os
import h5py
import pandas as pd
import numpy as np
import functools
import time
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from scipy import stats
from scipy.stats import linregress


fig,ax=plt.subplots(1,2,squeeze=False)

factor=0.05

df=pd.read_csv(str(ROOT_DIR)+f"/outputs/connections/brute_force/L23_V1/exc_to_in/factor_{factor}/degrees/degrees.csv")

df_in=df[df["degree_type"]=="indegree"]
df_out=df[df["degree_type"]=="outdegree"]

outs_bf,b_out,h_out_bf=in_out_degree_histo_bis(df_out)
ins_bf,b_in,h_in_bf=in_out_degree_histo_bis(df_in)

print("mean bf outdegree:",np.mean(outs_bf))
print("mean bf indegree:",np.mean(ins_bf))

ax[0,0].step(b_out[:-1]+0.5, h_out_bf,where="mid",label="brute force",color="red",linewidth=4)
ax[0,1].step(b_in[:-1]+0.5, h_in_bf,where="mid",label="brute force",color="red",linewidth=4)

p_cutoffs=[1e-06,1e-4,1e-2,1e-1,0.2,0.5]
colors=["blue","black","orange","green","purple","cyan"]

for p_c,c in zip(p_cutoffs,colors):
    df=pd.read_csv(str(ROOT_DIR)+f"/outputs/connections/kdtree/L23_V1/exc_to_in/factor_{factor}/cutoff_{p_c}/degrees/degrees.csv")
    df_in=df[df["degree_type"]=="indegree"]
    df_out=df[df["degree_type"]=="outdegree"]
    ins_kd,_,h_in_kd=in_out_degree_histo_bis(df_in,b_in)
    outs_kd,_,h_out_kd=in_out_degree_histo_bis(df_out,b_out)

    print(f"mean kd {p_c} indegree:",np.mean(ins_kd))
    print(f"mean kd {p_c} outdegree:",np.mean(outs_kd))
    ax[0,0].step(b_out[:-1]+0.5, h_out_kd,where="mid",label=f"kdtree {p_c}",color=c,linewidth="2")
    ax[0,1].step(b_in[:-1]+0.5, h_in_kd,where="mid",label=f"kdtree {p_c}",color=c,linewidth="2")
    result_in = stats.permutation_test((ins_bf, ins_kd),statistic=ks_statistic,permutation_type='independent',n_resamples=500,alternative='two-sided',random_state=42)
    
    print(f" pvalue indegree bf vs kd {p_c}:",result_in.pvalue)
    result_out = stats.permutation_test((outs_bf, outs_kd),statistic=ks_statistic,permutation_type='independent',n_resamples=500,alternative='two-sided',random_state=42)
    
    print(f" pvalue outdegree bf vs kd {p_c}:",result_out.pvalue)
    


ax[0,0].set_ylabel("fraction",fontsize=15)
ax[0,0].set_xlabel("outdegree",fontsize=15)
ax[0,1].set_xlabel("indegree",fontsize=15)
ax[0,0].tick_params(axis="both",labelsize=14)
ax[0,1].tick_params(axis="both",labelsize=14)

fig.tight_layout()
#fig.savefig(ROOT_DIR / "outputs" / "figures"/"figure_5" / "brute_force_versus_kdtree_out_indegrees_Fig5.png",dpi=300, bbox_inches="tight")

plt.show()


bf_mean_in=[]
bf_mean_out=[]

factors=["0.025","0.05","0.075","0.1","0.125","0.15","0.175","0.2","0.3","0.4","0.5","0.6","0.8","1"]

for factor in factors:
    df=pd.read_csv(str(ROOT_DIR)+f"/outputs/connections/brute_force/L23_V1/exc_to_in/factor_{factor}/degrees/degrees.csv")
    df_in=df[df["degree_type"]=="indegree"]
    df_out=df[df["degree_type"]=="outdegree"]

    outs_bf,b_out,h_out_bf=in_out_degree_histo_bis(df_out)
    ins_bf,b_in,h_in_bf=in_out_degree_histo_bis(df_in)
    bf_mean_in.append(np.mean(ins_bf))
    bf_mean_out.append(np.mean(outs_bf))


kdtrees_in_mean = []
kdtrees_out_mean = []

for p_c in p_cutoffs:
    kd_in_m = []
    kd_out_m = []

    for factor in factors:

        file = str(ROOT_DIR)+f"/outputs/connections/kdtree/L23_V1/exc_to_in/factor_{factor}/cutoff_{p_c}/degrees/degrees.csv"

        if not os.path.exists(file):
            kd_in_m.append(np.nan)
            kd_out_m.append(np.nan)
            continue

        df = pd.read_csv(file)

        if df.empty:
            kd_in_m.append(np.nan)
            kd_out_m.append(np.nan)
            continue

        df_in = df[df["degree_type"] == "indegree"]
        df_out = df[df["degree_type"] == "outdegree"]

        if df_in.empty or df_out.empty:
            kd_in_m.append(np.nan)
            kd_out_m.append(np.nan)
            continue

        ins_kd, _, h_in_kd = in_out_degree_histo_bis(df_in, b_in)
        outs_kd, _, h_out_kd = in_out_degree_histo_bis(df_out, b_out)

        kd_in_m.append(np.mean(ins_kd))
        kd_out_m.append(np.mean(outs_kd))

    kdtrees_in_mean.append(np.array(kd_in_m))
    kdtrees_out_mean.append(np.array(kd_out_m))


nber_neurons = np.array([2746, 5475, 8139, 10926, 13700, 16308, 19013,21812, 32727, 43357, 54672, 65369, 86873, 108733])

bf_mean_in = np.array(bf_mean_in)
bf_mean_out = np.array(bf_mean_out)

for p_c, kd_in, kd_out in zip(p_cutoffs, kdtrees_in_mean, kdtrees_out_mean):

    # Indegree
    valid_in = (np.isfinite(kd_in) & np.isfinite(bf_mean_in) & (bf_mean_in != 0))
    err_in = 100 * (kd_in[valid_in] - bf_mean_in[valid_in]) / bf_mean_in[valid_in]

    # Outdegree
    valid_out = (np.isfinite(kd_out) & np.isfinite(bf_mean_out) & (bf_mean_out != 0))
    err_out = 100 * (kd_out[valid_out] - bf_mean_out[valid_out]) / bf_mean_out[valid_out]

    if valid_in.sum() >= 3 and np.unique(nber_neurons[valid_in]).size >= 2:
        result_in = linregress(nber_neurons[valid_in], err_in)
        print(
            f"KD-tree cutoff={p_c} indegree: "
            f"R²={result_in.rvalue**2:.4f}, "
            f"p-value={result_in.pvalue:.4e}, mean:{np.mean(err_in)}, std:{np.std(err_in,ddof=1)}"
        )
    else:
        print(f"KD-tree cutoff={p_c} indegree: not enough data")

    if valid_out.sum() >= 3 and np.unique(nber_neurons[valid_out]).size >= 2:
        result_out = linregress(nber_neurons[valid_out], err_out)
        print(
            f"KD-tree cutoff={p_c} outdegree: "
            f"R²={result_out.rvalue**2:.4f}, "
            f"p-value={result_out.pvalue:.4e}, mean:{np.mean(err_out)}, std:{np.std(err_out,ddof=1)}"
        )
    else:
        print(f"KD-tree cutoff={p_c} outdegree: not enough data")





