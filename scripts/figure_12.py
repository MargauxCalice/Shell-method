"""
It reproduces figure 12 from the Shell Method Report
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

factor=0.025

df_bf=pd.read_csv(str(ROOT_DIR)+f"/outputs/connections/brute_force/L23_V1/exc_to_in/metrics/generation_metrics_factor_{factor}.csv")
bf_conn=np.mean(df_bf["n_connections"])

X_list=[50,100,200,400]

Y_list=[1,10,50,100,200,250,400]

colors=["blue","green","orange","purple","cyan","lime","brown"]
print(len(Y_list),len(colors))
cutoffs=[1e-6,1e-4,1e-2,1e-1,0.2,0.5]

df_list=[]

fig,ax=plt.subplots(2,2)
ax=ax.flatten()
for j,X in enumerate(X_list):
    
    Ys = {key: [] for key in Y_list}
    
    for cutoff in cutoffs:
        df=pd.read_csv(str(ROOT_DIR)+f"/outputs/connections/shell/L23_V1/exc_to_in/factor_{factor}/X{X}/cutoff_{cutoff}/metrics/generation_metrics.csv")
        for Y in Y_list:
            df_XY=df[df["Y"]==Y]
            Ys[Y].append(np.mean(df_XY["n_connections"]))
    
    for i,Y in enumerate(Y_list):
        mean_rel_err=100*((Ys[Y]-np.array([bf_conn]*len(Ys[Y])))/np.array([bf_conn]*len(Ys[Y])))
        ax[j].plot(cutoffs,mean_rel_err,color=colors[i])
        ax[j].scatter(cutoffs,mean_rel_err,color=colors[i])
        ax[j].set_xscale("log")
        ax[j].set_title(f"X = {X}")
    ax[j].tick_params(axis="both",labelsize=10)
    ax[j].axhline(0, color="black", linewidth=0.8)
ax[0].set_ylabel("relative error (%)",fontsize=12)
ax[2].set_ylabel("relative error (%)",fontsize=12)
ax[2].set_xlabel("probability cutoff",fontsize=12)
ax[3].set_xlabel("probability cutoff",fontsize=12)


fig.tight_layout()
#fig.savefig(str(ROOT_DIR)+"/outputs/figures/figure_12/relative_error_XY_vs_cutoff_figure12.png",dpi=300, bbox_inches="tight") 
plt.show() 

