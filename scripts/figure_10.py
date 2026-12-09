"""
This script reproduces Figure 10 from the Shell Method Report
"""
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from lib.utils import in_out_degree_histo_bis, ks_statistic

import h5py
import pandas as pd
import numpy as np
import functools
import time
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from scipy import stats
from scipy.stats import linregress
import re

fig,ax=plt.subplots(2,2,squeeze=False)

factor=0.025
cutoff=1e-06

df=pd.read_csv(str(ROOT_DIR)+f"/outputs/connections/brute_force/L23_V1/exc_to_in/factor_{factor}/degrees/degrees.csv")

df_in=df[df["degree_type"]=="indegree"]
df_out=df[df["degree_type"]=="outdegree"]



outs_bf,b_out,h_out_bf=in_out_degree_histo_bis(df_out)
ins_bf,b_in,h_in_bf=in_out_degree_histo_bis(df_in)

bf_in=np.array(ins_bf,dtype=float)
bf_out=np.array(outs_bf,dtype=float)

X_list=[50,100,200,400]
colors=["blue","green","orange","cyan"]

Y_list_X50=[1,10,50,75,100,200,250,400,600]
Y_list_X100=[1,10,50,100,150,200,250,400,600]
Y_list_X200=[1,10,50,100,200,250,300,400,600]
Y_list_X400=[1,10,50,100,200,250,400,500,600,800]

Y_LIST=[Y_list_X50,Y_list_X100,Y_list_X200,Y_list_X400]

for k,X in enumerate(X_list):
    mean_shell_in=[]
    rel_err_in=[]
    mean_shell_out=[]
    rel_err_out=[]
    
    for Y in Y_LIST[k]:
        
        df=pd.read_csv(str(ROOT_DIR)+f"/outputs/connections/shell/L23_V1/exc_to_in/factor_{factor}/X{X}/cutoff_{cutoff}/degrees/Y{Y}_degrees.csv")
        df_in=df[df["degree_type"]=="indegree"]
        df_out=df[df["degree_type"]=="outdegree"]
        shell_in,_,h_in_shell=in_out_degree_histo_bis(df_in,b_in)
        shell_out,_,h_out_shell=in_out_degree_histo_bis(df_out,b_out)
        
        shell_in=np.array(shell_in,dtype=float)
        shell_out=np.array(shell_out,dtype=float)
        
        err_in=100*(np.mean(shell_in)-np.mean(bf_in))/np.mean(bf_in)
        err_out=100*(np.mean(shell_out)-np.mean(bf_out))/np.mean(bf_out)
        
        mean_shell_in.append(np.mean(shell_in))
        rel_err_in.append(err_in)
        mean_shell_out.append(np.mean(shell_out))
        rel_err_out.append(err_out)

    ax[0,0].plot(Y_LIST[k],rel_err_in,c=colors[k])
    ax[0,0].scatter(Y_LIST[k],rel_err_in,c=colors[k])
    ax[0,0].axhline(0,c="black")
    ax[0,0].set_ylabel("relative error",fontsize=15)
    ax[0,1].plot(Y_LIST[k],mean_shell_in,c=colors[k])
    ax[0,1].scatter(Y_LIST[k],mean_shell_in,c=colors[k])
    ax[0,1].axhline(np.mean(bf_in),c="black")
    ax[0,1].set_ylabel("mean indegree",fontsize=15)
    ax[1,0].plot(Y_LIST[k],rel_err_out,c=colors[k])
    ax[1,0].scatter(Y_LIST[k],rel_err_out,c=colors[k])
    ax[1,0].axhline(0,c="black")
    ax[1,0].set_ylabel("relative error",fontsize=15)
    ax[1,0].set_xlabel("Y[log]",fontsize=15)
    ax[1,1].plot(Y_LIST[k],mean_shell_out,c=colors[k])
    ax[1,1].scatter(Y_LIST[k],mean_shell_out,c=colors[k])
    ax[1,1].axhline(np.mean(bf_out),c="black")
    ax[1,1].set_ylabel("mean outdegree",fontsize=15)
    ax[1,1].set_xlabel("Y[log]",fontsize=15)
    ax[1,1].set_xscale("log")
    ax[1,0].set_xscale("log")
    ax[0,1].set_xscale("log")
    ax[0,0].set_xscale("log")
fig.tight_layout()
fig.savefig(str(ROOT_DIR)+ "/outputs/figures/figure_10/shell_in_outdegrees_figure10.png",dpi=300, bbox_inches="tight")
plt.show()
