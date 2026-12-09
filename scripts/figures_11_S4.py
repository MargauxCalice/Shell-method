"""
This script reproduces Figures 11 and S4 from the Shell Method Report
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from lib.utils import extraction_pos_sonata
import h5py
import pandas as pd
import numpy as np
import functools
import time
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.collections import LineCollection

def plot_error_map(sp, tp, map_ref, map_other, map_nx, map_ny, map_range,
                   min_count=30, pct_clip=95, ax=None):
    """Relative difference map (other - ref) / ref in %, with the tissue shape visible.

    Three kinds of cells are drawn differently:
      - valid cells (>= min_count reference connections): diverging colour scale, centred on 0
      - cells INSIDE the tissue but with too few connections: light grey with hatching
      - cells with NO neuron at all (outside the tissue): white
    A black line outlines the occupied region (the shape of the cortical plane).
    """
    ext = [map_range[0][0], map_range[0][1], map_range[1][0], map_range[1][1]]
    # cells containing at least one neuron of either population = the tissue
    n_src = np.histogram2d(sp[:, 0], sp[:, 1], bins=(map_nx, map_ny), range=map_range)[0]
    n_tgt = np.histogram2d(tp[:, 0], tp[:, 1], bins=(map_nx, map_ny), range=map_range)[0]
    tissue = (n_src + n_tgt) > 0

    valid = map_ref >= min_count
    diff = np.where(valid, 100 * (map_other - map_ref) / np.maximum(map_ref, 1), np.nan)
    lim = np.nanpercentile(np.abs(diff), pct_clip) if np.isfinite(diff).any() else 1.0
    lim = max(lim, 1e-9)

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
    fig = ax.figure

    dx = (map_range[0][1] - map_range[0][0]) / map_nx
    dy = (map_range[1][1] - map_range[1][0]) / map_ny
    x0, y0 = map_range[0][0], map_range[1][0]

    few = tissue & ~valid
    for i, j in zip(*np.nonzero(few)):
        ax.add_patch(Rectangle((x0 + i * dx, y0 + j * dy), dx, dy, facecolor="#d0d0d0",
                               edgecolor="gray", hatch="///", lw=0.0, zorder=1))

    cmap = plt.get_cmap("coolwarm").copy(); cmap.set_bad(alpha=0.0)
    im = ax.imshow(diff.T, origin="lower", extent=ext, cmap=cmap, vmin=-lim, vmax=lim,
                   interpolation="nearest", zorder=2)

    segs = []
    pad = np.pad(tissue, 1)
    for i, j in zip(*np.nonzero(tissue)):
        xl, xr, yb, yt = x0 + i * dx, x0 + (i + 1) * dx, y0 + j * dy, y0 + (j + 1) * dy
        if not pad[i, j + 1]: segs.append([(xl, yb), (xl, yt)])    
        if not pad[i + 2, j + 1]: segs.append([(xr, yb), (xr, yt)]) 
        if not pad[i + 1, j]: segs.append([(xl, yb), (xr, yb)])  
        if not pad[i + 1, j + 2]: segs.append([(xl, yt), (xr, yt)]) 
    ax.add_collection(LineCollection(segs, colors="k", linewidths=1.2, zorder=3))

    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal")
    
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    return im

factor=0.025
X=100
N_SEEDS=5
#Y_list=[1,10,25,50,75,100] #X50
Y_list=[1,50,100,150,200,250] #X100
#Y_list=[1,50,100,200,300,400]#X200
#Y_list=[1,200,400,600,800,900]#X400
cutoff=1e-06
MAP_BINS = 10
MIN_MAP_COUNT=0

csv=str(ROOT_DIR)+f"/data/nodes/smart_v1_left_{factor}_node_types.csv"
h5=str(ROOT_DIR)+f"/data/nodes/smart_v1_left_{factor}_nodes.h5"
    
sp,tp,_,_=extraction_pos_sonata(csv,h5,"l23_exc","l23_in")


XMIN,YMIN=np.minimum(sp.min(0),tp.min(0)) 
XMAX,YMAX=np.maximum(sp.max(0),tp.max(0))  
CELL=max(XMAX-XMIN,YMAX-YMIN)/MAP_BINS 
MAP_NX,MAP_NY=int(np.ceil((XMAX-XMIN)/CELL)),int(np.ceil((YMAX-YMIN)/CELL))
MAP_RANGE=[[XMIN,XMIN+MAP_NX*CELL],[YMIN,YMIN+MAP_NY*CELL]]

df=pd.read_csv(str(ROOT_DIR)+f"/outputs/connections/brute_force/L23_V1/exc_to_in/factor_{factor}/connections/connections.csv")

bf_map = np.mean([np.histogram2d(sp[df["source"].dropna().astype(int), 0], sp[df["source"].dropna().astype(int), 1], bins=(MAP_NX,MAP_NY),range=MAP_RANGE)[0] for _, group in df.groupby("seed")], axis=0)

fig,ax=plt.subplots(2,3,figsize=(16,8))
ax=ax.flatten()

for k,Y in enumerate(Y_list):
   
    df_shell=pd.read_csv(str(ROOT_DIR)+f"/outputs/connections/shell/L23_V1/exc_to_in/factor_{factor}/X{X}/cutoff_{cutoff}/connections/Y{Y}_connections.csv")
    mean_map = np.mean([np.histogram2d(sp[df_shell["source"].dropna().astype(int), 0], sp[df_shell["source"].dropna().astype(int), 1], bins=(MAP_NX,MAP_NY),range=MAP_RANGE)[0] for _, group in df.groupby("seed")], axis=0)
       
    plot_error_map(sp, tp, bf_map, mean_map, MAP_NX, MAP_NY, MAP_RANGE,min_count=MIN_MAP_COUNT,  ax=ax[k])
    ax[k].set_xlabel("x (µm)")
    ax[k].set_ylabel("y (µm)")
    ax[k].set_title(f"shell Y={Y:g}")

fig.tight_layout()
fig.subplots_adjust(hspace=0.4,wspace=0.2)

#fig.savefig(str(ROOT_DIR)+f"/outputs/figures/figure_11/spatial_error_X{X}_figure11.png",dpi=300, bbox_inches="tight")

plt.show()
