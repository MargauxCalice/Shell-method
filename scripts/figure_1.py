"""
Script to reproduce Figure 1 and S1 of the shell method report
"""
import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
from lib.utils import extraction_pos_sonata
from lib.methods.probability import exponential_prob
from lib.methods.shell_method import _bin_positions, shell_average_probability
from lib.vizualisation import draw_grid
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
import h5py
import pandas as pd
import numpy as np

#Parameters of the shell method for the excitatory-to-inhibitory (Exc-to-Inh) connection type.
#See repo_shell/data/network_info/within_v1_layers.json for detailed information on all connection types within V1 layers.
X = 50.0                
Y = 100.0                
SIGMA=100
peak_p=0.6148
PROB_CUTOFF = 1e-2 #1e-4 for Figure S1
F=lambda d: exponential_prob(d, [SIGMA,peak_p])
factor=0.2

#Extract the positions of excitatory and inhibitory populations in layer 2/3 of V1
csv=str(ROOT_DIR)+f"/data/nodes/smart_v1_left_{factor}_node_types.csv"
h5=str(ROOT_DIR)+f"/data/nodes/smart_v1_left_{factor}_nodes.h5"
    
source_pos,target_pos,_,_=extraction_pos_sonata(csv,h5,"l23_exc","l23_in")

# Create the grid and assign neurons to spatial bins
combined_min = np.minimum(source_pos.min(axis=0), target_pos.min(axis=0))
src_bins, origin = _bin_positions(source_pos, X, origin=combined_min)
tgt_bins, _ = _bin_positions(target_pos, X, origin=combined_min)

## Select a source bin containing at least 3 neurons and located closest to the center of both populations.
center = lambda key: origin + (np.array(key) + 0.5) * X 
cands = [k for k, v in src_bins.items() if len(v) >= 3] 
target_pt=0.5*(np.minimum(source_pos.min(0), target_pos.min(0))+np.maximum(source_pos.max(0),target_pos.max(0)))
b_s = min(cands, key=lambda k: np.linalg.norm(center(k) - target_pt))
c_s = center(b_s) #bin source choisi

## Create the grid and assign neurons to spatial bins
n_shells_probe = 4096
samples_per_shell=64
probe_table = shell_average_probability(exponential_prob,[SIGMA, peak_p], Y, n_shells_probe,samples_per_shell)
above = np.nonzero(probe_table >= PROB_CUTOFF)[0]
n_shells = int(above.max()) + 1
table = probe_table[:n_shells]

#Define the plotting window. Here, the spatial window centered around the central source bin allows all shells retained according to the probability cutoff to be visualized.
half=(n_shells +0.5)*Y
win_lo,win_hi=c_s- half, c_s+half 
i0,j0=np.maximum(np.floor((win_lo-origin)/X).astype(int),0) 
i1,j1=np.floor((win_hi-origin)/X).astype(int)

# Identify the target bins potentially connected to the central source bin,based on the probability cutoff and the number of retained shells.
cell_k={}
for i in range(i0,i1+1):
    for j in range(j0,j1+1):
        k=int(np.linalg.norm(center((i,j))-c_s)//Y)
        cell_k[(i,j)]= k if (k<n_shells and table[k]>=PROB_CUTOFF) else -1

#Keep only the selected target neurons that are within the plotted window
in_win=lambda p: np.all((p>=win_lo) & (p<= win_hi), axis=1)
tgt_w=target_pos[in_win(target_pos)]

#Coordinates bin source neurons
s_in = source_pos[np.array(src_bins[b_s])]

#Define the color scheme for the shells
cmap_full = plt.get_cmap("plasma_r")
shell_colors = [cmap_full(0.08 + 0.84 * k / max(n_shells - 1, 1)) for k in range(n_shells)]

#plot the grid, shells, neurons, and the bin source
fig0, ax0 = plt.subplots(figsize=(9, 9))
fig0.subplots_adjust(left=0.15, right=0.82, bottom=0.25)
draw_grid(ax0, (win_lo[0], win_hi[0]), (win_lo[1],win_hi[1]), cell_k,origin,X,Y,shell_colors,b_s,n_shells,c_s,tgt_w,s_in,ms=3)
# colourbar by distance
norm = BoundaryNorm(np.arange(-0.5, n_shells + 0.5), n_shells)
sm_ = ScalarMappable(norm=norm, cmap=ListedColormap(shell_colors))
cb = fig0.colorbar(sm_, ax=ax0, fraction=0.04, pad=0.03, ticks=range(n_shells))
cb.ax.set_yticklabels([f"shell {k}: {k * Y:g}–{(k + 1) * Y:g} µm" for k in range(n_shells)], fontsize=7)
ax0.legend(
    handles=[
        Line2D([], [], marker="*", color="w", markerfacecolor="red",
               markeredgecolor="k", ms=13,
               label="source neurons of the chosen bin"),
        Line2D([], [], marker="o", color="w", markerfacecolor="#bbbbbb",
               markeredgecolor="k", ms=6, label="target neurons"),
        Line2D([], [], color="red", lw=2, label="chosen source bin B_S"),
        Line2D([], [], color="k", ls="--", lw=0.8,
               label="shell boundaries"),
        Rectangle((0, 0), 1, 1, facecolor="#e6e6e6",label="beyond cutoff (ignored)")],loc="upper center",bbox_to_anchor=(0.5, -0.15),ncol=2,fontsize=8,framealpha=0.9)

#plot the zoom-in on the two first shells 
fig1, ax1 = plt.subplots(figsize=(8, 8))
r = 2.2 * Y
draw_grid(ax1, (c_s[0] - r, c_s[0] + r), (c_s[1] - r, c_s[1] + r), cell_k,origin,X,Y,shell_colors,b_s,n_shells,c_s,tgt_w,s_in,ms=14)
for k in range(min(n_shells, 3)):
    ax1.annotate(f"shell {k}", (c_s[0] + (k + 0.5) * Y * 0.707, c_s[1] + (k + 0.5) * Y * 0.707),
                 fontsize=8, ha="center", bbox=dict(boxstyle="round,pad=0.15", fc="w", alpha=0.8), zorder=8)

#plot the probabilities
fig2, ax2 = plt.subplots(figsize=(9, 5))
dd = np.linspace(0, n_shells * Y * 1.15, 400)
ax2.plot(dd, F(dd), "k:", label="F(d)")
for k in range(n_shells):
    ax2.bar(k * Y + Y / 2, table[k], width=Y * 0.96, color=shell_colors[k], edgecolor="k", lw=0.5)
ax2.axhline(PROB_CUTOFF, color="gray", ls="--", lw=0.8, label=f"prob_cutoff = {PROB_CUTOFF:g}")
ax2.set_xlabel("distance from the source-bin centre (µm)")
ax2.set_ylabel("shell-averaged probability")

"""
fig0.savefig(ROOT_DIR / "outputs" / "figures"/"figure_1" / f"Cortical_plane_bins_{X:g}X_shell_{Y:g}Y_FigS1.png",dpi=300, bbox_inches="tight")
fig1.savefig(ROOT_DIR / "outputs" / "figures"/"figure_1" / f"Zoom_cortical_plane_bins_{X:g}X_shell_{Y:g}Y_FigS1.png",dpi=300, bbox_inches="tight")
fig2.savefig(ROOT_DIR / "outputs" / "figures"/"figure_1" / f"shell_averaged_probability_shell_{Y:g}Y_FigS1.png",dpi=300, bbox_inches="tight")
"""
plt.show()



