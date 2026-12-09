from matplotlib.patches import Rectangle, Circle
import numpy as np

def draw_grid(ax, xlim, ylim, cell_k,origin,X,Y,shell_colors,b_s,n_shells,c_s,tgt_w,s_in,show_neurons=True, ms=3):
    """
    Visualizes the gridding of neurons into bins of size X, together with the n_shells radial shells of width Y, centered on a given source bin.
    
    Args:
        ax (matplotlib.axes.Axes): Matplotlib axes on which to draw the grid.
        xlim (tuple): Minimum and maximum x-coordinates defining the plotting window (in microns).
        ylim (tuple): Minimum and maximum y-coordinates defining the plotting window (in microns).  
        cell_k (dict): Dictionary mapping target-bin coordinates (tuples of bin indices) to their corresponding shell indices (integers). 
        origin (numpy.ndarray): contains the (x, y) coordinates of the grid origin (in microns).
        X: grid bin size used to bin both populations (in microns).
        Y: Shell width used to group distances between source and target bin centers (in microns).
        shell_colors (list): List of RGBA color tuples, with one color assigned to each shell. Its length must equal `n_shells`.
        b_s (tuple): Indices of the source bin around which the shells are plotted.
        n_shells (int): Number of shells to plot. Also determines which target bins are included in the visualization based on their shell indices.
        cc_s (numpy.ndarray): Array containing the (x, y) coordinates of the source-bin center (in microns)
        tgt_w (numpy.ndarray): Array containing the coordinates of the target neurons to be plotted. Neurons outside the plotting window are excluded. Only used if `show_neurons=True`.
        s_in (numpy.ndarray): Array of shape (N, 2) containing the (x, y) positions of neurons belonging to the source bin b_s.
        show_neurons (bool): If True, plots the target neurons and the source neurons belonging to the selected source bin. If False, only the grid and shells are plotted. Defaults to True.
        ms (float): Marker size used to plot neurons. Only used if `show_neurons=True`.
    """
    #plot bin target s'il est dans la window des shell gardés
    for (i,j), k in cell_k.items(): 
        x0,y0=origin[0]+i*X,origin[1]+j*X 
        if x0 > xlim[1] or y0 > ylim[1] or x0 + X < xlim[0] or y0 + X < ylim[0]:
            continue
        col = shell_colors[k] if k >= 0 else "#e6e6e6"
        ax.add_patch(Rectangle((x0, y0), X, X, facecolor=col, edgecolor="white",
                                   lw=0.6, alpha=0.75 if k >= 0 else 0.6))
    # plot source bin central
    ax.add_patch(Rectangle(origin + np.array(b_s) * X, X, X, fill=False, edgecolor="red", lw=2.2, zorder=5))
    
    #plot les shell boundaries
    for k in range(1, n_shells + 1):
        ax.add_patch(Circle(c_s, k * Y, fill=False, ls="--", lw=0.8, edgecolor="k", alpha=0.55, zorder=4))
    
    #plot neurons outside les shells (gris) à l'intérieur des shells (noirs), dans le bin central (étoiles rouges) et le centre du bin source central par une croix rouge
    if show_neurons:
        kk = np.array([cell_k.get(tuple(((p - origin) // X).astype(int)),-1) for p in tgt_w])
        ax.scatter(tgt_w[kk < 0, 0], tgt_w[kk < 0, 1], s=ms, c="#9a9a9a", zorder=3)
        for k in range(n_shells):
            m = kk == k
            ax.scatter(tgt_w[m, 0], tgt_w[m, 1], s=ms, color=shell_colors[k], edgecolor="k", lw=0.25, zorder=3)
        ax.scatter(s_in[:, 0], s_in[:, 1], s=ms * 7, marker="*", c="red", edgecolor="k", lw=0.5, zorder=6)
    ax.plot(*c_s, "r+", ms=12, mew=2, zorder=7)
    
    ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal")
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
