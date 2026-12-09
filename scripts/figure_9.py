"""
This script reproduces Figure 9 from the Shell Method Report
"""
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

def plot_shell0(ax,X=100,n_cases_x=5,n_cases_y=5,Y=100,bin_source_x=2,bin_source_y=2,resolution=300,tolerance=1e-6):

    center_source_x = (bin_source_x + 0.5) * X
    center_source_y = (bin_source_y + 0.5) * X

    surface_bin = X**2
    surface_cercle = np.pi * Y**2

    erreur_shell0 = 0.0
    erreur_shell1 = 0.0
    surface_shell0_estimee = 0.0

    for i in range(n_cases_x + 1):
        ax.axvline(i * X, color="gray", linewidth=0.8)

    for j in range(n_cases_y + 1):
        ax.axhline(j * X, color="gray", linewidth=0.8)

    circle = Circle((center_source_x, center_source_y),Y,fill=False,edgecolor="black",linewidth=2,label="Circle")
    ax.add_patch(circle)

    for i in range(n_cases_x):
        for j in range(n_cases_y):

            bin_x = (i + 0.5) * X
            bin_y = (j + 0.5) * X

            d = np.sqrt((bin_x - center_source_x)**2+ (bin_y - center_source_y)**2)
            
            # Classification du bin
            if i == bin_source_x and j == bin_source_y:
                shell = 0
            else:
                shell = int(d // Y)

            x_samples = (i + (np.arange(resolution) + 0.5) / resolution) * X

            y_samples = (j + (np.arange(resolution) + 0.5) / resolution) * X

            XX, YY = np.meshgrid(x_samples, y_samples)

            distances = np.sqrt((XX - center_source_x)**2+ (YY - center_source_y)**2)

            inside = distances <= Y

            percentage_inside = np.mean(inside) * 100
            percentage_outside = 100 - percentage_inside

            surface_interieur = (percentage_inside / 100 * surface_bin)

            surface_exterieur = (percentage_outside / 100 * surface_bin)

            crossed = 0 < percentage_inside < 100
            
            on_circle = abs(d - Y) < tolerance

            if shell == 0:

                surface_shell0_estimee += surface_interieur
                erreur_shell0 += surface_exterieur

            elif shell == 1:

                erreur_shell1 += surface_interieur

            if crossed:

                ax.text(bin_x,bin_y - 8,f"IN: {percentage_inside:.1f}%",ha="center",va="center",fontsize=8,color="blue")

                ax.text(bin_x,bin_y + 2,f"OUT: {percentage_outside:.1f}%",ha="center",va="center",fontsize=8,color="green")

                ax.text(bin_x,bin_y + 17,f"Shell {shell}",ha="center",va="center",fontsize=8,color="purple",fontweight="bold")

            elif shell == 0:

                ax.text(bin_x,bin_y,"Shell 0",ha="center",va="center",fontsize=8,color="purple",fontweight="bold")

            if on_circle:

                ax.scatter(bin_x,bin_y,color="red",s=40,zorder=7)


    erreur_totale = erreur_shell0 + erreur_shell1

    erreur_shell0_pct = erreur_shell0 / surface_cercle * 100
    erreur_shell1_pct = erreur_shell1 / surface_cercle * 100
    erreur_totale_pct = erreur_totale / surface_cercle * 100

    print(f"Excess surface counted in Shell 0:{erreur_shell0_pct:.2f}%")

    print(f"Missing surface in Shell 0:{erreur_shell1_pct:.2f}%")

    print(f"Total classification error:{erreur_totale_pct:.2f}%")

    ax.set_xlim(0, n_cases_x * X)
    ax.set_ylim(0, n_cases_y * X)

    ax.set_aspect("equal")
    ax.set_xlabel("µm",fontsize=15)
    ax.set_ylabel("µm",fontsize=15)
    ax.grid(False)


def plot_all_shells(ax,X=100,n_cases_x=15,n_cases_y=15,Y=100,resolution=300,tolerance=1e-6,n_shells_to_display=5):

    case_x = n_cases_x // 2
    case_y = n_cases_y // 2

    center_x = (case_x + 0.5) * X
    center_y = (case_y + 0.5) * X

    surface_bin = X**2
    surface_cercle = np.pi * Y**2

    erreur_shell0 = 0.0
    erreur_shell1 = 0.0
    surface_shell0_estimee = 0.0

    red_points = []

    shell_color = "purple"

    for i in range(n_cases_x):
        for j in range(n_cases_y):

            bin_center_x = (i + 0.5) * X
            bin_center_y = (j + 0.5) * X

            d = np.sqrt((bin_center_x - center_x)**2+ (bin_center_y - center_y)**2)

            shell = int(d // Y)

            if i == case_x and j == case_y:
                shell = 0

            x_samples = (i + (np.arange(resolution) + 0.5) / resolution) * X

            y_samples = (j + (np.arange(resolution) + 0.5) / resolution) * X

            XX, YY = np.meshgrid(x_samples, y_samples)

            distances = np.sqrt((XX - center_x)**2+ (YY - center_y)**2)

            inside = distances <= Y

            percentage_inside = np.mean(inside) * 100
            percentage_outside = 100 - percentage_inside

            surface_interieur = (percentage_inside / 100) * surface_bin

            surface_exterieur = (percentage_outside / 100) * surface_bin

            if shell == 0:

                surface_shell0_estimee += surface_interieur
                erreur_shell0 += surface_exterieur

            elif shell >= 1:

                erreur_shell1 += surface_interieur


            for n in range(1, n_shells_to_display + 1):

                boundary_radius = n * Y

                if abs(d - boundary_radius) < tolerance:

                    red_points.append((bin_center_x, bin_center_y))

                    break


            crossed = 0 < percentage_inside < 100

            ax.add_patch(Rectangle((i * X, j * X),X,X,facecolor="white",alpha=0.5,edgecolor="black"))


    for n in range(1, n_shells_to_display + 1):

        shell_radius = n * Y

        circle = Circle((center_x, center_y),shell_radius,fill=False,edgecolor=shell_color,linewidth=1.8,linestyle="--",label=f"Shell boundary {n-1}/{n}: {shell_radius} µm")

        ax.add_patch(circle)


    if red_points:

        red_x, red_y = zip(*red_points)

        ax.scatter(red_x,red_y,color="red",s=35,zorder=10,label="Bin center on shell boundary")


    ax.scatter(center_x,center_y,color="black",marker="x",s=70,label="Circle center")

    erreur_totale = erreur_shell0 + erreur_shell1

    erreur_shell0_pct = erreur_shell0 / surface_cercle * 100
    erreur_shell1_pct = erreur_shell1 / surface_cercle * 100
    erreur_totale_pct = erreur_totale / surface_cercle * 100

 
    ax.set_xlim(0, n_cases_x * X)
    ax.set_ylim(0, n_cases_y * X)

    ax.set_aspect("equal")
    ax.set_xlabel("µm",fontsize=15)
    ax.set_ylabel("µm",fontsize=15)
    ax.grid(False)


X = 100
Y = 100#150

RESOLUTION = 300
TOLERANCE = 1e-6

# Paramètres du cutoff
SIGMA = 100
PROB_CUTOFF = 1e-6
PEAK = 0.6148

CUTOFF_R = SIGMA * np.sqrt(-2 * np.log(PROB_CUTOFF / PEAK))

# Nombre de frontières de shells à afficher
N_SHELLS_TO_DISPLAY = int(np.floor(CUTOFF_R / Y))
DISPLAY_RADIUS = N_SHELLS_TO_DISPLAY * Y

fig, ax = plt.subplots(1, 2, figsize=(20, 10))

# Premier subplot : Shell 0
plot_shell0(ax[0],X=X,n_cases_x=5,n_cases_y=5,Y=Y,bin_source_x=2,bin_source_y=2,resolution=RESOLUTION)

# Deuxième subplot : tous les shells
plot_all_shells(ax[1],X=X,n_cases_x=15,n_cases_y=15,Y=Y,resolution=RESOLUTION,n_shells_to_display=N_SHELLS_TO_DISPLAY)

#fig.savefig(str(ROOT_DIR)+"/outputs/figures/figure_9/boundary_effect_Figure9_right.png",dpi=300, bbox_inches="tight")

plt.show()
