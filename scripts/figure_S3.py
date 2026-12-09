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


factors = ["0.025","0.1","0.2","0.4","0.6","0.8"]


data = []
cv_results = []

for factor in factors:

    file_path = Path(str(ROOT_DIR)+f"/outputs/connections/brute_force/L23_V1/exc_to_in/metrics/generation_metrics_factor_{factor}.csv")

    if not file_path.exists():
        print(f"Missing file: {file_path}")
        continue

    df = pd.read_csv(file_path)
    df = df.dropna(subset=["execution_time"])

    if df.empty:
        continue

    data.append(df["execution_time"].values)
    n_neurons = df["n_neurons"].mean()

    mean_time = df["execution_time"].mean()
    std_time = df["execution_time"].std(ddof=1)

    # Coefficient of variation
    if mean_time != 0 and np.isfinite(std_time):
        cv = (std_time / mean_time) * 100
    else:
        cv = np.nan

    cv_results.append({
        "factor": factor,
        "n_neurons": n_neurons,
        "mean_execution_time": mean_time,
        "std_execution_time": std_time,
        "CV (%)": cv,
        "n_seeds": len(df)
    })


df_cv = pd.DataFrame(cv_results)
print("\nExecution time statistics:")
print(df_cv.to_string(index=False))

n_plots = len(data)

n_cols = 3
n_rows = int(np.ceil(n_plots / n_cols))

fig, axes = plt.subplots(n_rows, n_cols)

axes = np.array(axes).flatten()

for i, (values, row) in enumerate(zip(data, cv_results)):

    ax = axes[i]

    ax.boxplot(values,widths=0.5,patch_artist=True,showfliers=False)
    jitter = np.random.uniform(-0.08, 0.08, size=len(values))

    ax.scatter(1 + jitter,values,alpha=0.7,s=35,color="black",zorder=3)

    n_neurons = int(round(row["n_neurons"]))
    
    ax.set_title(f"N = {n_neurons:,}".replace(",", " "))
    if i in [0,3]:
        ax.set_ylabel("Execution time (s)")
    ax.set_xticks([])
    ax.grid(axis="y", alpha=0.3)

for j in range(n_plots, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.savefig(str(ROOT_DIR)+f"/outputs/figures/figure_S3/seed_variation_bf_figS3.png",dpi=300,bbox_inches="tight")
plt.show()


