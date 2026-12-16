"""
Simulates the networks stored in SONATA format for the different methods with a central pulse input
"""
import sys
from pathlib import Path
import os
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import pandas as pd 
import numpy as np
from lib.methods.shell_method import ShellMethodConnector
from lib.utils import node_interval, set_method, extraction_pos_sonata, save_conn,sim, raster_and_rate, syn_weights, modif_config_file, plot_multiple_raster_and_rate
import functools
from lib.methods.probability import gaussian_prob
import time
import matplotlib.pyplot as plt
#from bmtk.builder.networks import NetworkBuilder
from bmtk.builder.auxi.node_params import positions_columnar
import json
import h5py

def edge_func(source,target,connections_set):
    return int((source.node_id,target.node_id) in connections_set)


output_path_bf=str(ROOT_DIR)+f"/outputs/connections/brute_force/L23_V1/bmtk/bis/seed_0"

pop1="l23_exc"
pop2="l23_in"
factor=0.025
net_name=f"smart_v1_left_{str(factor)}"

csv=str(ROOT_DIR)+f"/data/nodes/smart_v1_left_{factor}_node_types.csv"
h5=str(ROOT_DIR)+f"/data/nodes/smart_v1_left_{factor}_nodes.h5"


sp,tp,interv_source,interv_target=extraction_pos_sonata(csv,h5,pop1,pop2)

populations = {
    "pop1": pop1,
    "pop2": pop2
}





methods = {
    "brute_force": {

        "output_path": output_path_bf,
        "config_file": str(ROOT_DIR) + "/config_files/config.bf_central_pulse.json",
        "output_dir": "$BASE_DIR/outputs/simulations/brute_force/L23_V1/central_pulse",
        "path_edges": str(ROOT_DIR)+f"/outputs/connections/brute_force/L23_V1/bmtk/bis/seed_0",
        "spikes_file": str(ROOT_DIR) + "/outputs/simulations/brute_force/L23_V1/central_pulse/spikes_brute_force.h5",
        "title": "Brute force method",
        "fig_name":"brute_force_central_pulse"
    }
}

cutoff=1e-6
X=100
Y_values=[50,100,150]#,150]
coeffs=[1,1,1]#,500] # X=50 (coeff 1 for w_c : 1.321) or coeff 0.95 and w_c: 1.38 ; X100 coeff 1 for w_c=1.38; X=150 coeff=1 for w=1.323
w_c=[1.321,1.38,1.323]#,20000]  1.323
for j,Y in enumerate(Y_values):

    methods[f"shell_Y{Y}"] = {
        "config_file": str(ROOT_DIR) + "/config_files/config.shell_central_pulse.json",
        "output_dir": f"$BASE_DIR/outputs/simulations/shell/L23_V1/{cutoff}/X{X}/Y{Y}/central_pulse",
        "path_edges": str(ROOT_DIR)+f"/outputs/connections/shell/L23_V1/bmtk/{cutoff}/X{X}/Y{Y}/bis/seed_0",
        "spikes_file": str(ROOT_DIR) + f"/outputs/simulations/shell/L23_V1/{cutoff}/X{X}/Y{Y}/central_pulse/spikes_shell.h5",
        "title": f"Shell method: X={X} and Y={Y}",
        "fig_name":f"shell_X{X}_Y{Y}_central_pulse",
        "amp_coeff":coeffs[j],
        "weight_coeff":w_c[j]
    }
    os.makedirs(str(ROOT_DIR) + f"/outputs/simulations/shell/L23_V1/{cutoff}/X{X}/Y{Y}/central_pulse", exist_ok=True)


# Store spike data for all methods
spikes_data = {}

for method_name, params in methods.items():

    print(f"\n{method_name.upper()}")

    if method_name == "brute_force":

        edge_csv = output_path_bf + f"/{net_name}_{net_name}_edge_types.csv"

        w_ee, w_ei, w_ie, w_ii = 295, 100, -30, -10
        input_amp = 500

    else:

        Y = int(method_name.split("Y")[-1])

        amp_coeff = params["amp_coeff"]
        weight_coeff = params["weight_coeff"]

        edge_csv = (
            str(ROOT_DIR)
            + f"/outputs/connections/shell/L23_V1/bmtk/{cutoff}/X{X}/Y{Y}/bis/seed_0"
            + f"/{net_name}_{net_name}_edge_types.csv"
        )

        w_ee, w_ei, w_ie, w_ii = (
            295 * weight_coeff,
            100 * weight_coeff,
            -30 * weight_coeff,
            -10 * weight_coeff
        )

        input_amp = 500 * amp_coeff

    # Set synaptic weights
    syn_weights(edge_csv, w_ee, w_ei, w_ie, w_ii)

    # Modify configuration file
    config_file = params["config_file"]

    modif_config_file(
        config_file,
        params["output_dir"],
        net_name,
        params["path_edges"],
        input_amp
    )

    # Run NEST simulation
    print("Running simulation...")
    sim(config_file)

    # Extract spikes
    with h5py.File(params["spikes_file"], "r") as h5:

        tmps = h5["spikes"][net_name]["timestamps"][()]
        node_ids = h5["spikes"][net_name]["node_ids"][()]

    spikes_data[method_name] = {
        "timestamps": np.asarray(tmps),
        "node_ids": np.asarray(node_ids),
        "title": params["title"]
    }


n_methods = len(methods)

fig, axes = plt.subplots(
    n_methods,
    2,
    figsize=(15, 3.5 * n_methods),
    sharex=True
)

if n_methods == 1:
    axes = axes.reshape(1, 2)

groups = {
    "exc": (interv_source[0], interv_source[1]),
    "in": (interv_target[0], interv_target[1])
}

for i, (method_name, params) in enumerate(methods.items()):

    data = spikes_data[method_name]

    ax_raster = axes[i, 0]
    ax_rate = axes[i, 1]

    plot_multiple_raster_and_rate(
        ax_raster=ax_raster,
        ax_rate=ax_rate,
        timestamps=data["timestamps"],
        node_ids=data["node_ids"],
        t_stop=1000.0,
        t_start=0.0,
        groups=groups,
        bin_ms=10.0,
        smooth_bins=1,
        title=data["title"]
    )

# X labels only on the bottom row
axes[-1, 0].set_xlabel("Time (ms)", fontsize=13)
axes[-1, 1].set_xlabel("Time (ms)", fontsize=13)

for ax in axes.flat:
    ax.tick_params(axis="both", labelsize=10)

fig.tight_layout()

#fig.savefig(str(ROOT_DIR)+f"/outputs/figures/central_pulse/central_pulse_factor_{factor}.png")

plt.show()


