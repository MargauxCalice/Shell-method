"""
Simulates the networks stored in SONATA format for the different methods used in Figure 13 of the report.
"""
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import pandas as pd 
import numpy as np
from lib.methods.shell_method import ShellMethodConnector
from lib.utils import node_interval, set_method, extraction_pos_sonata, save_conn,sim, raster_and_rate, syn_weights, modif_config_file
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


output_path_bf=str(ROOT_DIR)+f"/outputs/connections/brute_force/L23_V1/bmtk"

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

csv_path_brute_force = {
    "EE": Path(str(ROOT_DIR)+f"/outputs/connections/brute_force/L23_V1/exc_to_exc/factor_{factor}/connections/connections.csv"),
    "EI": Path(str(ROOT_DIR)+f"/outputs/connections/brute_force/L23_V1/exc_to_in/factor_{factor}/connections/connections.csv"),
    "IE": Path(str(ROOT_DIR)+f"/outputs/connections/brute_force/L23_V1/in_to_exc/factor_{factor}/connections/connections.csv"),
    "II": Path(str(ROOT_DIR)+f"/outputs/connections/brute_force/L23_V1/in_to_in/factor_{factor}/connections/connections.csv")
}



methods = {
    "brute_force": {
        "csv_paths": csv_path_brute_force,
        "output_path": output_path_bf,
        "config_file": str(ROOT_DIR) + "/config_files/config.brute_force.json",
        "output_dir": "$BASE_DIR/outputs/simulations/brute_force/L23_V1",
        "path_edges": str(ROOT_DIR)+f"/outputs/connections/brute_force/L23_V1/bmtk",
        "spikes_file": str(ROOT_DIR) + "/outputs/simulations/brute_force/L23_V1/spikes_brute_force.h5",
        "title": "Brute force method",
        "fig_name":"brute_force"
    }
}

cutoff=1e-6
X=100
Y_values=[50,100,150]

for Y in Y_values:

    methods[f"shell_Y{Y}"] = {
        "config_file": str(ROOT_DIR) + "/config_files/config.shell.json",
        "output_dir": f"$BASE_DIR/outputs/simulations/shell/L23_V1/{cutoff}/X{X}/Y{Y}",
        "path_edges": str(ROOT_DIR)+f"/outputs/connections/shell/L23_V1/bmtk/{cutoff}/X{X}/Y{Y}",
        "spikes_file": str(ROOT_DIR) + f"/outputs/simulations/shell/L23_V1/{cutoff}/X{X}/Y{Y}/spikes_shell.h5",
        "title": f"Shell method: X={X} and Y={Y}",
        "fig_name":f"shell_X{X}_Y{Y}"
    }
    
    csv_path_shell_XY={
    "EE": Path(str(ROOT_DIR)+f"/outputs/connections/shell/L23_V1/exc_to_exc/factor_{factor}/X{X}/cutoff_{cutoff}/connections/Y{Y}_connections.csv"),
    "EI": Path(str(ROOT_DIR)+f"/outputs/connections/shell/L23_V1/exc_to_in/factor_{factor}/X{X}/cutoff_{cutoff}/connections/Y{Y}_connections.csv"),
    "IE": Path(str(ROOT_DIR)+f"/outputs/connections/shell/L23_V1/in_to_exc/factor_{factor}/X{X}/cutoff_{cutoff}/connections/Y{Y}_connections.csv"),
    "II": Path(str(ROOT_DIR)+f"/outputs/connections/shell/L23_V1/in_to_in/factor_{factor}/X{X}/cutoff_{cutoff}/connections/Y{Y}_connections.csv")}


w_ee, w_ei, w_ie, w_ii = 25, 50, -100, -100

for method_name, params in methods.items():

    print(f"{method_name.upper()}")


    if method_name == "brute_force":
        edge_csv = output_path_bf + f"/{net_name}_{net_name}_edge_types.csv"

    else:
        Y = int(method_name.split("Y")[-1])

        edge_csv = (
            str(ROOT_DIR)+f"/outputs/connections/shell/L23_V1/bmtk/{cutoff}/X{X}/Y{Y}"
            f"/{net_name}_{net_name}_edge_types.csv")
    
    #set the connection weights
    syn_weights(edge_csv,w_ee,w_ei,w_ie,w_ii)

    config_file = params["config_file"]

    modif_config_file(config_file,params["output_dir"],net_name,params["path_edges"])

    #Simulation NEST
    print("Running simulation...")
    sim(config_file)

    #extract spikes
    with h5py.File(params["spikes_file"], "r") as h5:

        tmps = list(h5["spikes"][net_name]["timestamps"][()])
        node_ids = list(h5["spikes"][net_name]["node_ids"][()])

    raster_and_rate(
        tmps,
        node_ids,
        t_stop=1000.0,
        groups={"exc": (interv_source[0], interv_source[1]),"in": (interv_target[0], interv_target[1])},t_start=0.0,title=params["title"],save=False,fig_name=params["fig_name"])

    plt.show()

