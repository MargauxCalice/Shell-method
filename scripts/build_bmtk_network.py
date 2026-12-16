"""
Builds the network in a SONATA file compatible with BMTK.
Constructs the network for the brute-force method and the different shell configurations.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import pandas as pd 
import numpy as np
from lib.utils import extraction_pos_sonata,build_bmtk_network, edge_func
import json
import h5py

   
factor=0.05
pop1="l23_exc"
pop2="l23_in"
X=100
Y=150 #100, 150
cutoff=1e-06
net_name=f"smart_v1_left_{str(factor)}"

csv=str(ROOT_DIR)+f"/data/nodes/smart_v1_left_{factor}_node_types.csv"
h5=str(ROOT_DIR)+f"/data/nodes/smart_v1_left_{factor}_nodes.h5"


sp,tp,interv_source,interv_target=extraction_pos_sonata(csv,h5,pop1,pop2)

print(interv_source)

populations = {
    "pop1": pop1,
    "pop2": pop2
}

with open(str(ROOT_DIR)+"/data/network_info/L23_V1_conn_types.json", "r") as f:
    connection_types = json.load(f)


csv_path_brute_force = {
    "EE": Path(str(ROOT_DIR)+f"/outputs/connections/brute_force/L23_V1/exc_to_exc/factor_{factor}/connections/connections.csv"),
    "EI": Path(str(ROOT_DIR)+f"/outputs/connections/brute_force/L23_V1/exc_to_in/factor_{factor}/connections/connections.csv"),
    "IE": Path(str(ROOT_DIR)+f"/outputs/connections/brute_force/L23_V1/in_to_exc/factor_{factor}/connections/connections.csv"),
    "II": Path(str(ROOT_DIR)+f"/outputs/connections/brute_force/L23_V1/in_to_in/factor_{factor}/connections/connections.csv")
}

csv_path_shell_XY={
    "EE": Path(str(ROOT_DIR)+f"/outputs/connections/shell/L23_V1/exc_to_exc/factor_{factor}/X{X}/cutoff_{cutoff}/connections/Y{Y}_connections.csv"),
    "EI": Path(str(ROOT_DIR)+f"/outputs/connections/shell/L23_V1/exc_to_in/factor_{factor}/X{X}/cutoff_{cutoff}/connections/Y{Y}_connections.csv"),
    "IE": Path(str(ROOT_DIR)+f"/outputs/connections/shell/L23_V1/in_to_exc/factor_{factor}/X{X}/cutoff_{cutoff}/connections/Y{Y}_connections.csv"),
    "II": Path(str(ROOT_DIR)+f"/outputs/connections/shell/L23_V1/in_to_in/factor_{factor}/X{X}/cutoff_{cutoff}/connections/Y{Y}_connections.csv")
}

output_path_shell=str(ROOT_DIR)+f"/outputs/connections/shell/L23_V1/bmtk/{cutoff}/X{X}/Y{Y}/bis"
output_path_bf=str(ROOT_DIR)+"/outputs/connections/brute_force/L23_V1/bmtk/bis"

 
#build_bmtk_network(net_name,connection_types,csv_path_shell_XY,output_path_shell,h5,csv,populations,edge_func,interv_source,interv_target) #shell method
#build_bmtk_network(net_name,connection_types,csv_path_brute_force,output_path_bf,h5,csv,populations,edge_func,interv_source,interv_target) #brute force

