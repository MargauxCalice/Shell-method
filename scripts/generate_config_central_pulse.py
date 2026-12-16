import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lib.utils import extraction_pos_sonata
from lib.methods.probability import exponential_prob
from lib.methods.shell_method import _bin_positions, shell_average_probability
import json
import random
import copy

def update_json(json_file, output_file, node_ids, delays):

    with open(json_file, "r") as f:
        config = json.load(f)

    inputs = config["inputs"]
    original = inputs.get("current_clamp")

    if original is None:
        raise ValueError(f"No current_clamp entry found in {json_file}")

    new_inputs = {}

    for i, (node_id, delay) in enumerate(zip(node_ids, delays)):

        clamp = copy.deepcopy(original)

        clamp["node_set"]["node_id"] = [int(node_id)]
        clamp["delay"] = delay

        input_name = f"current_clamp_{i}"
        new_inputs[input_name] = clamp

    # Remove previous current_clamp entries
    for key in list(inputs.keys()):
        if key == "current_clamp" or key.startswith("current_clamp_"):
            del inputs[key]

    inputs.update(new_inputs)

    with open(output_file, "w") as f:
        json.dump(config, f, indent=4)

    print(f"{output_file}: {len(node_ids)} inputs created.")

#Parameters of the shell method for the excitatory-to-inhibitory (Exc-to-Inh) connection type.
#See repo_shell/data/network_info/within_v1_layers.json for detailed information on all connection types within V1 layers.
X = 50.0                
Y = 100.0                
SIGMA=100
peak_p=0.6148
PROB_CUTOFF = 1e-06 #1e-4 for Figure S1
F=lambda d: exponential_prob(d, [SIGMA,peak_p])
factor=0.025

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

node_ids=src_bins[b_s]




# Files
json_shell_file = str(ROOT_DIR)+"/config_files/config.template_shell_central_pulse.json"
output_shell_file = str(ROOT_DIR)+"/config_files/config.shell_central_pulse.json"

json_bf_file=str(ROOT_DIR)+"/config_files/config.template_bf_central_pulse.json"
output_bf_file=str(ROOT_DIR)+"/config_files/config.bf_central_pulse.json"

json_files = [json_shell_file,json_bf_file]
output_files=[output_shell_file,output_bf_file]


# Delay variation (ms)
delay_variation = 5

# Generate delays only once
base_delay = 100.0  # Original delay
delays = [base_delay + delay_variation + random.randint(-delay_variation, delay_variation) for _ in node_ids ]


# Update both JSON files using the same delays
for json_file, output_file in zip(json_files, output_files):
    update_json(json_file, output_file, node_ids, delays)



