import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
from lib.nodes_builder.nodes_in_nrrd import add_nodes_V1_in_nrrd

"""
Generates the 3D positions of the excitatory and inhibitory neuron populations in V1 (excluding layer 1) using a JSON file containing cell densities derived from the Blue Brain Cell Atlas and NRRD files representing anatomically realistic 3D volumes of the different V1 layers.

The factor parameter controls the neuronal density scaling:
-factor = 1.0: preserves the original cell density (100%).
-factor = 0.5: reduces the cell density to 50% of its original value.
"""

dict_path=ROOT_DIR/"data"/"network_info"/"dict_smart_v1_nodes_ex_in.json"
factor=0.2
z_limit=5000 
path_nrrd_folder=str(ROOT_DIR/"data"/"nrrd_files")+"/"
net=add_nodes_V1_in_nrrd (dict_path,factor,"left",z_limit,"smart_v1",path_nrrd_folder)
output_path=ROOT_DIR/"data"/"nodes"
net.build()
net.save_nodes(output_dir=output_path)

