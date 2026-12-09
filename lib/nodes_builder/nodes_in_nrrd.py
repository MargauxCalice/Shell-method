from bmtk.builder.auxi.node_params import positions_columnar,CellLocations
import pandas as pd
from bmtk.builder.networks import NetworkBuilder
import plotly.express as px
import math
import numpy as np
import json
import h5py
import matplotlib.pyplot as plt 
import warnings
# Ignore warnings related to NumPy deprecation
warnings.filterwarnings("ignore", category=np.VisibleDeprecationWarning)
#from numpy.exceptions import VisibleDeprecationWarning
#warnings.filterwarnings("ignore", category=VisibleDeprecationWarning)


def node_interval (cell_type_name,df_csv,list_id_type) :
    """
    For a given neuron type, it determines its range of neuron IDs 
    -----
    :param cell_type_name: str
        cell type name (has to match the ones in the node csv file (SONATA)
    :param df_csv : dataframe
        the node csv file (SONATA) in a dataframe format
    :param list_id_type: list
        the node_type_id list from the node h5 file (SONATA)
    -----
    :return: list
        list of 2 values : the first and the last neuron id of the given cell type in the the node_type_id list from the node h5 file (SONATA)
    """
	
    # Identify the column name that contains the cell type names
    for i in list(df_csv.columns):
    	if "_name" in i:
    		column=i
    
    # Filter the DataFrame to get the rows matching the given cell type
    df_1=df_csv.loc[df_csv[column]==cell_type_name]
    node_id=int(list(df_1["node_type_id"])[0])
    
    # Find the start index of the neuron type
    pre_start=list_id_type.index(node_id)
    
    # Reverse the list to find the last index of the neuron type
    list_id_type.reverse()
    pre_end= len(list_id_type)-list_id_type.index(node_id)
    list_id_type.reverse()
    
    return([pre_start,pre_end])


def get_population_loc_df(cell_location_obj):
    """
    Generates a DataFrame containing the x, y, z coordinates of neuron populations.
        
    Parameters:
    cell_location_obj (CellLocations): Object containing cell population locations.
    
    Returns:
    DataFrame: A DataFrame with neuron positions and optional tuning angles.
    """
 
    # Determine the column names, adding 'Tuning_angle'
    for pop_name in cell_location_obj._all_pop_names : 
    	if hasattr(getattr(cell_location_obj,pop_name),"tuning_angles") == True :
    		column_names=["x","y","z","Tuning_angle","Cell_type"]
    	else : 
    		column_names=["x","y","z","Cell_type"]
    position_df=pd.DataFrame(columns=column_names)
    
    # Iterate over all populations and collect position data
    for pop_name,pop_loc in zip(cell_location_obj._all_pop_names,cell_location_obj._all_positions):
        pop_loc_df=pd.DataFrame(pop_loc)
        pop_loc_df.columns = ['x','y','z']
        if "Tuning_angle" in column_names : 
        	pop_loc_df.loc[:,"Tuning_angle"] = list(getattr(cell_location_obj,pop_name).tuning_angles)
        pop_loc_df.loc[:,'Cell_type'] = pop_name
        position_df = pd.concat([position_df, pop_loc_df],ignore_index=True)
    return position_df

def hemi_functions (hemisphere,layer_location,pop_name,z_limit) : 
	
	"""
	Filters neuron based on the specified hemisphere and z-limit (limit between left and right hemispheres).
	
	Parameters:
    	hemisphere (str): 'left', 'right', or other.
    	layer_location (CellLocations): Object containing layer neuron positions.
    	pop_name (str): Name of the cell population.
    	z_limit (float): Threshold for filtering neurons based on the z-axis.
    
    	Returns:
    	tuple: Number of neurons and their filtered positions.
	"""
	
	positions_neurons=getattr(layer_location,pop_name).positions
	dfff=pd.DataFrame(positions_neurons)
	
	
	to_remove=[]
	if hemisphere =="left" : 
		for i,p in enumerate(positions_neurons) : 
			if p[2]>z_limit : 
				to_remove.append(i)
		positions_neurons=np.delete(positions_neurons, to_remove, axis=0)
		n_neurons=len(positions_neurons)
		print("left",n_neurons)			
	else : 
		if hemisphere == "right" : 
			for i,p in enumerate(positions_neurons) : 
				if p[2]<z_limit : 
					to_remove.append(i)
			positions_neurons=np.delete(positions_neurons, to_remove, axis=0)
			n_neurons=len(positions_neurons)
			print("right",n_neurons)
		else : 
			n_neurons=getattr(layer_location,pop_name).N
			positions_neurons=getattr(layer_location,pop_name).positions
			print("other: ",n_neurons)
	return(n_neurons,positions_neurons)

def add_nodes_V1_in_nrrd (dict_path,factor,hemisphere,z_limit,sonata_name,path_nrrd_folder) : 
	"""
	Places neurons in a nrrd volume 
	--------
	dict_path (str): Path to the JSON file defining neuron placement and parameters.
	factor (float): Percentage of the density to keep (must be =< 1).
	hemisphere (str): 'left' or 'right'.
	z_limit (float): Z-axis threshold for neuron filtering.
	sonata_name (str): Name for the SONATA network.
	path_nrrd_folder (str): Path to nrrd folder
	
	Returns
	-------
	NetworkBuilder: A BMTK network object with placed neurons.
	"""

	v1_info=json.load(open(dict_path,'r')) #load dict JSON file

	net=NetworkBuilder(sonata_name+"_"+hemisphere+"_"+str(factor)) #Create a new network object with specific name
	
	# Iterate over layers defined in the JSON file 
	for layer in v1_info.keys() : 
		location=v1_info[layer]["layer_name"]
		layer_factor_name=layer+"_factor_"+str(factor)+"_"+hemisphere
		layer_location=CellLocations(layer_factor_name)
		
		layer_location.dmin=v1_info[layer]["dmin"]
		layer_location.CCF_orientation=True
		
		maximum_density=v1_info[layer]["density"]*factor
		
		path_nrrd=path_nrrd_folder+v1_info[layer]["nrrd_file"]
		
		pop_names=[]
		proportions=[]
		
		#Extract population names and proportions from the configuration for each subtype in layer
		for subtype in v1_info[layer]["nodes_descriptions"] : 
			pop_names.append(subtype["pop_name"])
			proportions.append(subtype["proportion"])
		
		# Add neuron positions based on the nrrd file, density, and proportions
		layer_location.add_positions_nrrd(path_nrrd,maximum_density,pop_names=pop_names,partitions=proportions,method='prog',verbose=True)
		
		# Iterate over each neuron subtype and add them to the network
		for i,subtype in enumerate(v1_info[layer]["nodes_descriptions"]) : 
			
			n_neurons,positions_neurons=hemi_functions(hemisphere,layer_location,pop_names[i],z_limit)
			
			getattr(layer_location,pop_names[i]).tuning_angles = np.linspace(0.0,360.0,n_neurons)	
			
			net.add_nodes (N=n_neurons,
				       x=positions_neurons[:,0],
				       y=positions_neurons[:,1],
				       z=positions_neurons[:,2],
				       pop_name=pop_names[i],
				       model_type=subtype["model_type"],
				       model_template=subtype["model_template"],
				       dynamics_params=subtype["dynamics_params"],
				       ei=subtype["ei"],
				       location=location,
				       tuning_angle=getattr(layer_location,pop_names[i]).tuning_angles
			)
	return(net)
	





