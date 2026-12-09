import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
import numpy as np
import h5py
import pandas as pd
from scipy.stats import ttest_rel,wilcoxon,shapiro, ks_2samp
from bmtk.simulator import pointnet
import matplotlib.pyplot as plt
import time
from bmtk.builder.networks import NetworkBuilder
import json


def edge_func(source,target,connections_set):
    return int((source.node_id,target.node_id) in connections_set)

def build_bmtk_network(net_name,connection_types,csv_paths,output_path,h5,csv,populations,edge_func,interv_source,interv_target):   
        """
        Build and save a BMTK network from existing node and connection files.
        For each connection type, source and target node IDs are adjusted
        using the population offsets.
        Execution times and the number of connections are reported for each
        connection type, as well as for the overall network construction.

        Args:
            net_name (str): Name of the BMTK network to build.

            connection_types (dict): Dictionary describing the connection types to add. Each entry
                contains the source and target population names, their offsets,
                synaptic dynamics, synaptic weight and delay.

            csv_paths (dict): paths to CSV files containing source and target node IDs for each
                connection type (ee, ei, ie, ii)

            output_path (str): directory where the generated BMTK edge files will be saved.

            h5 (str): Path to the HDF5 file containing the node data.

            csv (str): Path to the CSV file containing the node types.

            populations (dict): Dictionary mapping population names to their corresponding
                population information (target or source population)

            edge_func (callable): Function used by BMTK to define the connectivity between
                source and target nodes.

            interv_source (list of 2 values): the first and the last neuron id of the source 
                cell type in the the node_type_id list from the node h5 file (SONATA)

            interv_target (list of 2 values): the first and the last neuron id of the target 
                cell type in the the node_type_id list from the node h5 file (SONATA)

        """
        t0 = time.perf_counter()

        net = NetworkBuilder(net_name)
        net.import_nodes(
            nodes_file_name=h5,
            node_types_file_name=csv
        )

        total = 0
        connection_results = {}

        for name, params in connection_types.items():
            
            t_start = time.perf_counter()

            params["source_pop"] = populations[params["source_pop"]]
            params["target_pop"] = populations[params["target_pop"]]
            
            if params["source_offset"] == "interv_target":
                params["source_offset"] = interv_target[0]

            if params["target_offset"] == "interv_target":
                params["target_offset"] = interv_target[0]
            
            df_connections = pd.read_csv(csv_paths[name])

            s = df_connections["source"].to_numpy() + params["source_offset"]
            t = df_connections["target"].to_numpy() + params["target_offset"]

            connections_set = set(zip(s, t))
            
            # Stockage des résultats
            connection_results[name] = connections_set

            n_connections = len(connections_set)
            total += n_connections

            print(f"{name} time:", time.perf_counter() - t_start)
            print(f"{name} #:", n_connections)

            # Ajout des connexions dans BMTK
            net.add_edges(
                source=net.nodes(),
                target=net.nodes(),
                connection_rule=edge_func,
                connection_params={
                    "connections_set": connections_set
                },
                model_template="static_synapse",
                dynamics_params=params["dynamics"],
                syn_weight=params["syn_weight"],
                delay=params["delay"]
            )


        # Construction et sauvegarde
        t0_bmtk = time.perf_counter()

        net.build()

        net.save_edges(
            output_dir=output_path
        )

        t_bmtk = time.perf_counter() - t0_bmtk
        t_bf = time.perf_counter() - t0

        print("BMTK time:", t_bmtk)
        print("Whole time:", t_bf)
        print("Total #:", total)

def syn_weights (edge_csv,w_ee,w_ei,w_ie,w_ii): 
    df=pd.read_csv(edge_csv,sep=" ")
    df.loc[df["edge_type_id"]==100,"syn_weight"]= w_ee
    df.loc[df["edge_type_id"]==101,"syn_weight"]= w_ei
    df.loc[df["edge_type_id"]==102,"syn_weight"]= w_ie
    df.loc[df["edge_type_id"]==103,"syn_weight"]= w_ii
    df.to_csv(edge_csv,index=False,sep=" ")

def modif_config_file (config_file,output_dir,net_name,path_edges):
    
    with open(config_file, "r") as f:
        config = json.load(f)
        config["manifest"]["$OUTPUT_DIR"]=output_dir
        config["inputs"]["current_clamp"]["node_set"]["population"]=net_name
        config["networks"]["nodes"][0]["nodes_file"]=f"$NETWORK_DIR/data/nodes/{net_name}_nodes.h5"
        config["networks"]["nodes"][0]["node_types_file"]=f"$NETWORK_DIR/data/nodes/{net_name}_node_types.csv"
        config["networks"]["edges"][0]["edges_file"]=path_edges+f"/{net_name}_{net_name}_edges.h5"
        config["networks"]["edges"][0]["edge_types_file"]=path_edges+f"/{net_name}_{net_name}_edge_types.csv"
    
    with open(config_file, "w") as f:
        json.dump(config, f, indent=4) 

def node_interval(cell_type_name, df_csv, list_id_type):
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
			column = i

	# Filter the DataFrame to get the rows matching the given cell type
	df_1 = df_csv.loc[df_csv[column] == cell_type_name]
	node_id = int(list(df_1["node_type_id"])[0])

	# Find the start index of the neuron type
	pre_start = list_id_type.index(node_id)

	# Reverse the list to find the last index of the neuron type
	list_id_type.reverse()
	pre_end = len(list_id_type) - list_id_type.index(node_id)
	list_id_type.reverse()

	return ([pre_start, pre_end])
	
def extraction_pos_sonata (csv,h5,source_pop_name,target_pop_name):
    """
    Extracts the x and z coordinates, corresponding to the medio-lateral and antero-posterior axes, respectively (according to the Allen Mouse Brain Common Coordinate Framework (CCFv3)), for the source and target populations stored in SONATA files.
    
    Args:
        csv (str): Path to the SONATA-format CSV file.
        h5 (str): Path to the SONATA-format HDF5 file.
        source_pop_name (str): Name of the source population to extract. The name must be included in the CSV file.
        target_pop_name (str): Name of the target population to extract. The name must be included in the CSV file.
    
    Returns:
        source_pop, target_pop: Two (N, 2) arrays of (x, y) positions
    
    """
    h5_1=h5py.File(h5)
    csv_pre=pd.read_csv(csv,sep=" ")
    node_name_pre=list(h5_1["nodes"].keys())[0]
    list_id_type_pre=list(h5_1["nodes"][node_name_pre]["node_type_id"][()])
    interv_source=node_interval(source_pop_name, csv_pre, list_id_type_pre)
    x_source=list(h5_1["nodes"][node_name_pre]['0']["x"])[interv_source[0]:interv_source[1]]
    z_source=list(h5_1["nodes"][node_name_pre]['0']["z"])[interv_source[0]:interv_source[1]]
    interv_target=node_interval(target_pop_name, csv_pre, list_id_type_pre)
    x_target=list(h5_1["nodes"][node_name_pre]['0']["x"])[interv_target[0]:interv_target[1]]
    z_target=list(h5_1["nodes"][node_name_pre]['0']["z"])[interv_target[0]:interv_target[1]]
    
    source_pop = np.column_stack((x_source, z_source))
    target_pop= np.column_stack((x_target, z_target))
    
    return source_pop, target_pop, interv_source,interv_target


def save_conn(s,t,path,name_file):
    df=pd.DataFrame()
    df["source"]=list(s)
    df["target"]=list(t)
    df.to_csv(path+"/"+name_file,index=False)
    
def test_stat_comparison(a,b,alt):
    """
    Test the normality of each distribution using the Shapiro–Wilk test. If either distribution 
    is not normally distributed, a non-parametric Mann–Whitney U test is applied. If both 
    distributions are normally distributed, a t-test is used. 
    
    Args:
        a, b (array-like): The two independent samples to compare. Each sample must contain
            at least 3 observations to perform the Shapiro–Wilk normality test.
        alt (str): Alternative hypothesis defining the direction of the test.
            Must be one of "two-sided", "less", or "greater", with the comparison
            defined from a to b.
    
    Returns: 
        pvalue (float): The p-value obtained from the statistical test.
    """
    _,p1=shapiro(a)
    _,p2=shapiro(b)
    if p1<0.05 or p2<0.05:
        stat,p_value=wilcoxon(a,b,alternative=alt)
    else:
        stat,p_value=ttest_rel(a,b,alternative=alt)
    return p_value

def set_method (method_func,name_method, *args, **kwargs):
    """
    Automates the setup and execution of a connectivity generation method.
    
    Args:
        method_func (callable): Function used to generate connectivity (e.g., brute-force, exact KD-tree, or shell method).
        name_method (str): Name assigned to the connectivity generation method.
        *args: Positional arguments passed to `method_func`. If arguments are provided without names, they must follow the order defined in the function signature.
        **kwargs: Keyword arguments passed to `method_func`. Argument names must match those defined in the function signature.
    
    Returns:
        dict: Dictionary mapping name_method to a function that generates connectivity using a specified random seed.
    """
    method = {name_method: lambda seed: method_func(*args,**kwargs,rng=np.random.default_rng(seed))}
    return method


def ks_statistic(x,y):
    """
    Compute the Kolmogorov-Smirnov statistic between two samples.

    Args:
        x (array-like): First sample.
        y (array-like): Second sample.

    Returns:
        float: The Kolmogorov-Smirnov statistic, measuring the maximum
            absolute difference between the empirical cumulative
            distribution functions of the two samples.
    """
    return ks_2samp(x,y).statistic


def in_out_degree_histo(df,b=None):
    """
     Compute the degree distribution histogram from a DataFrame.

    Args:
        df (pandas.DataFrame): DataFrame containing degree values in its
            columns. NaN values are ignored, and all remaining values
            are concatenated.
        b (array-like, optional): Histogram bin edges. If None, bin edges
            are automatically generated based on the maximum degree.

    Returns:
        degree (list): Concatenated degree values with NaNs removed.
        b (numpy.ndarray): Histogram bin edges.
        h (numpy.ndarray): Normalized histogram values (probability density) 
        for the degree distribution.
    """
    degree = [value for col in df.columns for value in df[col].dropna()]
    top = int(max(degree)) + 2
    if b is None:
        b=np.arange(0,top)-0.05
    h=np.histogram(degree, bins=b,density=True)[0]
    
    return(degree,b,h)

def in_out_degree_histo_bis(df,b=None):
    """
     Compute the degree distribution histogram from a DataFrame.

    Args:
        df (pandas.DataFrame): DataFrame containing degree values in its
            columns. NaN values are ignored, and all remaining values
            are concatenated.
        b (array-like, optional): Histogram bin edges. If None, bin edges
            are automatically generated based on the maximum degree.

    Returns:
        degree (list): Concatenated degree values with NaNs removed.
        b (numpy.ndarray): Histogram bin edges.
        h (numpy.ndarray): Normalized histogram values (probability density) 
        for the degree distribution.
    """
    #degree = [value for col in df.columns for value in df[col].dropna()]
    degree=df["degree"]
    top = int(max(degree)) + 2
    if b is None:
        b=np.arange(0,top)-0.05
    h=np.histogram(degree, bins=b,density=True)[0]
    
    return(degree,b,h)

def sim(config_file):
	configure=pointnet.Config.from_json(config_file)
	configure.build_env()
	network=pointnet.PointNetwork.from_config(configure)
	sim=pointnet.PointSimulator.from_config(configure,network)
	sim.run()



def spike_frequency (timestamps,start,end,interval,nber_cells):
	nber_interv=[]
	for i in np.arange(start,end,interval):
		tot=0
		for j in timestamps:
			if j>i and j<i+interval:
				tot=tot+1
		nber_interv.append(tot)
	pp=[]
	for i in nber_interv:
		pp.append(i/(interval*nber_cells*0.001))
	plt.plot(np.arange(start,end,interval),pp)
	print("mean Hz:",np.mean(nber_interv))
	plt.show()


def raster_and_rate(timestamps, node_ids, t_stop, groups=None, t_start=0.0, bin_ms=10.0, smooth_bins=1,title=None,save=False,fig_name=None):
    """
    timestamps : spike times in ms
    node_ids   : node id of each spike (same length as timestamps)
    groups     : {"name": (first_id, last_id_exclusive)}, e.g. {"l23_exc": (300, 1000), "l23_in": (1000, 1200)}
                 The number of neurons of each group is last - first, so silent neurons count in the rates.
                 None = a single group made of all the ids seen.
    """
    t, ids = np.asarray(timestamps, float), np.asarray(node_ids)
    keep = (t >= t_start) & (t < t_stop)
    t, ids = t[keep], ids[keep]
    if groups is None:
        groups = {"all": (ids.min(), ids.max() + 1)}
    T = (t_stop - t_start) / 1000.0
    edges = np.arange(t_start, t_stop + bin_ms, bin_ms)
    centers = 0.5 * (edges[1:] + edges[:-1])

    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for (name, (a, b)), c in zip(groups.items(), plt.cm.tab10.colors):
        m = (ids >= a) & (ids < b)
        n = b - a
        ax[0].plot(t[m], ids[m], "|", ms=2, color=c, label=name)                 # raster
        counts = np.histogram(t[m], edges)[0]
        rate = counts / n / (bin_ms / 1000.0)                                    # Hz per neuron
        if smooth_bins > 1:
            rate = np.convolve(rate, np.ones(smooth_bins) / smooth_bins, mode="same")
        ax[1].plot(centers, rate, color=c, label=f"{name}: mean {m.sum() / n / T:.2f} Hz")
        print(f"{name:12s} {n:6d} neurons, {m.sum():8d} spikes, mean rate {m.sum() / n / T:.3f} Hz")
    ax[0].set_ylabel("node id",fontsize=14)
    ax[0].legend(loc="upper right", markerscale=4, fontsize=14)
    ax[1].set_xlabel("time (ms)",fontsize=14)
    ax[1].set_ylabel(f"rate (Hz), {bin_ms:g} ms bins",fontsize=14)
    ax[1].legend(fontsize=14)
    ax[0].tick_params(axis="both",labelsize=13) 
    ax[1].tick_params(axis="both",labelsize=13)
    ax[0].set_title(title,fontsize=12)
    fig.tight_layout()
    if save==True:
        fig.savefig(str(ROOT_DIR)+f"/outputs/figures/figure_13/{fig_name}_Fig13.png",dpi=300, bbox_inches="tight")
    return fig


