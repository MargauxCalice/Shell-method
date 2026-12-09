"""
Generate connections using the shell method for different configurations.

For each configuration, the script can save:
    - Connections for all seeds in a single CSV file.
    - Inter-neuron distances for all seeds.
    - In-degrees and out-degrees for all seeds.
    - Generation metrics (execution time and number of connections).

All parameters and saving options are defined in the CONFIG and SAVE.
"""

import sys
import time
import functools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from lib.methods.shell_method import ShellMethodConnector
from lib.utils import set_method, extraction_pos_sonata
from lib.methods.probability import gaussian_prob, exponential_prob


CONFIG = {
    # Network
    "density_factor": 0.025,
    "nodes_name": "smart_v1_left",

    # Connection type
    "pre_name": "l23_exc",
    "post_name": "l23_in",
    "connection_type": "exc_to_in",

    # Shell method
    "X": 100,
    "Y_list": [1,10,50,100,200,250],#[1,10,50,100,200,250,400,500,600]
    "probability_function": exponential_prob, #gaussian_prob
    "probability_parameters": [100,0.6148],
    "probability_cutoffs": [1e-06,1e-4, 1e-2, 1e-1, 0.2, 0.5],
    "samples_per_shell": 64,

    # Random seeds
    "n_seeds": 5,
    "seed_start": 0,

    # Output
    "output_dir": Path(str(ROOT_DIR)+"/outputs/connections/shell/L23_V1")
}


# Select which data to save
SAVE = {
    "connections": False,
    "distances": False,
    "degrees": False,
    "metrics": False,
}


factor = CONFIG["density_factor"]
nodes_name = CONFIG["nodes_name"]

nodes_csv = ROOT_DIR / "data" / "nodes" / f"{nodes_name}_{factor}_node_types.csv"
nodes_h5 = ROOT_DIR / "data" / "nodes" / f"{nodes_name}_{factor}_nodes.h5"

sp, tp, _, _ = extraction_pos_sonata(str(nodes_csv),str(nodes_h5),CONFIG["pre_name"], CONFIG["post_name"],)
shell_func = functools.partial(ShellMethodConnector)

output_root = (CONFIG["output_dir"]/ CONFIG["connection_type"]/ f"factor_{factor}"/ f"X{CONFIG['X']}")


def get_output_dir(cutoff):
    """
    Return the output directory for a given probability cutoff.
    """
    return output_root / f"cutoff_{cutoff:g}"


def save_dataframe(df, directory, filename):
    """
    Save a DataFrame, creating the directory if necessary.
    """
    directory.mkdir(parents=True, exist_ok=True)
    df.to_csv(directory / filename, index=False)

def generate_connections(cutoff):
    """
    Generate connections for all Y values and seeds
    using a fixed probability cutoff.
    """

    results = []

    for Y in CONFIG["Y_list"]:

        print(f"\nGenerating connections: X={CONFIG['X']}, Y={Y}, cutoff={cutoff}")

        shell_method = set_method(shell_func,"shell",sp,tp,CONFIG["X"],Y,functools.partial(CONFIG["probability_function"]),CONFIG["probability_parameters"],cutoff,CONFIG["samples_per_shell"])

        # Store data from all seeds for this Y
        connections_data = []
        distances_data = []
        degrees_data = []
        
        #generate connections
        for method_idx, (method_name, fn) in enumerate(shell_method.items()):
            for seed_idx in range(CONFIG["n_seeds"]):
                seed = (CONFIG["seed_start"]+ seed_idx+ method_idx * 1000)
                t0 = time.perf_counter()
                s, t = fn(seed).build_kdtree()
                elapsed = time.perf_counter() - t0
                s = np.asarray(s, dtype=int)
                t = np.asarray(t, dtype=int)
                n_conn = len(s)
                print(
                    f"  {method_name}, seed={seed}: "
                    f"{n_conn} connections ({elapsed:.2f} s)"
                )
                
                #for metrics.csv
                results.append({
                    "method": method_name,
                    "seed": seed,
                    "density_factor": factor,
                    "probability_cutoff": cutoff,
                    "X": CONFIG["X"],
                    "Y": Y,
                    "n_neurons_source": len(sp),
                    "n_neurons_target": len(tp),
                    "n_connections": n_conn,
                    "execution_time": elapsed,
                })
                
                if SAVE["connections"]:

                    connections_data.append(
                        pd.DataFrame({
                            "seed": seed,
                            "source": s,
                            "target": t,
                        })
                    )

                if SAVE["distances"]:

                    distances = np.linalg.norm(sp[s] - tp[t], axis=1)

                    distances_data.append(
                        pd.DataFrame({
                            "seed": seed,
                            "distance": distances,
                        })
                    )

                if SAVE["degrees"]:

                    outdegrees = np.bincount(s, minlength=len(sp))
                    indegrees = np.bincount(t, minlength=len(tp))

                    degrees_data.append(
                        pd.concat([
                            pd.DataFrame({
                                "seed": seed,
                                "population": CONFIG["pre_name"],
                                "node_id": np.arange(len(sp)),
                                "degree": outdegrees,
                                "degree_type": "outdegree",
                            }),
                            pd.DataFrame({
                                "seed": seed,
                                "population": CONFIG["post_name"],
                                "node_id": np.arange(len(tp)),
                                "degree": indegrees,
                                "degree_type": "indegree",
                            }),
                        ], ignore_index=True)
                    )


        output_dir = get_output_dir(cutoff)
        #save results
        if SAVE["connections"] and connections_data:
            df_connections = pd.concat(connections_data, ignore_index=True)
            save_dataframe(df_connections,output_dir / "connections",f"Y{Y}_connections.csv",)

        if SAVE["distances"] and distances_data:
            df_distances = pd.concat(distances_data, ignore_index=True)
            save_dataframe(df_distances,output_dir / "distances",f"Y{Y}_distances.csv",)

        if SAVE["degrees"] and degrees_data:
            df_degrees = pd.concat(degrees_data, ignore_index=True)
            save_dataframe(df_degrees,output_dir / "degrees",f"Y{Y}_degrees.csv",)

    if SAVE["metrics"] and results:
        df_results = pd.DataFrame(results)
        save_dataframe(df_results,get_output_dir(cutoff) / "metrics",f"generation_metrics.csv")
    return results



all_results = []
for cutoff in CONFIG["probability_cutoffs"]:    
    print(f"Running experiment with probability cutoff = {cutoff}")
    results = generate_connections(cutoff)
    all_results.extend(results)


print("\nAll experiments completed.")
