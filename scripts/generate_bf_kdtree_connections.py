"""
Brute-force and KD-tree connectivity generation.

Only one method is executed per run:
    METHOD = "brute_force"
    or
    METHOD = "kdtree"

For each density factor, the script can save:
    - Connections for all seeds in a single CSV.
    - Inter-neuron distances for all seeds (for empirical probability).
    - In-degrees and out-degrees for all seeds.
    - Generation metrics (execution time and number of connections).

For KD-tree, several probability cutoffs can be tested.

All parameters and saving options are defined in CONFIG and SAVE.
"""

import sys
import time
import functools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from lib.methods.brute_force import brute_force_connectivity, brute_force_kdtree_connectivity
from lib.utils import set_method, extraction_pos_sonata
from lib.methods.probability import gaussian_prob, exponential_prob


METHOD = "brute_force" #"brute_force or kdtree


CONFIG = {
    # Network
    "nodes_name": "smart_v1_left",
    "density_factors": ["0.025"],

    # Connection type
    "pre_name": "l23_exc",
    "post_name": "l23_in",
    "connection_type": "exc_to_in",

    # Probability function
    "probability_function": exponential_prob,
    "probability_parameters": [100,0.6148],

    # KD-tree
    "probability_cutoffs": [1e-6],#,1e-4, 1e-2, 1e-1, 0.2, 0.5],

    # Random seeds
    "n_seeds": 5,
    "seed_start": 0,

    # Output
    "output_dir": Path(str(ROOT_DIR)+"/outputs/connections"), 
}


# Select which data to save
SAVE = {
    "connections": False,
    "distances": False,
    "degrees": False,
    "metrics": False,
}



if METHOD not in ["brute_force", "kdtree"]:
    raise ValueError("METHOD must be either 'brute_force' or 'kdtree'.")

bf_func = functools.partial(brute_force_connectivity)
kdtree_func = functools.partial(brute_force_kdtree_connectivity)

F = functools.partial(CONFIG["probability_function"])
param_list = CONFIG["probability_parameters"]

sigma, pmax = param_list


def compute_cutoff_radius(cutoff):
    """
    Convert a probability cutoff into a spatial search radius.
    Assumed probability functions:
    Exponential:
        P(d) = pmax * exp(-d / sigma)
    Gaussian:
        P(d) = pmax * exp(-d**2 / (2 * sigma**2))
    """

    if not 0 < cutoff < pmax:
        raise ValueError(f"Cutoff must be between 0 and pmax ({pmax}).")

    if CONFIG["probability_function"] is exponential_prob:

        return -sigma * np.log(cutoff / pmax)

    elif CONFIG["probability_function"] is gaussian_prob:

        return sigma * np.sqrt(-2 * np.log(cutoff / pmax))

    else:
        raise ValueError(
            "The cutoff radius formula is not defined "
            "for this probability function.")



output_root = (CONFIG["output_dir"] / METHOD / "L23_V1" / CONFIG["connection_type"])


def get_output_dir(factor, cutoff=None):
    """
    Return the output directory for a configuration.
    """

    directory = output_root / f"factor_{factor}"
    if cutoff is not None:
        directory = directory / f"cutoff_{cutoff:g}"

    return directory


def save_dataframe(df, directory, filename):
    """
    Save a DataFrame, creating the directory if necessary.
    """
    if df.empty:
        return

    directory.mkdir(parents=True, exist_ok=True)
    df.to_csv(directory / filename, index=False)


def generate_connections(factor, sp, tp, cutoff=None):
    """
    Generate connections for all seeds for one density factor
    and, optionally, one probability cutoff.
    """

    results = []
    connections_data = []
    distances_data = []
    degrees_data = []


    if METHOD == "brute_force":

        connectivity_method = set_method(bf_func,"brute_force",sp,tp,F,param_list,)

    else:

        cutoff_radius = compute_cutoff_radius(cutoff)
        connectivity_method = set_method(kdtree_func,f"kdtree_{cutoff:g}",sp,tp,F,param_list,cutoff_radius,)

    # Generate connections
    for method_name, fn in connectivity_method.items():
        for seed_idx in range(CONFIG["n_seeds"]):
            seed = CONFIG["seed_start"] + seed_idx
            t0 = time.perf_counter()
            s, t = fn(seed)
            elapsed = time.perf_counter() - t0
            s = np.asarray(s, dtype=int)
            t = np.asarray(t, dtype=int)
            n_conn = len(s)
            print(
                f"  {method_name}, factor={factor}, seed={seed}: "
                f"{n_conn} connections ({elapsed:.2f} s)"
            )

            #for metrics.csv
            results.append({
                "method": METHOD,
                "seed": seed,
                "density_factor": factor,
                "probability_cutoff": cutoff,
                "n_neurons_source": len(sp),
                "n_neurons_target": len(tp),
                "n_neurons": len(sp) + len(tp),
                "n_connections": n_conn,
                "execution_time": elapsed,
            })


            if SAVE["connections"]:
                connections_data.append(
                    pd.DataFrame({
                        "seed": seed,
                        "source": s,
                        "target": t,}))


            if SAVE["distances"]:
                distances = np.linalg.norm(sp[s] - tp[t],axis=1,)
                distances_data.append(
                    pd.DataFrame({
                        "seed": seed,
                        "distance": distances}))

            if SAVE["degrees"]:

                outdegrees = np.bincount(s,minlength=len(sp),)
                indegrees = np.bincount(t,minlength=len(tp),)
                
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

    #save results
    output_dir = get_output_dir(factor, cutoff)

    if SAVE["connections"] and connections_data:
        save_dataframe(pd.concat(connections_data, ignore_index=True),output_dir / "connections","connections.csv")

    if SAVE["distances"] and distances_data:
        save_dataframe(pd.concat(distances_data, ignore_index=True),output_dir / "distances",f"distances_seed{seed}_cutoff{cutoff}_factor_{factor}.csv")

    if SAVE["degrees"] and degrees_data:
        save_dataframe(pd.concat(degrees_data, ignore_index=True),output_dir / "degrees",f"degrees_seed{seed}_cutoff{cutoff}_factor_{factor}.csv")

    return results




all_results = []

for factor in CONFIG["density_factors"]:

    print(f"\nLoading network for density factor {factor}")

    nodes_csv = (ROOT_DIR / "data" / "nodes" / f"{CONFIG['nodes_name']}_{factor}_node_types.csv")
    nodes_h5 = (ROOT_DIR / "data" / "nodes" / f"{CONFIG['nodes_name']}_{factor}_nodes.h5")
    sp, tp, _, _ = extraction_pos_sonata(str(nodes_csv),str(nodes_h5),CONFIG["pre_name"],CONFIG["post_name"])
    print(
        f"Source neurons: {len(sp)}, "
        f"Target neurons: {len(tp)}"
    )

    # Brute force: one configuration per density factor
    # KD-tree: one configuration per density factor and cutoff
    if METHOD == "brute_force":
        print(f"\nRunning brute force for factor={factor}")
        results = generate_connections(factor,sp,tp)
        all_results.extend(results)

    else:
        for cutoff in CONFIG["probability_cutoffs"]:

            print(
                f"\nRunning KD-tree for factor={factor}, "
                f"cutoff={cutoff}")

            results = generate_connections(factor,sp,tp,cutoff)
            all_results.extend(results)



#save metrics
if SAVE["metrics"] and all_results:
    df_metrics = pd.DataFrame(all_results)
    metrics_dir = output_root / "metrics"
    save_dataframe(df_metrics,metrics_dir,f"generation_metrics_factor_{factor}.csv")

print("\nAll experiments completed.")
