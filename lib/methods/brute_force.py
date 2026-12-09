import numpy as np
from scipy.spatial import cKDTree
from typing import Callable, Optional, Dict, List, Tuple

def brute_force_connectivity(source_pos, target_pos, prob_func,param_list, rng=None):
    """
    Conventional pairwise approach where each potential neuron pair is evaluted individually to determine whether a connection should be established according to its inter-somatic distance and connection probability. Reference implementation, for validating the shell method's statistics. 
    
    Args:
        source_pos, target_pos: (N,2) arrays of (x,y) positions
        prob_func: vectorised callable corresponding to the probability function
        param_list: list of parameters required for the probability function
        rng (Optional): numpy random Generator. For reproducible connectivity, initialize rng with a fixed seed, e.g. rng = np.random.default_rng(12345)
    
    Returns:
       tuple[numpy.ndarray, numpy.ndarray]: Two int arrays containing the source and target indices for each generated connection.
    """
    rng = rng if rng is not None else np.random.default_rng()
    source_pos = np.asarray(source_pos)
    target_pos = np.asarray(target_pos)
    edges_src, edges_tgt = [], []
    for i, s in enumerate(source_pos):
        d = np.linalg.norm(target_pos - s, axis=1)
        p = np.asarray(prob_func(d,param_list))
        draws = rng.random(len(p)) < p
        for j in np.nonzero(draws)[0]:
            edges_src.append(i)
            edges_tgt.append(j)
    return np.array(edges_src), np.array(edges_tgt)


def brute_force_kdtree_connectivity(
    source_pos: np.ndarray,
    target_pos: np.ndarray,
    prob_func: Callable[[np.ndarray], np.ndarray],
    param_list: list,
    cutoff_radius: float,
    rng: Optional[np.random.Generator] = None,
):
    """
    An alternative to the classical brute-force method, using a KD-tree to find every
    (source, target) pair within cutoff radius then evaluate F exactly at each
    pair's true distance and draw one Bernoulli trial per pair.
    
    Args:
        source_pos, target_pos: (N,2) arrays of (x,y) positions
        prob_func: vectorised callable corresponding to the probability function
        param_list: list of parameters required for the probability function
        rng (Optional): numpy random Generator. For reproducible connectivity, initialize rng with a fixed seed, e.g. rng = np.random.default_rng(12345)
        cutoff_radius: float. Maximum distance in µm within which the KD-tree searches for candidate neuron pairs
    
    Returns:
       tuple[numpy.ndarray, numpy.ndarray]: Two int arrays containing the source and target indices for each generated connection.

    """

    rng = rng if rng is not None else np.random.default_rng()
    source_pos = np.asarray(source_pos, dtype=float)
    target_pos = np.asarray(target_pos, dtype=float)

    tree_s = cKDTree(source_pos)
    tree_t = cKDTree(target_pos)
    dist_mat = tree_s.sparse_distance_matrix(tree_t, max_distance=cutoff_radius, output_type="coo_matrix")

    p = np.asarray(prob_func(dist_mat.data,param_list), dtype=float)
    draws = rng.random(len(p)) < p
    return dist_mat.row[draws], dist_mat.col[draws]


