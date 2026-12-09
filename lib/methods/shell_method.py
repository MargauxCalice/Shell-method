from __future__ import annotations
import numpy as np
import h5py
import pandas as pd
from typing import Callable, Optional, Dict, List, Tuple
from scipy.spatial import cKDTree

class ShellMethodConnector:
    """
    Efficient generation of probabilistic connectivity between two neuronal populations embedded in a 2D cortical plane, using the shell method.
    """

    def __init__(
        self,
        source_pos: np.ndarray,
        target_pos: np.ndarray,
        X: float,
        Y: float,
        prob_func: Callable[[np.ndarray], np.ndarray],
        param_list:list,
        prob_cutoff: float,
        samples_per_shell:int,
        rng: Optional[np.random.Generator] = None,
    ):
        """
        source_pos, target_pos : Two (N, 2) arrays of (x, y) positions
        X : grid bin size used to bin both populations (in microns).
        Y : Shell width used to group distances between source and target bin centers (in microns).
        prob_func : vectorised callable corresponding to the probability function
        param_list: list of parameters required for the probability function
        prob_cutoff : Minimum average connection probability required for a shell to be considered when generating connectivity. If a shell has an average connection probability below this threshold, it is excluded from connectivity generation. Set to 0 to disable.
        samples_per_shell: int. Number of radial samples used to estimate the average connection probability within each shell.
        rng (Optional): numpy random Generator. For reproducible connectivity, initialize rng with a fixed seed, e.g. rng = np.random.default_rng(12345)
        """
        self.source_pos = np.asarray(source_pos, dtype=float)
        self.target_pos = np.asarray(target_pos, dtype=float)
        self.X = float(X)
        self.Y = float(Y)
        self.prob_func = prob_func
        self.param_list = param_list
        self.prob_cutoff = prob_cutoff
        self.samples_per_shell=samples_per_shell
        self.rng = rng if rng is not None else np.random.default_rng()

    def _prepare(self):
        """
        1)bin both populations on one shared grid
        2)estimate how many shells are kept
        3)precompute the shell-average probability table and the local search radius R
        
        Returns:
            src_bins: Dictionary where keys are tuples representing the coordinates of occupied source bins relative to the grid origin, and values are lists of indices of the source neurons contained in each bin.
            origin: numpy.ndarray containing the (x, y) coordinates of the grid origin (in microns).
            tgt_bins_arr: Dictionary where keys are tuples representing the coordinates of occupied target bins relative to the grid origin, and values are numpy.ndarrays of indices of the target neurons contained in each bin.
            shell_table: numpy.ndarray containing the average connection probability for each retained shell.
            R (int): Search radius, expressed as the number of bins to explore around each source bin, based on the number of retained shells, the shell width, and the spatial bin size.
        """
        #1)Build the grid in which both populations are grouped according to a grid origin set to the minimum (x, y) coordinates across both populationsthe, and a bin size X
        combined_min = np.minimum(self.source_pos.min(axis=0), self.target_pos.min(axis=0)) 
        src_bins, origin = _bin_positions(self.source_pos, self.X, origin=combined_min)
        tgt_bins, _ = _bin_positions(self.target_pos, self.X, origin=combined_min)
        tgt_bins_arr = {b: np.asarray(v) for b, v in tgt_bins.items()}

        if self.prob_cutoff > 0:
            #2)To determine the number of shells to be used, we set a default number of shells used to build a probe table assigning an average connection probability to each shell. Then, we keep only the shells whose average connection probability is greater than prob_cutoff. 
            n_shells_probe = 4096
            probe_table = shell_average_probability(self.prob_func,self.param_list, self.Y, n_shells_probe,self.samples_per_shell)
            above = np.nonzero(probe_table >= self.prob_cutoff)[0]  
            k_max = int(above.max()) if len(above) else -1
            if k_max < 0:
                return src_bins, origin, tgt_bins_arr, None
            
            shell_table=probe_table[:k_max+1]
        else:
            #No cutoff requested/given: we calculate the maximum potential distances along the x and y axes between the two populations. Then, we use these distances and the shell width to determine the number of shells required.
            span = np.maximum(self.source_pos.max(axis=0) - self.target_pos.min(axis=0),
                               self.target_pos.max(axis=0) - self.source_pos.min(axis=0))
            k_max = max(1, int(np.ceil(np.linalg.norm(span) / self.Y)))
            shell_table = shell_average_probability(self.prob_func,self.param_list, self.Y, k_max+1,self.samples_per_shell)
        
        return src_bins, origin, tgt_bins_arr, shell_table

    def build_kdtree(self, allow_self_connections: bool = False):
        """
        A KD-tree built on the occupied bin centers is used to find neighboring bins. Each retained source–target bin pair is assigned to a shell based on the distance between the bin centers. The corresponding shell-averaged connection probability is then assigned to the bin pair. For each source neuron, the number of target neurons to connect within the target bin is subsequently drawn from a binomial distribution using this probability.
        
        Args:
            allow_self_connections (bool): If `False`, self-connections are removed when the source and target populations are identical. If `True`, self-connections are retained when the source and target populations are identical.
            
        Returns: 
        tuple[numpy.ndarray, numpy.ndarray]: Two int arrays containing the source and target neuron indices for each generated connection.
            
        """

        src_bins, origin, tgt_bins_arr, shell_table = self._prepare()
        if shell_table is None:
            return np.array([], dtype=int), np.array([], dtype=int) #If the shell table is empty, no connections are generated
        
        #1)Retrieve the source and target bin centers (in microns).
        src_keys = list(src_bins.keys()) 
        tgt_keys = list(tgt_bins_arr.keys())
        src_centers = origin + (np.array(src_keys, dtype=float) + 0.5) * self.X
        tgt_centers = origin + (np.array(tgt_keys, dtype=float) + 0.5) * self.X
        
        #2)Use the KD-tree to compute distances between source-bin and target-bin centers. Retain the bin pairs and their corresponding distances if they are less than n_shells * Y (zero-distance pairs are also included, i.e. when the source and target bins are the same)
        n_shells = len(shell_table)
        pairs = cKDTree(src_centers).sparse_distance_matrix(
            cKDTree(tgt_centers), max_distance=n_shells * self.Y, output_type="ndarray")
        pi, pj, pd = pairs["i"], pairs["j"], pairs["v"]
        k = (pd // self.Y).astype(int) # Assign each source–target bin-center distance to its corresponding shell.
        ok = k < n_shells 
        pi, pj, k = pi[ok], pj[ok], k[ok] 

        #3)Assign the average connection probabilities to the source–target bin pairs based on their corresponding shells. 
        F_all = shell_table[k]
        if self.prob_cutoff > 0:
            keep = F_all >= self.prob_cutoff #Safety check for non-monotonic probability functions.
            pi, pj, F_all = pi[keep], pj[keep], F_all[keep]
        
        #4)Reformat the data to facilitate potential vectorization of subsequent computations
        order = np.argsort(pi, kind="stable")
        pi, pj, F_all = pi[order], pj[order], F_all[order]
        src_arrs = [np.asarray(src_bins[b]) for b in src_keys]
        tgt_arrs = [tgt_bins_arr[b] for b in tgt_keys]
        same_population = np.array_equal(self.source_pos, self.target_pos) #Check whether the source and target populations are identical
        
        #5)For each source–target bin pair, draw the number of target neurons to connect for each source neuron independently from a binomial distribution. Then, randomly select the corresponding number of target neurons without replacement for each source neuron.
        edges_src, edges_tgt = [], []
        for a, b, F in zip(pi, pj, F_all):
            s_neurons_arr = src_arrs[a] 
            t_neurons = tgt_arrs[b]
            n_s, n_t = len(s_neurons_arr), len(t_neurons)
            M_per_source = self.rng.binomial(n_t, min(F, 1.0), size=n_s)
            active = np.nonzero(M_per_source)[0]
            if len(active) == 0:
                continue
            Ms = M_per_source[active]
            
            rand = self.rng.random((len(active), n_t))
            rank = np.argsort(np.argsort(rand, axis=1), axis=1)
            rows, cols = np.nonzero(rank < Ms[:, None])
            chosen_s = s_neurons_arr[active[rows]]
            chosen_t = t_neurons[cols]
            
            #This block is executed only if `allow_self_connections` is `False` (self-connections are not allowed) and the source and target populations are identical. In this case, self-connections are removed. If `allow_self_connections` is `True` and both populations are identical, self-connections are retained if any are generated. 
            if not allow_self_connections and same_population:
                keep = chosen_s != chosen_t
                chosen_s, chosen_t = chosen_s[keep], chosen_t[keep]
            edges_src.append(chosen_s)
            edges_tgt.append(chosen_t)
        if edges_src:
            return np.concatenate(edges_src), np.concatenate(edges_tgt)
        return np.array([], dtype=int), np.array([], dtype=int)
    
def shell_average_probability(prob_func,param_list,Y,n_shells,samples_per_shell):
    """
    Each shell k = 0 .. n_shells-1 covers a distance interval of [k*Y, (k+1)*Y], which is subdivided into samples_per_shell radial samples. The connection probability is evaluated at each sample distance and then averaged over the shell. This average is weighted by the sample distances to account for the increasing area of the spherical shell (an annulus in a 2D plane), i.e., larger radial distances correspond to larger areas and therefore contribute more to the average probability.
   
    Args:
        prob_func: vectorised callable corresponding to the probability function
        param_list: list of parameters required for the probability function
        Y (float): Shell width used to group distances between source and target bin centers (in microns)
        n_shells (int): number of shells 
        samples_per_shell: Number of samples into which each shell is subdivided. The connection probability is evaluated at each sample point. The corresponding distances are also used to weight the shell-averaged probability.
        
    Returns:
        numpy.ndarray: Contains the average connection probability for each shell.
    """
    shell_avg = np.empty(n_shells, dtype=float)
    for k in range(n_shells):
        lo, hi = k * Y, (k + 1) * Y
        r = lo + (np.arange(samples_per_shell) + 0.5) * (hi - lo) / samples_per_shell
        f = np.asarray(prob_func(r,param_list), dtype=float)
        shell_avg[k] = np.average(f, weights=r)
    return shell_avg


def _bin_positions(positions, X, origin):
    """
    Assign each neuron to a grid bin of size X. 
    
    Args:
        positions (numpy.ndarray): (N, 2) array of (x, y) positions
        X (float): grid bin size used to bin both populations (in microns).
        origin (numpy.ndarray): (x, y) coordinates of the grid origin. If none, on prends the minimum (x, y) coordinates de l'argument positions. It is important to pass a shared origin when binning two populations that need to be compared by grid index.
        
    Returns:
        bins (dict): Dictionary of the form {(i, j): [neuron indices]}, where each key is a tuple representing the bin coordinates and each value is a list of the indices of the neurons contained in that bin. Only occupied bins (i.e. bins containing at least one neuron) are included.
        origin (numpy.ndarray): (x, y) coordinates of the grid origin. If no origin is provided as an argument, the function determines it automatically and returns it. 
    """
    if origin is None:
        origin = positions.min(axis=0)
    idx = np.floor((positions - origin) / X).astype(int)
    bins: Dict[Tuple[int, int], List[int]] = {}
    for n, (i, j) in enumerate(idx):
        bins.setdefault((int(i), int(j)), []).append(n)
    return bins, origin
    
    
    
