"""
Bin pair method, variant of the shell method WITHOUT shell averaging

Instead of the shell-averaged probability (Eq. 1), the probability of a bin pair is the
probability function evaluated at the actual distance between the two bin centers.
"""
from __future__ import annotations
import numpy as np
from typing import Callable, Optional, Dict, List, Tuple
from scipy.spatial import cKDTree

class BinPairMethodConnector:
    """
    Efficient generation of probabilistic connectivity between two neuronal populations embedded in
    a 2D cortical plane. Neurons are binned on a regular grid and the probability of a connection
    between a source bin and a target bin is the probability function evaluated at the distance between
    the two bin centers.
    """

    def __init__(
        self,
        source_pos: np.ndarray,
        target_pos: np.ndarray,
        X: float,
        prob_func: Callable[[np.ndarray], np.ndarray],
        param_list: list,
        prob_cutoff: float,
        rng: Optional[np.random.Generator] = None,
    ):
        """
        source_pos, target_pos : Two (N, 2) arrays of (x, y) positions
        X : grid bin size used to bin both populations (in microns).
        prob_func : vectorised callable prob_func(distance_array, param_list) -> probability_array
        param_list: list of parameters required for the probability function
        prob_cutoff : Minimum connection probability, evaluated at the distance between bin centres,
            for a bin pair to be considered. Bin pairs with a lower probability are not connected.
            Set to 0 to disable (then every bin pair is considered, which is slow for large tissues).
        rng (Optional): numpy random Generator. For reproducible connectivity, initialize rng with
            a fixed seed, e.g. rng = np.random.default_rng(12345)
        """
        self.source_pos = np.asarray(source_pos, dtype=float)
        self.target_pos = np.asarray(target_pos, dtype=float)
        self.X = float(X)
        self.prob_func = prob_func
        self.param_list = param_list
        self.prob_cutoff = prob_cutoff
        self.rng = rng if rng is not None else np.random.default_rng()

    def _cutoff_radius(self, n_points: int = 20001):
        """
        Largest distance at which the probability function is still >= prob_cutoff. It is the search
        radius of the KD-tree. Found numerically on a fine grid of distances, so that it also works for
        non-monotonic probability functions (the farthest distance above the cutoff is used).

        The grid goes up to the largest possible distance between two bin centres: the largest distance
        between the two populations plus one bin diagonal (each bin centre is at most half a diagonal from
        its neurons).

        Returns the radius (microns), or None if the probability never reaches prob_cutoff.
        """
        span = np.maximum(self.source_pos.max(axis=0) - self.target_pos.min(axis=0),
                          self.target_pos.max(axis=0) - self.source_pos.min(axis=0))
        r_max = float(np.linalg.norm(span) + self.X * np.sqrt(self.source_pos.shape[1]))
        r = np.linspace(0.0, r_max, n_points)
        f = np.asarray(self.prob_func(r, self.param_list), dtype=float)
        above = np.nonzero(f >= self.prob_cutoff)[0]       # with prob_cutoff = 0 every distance qualifies
        if len(above) == 0:
            return None
        return float(r[above.max()] + (r[1] - r[0]))        # one grid step of margin

    def _prepare(self):
        """
        1) bin both populations on one shared grid
        2) find the search radius set by the probability cutoff

        Returns:
            src_bins: Dictionary {(i, j): [indices of the source neurons in the bin]} of occupied source bins.
            origin: numpy.ndarray with the (x, y) coordinates of the grid origin (in microns).
            tgt_bins_arr: Dictionary {(i, j): numpy.ndarray of target neuron indices} of occupied target bins.
            r_cut (float or None): search radius in microns, None if no bin pair can be connected.
        """
        combined_min = np.minimum(self.source_pos.min(axis=0), self.target_pos.min(axis=0))
        src_bins, origin = _bin_positions(self.source_pos, self.X, origin=combined_min)
        tgt_bins, _ = _bin_positions(self.target_pos, self.X, origin=combined_min)
        tgt_bins_arr = {b: np.asarray(v) for b, v in tgt_bins.items()}

        r_cut = self._cutoff_radius()
        return src_bins, origin, tgt_bins_arr, r_cut

    def build_kdtree(self, allow_self_connections: bool = False):
        """
        A KD-tree built on the occupied bin centres is used to find neighbouring bins. For every retained
        source-target bin pair, the connection probability is the probability function evaluated at the
        distance between the two bin centres. For each source neuron, the number of target neurons to
        connect within the target bin is then drawn from a binomial distribution with this probability.

        Args:
            allow_self_connections (bool): If `False`, self-connections are removed when the source and
                target populations are identical.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray]: source and target neuron indices of each connection.
        """
        src_bins, origin, tgt_bins_arr, r_cut = self._prepare()
        if r_cut is None:
            return np.array([], dtype=int), np.array([], dtype=int)   # no connections are possible

        src_keys = list(src_bins.keys())
        tgt_keys = list(tgt_bins_arr.keys())
        src_centers = origin + (np.array(src_keys, dtype=float) + 0.5) * self.X
        tgt_centers = origin + (np.array(tgt_keys, dtype=float) + 0.5) * self.X

        pairs = cKDTree(src_centers).sparse_distance_matrix(
            cKDTree(tgt_centers), max_distance=r_cut, output_type="ndarray")
        pi, pj, pd = pairs["i"], pairs["j"], pairs["v"]

        F_all = np.asarray(self.prob_func(pd, self.param_list), dtype=float)
        if self.prob_cutoff > 0:
            keep = F_all >= self.prob_cutoff      # also removes the pairs between r_cut and the margin,
            pi, pj, F_all = pi[keep], pj[keep], F_all[keep]   # and handles non-monotonic functions

        order = np.argsort(pi, kind="stable")
        pi, pj, F_all = pi[order], pj[order], F_all[order]
        src_arrs = [np.asarray(src_bins[b]) for b in src_keys]
        tgt_arrs = [tgt_bins_arr[b] for b in tgt_keys]
        same_population = np.array_equal(self.source_pos, self.target_pos)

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

            if not allow_self_connections and same_population:
                keep = chosen_s != chosen_t
                chosen_s, chosen_t = chosen_s[keep], chosen_t[keep]
            edges_src.append(chosen_s)
            edges_tgt.append(chosen_t)
        if edges_src:
            return np.concatenate(edges_src), np.concatenate(edges_tgt)
        return np.array([], dtype=int), np.array([], dtype=int)

def _bin_positions(positions, X, origin=None):
    """
    Assign each neuron to a grid bin of size X.

    Args:
        positions (numpy.ndarray): (N, 2) array of (x, y) positions
        X (float): grid bin size (in microns).
        origin (numpy.ndarray or None): (x, y) of the grid origin. If None, the minimum (x, y) of `positions`
            is used. Pass a shared origin when binning two populations that are compared by grid index.

    Returns:
        bins (dict): {(i, j): [neuron indices]} for the occupied bins only.
        origin (numpy.ndarray): the origin used.
    """
    if origin is None:
        origin = positions.min(axis=0)
    idx = np.floor((positions - origin) / X).astype(int)
    bins: Dict[Tuple[int, int], List[int]] = {}
    for n, (i, j) in enumerate(idx):
        bins.setdefault((int(i), int(j)), []).append(n)
    return bins, origin
