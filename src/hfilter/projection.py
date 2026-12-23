"""Band character: weight of each eigenstate of H(k) on groups of WFs or on given states."""
import numpy as np


def eig(ham, k):
    """Eigen-decomposition of H(k).
    k: (nk, 3) reduced coords. RETURN e (nk, nw) eV ascending, v (nk, nw, nw); v[i, :, n] = 
state n at k_i
    in the WF (Bloch-sum) basis."""
    return np.linalg.eigh(ham.hk(k))
    

def group_weights(v, groups):
    """Weight of every eigenstate on each group of WFs.
    v: (nk, nw, nb) from eig. groups: {name: list of 0-based WF indices}.
    RETURN {name: (nk, nb)}, w = sum_{x in group} |v[x, n]|^2 (0..1).
    Raises ValueError for an empty group or an index outside 0..nw-1."""
    nw = v.shape[1]
    out = {}
    for name, idx in groups.items():
        idx = np.asarray(idx, int)
        if idx.size == 0 or idx.min() < 0 or idx.max() >= nw:
            raise ValueError(f"group '{name}': indices must be non-empty and in 0..{nw - 1}")
        out[name] = (np.abs(v[:, idx, :]) ** 2).sum(axis=1)
    return out
    

def state_weights(v, states):
    """Weight of every eigenstate on span{phi_j(k)}.
    states: (nk, nw, m), columns orthonormal at each k (e.g. the kagome ψ-).
    RETURN (nk, nb) = sum_j |<phi_j|ψ_n>|^2."""
    return (np.abs(np.einsum("kwj,kwn->kjn", np.conj(states), v)) ** 2).sum(axis=1)
    

def average_degenerate(e, weights, tol=2e-3):
    """Replace the weights of (near-)degenerate bands (gap < tol eV) by their subspace average.
    The average = trace of the projector / size, independent of the eigensolver's basis.
    weights: {name: (nk, nb)}. RETURN new dict (input unchanged)."""
    out = {name: w.copy() for name, w in weights.items()}
    for i in range(e.shape[0]):
        edges = np.flatnonzero(np.diff(e[i]) >= tol) + 1        # where a new subspace starts
        for blk in np.split(np.arange(e.shape[1]), edges):
            if blk.size > 1:
                for w in out.values():
                    w[i, blk] = w[i, blk].mean()
    return out