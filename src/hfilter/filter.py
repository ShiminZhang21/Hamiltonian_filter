"""Hopping mask = element-wise weight on H(R).

Contract (true after every method call):
weight : real (nR, nw, nw), aligned with irvec; 1 = keep, 0 = cut, else scale
Hermitian: weight[R, m, n] == weight[-R, n, m]
Applied as ham_r * weight (see Hamiltonian.apply_mask).
"""
import numpy as np

class Mask:
    def __init__(self, irvec, num_wann: int, name: str = "mask"):            
        self.irvec = np.asarray(irvec, dtype=int)                            # (nR, 3)
        self.num_wann = num_wann
        self.name = name
        self.weight = np.ones((len(self.irvec), num_wann, num_wann))         # 1 = keep
        idx = {tuple(R): i for i, R in enumerate(self.irvec.tolist())}       # a dictionary map (Rx,Ry,Rz) to iR index
        self._r_idx = idx                                                    # R -> iR
        self._minus = np.array([idx[tuple(-x for x in R)] for R in self.irvec.tolist()])
    @classmethod
    def for_hamiltonian(cls, ham, name="mask"):
        """build maks from hamiltonian"""
        return cls(ham.irvec, ham.num_wann, name)
    # ---------- primitives ----------
    def set_factor(self, R, m: int, n: int, factor: float = 0.0):
        """
        INPUT: 
        R=[Rx,Ry,Rz] in lattice unit; m, n: 0-based WF indices.
        factor: float, the weight apply on the target matrix element
        OUTPUT: 
        weight = factor on hopping (R, m, n) and its Hermitian partner (-R, n, m).
        """
        if not np.isreal(factor):
            raise ValueError("factor must be real (Hermiticity)")
        R = tuple(int(x) for x in R)
        if R not in self._r_idx:
            raise KeyError(f"R={R} not in irvec")
        iR = self._r_idx[R]
        self.weight[iR, m, n] = factor
        self.weight[self._minus[iR], n, m] = factor
        return self
    def set_all_factors(self, entries, factor: float = 0.0, label: str = "set_all"):
        """entries: [(R, m, n), ...]; each gets `factor` together with its partner."""
        for R, m, n in entries:
            self.set_factor(R, m, n, factor)
        return self
    def report(self, ham=None, label=str) -> str:
        """One line per entry with weight != 1. WF indices are 0-based.
        ham: also print |H_mn(R)| before masking; label: function n -> name of WF n."""
        hits = np.argwhere(self.weight != 1)                 # rows (iR, m, n)
        lines = [f"mask '{self.name}': {len(hits)} modified entries"]
        for iR, m, n in hits:
            t = "" if ham is None else f"  |H| = {abs(ham.ham_r[iR, m, n]):.4f} eV"
            lines.append(f"  R = {str(self.irvec[iR]):<10} {label(m):>9} (WF {m:>2}) - "
                        f"{label(n):<9} (WF {n:>2})  x {self.weight[iR, m, n]:g}{t}") 
        return "\n".join(lines)

##Mask type: dz orbital verticle bond between Fe: 
def vertical_bonds(irvec, lattice, centres, wfs, max_dist: float, z_tol: float = 0.99):
    """Bonds between the WFs in `wfs` that are nearly parallel to z and short enough.
    wfs: the range of wavefnuction of choice. 
    Bond vector d = R.lattice + centres[n] - centres[m]; keep 0 < |d| <= max_dist (Å)
    and |d_z|/|d| >= z_tol. RETURN: [(R, m, n), ...], 0-based, for Mask.set_all_factors.
    """
    out = []
    for R in np.asarray(irvec):
        for m in wfs:
            for n in wfs:
                d = R @ lattice + centres[n] - centres[m]
                r = np.linalg.norm(d)
                if 1e-3 < r <= max_dist and abs(d[2]) / r >= z_tol:
                    out.append((tuple(int(x) for x in R), m, n))
    return out 