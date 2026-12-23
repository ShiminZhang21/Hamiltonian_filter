# Hamiltonian loader for Wannier functions
from .parser import read_hr
import numpy as np
import os

class Hamiltonian:
    """
    H(k) = sum_R exp(2*pi*i k*R)H(R), k and R in reduced coordinates. 
    ham_r[iR,m,n]=<w_m,0|H|w_n,R> in eV, already divided by ndegen
    """
    def __init__(self, irvec, ham_r):
        #==================================================
        #===== parameters initialization===================
        #==================================================
        #[TODO] Add any necessary initialization code for the hamiltonian
        self.irvec = np.asarray(irvec, dtype=int) #(nR, 3)
        self.ham_r = np.asarray(ham_r, dtype=complex) #(nR, nw, nw)

    @classmethod
    def from_wannier90(cls, hr_path: str | os.PathLike) -> "Hamiltonian":
        hr = read_hr(hr_path)
        return cls(hr.irvec, hr.ham_r / hr.ndegen[:, None, None]) #devide hamiltonian by its R degeneracy 

    @property
    def num_wann(self) -> int:
        #number of orbitals
        return self.ham_r.shape[1] 

    def hk(self, k) -> np.ndarray:
        """
        do fourier transformation from H(R)-> H(k)
        k: the k point list (nk, 3) in reduced (fractional) coordinates -> H(k): (nk,nw,nw) """
        phase = np.exp(2j* np.pi * np.atleast_2d(k) @ self.irvec.T) # (nk,3) @ (3, nrpts)=(nk, nrpts)
        return np.einsum("kr,rmn->kmn", phase, self.ham_r) #fourier: Sum_nrpts (nk,nrpts)* (nrpts, num_wann, num_wann) -> (nk, num_wann, num_wann)

    def bands(self, k) -> np.ndarray:
        """Eigenvalues in eV, sorted: (nk, nw)"""
        return np.linalg.eigvalsh(self.hk(k))
    
    def apply_mask(self, mask) -> "Hamiltonian":
        """NEW Hamiltonian with ham_r * mask.weight (element-wise)."""
        if not np.array_equal(mask.irvec, self.irvec) or mask.weight.shape != self.ham_r.shape:
            raise ValueError(f"mask '{mask.name}' does not match this Hamiltonian")
        return Hamiltonian(self.irvec.copy(), self.ham_r * mask.weight)