#this is the parser to get information from wannier90 and QE.
#it produce raw informaion for later conversion to hamiltonian and filter mask
from dataclasses import dataclass
import numpy as np
import os

@dataclass(frozen=True)
class HrData:
    """Raw content of a wannier90 seedname_hr.dat file.

    Attributes
    ----------
    header : str        First line of the file (write date).
    num_wann : int      Number of Wannier functions.
    nrpts : int         Number of Wigner–Seitz lattice vectors R.
    ndegen : (nrpts,) int      Degeneracy of each R.
    irvec : (nrpts, 3) int     R in units of a1, a2, a3.
    ham_r : (nrpts, num_wann, num_wann) complex, eV
        ham_r[iR, m, n] = <w_m,0|H|w_n,R>. NOT divided by ndegen.
        Orbital indices are 0-based (file index - 1).
    """
    header: str #header
    num_wann: int #number of wannier orbitals
    nrpts: int #number of real space lattice vector R
    ndegen: np.ndarray   # (nrpts,) int, Wigner–Seitz degeneracy of each R
    irvec: np.ndarray    # (nrpts, 3) int, R in units of a1, a2, a3
    ham_r: np.ndarray    # (nrpts, num_wann, num_wann) complex, eV, NOT divided by ndegen
                        # ham_r[iR, m, n] = <w_m,0|H|w_n,R>, indices 0-based


def read_hr(file_path: str | os.PathLike) -> HrData:
    #parse the wannier90_hr.dat file to get the raw information
    raise NotImplementedError("This method is not implemented yet.")