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
    """Read a wannier90 seedname_hr.dat file.
    Raises
    ------
    ValueError  if the file is truncated or the (R, m, n) ordering is not the
                wannier90 one.
    """

    #parse the wannier90_hr.dat file to get the raw information
    with open(file_path) as f:
        header = f.readline().strip() #first line for header
        num_wann = int(f.readline()) #second line for num_wann
        nrpts = int(f.readline()) #third line for number of R
        ndegen = []
        # read the list of degeneracy for each R
        while len(ndegen) < nrpts:
            line = f.readline()
            if not line:
                raise ValueError(f"{file_path}: EOF while reading ndegen")
            ndegen.extend(int(x) for x in line.split())
        if len(ndegen) != nrpts:
            raise ValueError(f"{file_path}: ndegen list is not completed, current length:{len(ndegen)}, expected length: {nrpts}")
        ndegen = np.array(ndegen, dtype=int)
        # matrix block: R1 R2 R3 m n ReH ImH, continued from current file position; data shape [[R1,R2,...m,..ImH],...]
        data = np.loadtxt(f, ndmin=2)

    #check data shape:
    n_rows = nrpts * num_wann**2 #expected length of matrix element number
    if data.shape != (n_rows, 7):
        raise ValueError(f"{file_path}: expected ({n_rows},7) matrix rows, got {data.shape}")
    # File order: m fastest, then n, then R  ->  reshape gives [iR, n, m, col]
    blocks = data.reshape(nrpts, num_wann, num_wann, 7) #reshape make block[R][n][m] to give certain row.
    blocks = blocks.transpose(0, 2, 1, 3) #switch the 1st and 2nd index, [iR, m, n, col]; 

    #the (R1,R2,R3) for each R
    irvec = blocks[:, 0, 0, :3].astype(int) # this give a list of irvec[iR]=[R1,R2,R3] of this iR index
    ham_r = (blocks[..., 5] + 1j * blocks[..., 6]) #ham_r[iR, m, n], (m,n) order is  11 12 13 14... 21 22 23 24...

    #order check: 
    idx = np.arange(1, num_wann + 1)
    if not (np.all(blocks[..., 3] == idx[None, :, None]) and      # m on axis 1 
            np.all(blocks[..., 4] == idx[None, None, :])):         # n on axis 2
        raise ValueError(f"{file_path}: (m, n) ordering is not wannier90's")
    if not np.all(blocks[..., :3] == irvec[:, None, None, :]): 
        raise ValueError(f"{file_path}: R is not constant within a block")

    return HrData(header=header, num_wann=num_wann, nrpts=nrpts,
                    ndegen=ndegen, irvec=irvec, ham_r=np.ascontiguousarray(ham_r)) #contiguousearray for performance and memory layout