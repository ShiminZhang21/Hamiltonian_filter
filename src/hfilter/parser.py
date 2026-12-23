#this is the parser to get information from wannier90 and QE.
#it produce raw informaion for later conversion to hamiltonian and filter mask
from dataclasses import dataclass
import numpy as np
import os
import pandas as pd
from scipy.io import FortranFile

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

def read_labelinfo(file_path) -> tuple[list[str], np.ndarray]:
    """
    Read the label info for band structures
    seedname_band.labelinfo.dat -> (labels, idx), idx 0-based k index.
    RETURN: 
    [list of label], [list of k index at those label]"""
    labels, idx = [], []
    with open(file_path) as f:
        for line in f:
            s = line.split()
            if s:
                labels.append(s[0])
                idx.append(int(s[1]) - 1)
    return labels, np.array(idx, dtype=int)

def read_k_path(file_name: str | os.PathLike) -> np.ndarray:
    """
    Load the coordinate of the k point from seedname_band.kpt
    k: the k point list (nk, 3) in reduced (fractional) coordinates
    """
    with open(file_name) as f:
        nk = int(f.readline())
        k = np.loadtxt(f, ndmin=2)[:, :3]
    if k.shape != (nk, 3):
        raise ValueError(f"{file_name}: header says {nk} k-points, found {k.shape[0]}")
    return k # (nk, 3); col 4 is weight

def read_band_dat(file_path) -> tuple[np.ndarray, np.ndarray]:
    """
    Read the band structure data from wannier output
    seedname_band.dat -> (x, E): x (nk,), E (nk, nbands) in eV.
    File = one block per band (x, E), blocks separated by blank lines.
    RETURN: x (nk,) , E (nk, nbands)
    """
    data = np.loadtxt(file_path)                 # blank lines are skipped
    x_all = data[:, 0]
    nk = int(np.argmax(x_all[1:] < x_all[:-1])) + 1   # x restarts at band 2
    return x_all[:nk], data[:, 1].reshape(-1, nk).T

#-------Orbital and atom information parser-----
def _read_block(lines: list[str], name: str, file_path) -> list[list[str]]:
    """Split lines between 'begin name' and 'end name' (comments already stripped)."""
    i = next((i for i, l in enumerate(lines) if l.lower() == f"begin {name}"), None)
    if i is None:
        raise ValueError(f"{file_path}: no 'begin {name}' block")
    j = next((j for j in range(i + 1, len(lines)) if lines[j].lower() == f"end {name}"), None)
    if j is None:
        raise ValueError(f"{file_path}: 'begin {name}' has no matching 'end {name}'")
    return [l.split() for l in lines[i + 1:j] if l] ##get the splitted line by space for lines within blocks

def read_win_geometry(file_path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    read the lattice parameter, species list, and fraction coordinate from win file
    RETURN
    lattice: 3x3 array with each vector the lattice[i,:]
    species: species[i]=str(atom type)
    frac_coord: atom coordinate in frction, frac_coord[i:]=[x,y,z] for atom i
    """
    with open(file_path) as f:
        lines = [l.split("!")[0].strip() for l in f] #reomve comment after !, and remove space

    cell = _read_block(lines, "unit_cell_cart", file_path)
    unit = cell[0][0].lower() if len(cell) == 4 else "ang"
    lattice = np.array(cell[-3:], dtype=float) # last 3 rows skip the "Ang" line
    if unit.startswith("bohr"):
        lattice *= 0.529177210903        

    atoms = _read_block(lines, "atoms_frac", file_path)
    species = np.array([a[0] for a in atoms])
    frac_coord = np.array([a[1:4] for a in atoms], dtype=float)
    return lattice, species, frac_coord

def read_centres_xyz(path, num_wann: int | None = None) -> np.ndarray:
    """seedname_centres.xyz -> WF centres (nw, 3), Cartesian Å, in WF order.
    File: line 1 = number of entries (WFs + atoms), line 2 = comment,
    then 'X x y z' per WF followed by one line per atom (ignored)."""
    with open(path) as f:
        n_entries = int(f.readline())                         
        f.readline()                                          # comment
        rows = [l.split() for l in f if l.strip()]
    if len(rows) != n_entries:
        raise ValueError(f"{path}: header says {n_entries} entries, found {len(rows)}")
    centres = np.array([r[1:4] for r in rows if r[0] == "X"], dtype=float)
    if num_wann is not None and len(centres) != num_wann: 
        raise ValueError(f"{path}: expected {num_wann} WF centres, found {len(centres)}")
    return centres


def read_nnkp_projections(file_path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """read the 'projection' block from seedname.nnkp -> trial orbitals g_m
    Per projection 2 lines: 
        A: x y z l mr r : site(fractional coordinate), wannier90 l and mr, radial type
        B: zaxis(3) xaxis(3) zona: orbital frame, radial decay(Angstrom^-1)
    RETURN: site (ng, 3) frac, l (ng, ) int, mr (ng, ) int
    usage: site, l, mr = read_nnkp_projections("../../FeSn.nnkp") 
        site is the site coordinate in frac coordinate. 
        l: angular momentum
        mr: orbita type, for l=2, mr=1..5 = dz2, dxz, dyz, dx2-y2, dxy;
            for l=1, mr=1...3 = pz, px, py
    """
    with open(file_path) as f:
        lines = [line.strip() for line in f]
    rows = _read_block(lines, 'projections', file_path)

    ng = int(rows[0][0]) #the number of trial orbitals g_m 
    if len(rows) != 1+ 2*ng:
        raise ValueError(f"{file_path}: expected {2*ng} projection lines, found {len(rows) - 1}")
    a, b = rows[1::2], rows[2::2]
    site = np.array([r[:3] for r in a], dtype=float) #line 1 first 3 column is fractionl coord of site
    l = np.array([r[3] for r in a], dtype=int) #line 1 4th column is angular momentum L 
    mr = np.array([r[4] for r in a], dtype=int) #line 1 5th column is mr for orbital

    axes = np.array([r[:6] for r in b], dtype=float) #z axis and x axis definition for local reference frame
    if not np.allclose(axes, [0, 0, 1, 1, 0, 0]):
        raise ValueError(f"{file_path}: projections with rotated local axes are not supported")
    return site, l, mr
        
def read_amn(file_path) -> np.ndarray:
    """
    seedname.amn -> A (nk, nb, ng) complex. this is the wannier function projection to the initial trial function: 
    header row gives (nb, nk, ng) number of band, k, trial wfc
    data rows: b m k Re Im = band, projection, k
    A(k,b,m) = <psi_bk|g_m>, 0-based
    To get the projection from wannier function to trial: Pmn = <g_m|w_n> = (1/Nk)sum_k sum_b A*_bm(k) V_bn(k)
    """
    with open(file_path) as f:
        f.readline()
        nb, nk, ng = (int(x) for x in f.readline().split()) #2nd line = <number of KS band> <number of k point> <number of trial functions>
        data = pd.read_csv(f, sep=r"\s+", header=None).to_numpy()
    if data.shape !=(nb*nk*ng,5):
        raise ValueError(f"{file_path}: expected ({nb*nk*ng},5) rows, got {data.shape}")
    blocks = data.reshape(nk, ng, nb, 5)
    #check the reshape
    if not (np.all(blocks[...,0] == np.arange(1, nb + 1)) and  
            np.all(blocks[...,1] == np.arange(1, ng + 1)[:, None]) and 
            np.all(blocks[...,2] == np.arange(1, nk + 1)[:, None, None])):
        raise ValueError(f"{file_path}: (b, m, k) ordering is not wannier90's ")
    A = blocks[..., 3] + 1j * blocks[...,4] #make it the complex number
    return A.transpose(0,2,1) #the shape of A is now (nk, nb, ng), give a complex number for projection


#read the .cnk for rotation matrix:
@dataclass(frozen=True)
class ChkData:
    """
    Gauge matrices from seedname.chk (disentangled run)
    lwindow : (nk, nb) bool          band b is inside the outer window at k
    ndimwin : (nk,) int              number of bands in the window at k
    u_dis   : (nk, nb, nw) complex   rows = WINDOW bands (first ndimwin[k] used)
    u       : (nk, nw, nw) complex
    """
    lwindow: np.ndarray
    ndimwin: np.ndarray
    u_dis: np.ndarray
    u: np.ndarray    
    
def read_chk(file_path) -> ChkData:
    """Read the gauge matrices from a wannier90 v3 seedname.chk (Fortran unformatted)."""
    with FortranFile(file_path, "r") as f:
        f.read_record("S1")                      # header
        nb = int(f.read_ints("i4")[0])           # num_bands
        f.read_ints("i4")                        # num_exclude_bands
        f.read_record("i4")                      # exclude list
        f.read_reals("f8")                       # real lattice
        f.read_reals("f8")                       # reciprocal lattice
        nk = int(f.read_ints("i4")[0])           # num_kpts
        f.read_ints("i4")                        # mp_grid
        f.read_reals("f8")                       # k-points
        f.read_ints("i4")                        # nntot
        nw = int(f.read_ints("i4")[0])           # num_wann
        f.read_record("S1")                      # checkpoint name
        if not f.read_ints("i4")[0]:             # have_disentangled
            raise ValueError(f"{file_path}: no disentanglement data, not supported")
        f.read_reals("f8")                       # omega_invariant
        # Fortran: first index fastest -> reverse the shape, then transpose
        lwindow = f.read_ints("i4").reshape(nk, nb) != 0
        ndimwin = f.read_ints("i4")
        u_dis = f.read_record("c16").reshape(nk, nw, nb).transpose(0, 2, 1)
        u = f.read_record("c16").reshape(nk, nw, nw).transpose(0, 2, 1)
    return ChkData(lwindow=lwindow, ndimwin=ndimwin, u_dis=u_dis, u=u)
