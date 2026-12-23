"""WF index -> (atom, orbital), derived from the wannier90 output files."""
from pathlib import Path
import numpy as np
from .parser import (read_amn, read_centres_xyz, read_chk,
                    read_nnkp_projections, read_win_geometry)

ORB_NAMES = {1: ("pz", "px", "py"),                          # wannier90 l=1, mr=1..3
            2: ("dz2", "dxz", "dyz", "dx2-y2", "dxy")}      # wannier90 l=2, mr=1..5

class WannierOrbitals:
    """What each Wannier function (WF) is and where it sits. Indices are 0-based.
    
    orb = WannierOrbitals(root="path/to/dp48_dn", seedname="FeSn")
    """

    def __init__(self, root, seedname: str, verbose: bool = True):
        self.root = Path(root)
        self.seedname = seedname
        self.verbose = verbose
        # 1. raw file content
        self._load()
        # 2. derived information
        self.P = self.compute_projection()                   # (ng, nw) complex, projection from <g_m|w_n>
        self.weight = self._character_weight()               # (ng, nw), the normalized projection weight on each trial wfc
        self.trial = self.weight.argmax(axis=0)              # (nw,) the index of dominant g_m of each WF
        self.atom, self.dist = self.match_atoms(self.centres)   # (nw,), (nw,) Å
        self._check_sites()

    # -----------1. Loading ---------------
    def _read(self, reader, suffix: str, what:str):
        """Report, then call reader(root/seedname+suffix)"""
        path = self.root / f"{self.seedname}{suffix}"
        if self.verbose:
            print(f"loading {what} from {path}", flush=True)
        return reader(path)
    def _load(self):
        #load lattice information from .win
        self.lattice, self.species, self.atom_frac = self._read(
            read_win_geometry, ".win", "lattice and atom"
        )
        #load trial orbital g_m information from .nnkp
        self.site, self.l, self.mr = self._read(
            read_nnkp_projections, ".nnkp", "trial orbitals g_m"
        )
        #load WF center: 
        self.centres = self._read(read_centres_xyz, "_centres.xyz", "WF centres")
        #load U matrix: 
        self.chk = self._read(read_chk, ".chk", "U matrices")
        #load projection of guess orbital to KS orbital:
        self.A = self._read(read_amn, ".amn", "projections A")

        #the file must describe the same run: 
        nk, nb, nw = self.chk.u_dis.shape
        if self.A.shape != (nk, nb, len(self.l)):
            raise ValueError(f"amn shape {self.A.shape} doesn't match chk/nnkp ({nk, nb, len(self.l)})")
        if len(self.centres) != nw:
            raise ValueError(f"{len(self.centres)} WF centers, but chk has {nw} WFs")
    @property
    def num_wann(self) -> int:
        return self.chk.u.shape[2]
    # ---------- 2. which orbital ----------
    def compute_projection(self) -> np.ndarray:
        """P[m, n] = <g_m|w_n> = (1/Nk) sum_k sum_b conj(A[k,b,m]) V[k,b,n],  V = U_dis U."""
        nk, nb, _ = self.A.shape
        V = np.zeros((nk, nb, self.num_wann), dtype=complex)
        for k in range(nk):                                  # window rows -> true band rows
            V[k, self.chk.lwindow[k]] = self.chk.u_dis[k, :self.chk.ndimwin[k]] @ self.chk.u[k]
        return np.einsum("kbm,kbn->mn", self.A.conj(), V) / nk
        
    def _character_weight(self) -> np.ndarray:
        """|P_mn|^2 / sum_m |P_mn|^2: share of trial orbital m in WF n (columns sum to 1)."""
        p2 = np.abs(self.P) ** 2
        return p2 / p2.sum(axis=0)
    # ---------- 3. which atom ----------
    def match_atoms(self, points, tol: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
        """Nearest atom, modulo lattice vectors, of each Cartesian point (Å).
        RETURN: atom index (n,), distance (n,) in Angtrom."""
        frac = points @ np.linalg.inv(self.lattice)
        d = frac[:, None, :] - self.atom_frac[None, :, :]    # (n, natom, 3)
        d -= np.round(d)                                     # remove lattice vectors
        dist = np.linalg.norm(d @ self.lattice, axis=-1)     # (n, natom), Å
        if dist.min(axis=1).max() > tol:
            raise ValueError(f"a point is more than {tol} Å from every atom")
        return dist.argmin(axis=1), dist.min(axis=1) #atom index of closest atom to center, minimum distance in A
    
    def _check_sites(self):
        """The WF centre and its dominant trial orbital must be on the same atom."""
        site_atom, _ = self.match_atoms(self.site @ self.lattice)
        bad = np.flatnonzero(self.atom != site_atom[self.trial])
        if len(bad):
            raise ValueError(f"WFs {bad} (0-based): centre and trial orbital on different atoms")
    # ---------- 4. names and search ----------
    def atom_name(self, i: int) -> str:
        """ i: given atom index. return string for atom name
        Fe1', 'Fe2', ..., 'Sn1': numbered from 1 within each element."""
        return f"{self.species[i]}{np.sum(self.species[:i + 1] == self.species[i])}"
        
    def orb_name(self, n: int) -> str:
        """
        given wannier WF index n, return orbital type name
        """
        m = self.trial[n] #wannier w_n orbital is dominated by mth trial function
        return ORB_NAMES[self.l[m]][self.mr[m] - 1] #return orbital of this trial function. 
        
    def label(self, n: int) -> str:
        """ given index n for wannier function, return atom type and orbital name
        Label of WF n (0-based), e.g. label(0) -> 'Fe1 dz2'."""
        return f"{self.atom_name(self.atom[n])} {self.orb_name(n)}"
        
    def find(self, atom: str | None = None, orb: str | None = None) -> list[int]:
        """0-based WF indices. atom: element 'Fe' or single atom 'Fe1'; None = any."""
        return [n for n in range(self.num_wann)
                if atom in (None, self.species[self.atom[n]], self.atom_name(self.atom[n]))
                and orb in (None, self.orb_name(n))]

    # ---------- 5. report ----------
    def report(self) -> str:
        """Table with one line per WF: index (0-based), centre (Cartesian Å), atom,
        l and mr of the dominant trial orbital (wannier90 numbering), orbital name,
        and its weight |P_mn|^2 / sum_m |P_mn|^2 (1 = pure)."""
        lines = [f"{'WF':>3}  {'centre x':>9} {'y':>9} {'z':>9}  {'atom':<5} {'l':>2} {'mr':>3}  {'orbital':<7} {'weight':>6}"]
        for n in range(self.num_wann):
            x, y, z = self.centres[n]
            m = self.trial[n]
            lines.append(f"{n:>3}  {x:9.4f} {y:9.4f} {z:9.4f}  {self.atom_name(self.atom[n]):<5} "
                         f"{self.l[m]:>2} {self.mr[m]:>3}  {self.orb_name(n):<7} {self.weight[m, n]:6.3f}")
        return "\n".join(lines)
