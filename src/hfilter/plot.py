#wave function plotter for band structure
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
from .parser import read_k_path, read_labelinfo

@dataclass(frozen=True)
class KPath:
    """
    prepare K path information for plotting. 
    k (nk,3) reduced; x (nk,) plot coordinate; ticks (nlab,) x of labels."""
    k: np.ndarray            # (nk, 3)  k-points in reduced coords, which you feed to hr.bands(k)
    x: np.ndarray            # (nk,)    horizontal plot coordinate for each k-point
    ticks: np.ndarray        # (nlab,)  x-positions of the high-symmetry labels
    tick_labels: list[str]   # (nlab,)  label text, e.g. ["Γ", "X", "M", "Γ"]

    @classmethod
    def from_wannier90(cls, kpt_path, labelinfo_path, equal_segments=True) -> "KPath":
        """Build from kpt_path: seedname_band.kpt + labelinfo_path: seedname_band.labelinfo.dat.
        Usage: kpath = KPath.from_wannier90("FeSn_band.kpt", "FeSn_band.labelinfo.dat")
        """
        k = read_k_path(kpt_path)
        labels, idx = read_labelinfo(labelinfo_path)
        if idx.min() < 0 or idx.max() >= len(k):
            raise ValueError(f"label index out of range for {len(k)} k-points")
        return cls.from_points(k, labels, idx, equal_segments)
    @classmethod
    def from_points(cls, k, labels, idx, equal_segments=True):
        """idx: 0-based k index of each label (from read_labelinfo).
        equal_segments=True: every segment width 1 (reference style);
        False: x = cumulative |Δk| in reduced units."""
        k = np.asarray(k, float)
        if equal_segments:
            x = np.interp(np.arange(len(k)), idx, np.arange(len(idx)))
        else: 
            x = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(k, axis=0), axis=1))])
        labels = ["Γ" if s.upper() in ("G", "GAMMA") else s for s in labels]
        return cls(k, x, x[idx], labels)

def plot_bands(hams, kpath, labels=None, ref_bands=None, ref_label="Wannier90",
                e_fermi=0.0, ylim=(-1.5, 1.5), ax=None, colors=None):
    """Plot bands of each Hamiltonian in `hams` along `kpath`.

    ref_bands : (nk, nb) eV on the SAME k points, or None to skip
                (e.g. read_band_dat output). Drawn grey, solid, underneath.
    Energies are shifted by e_fermi. Returns ax.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    labels = labels or [f"H{i}" for i in range(len(hams))]
    colors = colors or ["tab:orange", "tab:blue", "tab:red", "tab:green"]
    x = kpath.x

    if ref_bands is not None:
        ax.plot(x, ref_bands - e_fermi, color="0.45", lw=1.6)
        ax.plot([], [], color="0.45", lw=1.6, label=ref_label)   # one legend entry

    for ham, lab, c in zip(hams, labels, colors):
        E = ham.bands(kpath.k) - e_fermi
        ax.plot(x, E, "--", color=c, lw=1.1)
        ax.plot([], [], "--", color=c, lw=1.1, label=lab)

    for t in kpath.ticks:
        ax.axvline(t, color="k", lw=0.5)
    ax.axhline(0, color="k", ls=":", lw=0.6)
    ax.set_xticks(kpath.ticks, kpath.tick_labels)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(*ylim)
    ax.set_ylabel(r"E $-$ E$_F$ (eV)")
    ax.legend(loc="lower right", fontsize=9)
    return ax

def plot_fat_bands(e, weight, kpath, e_fermi=0.0, ylim=(-1.5, 1.5), ax=None, title=None,
                    cmap="Blues", size=9):
    """Bands in grey; every (k, E_n) point coloured by weight[k, n] (0..1).
    e, weight: (nk, nb) on kpath.k. RETURN (ax, scatter) -- pass scatter to fig.colorbar."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.8))
    E = e - e_fermi
    ax.plot(kpath.x, E, color="0.85", lw=0.6, zorder=1)
    X = np.repeat(kpath.x[:, None], E.shape[1], axis=1)
    o = np.argsort(weight, axis=None)                       # large weights drawn last (on top)
    sc = ax.scatter(X.ravel()[o], E.ravel()[o], c=weight.ravel()[o], s=size, cmap=cmap,
                    vmin=0, vmax=1, lw=0, zorder=2)
    for t in kpath.ticks:
        ax.axvline(t, color="0.7", lw=0.5)
    ax.axhline(0, color="k", ls=":", lw=0.6)
    ax.set_xticks(kpath.ticks, kpath.tick_labels)
    ax.set_xlim(kpath.x[0], kpath.x[-1]); ax.set_ylim(*ylim)
    ax.set_ylabel(r"E $-$ E$_F$ (eV)")
    if title:
        ax.set_title(title, fontsize=10)
    return ax, sc