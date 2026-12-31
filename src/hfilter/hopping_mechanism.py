"""Hopping mechanism: where do the hoppings carry a given real-space state?

Formula
    H[j, t] = H_nm(R_j - R)                     bond from source j = (m, R_j) to target t = (n, R)
    A[j, t] = H[j, t] W_j                       amplitude carried by this bond
    S[t]    = sum_j |A[j, t]|                   what could arrive at the target without cancellation
    T[t]    = |sum_j A[j, t]|                   what really arrives, = |(H W)_n(R)|

    One bond cannot cancel alone: cancellation belongs to the TARGET, where several bonds meet.
        weak         S small                    the hoppings to this target are small
        frustrated   S large, T/S near 0        strong bonds, cancelled by the signs of W
        leak         S large, T/S not small     strong bonds, not cancelled: W spreads to this target

    W is an exact eigenstate (flat band) if both hold:
        on every other site    T = 0
        on the sources         (H W)_j / W_j = the same energy E on every site (site_energies)

Workflow
    1. split_state        state {(m, R): amplitude} -> source list + amplitudes W
    2. reachable_sites    H -> all sites (n, R) the sources can hop to, sources excluded
       sites_within       keep those within a distance; any other choice is a list comprehension:
                              [(n, R) for n, R in sites if R[2] == 0]
                              [(n, R) for n, R in sites if n in sn_list]
    3. hopping_matrix     source list, target list -> H[j, t]
       hopping_map        the same together with W -> HoppingMap with A, S, T
       internal_map       HoppingMap of the bonds AMONG the sources (targets = sources)
    4. classify, site_energies, report_targets, report_bonds, plot_cancellation, plot_target

Input state
    Any state: largest_terms(W) from Real_space.py, a hand-written cluster, one orbital, ...
    This file does not know about k points. If W repeats along a direction (made at fixed k3), write
    out the copies, band_to_real_space(..., cells=(n1, n2, n3)) with n3 >= 2 max|R3| + 1, and use only
    targets in the middle cell (R[2] == 0). Otherwise bonds are missing at the cut and a cancelled
    target looks like a leak.

Conventions
    A site is (m, (R1, R2, R3)): WF index (0-based) and cell. Energies in eV.
    H_mn(R) = <m,0|H|n,R> as in hamiltonian.py.
    ns = number of sources, nt = number of targets, nw = number of WFs.
    A, S, T are proportional to W: normalise W first (norm 1 in one cell if W repeats).
    S depends on the choice of orbital axes (px, py); sqrt(sum T^2) over a whole p or d shell does not.
"""
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt

CLASSES = ("weak", "frustrated", "leak")
CLASS_COLORS = {"weak": "#b5b3ab", "frustrated": "#008a17", "leak": "#191919"}   # also used in Plot_real_space.py
_PLUS, _MINUS, _INK = "#ec4647", "#257de0", "#0b0b0b"


def _site(m, R):
    """(m, R) with plain int entries, so that sites can be compared."""
    return int(m), tuple(int(x) for x in R)


# ==================================================
# ===== 1. sources =================================
# ==================================================
def split_state(state):
    """
    Separate a state into its sites and its amplitudes.

    INPUT
        state   : dict {(m, (R1, R2, R3)): amplitude}
                  or list [(m, (R1, R2, R3), amplitude), ...] = output of largest_terms
    OUTPUT
        sources : list [(m, (R1, R2, R3)), ...], length ns
        W       : complex array (ns,), amplitude on each source
    ERROR
        ValueError if the state is empty or a site appears twice
    """
    terms = [(m, R, x) for (m, R), x in state.items()] if isinstance(state, dict) else list(state)
    sources = [_site(m, R) for m, R, _ in terms]
    if not sources:
        raise ValueError("state is empty")
    if len(set(sources)) != len(sources):
        raise ValueError("a site appears twice in state")
    return sources, np.array([x for _, _, x in terms], complex)


# ==================================================
# ===== 2. targets =================================
# ==================================================
def reachable_sites(ham, sources):
    """
    All sites the sources can hop to: every WF n in every cell R = R_j - dR, dR in ham.irvec.

    INPUT
        ham     : hfilter Hamiltonian, the full H(R1, R2, R3)
        sources : list [(m, (R1, R2, R3)), ...]
    OUTPUT
        sites   : list [(n, (R1, R2, R3)), ...], the sources themselves are left out
    """
    src = {_site(m, R) for m, R in sources}
    Rj = np.array(sorted({R for _, R in src}))                                       # source cells
    cells = np.unique((Rj[:, None, :] - ham.irvec[None, :, :]).reshape(-1, 3), axis=0)
    return [(n, R) for R in map(tuple, cells.tolist()) for n in range(ham.num_wann) if (n, R) not in src]


def sites_within(sites, lattice, centres, origin, r_max):
    """
    The sites whose WF centre is within r_max of a point.
    The leak of a map made with this list counts only these targets: increase r_max to check.

    INPUT
        sites   : list [(n, (R1, R2, R3)), ...]
        lattice : float array (3, 3), rows = lattice vectors (Angstrom), e.g. WannierOrbitals.lattice
        centres : float array (nw, 3), WF centres (Angstrom), e.g. WannierOrbitals.centres
        origin  : 3 floats, Cartesian (Angstrom), e.g. the centre of the state
        r_max   : float, Angstrom
    OUTPUT
        list of the sites kept, same order
    """
    n = np.array([n for n, _ in sites], int)
    R = np.array([R for _, R in sites], float).reshape(-1, 3)
    d = np.linalg.norm(np.asarray(centres)[n] + R @ np.asarray(lattice) - np.asarray(origin, float), axis=1)
    return [s for s, x in zip(sites, d) if x <= r_max]


# ==================================================
# ===== 3. hopping matrix ==========================
# ==================================================
def hopping_matrix(ham, sources, targets):
    """
    Hopping between two lists of sites.

    INPUT
        ham     : hfilter Hamiltonian
        sources : list [(m, (R1, R2, R3)), ...], length ns
        targets : list [(n, (R1, R2, R3)), ...], length nt
    OUTPUT
        H       : complex array (ns, nt), H[j, t] = H_nm(R_j - R) in eV; 0 if H has no such R
    ERROR
        ValueError if a list is empty or a WF index is not in 0..nw-1
    """
    if len(sources) == 0 or len(targets) == 0:
        raise ValueError("sources and targets must not be empty")
    m, n = (np.array([s[0] for s in x], int) for x in (sources, targets))
    Rj, R = (np.array([s[1] for s in x], int) for x in (sources, targets))
    if min(m.min(), n.min()) < 0 or max(m.max(), n.max()) >= ham.num_wann:
        raise ValueError(f"WF index not in 0..{ham.num_wann - 1}")
    # table[R1, R2, R3] = position of R in irvec, -1 = not in irvec
    top = np.abs(ham.irvec).max(axis=0)
    table = np.full(2 * top + 1, -1)
    table[tuple((ham.irvec + top).T)] = np.arange(len(ham.irvec))
    dR = Rj[:, None, :] - R[None, :, :]                                              # (ns, nt, 3)
    inside = (np.abs(dR) <= top).all(axis=2)
    iR = np.full(inside.shape, -1)
    iR[inside] = table[tuple((dR[inside] + top).T)]
    return np.where(iR >= 0, ham.ham_r[iR, n[None, :], m[:, None]], 0.0)


@dataclass(frozen=True)
class HoppingMap:
    """
    Bonds from the sources to the targets, with the amplitudes of the state. Made by hopping_map.

    sources : list [(m, (R1, R2, R3)), ...], length ns
    W       : complex array (ns,), amplitude on each source
    targets : list [(n, (R1, R2, R3)), ...], length nt
    H       : complex array (ns, nt), hopping in eV
    """
    sources: list
    W: np.ndarray
    targets: list
    H: np.ndarray

    @property
    def A(self) -> np.ndarray:
        """(ns, nt) complex, amplitude carried by each bond."""
        return self.H * self.W[:, None]

    @property
    def S(self) -> np.ndarray:
        """(nt,), sum_j |A[j, t]|."""
        return np.abs(self.A).sum(axis=0)

    @property
    def T(self) -> np.ndarray:
        """(nt,), |sum_j A[j, t]|."""
        return np.abs(self.A.sum(axis=0))

    @property
    def leak(self) -> float:
        """sqrt(sum_t T^2) over the listed targets, eV."""
        return float(np.linalg.norm(self.T))


def hopping_map(ham, state, targets):
    """
    Hopping matrix together with the state.

    INPUT
        ham     : hfilter Hamiltonian
        state   : dict or list, see split_state
        targets : list [(n, (R1, R2, R3)), ...], e.g. from reachable_sites
    OUTPUT
        HoppingMap
    ERROR
        ValueError if a target is also a source (there H W = E W, not 0; use internal_map),
        or if a target is listed twice
    """
    sources, W = split_state(state)
    targets = [_site(n, R) for n, R in targets]
    if len(set(targets)) != len(targets):
        raise ValueError("a target is listed twice")
    both = set(sources) & set(targets)
    if both:
        raise ValueError(f"{len(both)} targets are also sources, e.g. {min(both)}")
    return HoppingMap(sources, W, targets, hopping_matrix(ham, sources, targets))


def internal_map(ham, state, sites=None, e_fermi=0.0):
    """
    The bonds among the sites of the state itself: every target is also a source.
    Here a nonzero sum is not a leak: sum_j A[j, t] = E_t W_t, with E_t from site_energies. So classify
    and leak have no meaning for this map. An arrow A[j, t] with the sign of W_t raises E_t, one with
    the opposite sign lowers it.

    INPUT
        ham     : hfilter Hamiltonian
        state   : dict or list, see split_state
        sites   : list of source sites used as targets; None = all. If W repeats along c, give only the
                  sources in the middle cell
        e_fermi : float, eV, subtracted from the on-site energies
    OUTPUT
        HoppingMap. H[j, t] with source j = target t is the on-site energy minus e_fermi
    ERROR
        ValueError if a site is not a source
    """
    sources, W = split_state(state)
    sites = list(sources) if sites is None else [_site(m, R) for m, R in sites]
    if not set(sites) <= set(sources):
        raise ValueError("internal_map: a site is not a source")
    H = hopping_matrix(ham, sources, sites).astype(complex)
    index = {q: j for j, q in enumerate(sources)}
    H[[index[q] for q in sites], np.arange(len(sites))] -= e_fermi
    return HoppingMap(sources, W, sites, H)


# ==================================================
# ===== 4. analysis ================================
# ==================================================
def classify(hmap, s_min=0.05, r_max=0.1):
    """
    Class of every target.

    INPUT
        hmap  : HoppingMap
        s_min : float, eV. S < s_min -> 'weak'
        r_max : float. S >= s_min and T/S < r_max -> 'frustrated', otherwise 'leak'
    OUTPUT
        str array (nt,): 'weak', 'frustrated' or 'leak'
    """
    S, T = hmap.S, hmap.T
    return np.where(S < s_min, "weak", np.where(T < r_max * S, "frustrated", "leak"))


def site_energies(ham, state, sites=None, e_fermi=0.0):
    """
    E_j = (H W)_j / W_j on the source sites; one common value = W solves H W = E W there.

    INPUT
        ham     : hfilter Hamiltonian
        state   : dict or list, see split_state
        sites   : list of source sites to evaluate; None = all. If W repeats along c, give only the
                  sources in the middle cell (all sources still contribute to the sum)
        e_fermi : float, eV, subtracted
    OUTPUT
        E       : complex array (len(sites),), eV. The imaginary part must be ~0 for an eigenstate
    ERROR
        ValueError if a site is not a source
    """
    sources, W = split_state(state)
    amp = dict(zip(sources, W))
    sites = sources if sites is None else [_site(m, R) for m, R in sites]
    if not set(sites) <= set(sources):
        raise ValueError("site_energies: a site is not a source")
    return W @ hopping_matrix(ham, sources, sites) / np.array([amp[s] for s in sites]) - e_fermi


# ==================================================
# ===== 5. reports =================================
# ==================================================
def report_targets(hmap, groups=None, s_min=0.05, r_max=0.1):
    """
    One line per group of target WFs.

    INPUT
        hmap         : HoppingMap
        groups       : dict {name: list of WF indices}; None = one group with all targets
        s_min, r_max : thresholds, see classify
    OUTPUT
        str. Columns: number of weak / frustrated / leak targets, largest S with the T/S of that
        target, largest T, 'no-phase' = sqrt(sum S^2), 'leak' = sqrt(sum T^2) (eV)
    """
    wf = np.array([n for n, _ in hmap.targets])
    groups = groups or {"all targets": sorted(set(wf.tolist()))}
    S, T, kind = hmap.S, hmap.T, classify(hmap, s_min, r_max)
    lines = [f"{len(hmap.sources)} sources, {len(hmap.targets)} targets. "
             f"weak: S < {s_min:g} eV; frustrated: T/S < {r_max:g}; leak: the rest",
             f"{'target group':24s} {'weak':>6s} {'frust':>6s} {'leak':>6s} | {'max S':>8s} {'T/S there':>9s} "
             f"{'max T':>8s} | {'no-phase':>8s} {'leak':>8s}"]
    for name, ix in groups.items():
        q = np.flatnonzero(np.isin(wf, ix))
        if q.size == 0:
            lines.append(f"{name:24s} no target in the list")
            continue
        s, t = S[q], T[q]
        i = s.argmax()
        lines.append(f"{name:24s} " + " ".join(f"{(kind[q] == c).sum():6d}" for c in CLASSES) +
                     f" | {s[i]:8.4f} {t[i] / s[i] if s[i] > 0 else 0.0:9.4f} {t.max():8.4f}"
                     f" | {np.linalg.norm(s):8.4f} {np.linalg.norm(t):8.4f}")
    lines.append(f"leak on all listed targets {hmap.leak:.4f} eV")
    return "\n".join(lines)


def report_bonds(hmap, target, label=str, a_min=1e-3):
    """
    The bonds that meet on one target, largest first. H and W are listed separately: a small A can
    come from a weak hopping H or from a small amplitude W.

    INPUT
        hmap   : HoppingMap
        target : (n, (R1, R2, R3)), one entry of hmap.targets
        label  : function WF index -> name, e.g. WannierOrbitals.label
        a_min  : float, eV; bonds with |A| < a_min are only counted
    OUTPUT
        str, one line per bond (real parts; imaginary parts are printed only if > 1e-3)
    ERROR
        ValueError if target is not in hmap.targets
    """
    n, R = _site(*target)
    t = hmap.targets.index((n, R))
    H, A = hmap.H[:, t], hmap.A[:, t]
    S, T = np.abs(A).sum(), abs(A.sum())
    lines = [f"target {label(n)} cell {R}: S = {1e3 * S:.1f} meV, T = {1e3 * T:.1f} meV, "
             f"T/S = {T / S if S > 0 else 0.0:.4f}",
             f"  {'source':12s} {'cell':>12s} {'H (meV)':>10s} {'W':>8s} {'A (meV)':>10s}"]
    order = [j for j in np.argsort(-np.abs(A), kind="stable") if abs(A[j]) >= a_min]
    for j in order:
        m, Rj = hmap.sources[j]
        im = "" if max(abs(H[j].imag), abs(hmap.W[j].imag), abs(A[j].imag)) < 1e-3 else f"   Im A = {1e3 * A[j].imag:+.1f}"
        lines.append(f"  {label(m):12s} {str(Rj):>12s} {1e3 * H[j].real:+10.1f} {hmap.W[j].real:+8.3f} {1e3 * A[j].real:+10.1f}{im}")
    lines.append(f"  {len(A) - len(order)} more sources with |A| < {1e3 * a_min:g} meV")
    return "\n".join(lines)


# ==================================================
# ===== 6. plots ===================================
# ==================================================
def plot_cancellation(hmap, s_min=0.05, r_max=0.1, ax=None, title=None):
    """
    Overview: every target is one point, S on x and T on y.
    Weak = left of the vertical line, frustrated = right and near T = 0, leak = up to the line T = S.

    INPUT
        hmap         : HoppingMap
        s_min, r_max : thresholds, see classify
        ax, title    : matplotlib Axes (None = new figure), title text
    OUTPUT
        ax
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.8), layout="constrained")
    kind, S, T = classify(hmap, s_min, r_max), hmap.S, hmap.T
    top = 1.08 * max(S.max(), s_min)
    ax.plot([0, top], [0, top], color="#c3c2b7", lw=1)
    ax.plot([s_min, top], [r_max * s_min, r_max * top], color="#c3c2b7", lw=1, ls="--")
    ax.axvline(s_min, color="#c3c2b7", lw=1, ls=":")
    ax.text(0.70 * top, 0.74 * top, "T = S: no cancellation", rotation=45, rotation_mode="anchor",
            ha="center", fontsize=8, color="#52514e", transform_rotates_text=True)
    for c, mark in zip(CLASSES, ("o", "o", "D")):
        q = kind == c
        ax.scatter(S[q], T[q], s=34, marker=mark, color=CLASS_COLORS[c], edgecolor="white", lw=0.6,
                   label=f"{c} ({q.sum()})", zorder=3, clip_on=False)
    ax.set(xlim=(0, top), ylim=(0, top), xlabel="S = sum |A_j|  (eV), could arrive",
           ylabel="T = |sum A_j|  (eV), arrives")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    if title:
        ax.set_title(title, fontsize=10)
    return ax


def plot_target(hmap, target, order=None, names=None, label=str, a_min=1e-3, ax=None):
    """
    Detail: running sum of the bonds that meet on one target. Red bar = positive, blue = negative,
    black = what is left. Only the real part is drawn.

    INPUT
        hmap   : HoppingMap
        target : (n, (R1, R2, R3)), one entry of hmap.targets
        order  : list of source indices j in drawing order; None = |A| >= a_min, in source order
        names  : list of tick labels for `order`; None = label(m)
        label  : function WF index -> name
        a_min  : float, eV, used when order is None
        ax     : matplotlib Axes, None = new figure
    OUTPUT
        ax
    ERROR
        ValueError if target is not in hmap.targets, or if the amplitudes are complex
        (|Im A| > 1 meV): fix the global phase of W first
    """
    n, R = _site(*target)
    A = 1e3 * hmap.A[:, hmap.targets.index((n, R))]
    if np.abs(A.imag).max() > 1.0:
        raise ValueError("complex amplitudes: multiply W by a phase that makes it real")
    if order is None:
        order = np.flatnonzero(np.abs(A) >= 1e3 * a_min)
    a = A.real[np.asarray(order, int)]
    if ax is None:
        _, ax = plt.subplots(figsize=(max(4.0, 0.42 * len(a) + 1.5), 3.6), layout="constrained")
    names = names or [label(hmap.sources[j][0]) for j in order]
    end = np.cumsum(a)
    ax.bar(np.arange(len(a)), a, bottom=end - a, width=0.7, color=[_PLUS if x > 0 else _MINUS for x in a])
    ax.bar(len(a) + 0.3, A.real.sum(), width=0.7, color=_INK)
    ax.axhline(0, color=_INK, lw=0.6)
    ax.use_sticky_edges = False                                       # leave a margin above and below the bars
    ax.margins(y=0.08)
    ax.autoscale_view()
    ax.set_xticks([*range(len(a)), len(a) + 0.3], [*names, "sum"], rotation=90, fontsize=8)
    ax.set_ylabel("running sum of A_j (meV)")
    ax.set_title(f"{label(n)}, cell {R}: S = {np.abs(A).sum():.0f}, "
                 f"T = {abs(A.sum()):.1f} meV", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    return ax
