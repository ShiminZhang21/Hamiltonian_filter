"""Real-space wavefunction of a band segment.

Formula
    W_m(R) = 1/Nk  sum_{k in X}  sum_i  c_mi(k) g_i(k) exp(+2 pi i k.R)

    X        the k points of the band segment (a plane, a line, ...)
    i        the band: one state per k (bands=...), or all bands inside an energy window (window=...)
             CAUTION: a window that holds several bands mixes them into the shape of the reference. W is
             then not made of single eigenstates and must not be read as the character of one band
    c_mi(k)  eigenvector of H(k): component on WF m of band i. Its phase is ARBITRARY at every k.
    g_i(k)   phase strategy: the factor that makes c(k) g(k) smooth in k (see gauge_factor)
    R        cell (R1, R2, R3)

    If the band is flat on X (same energy E at every k), H W = E W for any g(k):
    g(k) changes the shape of W (compact or spread out), not its energy.

Workflow
    1. plane_mesh / line_mesh    choose X
    2. band_to_real_space        H(k) -> c(k) -> g(k) -> W(R)
         reference_k             reference state in k space
         gauge_factor            g(k) from the overlap <c|ref>, methods 'proj', 'svd', 'raw'
    3. largest_terms             list the sites that carry W
       projector_spread          how far the band spreads, without reference state and phase choice
    4. save_real_space           write W to .npy (load_real_space reads it)

Conventions
    k and R are in reduced (fractional) coordinates, energies in eV, WF indices are 0-based.
    H(k) = sum_R exp(2 pi i k.R) H(R), as in hamiltonian.py.
    nk = number of k points, nw = number of WFs, nb = number of bands (= nw).
    NORM: on a uniform mesh W repeats after one period (N x N cells for plane_mesh(N), N cells for line_mesh(N)).
    W is normalised so that sum |W|^2 over ONE FULL PERIOD = 1, whatever box is stored. |W_m(R)|^2 is then the
    true weight on that site, and sum |W|^2 over the box is the true weight inside the box (info['captured']).
    W has shape (n1, n2, n3, nw). Cell (R1, R2, R3) is stored at index (R1 + n1//2, R2 + n2//2, R3 + n3//2).
"""
import numpy as np

GAUGES = ("proj", "svd", "raw")


# ==================================================
# ===== 1. k points of the segment X ===============
# ==================================================
def plane_mesh(n, k3=0.0):
    """
    X = a whole plane at fixed k3: n x n uniform points, shifted by half a step so that
    G, M, K (where bands are often degenerate) are not on the mesh.

    INPUT
        n   : int, number of points along k1 and along k2
        k3  : float, the fixed third coordinate (0.0 = plane through G, 0.5 = plane through A)
    OUTPUT
        k   : float array (n*n, 3), reduced coordinates
    """
    g = (np.arange(n) + 0.5) / n
    a, b = np.meshgrid(g, g, indexing="ij")
    return np.stack([a.ravel(), b.ravel(), np.full(n * n, float(k3))], axis=1)


def line_mesh(k_start, k_end, n):
    """
    X = a straight line: n uniform points from k_start to k_end, shifted by half a step.
    W is then localized only along the line direction and extended perpendicular to it.
    For a clean sum let the line span a full period, e.g. (0,0,0) -> (1,0,0) = G - M - G.

    INPUT
        k_start, k_end : 3 floats each, end points in reduced coordinates
        n              : int, number of points
    OUTPUT
        k              : float array (n, 3), reduced coordinates
    """
    k0, k1 = np.asarray(k_start, float), np.asarray(k_end, float)
    return k0 + ((np.arange(n) + 0.5) / n)[:, None] * (k1 - k0)


# ==================================================
# ===== 2. phase strategy g(k) =====================
# ==================================================
def reference_k(ref, k, nw):
    """
    Reference state in k space:  ref_m(k) = sum_R exp(-2 pi i k.R) ref_m(R).
    A reference on ONE site in the home cell is constant in k; one on several cells depends on k.

    INPUT
        ref : int                     -> one WF in the home cell, amplitude 1
              or dict {(m, (R1, R2, R3)): amplitude} -> several sites, e.g. the 6 sites of a hexagon
        k   : float array (nk, 3)
        nw  : int, number of WFs
    OUTPUT
        r   : complex array (nk, nw), ref_m(k)
    ERROR
        ValueError if a WF index is outside 0..nw-1
    """
    if isinstance(ref, (int, np.integer)):
        ref = {(int(ref), (0, 0, 0)): 1.0}
    r = np.zeros((len(k), nw), complex)
    for (m, R), x in ref.items():
        if not 0 <= m < nw:
            raise ValueError(f"ref: WF index {m} is not in 0..{nw - 1}")
        r[:, m] += x * np.exp(-2j * np.pi * k @ np.asarray(R, float))
    return r


def gauge_factor(overlap, method="proj"):
    """
    The phase strategy: g_i(k) from the overlap A_i(k) = <c_i(k)|ref(k)>.
    If c_i -> c_i exp(i phi), then A_i -> A_i exp(-i phi), so the arbitrary phase cancels in c_i A_i.

    method   g_i(k)       c g is                     use it for
    'proj'   A_i          projection of ref on the   most compact W when ref is close to the answer.
                          band, |c g| = |A|          k points where ref does not fit the band count
                                                     less. Copies of W in other cells are NOT orthogonal.
    'svd'    A_i / |A|    same phase, but norm 1     Wannier function: every k counts equally and copies
                          at every k                 of W in other cells are orthonormal (full uniform mesh
                                                     only). Makes tails if A(k) -> 0 somewhere.
    'raw'    1            c from the eigensolver,    comparison only: shows what happens when the phase
                          arbitrary phase            is not fixed. If several bands are in the window
                                                     the one with the largest |A_i| is taken.

    |A| = sqrt(sum_i |A_i|^2). 'svd' is the Wannier90 / PythTB recipe A = V S U^+, g = V U^+; for one
    reference state the matrix A has one column and the recipe reduces to A / |A|.

    INPUT
        overlap : complex array (nk, nb), A_i(k); must be 0 for bands outside the window
        method  : 'proj', 'svd' or 'raw'
    OUTPUT
        g       : complex array (nk, nb), 0 for bands outside the window
    ERROR
        ValueError for an unknown method, or for 'svd' if A(k) = 0 at some k (phase undefined)
    """
    if method == "proj":
        return overlap.copy()
    if method == "svd":
        size = np.linalg.norm(overlap, axis=1)                       # (nk,), |A(k)|
        if size.min() < 1e-10:
            raise ValueError(f"svd: ref has no weight in the band at {(size < 1e-10).sum()} k points; "
                             "choose another ref or use 'proj'")
        return overlap / size[:, None]
    if method == "raw":
        g = np.zeros_like(overlap)
        g[np.arange(len(g)), np.abs(overlap).argmax(axis=1)] = 1.0
        return g
    raise ValueError(f"method '{method}' is not one of {GAUGES}")


# ==================================================
# ===== 3. band -> real space ======================
# ==================================================
def band_to_real_space(ham, k, window, ref, cells, e_fermi=0.0, method="proj", bands=None):
    """
    Real-space wavefunction W of a band on the k points X. The band is given by `bands` or by `window`.

    INPUT
        ham     : hfilter Hamiltonian
        k       : float array (nk, 3), the segment X (plane_mesh, line_mesh or any uniform list)
        window  : (emin, emax), eV relative to e_fermi. Must contain the band at EVERY k of X.
                  None if `bands` is given
        ref     : reference state that fixes the phase: a WF index (e.g. the strongest orbital of the
                  band) or a dict {(m, (R1, R2, R3)): amplitude}; see reference_k
        cells   : (n1, n2, n3), number of cells of the real-space box. Along a direction sampled with
                  n k points use at most n cells, otherwise W repeats itself
        e_fermi : float, eV, subtracted from all band energies
        method  : 'proj', 'svd' or 'raw', how g(k) is made; see gauge_factor
        bands   : int array (nk,), index of ONE eigenstate at every k (0 = lowest energy); None = use window
    OUTPUT
        W       : complex array (n1, n2, n3, nw), norm 1 over one full period of the mesh, NOT over the box
        info    : dict
                    'emin', 'emax' : lowest / highest energy found in the window on X (eV); flatness check
                    'nbands'       : (min, max) number of bands in the window per k; (1, 1) = one clean band
                    'share'        : fraction of ref inside the band, 0..1. Near 0 = bad ref
                    'captured'     : sum |W|^2 in the box = true weight inside it. 1 = the box is one full period,
                                     < 1 = a tail lies outside, > 1 = the box holds repeated copies
                                     (e.g. 5 for n3 = 5 cells along c with a mesh at one fixed k3)
                    'min_overlap'  : smallest |A(k)| / largest |A(k)| on X. Near 0 = expect tails with 'svd'
    ERROR
        ValueError if both or none of window and bands are given, if the window is empty at some k,
        or if ref has no weight in the band
    """
    k = np.atleast_2d(np.asarray(k, float))
    if (window is None) == (bands is None):
        raise ValueError("give either window or bands")

    # --- eigenvectors c(k) and the bands that are used
    e, c = np.linalg.eigh(ham.hk(k))                                 # e (nk, nb), c (nk, nw, nb)
    e = e - e_fermi
    if bands is None:
        inside = (e > window[0]) & (e < window[1])                   # (nk, nb), True = band is used
    else:
        inside = np.arange(e.shape[1]) == np.broadcast_to(bands, len(k))[:, None]
        if (inside.sum(axis=1) != 1).any():
            raise ValueError(f"bands: index not in 0..{e.shape[1] - 1}")
    nb = inside.sum(axis=1)                                          # (nk,), bands used at each k
    if nb.min() == 0:
        raise ValueError(f"no band in the window {window} at {(nb == 0).sum()} of {len(k)} k points, "
                         f"e.g. k = {k[np.argmin(nb)]}")

    # --- overlap with the reference state, A_i(k) = <c_i(k)|ref(k)>
    r = reference_k(ref, k, c.shape[1])                              # (nk, nw)
    A = np.einsum("kmi,km->ki", c.conj(), r) * inside                # (nk, nb), 0 outside the window
    size = np.linalg.norm(A, axis=1)                                 # (nk,), |A(k)|
    if size.max() < 1e-10:
        raise ValueError("ref has no weight in this band: choose another ref")

    # --- fix the phase: c(k) g(k)
    cg = np.einsum("kmi,ki->km", c, gauge_factor(A, method))         # (nk, nw)

    # --- Fourier sum over X; exp(2 pi i k.R) is split into the three directions
    cells = tuple(int(n) for n in cells)
    ph = [np.exp(2j * np.pi * np.outer(np.arange(n) - n // 2, k[:, i])) for i, n in enumerate(cells)]
    W = np.einsum("xk,yk,zk,km->xyzm", *ph, cg, optimize=True) / len(k)
    W /= np.sqrt((np.abs(cg) ** 2).sum() / len(k))                   # Parseval: = sum |W|^2 over one full period

    info = dict(emin=float(e[inside].min()), emax=float(e[inside].max()),
                nbands=(int(nb.min()), int(nb.max())),
                captured=float((np.abs(W) ** 2).sum()),
                share=float((size ** 2).sum() / (np.abs(r) ** 2).sum()),
                min_overlap=float(size.min() / size.max()))
    return W, info


# ==================================================
# ===== 4. read the result, save, load =============
# ==================================================
def largest_terms(W, eta=1e-3):
    """
    The sites that carry W: components with true weight |W_m(R)|^2 > eta, largest first.
    len(largest_terms(W, eta)) = number of nonzero terms (6 for the ideal kagome hexagon).

    INPUT
        W   : complex array (n1, n2, n3, nw) from band_to_real_space
        eta : float, threshold on |W_m(R)|^2 (not rescaled by the box, so the list does not depend on its size)
    OUTPUT
        terms : list of (m, (R1, R2, R3), amplitude); m = WF index, amplitude = complex W_m(R)
    """
    p = np.abs(W) ** 2
    idx = np.argwhere(p > eta)                                       # (nterms, 4): cell index and WF
    idx = idx[np.argsort(-p[tuple(idx.T)], kind="stable")]
    half = np.array(W.shape[:3]) // 2                                # array index -> cell R
    return [(int(i[3]), tuple(int(x) for x in i[:3] - half), complex(W[tuple(i)])) for i in idx]


def projector_spread(ham, k, bands, lattice, centres):
    """
    How far one band spreads in real space. No reference state and no phase choice enter:
        P_mn(R) = 1/Nk sum_k c_m(k) conj(c_n(k)) exp(2 pi i k.R),   sum over m, n, R of |P_mn(R)|^2 = 1
    |P_mn(R)|^2 is the weight that connects WF n in cell 0 with WF m in cell R. One orbital per band on one
    site gives all weight at distance 0, whatever its dispersion: spread measures the change of the
    eigenvector with k, not the band width.

    INPUT
        ham     : hfilter Hamiltonian
        k       : float array (n*n, 3) from plane_mesh(n)
        bands   : int array (n*n,), index of one eigenstate at every k
        lattice : float array (3, 3), rows = lattice vectors (Angstrom)
        centres : float array (nw, 3), WF centres (Angstrom). Set z = 0 to measure in-plane distances only
    OUTPUT
        r       : float array, distances (Angstrom), increasing
        total   : float array, weight within distance r (0..1)
    ERROR
        ValueError if k is not an n x n mesh
    """
    n = int(round(np.sqrt(len(k))))
    if n * n != len(k):
        raise ValueError("k must come from plane_mesh(n)")
    _, c = np.linalg.eigh(ham.hk(k))
    c = c[np.arange(len(k)), :, bands]                               # (nk, nw)
    g = np.arange(n) - n // 2
    R = np.array([(x, y, 0) for x in g for y in g])
    P = np.exp(2j * np.pi * R @ k.T) @ (c[:, :, None] * c[:, None, :].conj()).reshape(len(k), -1) / len(k)
    centres = np.asarray(centres, float)
    d = (R @ np.asarray(lattice))[:, None, None] + centres[None, :, None] - centres[None, None, :]
    d = np.linalg.norm(d, axis=-1).ravel()
    order = np.argsort(d)
    return d[order], np.cumsum(np.abs(P.ravel()[order]) ** 2)


def save_real_space(path, W):
    """
    Write W to a .npy file. Only the array is stored: note window, ref and method in Experiment.md.

    INPUT
        path : file name; '.npy' is added if missing
        W    : complex array (n1, n2, n3, nw)
    OUTPUT
        none (writes the file; an existing file is overwritten)
    """
    np.save(path, W)


def load_real_space(path):
    """
    Read W written by save_real_space.

    INPUT
        path : file name including '.npy'
    OUTPUT
        W    : complex array (n1, n2, n3, nw), cell R at index R + n//2
    """
    return np.load(path)
