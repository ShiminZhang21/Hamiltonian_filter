
1. Parser for hr.dat [done]
    - read_hr(path) -> HrData (ham_r NOT divided by ndegen)
    - tests: tests/test_parser.py (11 pass)

2. Hamiltonian class (hamiltonian.py) [done]
    - __init__(irvec, ham_r, ...): arrays only, ham_r already / ndegen
    - from_wannier90(path) classmethod: read_hr + divide by ndegen
    - hk(k): H(k) = sum_R exp(2*pi*i k.R) H(R), k in reduced coords
    - bands(kpath) -> eigenvalues (nk, nw)
    - E0: compare bands with ../FeSn_band.dat (expect small deviation: use_ws_distance)

3. Orbital info (orbitals.py / projection.py) [TODO]
    3a read WF centres from FeSn_centres.xyz
    3b read FeSn.nnkp: lattice + projection sites, l, mr (guess orbitals g_m)
    3c compute P_mn = <g_m|w_n> from FeSn.amn + FeSn.chk -> save P.npz (run once)
    3d build orbital table: WF -> atom, centre, character weights |P_mn|^2
    - tests: chk U(k) unitary; one dz2 WF per Fe; WF 1,6,11,16,21,26 are dz2
    
4. Geometry from FeSn.win [done]
    - read unit_cell_cart, atoms_frac

5. Mask (filter.py, functions only) [TODO]
    - make_interlayer_dz2_mask(table, positions, lattice, irvec, z_tol=0.99) -> bool (nR,nw,nw)
    rule: both WFs dz2, different Fe, bond d = R.A + tau_n - tau_m with |d_z|/|d| >= z_tol
    include Hermitian partner; never on-site [TODO]
    - apply_mask(ham, mask, factor=0.0) -> NEW Hamiltonian (factor real)[done]
    - tests: exactly 12 entries on FeSn_hr.dat; mask[R,m,n] == mask[-R,n,m];
            factor=1 gives identical bands; original ham unchanged

6. Plot (plot.py) [done]
    - plot_bands([ham, ham_masked], kpath, labels, ax=None)


8. Band character / fat bands (projection.py + plot.plot_fat_bands) [done]
    - eig(ham, k) -> e (nk,nw), v (nk,nw,nw)
    - group_weights(v, groups) -> {name: (nk,nb)}, w = sum_{x in X} |v[x,n]|^2  (no inverse FT 
needed:
    H(k) is in the WF Bloch-sum basis, so v[x,n] is already the amplitude on WF x)
    - state_weights(v, states) for arbitrary orthonormal states (e.g. kagome ψ±)
    - average_degenerate(e, weights, tol=2e-3): basis-independent weights for degenerate bands
    - plot_fat_bands(e, weight, kpath, ...) -> (ax, scatter)
    - tests: diagonal H 0/1; partition sums to 1; gauge invariance of averaged weights;
            state_weights(WF basis) == group_weights; bad group raises[TODO]

Documentation [TODO]
    8a docstrings (= API documentation): every public function/class states
        purpose, inputs, RETURN with shape + unit + index base, errors raised
    8b README.md: install (pip install -e .), required wannier90 files
        (win, nnkp, amn, chk, _centres.xyz, _hr.dat), short usage example
    8c Code_doc.md: one line per module; conventions (0-based, eV, Å, ndegen)
    8d each experiment: command, input path, settings, result
    - optional, only if others use the package: HTML API pages with pdoc