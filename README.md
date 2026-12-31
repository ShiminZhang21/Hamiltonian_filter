# hfilter

Analyse and modify Wannier90 tight-binding Hamiltonians.

`hfilter` reads the Hamiltonian H(R) written by Wannier90, tells you which atom and orbital each Wannier
function (WF) belongs to, and lets you ask which hoppings are responsible for a feature of the band structure:

- **Switch hoppings off or rescale them**, chosen by atom, orbital and bond geometry, and compare the bands.
- **Find the character of each band**: its weight on any group of WFs, or on any state you define.
- **Build the real-space state of a band** from its eigenvectors in k space.
- **Map the hoppings that act on this state**, and see where they cancel by interference and where they leak.

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/ShiminZhang21/Hamiltonian_filter.git
cd Hamiltonian_filter
pip install -e ".[plot,test]"
```

The core needs numpy, scipy and pandas. `plot` adds matplotlib and plotly, `test` adds pytest.

## Input files

All files come from one Wannier90 (v3) run and share a seedname, here `FeSn`.

| File | Used for | Read by |
|---|---|---|
| `FeSn_hr.dat` | hoppings H(R) | `Hamiltonian.from_wannier90` |
| `FeSn.win`, `FeSn.nnkp`, `FeSn.amn`, `FeSn.chk`, `FeSn_centres.xyz` | lattice, atoms, WF centres, orbital character of each WF | `WannierOrbitals` |
| `FeSn_band.kpt`, `FeSn_band.labelinfo.dat` | k path and its labels | `KPath.from_wannier90` |
| `FeSn_band.dat` (optional) | Wannier90's own bands, for comparison | `parser.read_band_dat` |

Set `write_hr = true`, `write_xyz = true` and `bands_plot = true` in the `.win` file to get them.
The `.chk` reader expects a run with disentanglement.

## Quick start

### 1. Load the model and plot the bands

```python
from pathlib import Path
from hfilter.hamiltonian import Hamiltonian
from hfilter.orbitals import WannierOrbitals
from hfilter.plot import KPath, plot_bands

folder = Path("path/to/wannier_run")
ef = 14.19                                           # Fermi level (eV), from the DFT run

ham = Hamiltonian.from_wannier90(folder / "FeSn_hr.dat")
orb = WannierOrbitals(folder, "FeSn")
print(orb.report())                                  # one line per WF: centre, atom, orbital, purity

path = KPath.from_wannier90(folder / "FeSn_band.kpt", folder / "FeSn_band.labelinfo.dat")
ax = plot_bands([ham], path, ["full"], e_fermi=ef)
ax.figure.savefig("bands.pdf")
```

### 2. Switch off selected hoppings

This cuts the vertical Fe dz2 - dz2 hoppings up to 5 Angstrom.

```python
from hfilter.filter import Mask, vertical_bonds

dz2 = orb.find("Fe", "dz2")                          # WF indices, also orb.find("Fe1") or orb.find(orb="pz")
bonds = vertical_bonds(ham.irvec, orb.lattice, orb.centres, dz2, max_dist=5.0)
mask = Mask.for_hamiltonian(ham, "vertical dz2-dz2").set_all_factors(bonds, 0.0)
print(mask.report(ham, orb.label))                   # every modified hopping and its size

ham_cut = ham.apply_mask(mask)                       # a new Hamiltonian, `ham` is unchanged
ax = plot_bands([ham, ham_cut], path, ["full", "cut"], e_fermi=ef)
ax.figure.savefig("bands_cut.pdf")
```

A factor of 0 cuts a hopping, 1 keeps it, any other real number rescales it. The Hermitian partner is
changed together with it. For your own rule, pass any list of `(R, m, n)` to `set_all_factors`.

### 3. Band character

```python
from hfilter.plot import plot_fat_bands
from hfilter.projection import average_degenerate, eig, group_weights

e, v = eig(ham, path.k)
w = average_degenerate(e, group_weights(v, {"dz2": dz2}))
ax, sc = plot_fat_bands(e, w["dz2"], path, e_fermi=ef, title="Fe dz2")
ax.figure.colorbar(sc, ax=ax, label="Weight")
ax.figure.savefig("fat_bands.pdf")
```

The weight of a single state inside a degenerate level is arbitrary. `average_degenerate` replaces it by the
average over the level (default tolerance 2 meV). `state_weights` gives the weight on any state you define,
for example a combination of orbitals on several atoms.

### 4. Real-space state of a band, and the hoppings that act on it

```python
import numpy as np
from hfilter.Real_space import band_to_real_space, largest_terms, plane_mesh
from hfilter.hopping_mechanism import hopping_map, reachable_sites, report_targets, split_state
from hfilter.Plot_real_space import LatticePlot

n = 12
k = plane_mesh(n)                                    # n x n points in the kz = 0 plane
_, v = eig(ham, k)
band = group_weights(v, {"dz2": dz2})["dz2"].argmax(axis=1)   # one band per k: the most dz2-like

# the k points have a fixed kz, so the state repeats along c: write out 5 cells, use the middle one
W, info = band_to_real_space(ham, k, None, ref=dz2[0], cells=(n, n, 5), e_fermi=ef, bands=band)
state = largest_terms(W, eta=1e-3)                   # sites that carry the state

targets = [t for t in reachable_sites(ham, split_state(state)[0]) if t[1][2] == 0]
hmap = hopping_map(ham, state, targets)
print(report_targets(hmap, {"Fe": orb.find("Fe"), "Sn": orb.find("Sn")}))

lat = LatticePlot.from_orbitals(orb)
lat.plot_phase_amplitude(state).write_html("state.html")      # interactive 3D, opens in any browser
lat.plot_hopping(hmap).write_html("hopping.html")
```

Each target site is put in one of three classes:

| Class | Meaning |
|---|---|
| weak | the hoppings into this site are small |
| frustrated | the hoppings are strong but cancel by interference |
| leak | the hoppings are strong and do not cancel, so the state spreads to this site |

## Example: flat band of the ideal kagome lattice

This example needs no Wannier90 files. The model has one orbital on each of the three sites and only
nearest-neighbour hopping t.

```python
import numpy as np
from hfilter.hamiltonian import Hamiltonian
from hfilter.hopping_mechanism import internal_map
from hfilter.Plot_real_space import LatticePlot
from hfilter.Real_space import band_to_real_space, largest_terms, plane_mesh

a, c, t = 5.3, 4.5, -0.1                             # Angstrom, Angstrom, eV
lattice = np.array([[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]])
sites = np.array([[0, 0.5, 0], [0.5, 0.5, 0], [0.5, 0, 0]]) @ lattice

# hopping t between all pairs of sites at distance a/2
irvec = np.array([(x, y, 0) for x in (-1, 0, 1) for y in (-1, 0, 1)])
bond = sites[None, None] + (irvec @ lattice)[:, None, None] - sites[None, :, None]
ham = Hamiltonian(irvec, t * np.isclose(np.linalg.norm(bond, axis=-1), a / 2))

# reference state: one hexagon with alternating signs, given as {(site, cell): amplitude}
hexagon = {(2, (0, 0, 0)): 1, (1, (0, 0, 0)): -1, (0, (0, 0, 0)): 1,
           (2, (-1, 0, 0)): -1, (1, (-1, -1, 0)): 1, (0, (0, -1, 0)): -1}

n = 24
flat = np.full(n * n, 2)                             # the flat band is the highest of the three (t < 0)
W, info = band_to_real_space(ham, plane_mesh(n), None, hexagon, (n, n, 1), method="svd", bands=flat)
state = largest_terms(W, eta=1e-3)

lat = LatticePlot(lattice, ["Fe"] * 3, sites, [0, 1, 2], np.zeros((3, 3), int), ["Fe1", "Fe2", "Fe3"],
                  bonds={("Fe", "Fe"): 2.7})
view = ((-3, 2), (-3, 2), (0, 0))
lat.plot_phase_amplitude(state, view, title="Ideal kagome").write_html("kagome_state.html")
lat.plot_internal_hopping(internal_map(ham, state), view).write_html("kagome_internal_hopping.html")
```

**Real-space state of the flat band.** The circle size is the amplitude |W| and the colour is its phase
(red +, blue -). Most of the weight sits on one hexagon with alternating signs, as expected for a kagome flat band.

![Real-space state of the kagome flat band: a hexagon with alternating signs](docs/images/kagome_state.png)

**Hopping between the sites of this state.** Each arrow is the hopping multiplied by the amplitude of the
site it starts from, A = H W (red positive, blue negative).

![Internal hopping map of the kagome flat-band state](docs/images/kagome_internal_hopping.png)

`plot_hopping` draws the other part, the arrows from the state to the sites around it.

## Modules

| Module | Content |
|---|---|
| `parser` | readers for the Wannier90 files |
| `hamiltonian` | `Hamiltonian`: H(R), H(k), bands, applying a mask |
| `orbitals` | `WannierOrbitals`: atom, orbital and centre of each WF, search by name |
| `filter` | `Mask`: factor on each hopping; `vertical_bonds`: bond selection |
| `projection` | eigenstates, weights on WF groups or given states, degenerate averaging |
| `plot` | `KPath`, band plots, orbital-projected bands |
| `Real_space` | real-space state of a band, its main sites and its spread |
| `hopping_mechanism` | hopping maps, cancellation and leak at each site, reports and plots |
| `Plot_real_space` | `LatticePlot`: interactive 3D plots of the lattice, the state and the hoppings |

Each function documents its inputs, outputs and units in its docstring.

## Conventions

- Energies in eV, lengths in Angstrom, k and R in reduced coordinates. WF indices start at 0.
- H(k) = sum_R exp(2 pi i k.R) H(R), with H_mn(R) = <m,0|H|n,R> already divided by the Wigner-Seitz degeneracy.
- WF centres are not included in the phase.

## Limitations

- Wannier90's `use_ws_distance` correction is not applied, so the bands can differ slightly from
  `FeSn_band.dat`. Compare them with `plot_bands(..., ref_bands=...)` before using the model.
- A modified Hamiltonian is not self-consistent: the Fermi level and the charge are not updated.
- `Real_space`, `hopping_mechanism` and `Plot_real_space` have no automated tests yet.

## Tests

```bash
pytest
```

Set `HFILTER_HR_FILE=/path/to/seedname_hr.dat` to also run the parser tests on a real file.
