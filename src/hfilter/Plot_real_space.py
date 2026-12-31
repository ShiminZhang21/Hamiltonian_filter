"""Interactive 3D plots of the lattice, a real-space state W, and its hopping mechanism (plotly).

Workflow
    lat = LatticePlot.from_orbitals(orb)          structure: atoms, cells, which WF sits on which atom
    lat.plot_atoms(cells)                         1. the lattice only
    lat.plot_amplitude(state, cells, orbitals)    2. |W| on every atom
    lat.plot_phase(state, cells, orbitals)        3. phase of W on every atom
    lat.plot_phase_amplitude(state, cells, orbitals)  both: circle size = |W|, colour = phase
    lat.plot_hopping(hmap, cells, orbitals)       4. arrows A[j, t] = H W from sources to targets
    lat.plot_internal_hopping(imap, cells, orbitals)  5. arrows among the sites of the state itself
    fig.show()                in a notebook
    fig.write_html("x.html")  file that opens in any browser, without internet

Common arguments
    cells    : ((min, max), (min, max), (min, max)), first and last cell drawn along a1, a2, a3
               (both included), e.g. ((-1, 1), (-1, 1), (0, 0))
    orbitals : None = all, or a list of WF indices and / or names. A name can be an orbital 'dz2',
               an element 'Fe', an atom 'Fe1', or both: 'Fe dz2', 'Fe1 dz2'
    state    : {(m, (R1, R2, R3)): amplitude} or the output of largest_terms (Real_space.py)
    hmap     : HoppingMap from hopping_map (hopping_mechanism.py)
    imap     : HoppingMap from internal_map (hopping_mechanism.py)

Phase colours (plot_phase, plot_phase_amplitude and the arrows): 0 = red (+), 180 deg = blue (-), +90 = yellow, -90 = violet.
The global phase of W is arbitrary; it is fixed so that the largest |W| has phase 0.
Positions are Cartesian in Angstrom. WFs are drawn on their atom, not on their exact centre.
"""
import itertools
import numpy as np
import plotly.graph_objects as go
from .hopping_mechanism import CLASS_COLORS, classify, split_state

CELLS = ((-1, 1), (-1, 1), (0, 0))
_ATOM = ("#a3a19a", "#dcd8cc", "#c3d3c6", "#d6c7d8")                  # muted: one tone per element
_AMP = [[0.0, "#cfe1f8"], [0.5, "#257de0"], [1.0, "#0b2f5c"]]          # sequential, |W|
_WHEEL = np.array([[236, 70, 71], [242, 166, 0], [37, 125, 224], [106, 76, 226]])   # 0, 90, 180, 270 deg
_NPHASE = 8                                                           # arrows: number of phase colours
_DRAWN = 0.86                                                         # measured: circle diameter / marker size of Scatter3d


def _phase_color(angle):
    """angle in rad -> 'rgb(r,g,b)' on the cyclic colour wheel."""
    x = (angle % (2 * np.pi)) / (np.pi / 2)
    i, f = int(x) % 4, x - int(x)
    r, g, b = (1 - f) * _WHEEL[i] + f * _WHEEL[(i + 1) % 4]
    return f"rgb({r:.0f},{g:.0f},{b:.0f})"


_PHASE_SCALE = [[i / 24, _phase_color(2 * np.pi * i / 24 - np.pi)] for i in range(25)]      # -180 .. 180


def _unit_phase(W):
    """Factor that makes the largest |W| real and positive."""
    x = W[np.abs(W).argmax()]
    return np.conj(x) / abs(x)


class LatticePlot:
    """
    Structure information for plotting, and the plots drawn on it.

    INPUT
        lattice  : float array (3, 3), rows a1, a2, a3 (Angstrom)
        species  : list of element names, length natom
        atom_pos : float array (natom, 3), Cartesian positions in the home cell (Angstrom)
        wf_atom  : int array (nw,), atom index of each WF
        wf_shift : int array (nw, 3), cell shift: WF n of cell R sits on atom wf_atom[n] of cell R + wf_shift[n]
        labels   : list of nw names 'atom orbital', e.g. 'Fe1 dz2'
        bonds    : dict {(element, element): max distance} drawn as thin grey lines, e.g. {("Fe", "Fe"): 2.7};
                   None = no lines
    """

    def __init__(self, lattice, species, atom_pos, wf_atom, wf_shift, labels, bonds=None):
        self.lattice = np.asarray(lattice, float)
        self.species = list(species)
        self.atom_pos = np.asarray(atom_pos, float)
        self.wf_atom = np.asarray(wf_atom, int)
        self.wf_shift = np.asarray(wf_shift, int)
        self.labels = list(labels)
        self.bonds = bonds or {}

    @classmethod
    def from_orbitals(cls, orb, bonds=None) -> "LatticePlot":
        """
        INPUT
            orb   : hfilter WannierOrbitals
            bonds : see class
        OUTPUT
            LatticePlot
        """
        frac = orb.centres @ np.linalg.inv(orb.lattice)
        shift = np.round(frac - orb.atom_frac[orb.atom]).astype(int)
        return cls(orb.lattice, orb.species, orb.atom_frac @ orb.lattice, orb.atom, shift,
                   [orb.label(n) for n in range(orb.num_wann)], bonds)

    # ==================================================
    # ===== helpers ====================================
    # ==================================================
    def atom_name(self, i) -> str:
        """Atom index -> 'Fe1', numbered within each element."""
        return f"{self.species[i]}{self.species[:i + 1].count(self.species[i])}"

    def node(self, n, R):
        """WF n of cell R -> (atom index, cell of the atom): the point where it is drawn."""
        return int(self.wf_atom[n]), tuple(int(x) for x in np.asarray(R) + self.wf_shift[n])

    def position(self, node) -> np.ndarray:
        """(atom index, cell) -> Cartesian position (Angstrom)."""
        return self.atom_pos[node[0]] + np.asarray(node[1], float) @ self.lattice

    def select(self, orbitals=None) -> list:
        """
        INPUT
            orbitals : see 'Common arguments' at the top of the file
        OUTPUT
            sorted list of WF indices
        ERROR
            ValueError if a name or index matches no WF
        """
        if orbitals is None:
            return list(range(len(self.labels)))
        if isinstance(orbitals, (str, int, np.integer)):
            orbitals = [orbitals]
        out = set()
        for x in orbitals:
            if isinstance(x, str):
                hit = []
                for n, lab in enumerate(self.labels):
                    atom, orb = lab.split()
                    el = self.species[self.wf_atom[n]]
                    if x in (lab, atom, orb, el, f"{el} {orb}"):
                        hit.append(n)
            else:
                hit = [int(x)] if 0 <= x < len(self.labels) else []
            if not hit:
                raise ValueError(f"orbital {x!r} matches no WF")
            out.update(hit)
        return sorted(out)

    @staticmethod
    def _inside(node, cells) -> bool:
        return all(lo <= x <= hi for x, (lo, hi) in zip(node[1], cells))

    def _group(self, terms, cells):
        """[(n, R, value), ...] -> {node: [(n, value), ...] largest first}, nodes inside `cells` only."""
        out = {}
        for n, R, x in terms:
            q = self.node(n, R)
            if self._inside(q, cells):
                out.setdefault(q, []).append((n, x))
        return {q: sorted(v, key=lambda t: -abs(t[1])) for q, v in out.items()}

    # ==================================================
    # ===== 1. lattice =================================
    # ==================================================
    def plot_atoms(self, cells=CELLS, atom_size=9, opacity=1.0, show_cell=True, title=None, zoom=1.0):
        """
        The lattice: one marker per atom, the home unit cell and the bond lines. Base of all other plots.

        INPUT
            cells     : range of cells, see top of file
            atom_size : marker size in pixels
            opacity   : 0..1, of atoms and bond lines (the other plots use a faint lattice)
            show_cell : bool, draw the box of the cell (0, 0, 0)
            title     : str or None
            zoom      : float, > 1 makes the structure larger in the window
        OUTPUT
            plotly Figure
        """
        Rs = list(itertools.product(*(range(lo, hi + 1) for lo, hi in cells)))
        nodes = [(i, R) for R in Rs for i in range(len(self.species))]
        if not nodes:
            raise ValueError(f"cells = {cells} contains no cell")
        pos = np.array([self.position(q) for q in nodes])
        el = np.array([self.species[i] for i, _ in nodes])
        fig = go.Figure()

        for (a, b), dmax in self.bonds.items():
            ia, ib = np.flatnonzero(el == a), np.flatnonzero(el == b)
            d = np.linalg.norm(pos[ia][:, None] - pos[ib][None], axis=2)
            seg = [(ia[x], ib[y]) for x, y in np.argwhere((d > 0.1) & (d <= dmax)) if a != b or ia[x] < ib[y]]
            if seg:
                xyz = np.concatenate([[pos[x], pos[y], [np.nan] * 3] for x, y in seg])
                fig.add_trace(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines", hoverinfo="skip",
                                           line=dict(color="#c3c2b7", width=2), opacity=opacity, showlegend=False))
        if show_cell:
            c = np.array(list(itertools.product((0, 1), repeat=3)))
            edge = [(u, v) for u in range(8) for v in range(u + 1, 8) if np.abs(c[u] - c[v]).sum() == 1]
            xyz = np.concatenate([[c[u] @ self.lattice, c[v] @ self.lattice, [np.nan] * 3] for u, v in edge])
            fig.add_trace(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines", hoverinfo="skip",
                                       line=dict(color="#898781", width=1.5), name="unit cell"))
        for i, name in enumerate(dict.fromkeys(self.species)):
            q = np.flatnonzero(el == name)
            fig.add_trace(go.Scatter3d(
                x=pos[q, 0], y=pos[q, 1], z=pos[q, 2], mode="markers", name=name, opacity=opacity,
                marker=dict(size=atom_size, color=_ATOM[i % len(_ATOM)], line=dict(color="#666666", width=1)),
                text=[f"{self.atom_name(nodes[j][0])}, cell {nodes[j][1]}" for j in q], hoverinfo="text"))
        hide = dict(visible=False)
        span = np.maximum(np.ptp(pos, axis=0), 1.0)
        flat = np.hypot(span[0], span[1])
        ratio = zoom * min(3.4 / flat, 2.3 / (span[2] + 0.4 * flat)) * span   # fills the window; same scale along x, y, z
        fig.update_layout(title=title, width=950, height=720, margin=dict(l=0, r=0, t=50, b=0),
                          paper_bgcolor="white", legend=dict(x=0.01, y=0.98, itemsizing="constant"),
                          scene=dict(aspectmode="manual", aspectratio=dict(zip("xyz", ratio)), xaxis=hide, yaxis=hide, zaxis=hide,
                                     camera=dict(projection=dict(type="orthographic"),
                                                 eye=dict(x=0.5, y=-1.9, z=0.75))))
        return fig

    # ==================================================
    # ===== 2. and 3. real-space state =================
    # ==================================================
    def _state(self, state, cells, orbitals, eta):
        """Terms to draw as {node: [(n, W), ...]}, and a text with the weight they carry."""
        sources, W = split_state(state)
        W = W * _unit_phase(W)
        wfs = set(self.select(orbitals))
        total = (np.abs(W) ** 2).sum()
        nodes = self._group([(n, R, w) for (n, R), w in zip(sources, W)
                             if n in wfs and abs(w) ** 2 > eta * total], cells)
        if not nodes:
            raise ValueError("nothing to draw: check cells, orbitals and eta")
        drawn = sum(abs(w) ** 2 for v in nodes.values() for _, w in v)
        return nodes, f"{len(nodes)} atoms, drawn weight sum |W|^2 = {drawn:.3f} of {total:.3f}"

    def _hover(self, q, terms):
        lines = [f"<b>{self.atom_name(q[0])}, cell {q[1]}</b>"]
        lines += [f"{self.labels[n]}: |W| = {abs(w):.3f}, phase {np.degrees(np.angle(w)):+.0f} deg" for n, w in terms]
        return "<br>".join(lines)

    def _nodes(self, fig, nodes, size, color, scale, lim, bar):
        """Add one marker per node."""
        p = np.array([self.position(q) for q in nodes])
        fig.add_trace(go.Scatter3d(
            x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers", name="W", showlegend=False, hoverinfo="text",
            text=[self._hover(q, v) for q, v in nodes.items()],
            marker=dict(size=size, color=color, colorscale=scale, cmin=lim[0], cmax=lim[1], opacity=1,
                        line=dict(color="#191919", width=1), colorbar=dict(len=0.6, thickness=14, **bar))))

    @staticmethod
    def _size_key(fig, a_max, max_size, bottom=35):
        """Three circles with their |W| at the lower left, fixed on the page (pixels)."""
        text = dict(xref="paper", yref="paper", x=0, y=0, yanchor="middle", showarrow=False, font=dict(size=12))
        fig.add_annotation(text="|W|", xanchor="left", xshift=20, yshift=bottom, **text)
        x = 55
        for f in (0.25, 0.5, 1.0):
            d = _DRAWN * f * max_size
            fig.add_shape(type="circle", xref="paper", yref="paper", xanchor=0, yanchor=0,
                          xsizemode="pixel", ysizemode="pixel", x0=x, x1=x + d, y0=bottom - d / 2, y1=bottom + d / 2,
                          fillcolor="#e4e2da", line=dict(color="#191919", width=1.4))
            fig.add_annotation(text=f"{f * a_max:.2g}", xanchor="left", xshift=x + d + 2, yshift=bottom, **text)
            x += d + 45

    def plot_amplitude(self, state, cells=CELLS, orbitals=None, eta=1e-6, max_size=26, title=None):
        """
        Amplitude of W on every atom; colour and marker size both show it.
        If several selected WFs sit on one atom, the value is sqrt(sum |W_m|^2).

        INPUT
            state, cells, orbitals : see top of file
            eta      : float, terms with |W|^2 < eta * sum |W|^2 are not drawn
            max_size : marker size (pixels) of the largest amplitude
            title    : str or None
        OUTPUT
            plotly Figure. The title gives the drawn weight and the total weight of `state`
            (total = 5 if state holds 5 copies of norm 1 along c)
        ERROR
            ValueError if nothing is left to draw
        """
        nodes, info = self._state(state, cells, orbitals, eta)
        a = np.array([np.sqrt(sum(abs(w) ** 2 for _, w in v)) for v in nodes.values()])
        fig = self.plot_atoms(cells, 5, 0.35, title=f"{title or 'Amplitude of W'} ({info})")
        self._nodes(fig, nodes, 6 + (max_size - 6) * a / a.max(), a, _AMP, (0, a.max()), dict(title="|W|"))
        return fig

    def plot_phase(self, state, cells=CELLS, orbitals=None, eta=1e-6, max_size=26, title=None):
        """
        Phase of W on every atom: colour = phase, marker size = amplitude.
        A phase belongs to ONE WF. If several selected WFs sit on one atom, the largest one is drawn;
        hover shows all. Select a single orbital type to avoid this.

        INPUT, OUTPUT, ERROR : as plot_amplitude
        """
        nodes, info = self._state(state, cells, orbitals, eta)
        w = np.array([v[0][1] for v in nodes.values()])
        a = np.abs(w)
        fig = self.plot_atoms(cells, 5, 0.35, title=f"{title or 'Phase of W'} ({info})")
        self._nodes(fig, nodes, 6 + (max_size - 6) * a / a.max(), np.degrees(np.angle(w)), _PHASE_SCALE, (-180, 180),
                    dict(title="phase (deg)", tickvals=[-180, -90, 0, 90, 180],
                         ticktext=["180 (-)", "-90", "0 (+)", "+90", "180 (-)"]))
        return fig

    def plot_phase_amplitude(self, state, cells=CELLS, orbitals=None, eta=1e-6, max_size=34, title=None):
        """
        Amplitude and phase of W in one plot: circle diameter = |W|, colour = phase.
        The diameter is proportional to |W| (half the diameter = half the amplitude), and a size key is
        drawn at the lower left. Marker sizes below 3 pixels are raised to 3.
        A phase belongs to ONE WF. If several selected WFs sit on one atom, size and colour are those of
        the largest one; hover shows all. Select a single orbital type to avoid this.

        INPUT
            max_size : marker size (pixels) of the largest amplitude
            others   : as plot_amplitude
        OUTPUT, ERROR : as plot_amplitude
        """
        nodes, info = self._state(state, cells, orbitals, eta)
        w = np.array([v[0][1] for v in nodes.values()])
        a = np.abs(w)
        fig = self.plot_atoms(cells, 5, 0.35, title=f"{title or 'Amplitude and phase of W'} ({info})")
        self._nodes(fig, nodes, np.maximum(3, max_size * a / a.max()), np.degrees(np.angle(w)), _PHASE_SCALE,
                    (-180, 180), dict(title="phase (deg)", tickvals=[-180, -90, 0, 90, 180],
                                      ticktext=["180 (-)", "-90", "0 (+)", "+90", "180 (-)"]))
        self._size_key(fig, a.max(), max_size)
        return fig

    # ==================================================
    # ===== 4. hopping mechanism =======================
    # ==================================================
    @staticmethod
    def _edges(A, arrows, a_min, thresholds):
        """Slider positions (eV); every arrow belongs to the interval that contains its |A|."""
        big = max(abs(A[j, t]) for j, t in arrows)
        if thresholds is None:
            thresholds = [a_min * x for x in (2, 5, 10, 20, 50, 100, 200, 500) if a_min * x <= big]
        return [a_min] + [float(x) for x in thresholds if x > a_min]

    def _arrows(self, fig, hmap, A, arrows, edges, side=0.0, gap=0.6):
        """
        Draw the bonds arrows = [(j, t), ...]; bonds inside one atom are skipped.
        side : shift (Angstrom) to the right of the arrow, so that j -> t and t -> j lie next to each other
        gap  : distance (Angstrom) between the arrow and the target atom
        Returns the indices of the new traces, the interval of `edges` of each, and the colours used.
        """
        big = max(abs(A[j, t]) for j, t in arrows)
        first, step_of, bundle = len(fig.data), [], {}
        for j, t in arrows:
            b = int(np.searchsorted(edges, abs(A[j, t]), side="right")) - 1
            c = int(np.round(np.angle(A[j, t]) / (2 * np.pi / _NPHASE))) % _NPHASE
            bundle.setdefault((b, c), []).append((j, t))
        for (b, c), group in sorted(bundle.items()):
            color = _phase_color(2 * np.pi * c / _NPHASE)
            width = 2 + 10 * np.mean([abs(A[j, t]) for j, t in group]) / big
            line, tip, vec, text = [], [], [], []
            for j, t in group:
                p, q = self.position(self.node(*hmap.sources[j])), self.position(self.node(*hmap.targets[t]))
                d = np.linalg.norm(q - p)
                if d < 1e-6:                                          # bond inside one atom: no arrow possible
                    continue
                u = (q - p) / d
                if side:
                    v = np.cross(u, [0, 0, 1.0] if abs(u[2]) < 0.99 else [1.0, 0, 0])
                    p, q = p + side * v / np.linalg.norm(v), q + side * v / np.linalg.norm(v)
                end = q - min(gap, 0.25 * d) * u                      # stop before the target marker
                line += [p, end - 0.3 * u, [np.nan] * 3]
                tip.append(end); vec.append(u)
                text.append(f"{self.labels[hmap.sources[j][0]]} {hmap.sources[j][1]} -> "
                            f"{self.labels[hmap.targets[t][0]]} {hmap.targets[t][1]}<br>"
                            f"H = {1e3 * hmap.H[j, t].real:+.1f} meV, |W| = {abs(hmap.W[j]):.3f}<br>"
                            f"|A| = {1e3 * abs(A[j, t]):.1f} meV, phase {np.degrees(np.angle(A[j, t])):+.0f} deg")
            if not tip:
                continue
            line, tip, vec = np.array(line, float), np.array(tip), np.array(vec)
            fig.add_trace(go.Scatter3d(x=line[:, 0], y=line[:, 1], z=line[:, 2], mode="lines", hoverinfo="skip",
                                       line=dict(color=color, width=width), showlegend=False))
            fig.add_trace(go.Cone(x=tip[:, 0], y=tip[:, 1], z=tip[:, 2], u=vec[:, 0], v=vec[:, 1], w=vec[:, 2],
                                  anchor="tip", sizemode="raw", sizeref=0.45 + 0.35 * width / 12, showscale=False,
                                  colorscale=[[0, color], [1, color]], text=text, hoverinfo="text",
                                  lighting=dict(ambient=0.9, diffuse=0.2, specular=0)))
            step_of += [b, b]
        return list(range(first, first + len(step_of))), step_of, sorted({c for _, c in bundle})

    def _sources(self, fig, hmap, W, used, cells, max_size, extra=None):
        """One circle per source atom: all inside `cells`, and those in `used` (source indices) elsewhere.
        extra : dict {source index: hover text} or None."""
        src = {}
        for j, (m, R) in enumerate(hmap.sources):
            q = self.node(m, R)
            if j in used or self._inside(q, cells):
                src.setdefault(q, []).append((j, m, W[j]))
        src = {q: sorted(v, key=lambda x: -abs(x[2])) for q, v in src.items()}
        text = [self._hover(q, [(m, w) for _, m, w in v]) + "".join(f"<br>{extra[j]}" for j, _, _ in v if extra and j in extra)
                for q, v in src.items()]
        p = np.array([self.position(q) for q in src])
        a = np.array([abs(v[0][2]) for v in src.values()])
        fig.add_trace(go.Scatter3d(
            x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers", showlegend=False, hoverinfo="text", text=text, name="W",
            marker=dict(size=np.maximum(3, max_size * a / a.max()), opacity=1,
                        color=[_phase_color(np.angle(v[0][2])) for v in src.values()], line=dict(color="#191919", width=1))))
        self._size_key(fig, a.max(), max_size)

    def _arrow_controls(self, fig, edges, moving, step_of, colors):
        """Legend entries of the arrow colours, and the slider: only the arrow traces change."""
        for c in colors:
            deg = (c * 360 // _NPHASE + 180) % 360 - 180
            name = {0: "A > 0", -180: "A < 0"}.get(deg, f"A, phase {deg:+d} deg")
            fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode="lines", name=name,
                                       line=dict(color=_phase_color(np.radians(deg)), width=6)))
        if len(edges) > 1:
            steps = [dict(method="restyle", label=f"{1e3 * x:g}", args=[{"visible": [b >= i for b in step_of]}, moving])
                     for i, x in enumerate(edges)]
            fig.update_layout(margin=dict(b=90), sliders=[dict(
                active=0, steps=steps, x=0.1, len=0.8, pad=dict(t=10),
                currentvalue=dict(prefix="show arrows with |A| >= ", suffix=" meV"))])

    def plot_hopping(self, hmap, cells=CELLS, orbitals=None, targets=None, a_min=0.01, thresholds=None,
                     s_min=0.05, r_max=0.1, title=None, max_arrows=5000, max_size=20):
        """
        Arrows from the sources to the targets, one per bond with |A| >= threshold.
            arrow colour     phase of A = H W: red = positive, blue = negative. Red and blue arrows of
                             similar width that meet on one target cancel
            arrow width      grows with |A|
            circle           source, colour = phase of W, diameter proportional to |W| (key at the lower left)
            diamond          target atom, colour = class: weak grey, frustrated green, leak black.
                             S, T and the class always use ALL sources of hmap, also hidden arrows
        A slider under the figure changes the threshold.
        Arrows to several orbitals of one atom lie on top of each other: choose them with `orbitals`.

        INPUT
            hmap         : HoppingMap
            cells        : cells of the background lattice, and the range in which TARGETS are drawn.
                           All sources in this range are drawn; one outside only if it has an arrow
            orbitals     : target orbitals, see top of file
            targets      : list [(n, (R1, R2, R3)), ...] to draw, None = all targets of hmap
            a_min        : float, eV, smallest |A| that can be drawn = first position of the slider
            thresholds   : increasing list of slider positions (eV) above a_min; None = automatic
            s_min, r_max : class limits, see hopping_mechanism.classify
            title        : str or None
            max_arrows   : int, limit that keeps the figure usable
            max_size     : marker size (pixels) of the source with the largest |W|
        OUTPUT
            plotly Figure
        ERROR
            ValueError if no arrow is left, if there are more than max_arrows,
            or if a target is not in hmap.targets
        """
        ph = _unit_phase(hmap.W)
        A, S, T, kind = hmap.A * ph, hmap.S, hmap.T, classify(hmap, s_min, r_max)
        wfs = set(self.select(orbitals))
        if targets is None:
            chosen = range(len(hmap.targets))
        else:
            index = {t: i for i, t in enumerate(hmap.targets)}
            want = [(int(n), tuple(int(x) for x in R)) for n, R in targets]
            if not set(want) <= set(index):
                raise ValueError(f"targets not in hmap: {sorted(set(want) - set(index))[:3]}")
            chosen = [index[t] for t in want]
        chosen = [t for t in chosen if hmap.targets[t][0] in wfs and self._inside(self.node(*hmap.targets[t]), cells)]
        arrows = [(j, t) for t in chosen for j in np.flatnonzero(np.abs(A[:, t]) >= a_min)]
        if not arrows:
            raise ValueError(f"no bond with |A| >= {a_min:g} eV for these targets: lower a_min or change cells")
        if len(arrows) > max_arrows:
            raise ValueError(f"{len(arrows)} arrows > max_arrows = {max_arrows}: raise a_min or select orbitals")
        if title is None:
            title = "Hopping amplitudes A = H W"
        fig = self.plot_atoms(cells, 5, 0.35, title=title)

        edges = self._edges(A, arrows, a_min, thresholds)
        moving, step_of, colors = self._arrows(fig, hmap, A, arrows, edges)

        # --- source and target atoms
        self._sources(fig, hmap, hmap.W * ph, {j for j, _ in arrows}, cells, max_size)
        tgt = {}
        for t in sorted({t for _, t in arrows}):
            tgt.setdefault(self.node(*hmap.targets[t]), []).append(t)
        for c in ("weak", "frustrated", "leak"):
            # an atom with several target orbitals gets the most serious class
            qs = [q for q, ts in tgt.items() if max((kind[t] == "leak") * 2 + (kind[t] == "frustrated") for t in ts)
                  == ("weak", "frustrated", "leak").index(c)]
            if not qs:
                continue
            p = np.array([self.position(q) for q in qs])
            text = ["<br>".join([f"<b>{self.atom_name(q[0])}, cell {q[1]}</b>"] + [
                f"{self.labels[hmap.targets[t][0]]}: S = {1e3 * S[t]:.0f}, T = {1e3 * T[t]:.1f} meV, {kind[t]}"
                for t in tgt[q]]) for q in qs]
            fig.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers", name=f"target: {c}",
                                       text=text, hoverinfo="text",
                                       marker=dict(size=7, symbol="diamond", color=CLASS_COLORS[c],
                                                   line=dict(color="#191919", width=1))))
        self._arrow_controls(fig, edges, moving, step_of, colors)
        return fig

    # ==================================================
    # ===== 5. hopping among the sites of the state ====
    # ==================================================
    def plot_internal_hopping(self, imap, cells=CELLS, orbitals=None, a_min=0.01, thresholds=None, title=None,
                              max_arrows=5000, max_size=26):
        """
        Arrows between the sites where W is not zero, one per bond and direction with |A| >= threshold.
            circle   site of the state, colour = phase of W, diameter proportional to |W|
            arrow    A[j, t] = H W_j that site j sends to site t, colour = phase of A (red +, blue -).
                     An arrow with the colour of the circle it points to RAISES the energy of that site,
                     the opposite colour LOWERS it. The two directions of a bond lie next to each other
            hover    on a circle: E_t = (H W)_t / W_t = on-site energy + hopping from the other sources
        On-site energies and bonds between two WFs of one atom have no arrow, but they are in the hover.
        A slider under the figure changes the threshold. S, T and the target classes are not used here.

        INPUT
            imap       : HoppingMap from internal_map
            cells      : cells of the background lattice, and the range in which targets are drawn.
                         A source outside this range is drawn only if it has an arrow
            orbitals   : BOTH ends of the arrows, see top of file. All sources stay drawn as circles
            a_min, thresholds, title, max_arrows, max_size : as plot_hopping
        OUTPUT
            plotly Figure
        ERROR
            ValueError if a target of imap is not a source, if no arrow is left, or if there are more
            than max_arrows
        """
        index = {q: j for j, q in enumerate(imap.sources)}
        if not set(imap.targets) <= set(index):
            raise ValueError("a target is not a source: use internal_map")
        ph = _unit_phase(imap.W)
        A, W = imap.A * ph, imap.W * ph
        wfs = set(self.select(orbitals))
        node_s, node_t = [self.node(*q) for q in imap.sources], [self.node(*q) for q in imap.targets]
        arrows = [(j, t) for j, t in np.argwhere(np.abs(A) >= a_min)
                  if imap.sources[j][0] in wfs and imap.targets[t][0] in wfs
                  and self._inside(node_t[t], cells) and node_s[j] != node_t[t]]
        if not arrows:
            raise ValueError(f"no bond with |A| >= {a_min:g} eV among these sites: lower a_min or change cells")
        if len(arrows) > max_arrows:
            raise ValueError(f"{len(arrows)} arrows > max_arrows = {max_arrows}: raise a_min or select orbitals")
        fig = self.plot_atoms(cells, 5, 0.35, title=title or "Hopping among the sites of the state")
        edges = self._edges(A, arrows, a_min, thresholds)
        moving, step_of, colors = self._arrows(fig, imap, A, arrows, edges, side=0.13, gap=0.45)
        extra = {}
        for t, q in enumerate(imap.targets):
            j = index[q]
            E, own = (A[:, t].sum() / W[j]).real, imap.H[j, t].real
            extra[j] = f"{self.labels[q[0]]}: E = {E:+.3f} eV = on-site {own:+.3f}, hopping {E - own:+.3f}"
        self._sources(fig, imap, W, {j for j, _ in arrows}, cells, max_size, extra)
        self._arrow_controls(fig, edges, moving, step_of, colors)
        return fig
