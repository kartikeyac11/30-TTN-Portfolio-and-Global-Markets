import os
import itertools
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


OUT_DIR = r"c:\Users\Admin\Downloads\Work\38 - SYK"
os.makedirs(OUT_DIR, exist_ok=True)


def kron_n(ops):
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


def build_majorana_ops(n_majoranas):
    """Jordan-Wigner Majorana operators gamma_a, with {gamma_a,gamma_b}=2 delta_ab."""
    if n_majoranas % 2 != 0:
        raise ValueError("n_majoranas must be even.")

    n_qubits = n_majoranas // 2
    i2 = np.eye(2, dtype=complex)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)

    gammas = []
    for j in range(n_qubits):
        prefix = [sz] * j
        suffix = [i2] * (n_qubits - j - 1)
        gammas.append(kron_n(prefix + [sx] + suffix))  # gamma_{2j}
        gammas.append(kron_n(prefix + [sy] + suffix))  # gamma_{2j+1}
    return gammas


def pair_indices(m):
    return list(itertools.combinations(range(m), 2))


def four_indices(m):
    return list(itertools.combinations(range(m), 4))


class SYKChainToy:
    """
    Small q=4 SYK-chain toy model:
    - L sites (SYK dots)
    - m Majoranas per site
    - on-site q=4 random couplings
    - nearest-neighbor inter-site (2+2) q=4 random couplings
    - boundary bond scaled by lambda_b in [0,1] to interpolate OBC -> PBC
    """

    def __init__(self, l_sites=3, m_per_site=4, j_scale=1.0, k_scale=0.8, seed=13):
        self.l_sites = l_sites
        self.m_per_site = m_per_site
        self.n_majoranas = l_sites * m_per_site
        if self.n_majoranas % 2 != 0:
            raise ValueError("Total number of Majoranas must be even.")

        self.rng = np.random.default_rng(seed)
        self.gammas = build_majorana_ops(self.n_majoranas)
        self.dim = self.gammas[0].shape[0]
        self.j_scale = j_scale
        self.k_scale = k_scale

        self._build_term_blocks()

    def site_modes(self, x):
        start = x * self.m_per_site
        return list(range(start, start + self.m_per_site))

    def _build_term_blocks(self):
        onsite_terms = []
        nn_terms = []
        boundary_terms = []

        onsite_scale = self.j_scale / max(1.0, self.m_per_site ** 1.5)
        bond_scale = self.k_scale / max(1.0, self.m_per_site ** 1.5)

        # On-site q=4 terms.
        for x in range(self.l_sites):
            local = self.site_modes(x)
            for comb in four_indices(self.m_per_site):
                inds = [local[i] for i in comb]
                coeff = self.rng.normal(0.0, onsite_scale)
                op = (
                    self.gammas[inds[0]]
                    @ self.gammas[inds[1]]
                    @ self.gammas[inds[2]]
                    @ self.gammas[inds[3]]
                )
                onsite_terms.append((coeff, op))

        # Nearest-neighbor inter-site (2+2) terms for open links.
        open_links = [(x, x + 1) for x in range(self.l_sites - 1)]
        for x, y in open_links:
            modes_x = self.site_modes(x)
            modes_y = self.site_modes(y)
            for ij in pair_indices(self.m_per_site):
                for kl in pair_indices(self.m_per_site):
                    i, j = modes_x[ij[0]], modes_x[ij[1]]
                    k, l = modes_y[kl[0]], modes_y[kl[1]]
                    coeff = self.rng.normal(0.0, bond_scale)
                    op = self.gammas[i] @ self.gammas[j] @ self.gammas[k] @ self.gammas[l]
                    nn_terms.append((coeff, op))

        # Boundary link terms for periodic closure (scaled by lambda_b later).
        x, y = self.l_sites - 1, 0
        modes_x = self.site_modes(x)
        modes_y = self.site_modes(y)
        for ij in pair_indices(self.m_per_site):
            for kl in pair_indices(self.m_per_site):
                i, j = modes_x[ij[0]], modes_x[ij[1]]
                k, l = modes_y[kl[0]], modes_y[kl[1]]
                coeff = self.rng.normal(0.0, bond_scale)
                op = self.gammas[i] @ self.gammas[j] @ self.gammas[k] @ self.gammas[l]
                boundary_terms.append((coeff, op))

        h_onsite = np.zeros((self.dim, self.dim), dtype=complex)
        h_nn = np.zeros((self.dim, self.dim), dtype=complex)
        h_boundary = np.zeros((self.dim, self.dim), dtype=complex)

        for coeff, op in onsite_terms:
            h_onsite += coeff * op
        for coeff, op in nn_terms:
            h_nn += coeff * op
        for coeff, op in boundary_terms:
            h_boundary += coeff * op

        # Numerical cleanup for Hermiticity.
        self.h_open = 0.5 * ((h_onsite + h_nn) + (h_onsite + h_nn).conj().T)
        self.h_boundary = 0.5 * (h_boundary + h_boundary.conj().T)

    def hamiltonian(self, lambda_b):
        return self.h_open + lambda_b * self.h_boundary

    def spectrum_data(self, lambdas):
        eigvals = []
        rvals = []
        gaps = []
        corr_mats = []
        edge_corr = []

        probe_modes = [x * self.m_per_site for x in range(self.l_sites)]
        corr_ops = {}
        for a in range(self.l_sites):
            for b in range(self.l_sites):
                if a == b:
                    continue
                ia = probe_modes[a]
                ib = probe_modes[b]
                corr_ops[(a, b)] = 1j * (self.gammas[ia] @ self.gammas[ib])

        for lam in lambdas:
            h = self.hamiltonian(lam)
            vals, vecs = np.linalg.eigh(h)
            eigvals.append(vals.real)

            spacings = np.diff(vals.real)
            if len(spacings) >= 3:
                s1 = spacings[:-1]
                s2 = spacings[1:]
                with np.errstate(divide="ignore", invalid="ignore"):
                    r = np.where(np.maximum(s1, s2) > 0, np.minimum(s1, s2) / np.maximum(s1, s2), np.nan)
                rvals.append(np.nanmean(r))
            else:
                rvals.append(np.nan)

            gaps.append(vals.real[1] - vals.real[0])

            gs = vecs[:, 0]
            cm = np.zeros((self.l_sites, self.l_sites), dtype=float)
            for a in range(self.l_sites):
                for b in range(self.l_sites):
                    if a == b:
                        continue
                    op = corr_ops[(a, b)]
                    val = np.vdot(gs, op @ gs)
                    cm[a, b] = np.abs(np.real(val))
            corr_mats.append(cm)

            edge_corr.append(cm[0, self.l_sites - 1])

        return (
            np.array(eigvals),
            np.array(rvals),
            np.array(gaps),
            np.array(corr_mats),
            np.array(edge_corr),
        )


def animate_geometry(l_sites, m_per_site):
    fig, ax = plt.subplots(figsize=(8.8, 4.5), constrained_layout=True)

    center_x = np.linspace(-2.6, 2.6, l_sites)
    center_y = np.zeros(l_sites)
    dot_colors = ["#1D3557", "#2A9D8F", "#E76F51", "#6A4C93", "#3A86FF"]

    dot_radius = 0.72
    mode_radius = 0.18

    circles = []
    for i in range(l_sites):
        c = plt.Circle((center_x[i], center_y[i]), dot_radius, fill=False, lw=2, color=dot_colors[i % len(dot_colors)])
        ax.add_patch(c)
        circles.append(c)
        ax.text(center_x[i], center_y[i] + 1.0, f"SYK dot {i}", ha="center", fontsize=10)

        th = np.linspace(0, 2 * np.pi, m_per_site, endpoint=False)
        px = center_x[i] + mode_radius * np.cos(th)
        py = center_y[i] + mode_radius * np.sin(th)
        ax.scatter(px, py, s=36, color=dot_colors[i % len(dot_colors)], zorder=3)

    open_links = []
    for i in range(l_sites - 1):
        ln, = ax.plot(
            [center_x[i] + dot_radius, center_x[i + 1] - dot_radius],
            [0, 0],
            lw=4,
            color="#264653",
            alpha=1.0,
        )
        open_links.append(ln)

    boundary_link, = ax.plot(
        [center_x[-1], center_x[0]],
        [0.6, 0.6],
        lw=4,
        color="#F4A261",
        alpha=0.0,
    )
    boundary_hint = ax.text(0, 1.28, "Boundary link off (open chain)", ha="center", fontsize=11)

    ax.set_xlim(-3.7, 3.7)
    ax.set_ylim(-1.5, 1.6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("SYK Chain Geometry: OBC to PBC")

    n_frames = 70

    def update(frame):
        s = frame / (n_frames - 1)
        boundary_link.set_alpha(s)
        if s < 0.5:
            boundary_hint.set_text("Boundary link off (open chain)")
        else:
            boundary_hint.set_text("Boundary link on (closed/periodic chain)")
        return circles + open_links + [boundary_link, boundary_hint]

    ani = FuncAnimation(fig, update, frames=n_frames, interval=90, blit=False)
    ani.save(os.path.join(OUT_DIR, "01_syk_geometry_open_to_closed.gif"), writer=PillowWriter(fps=12))
    plt.close(fig)


def animate_spectrum(lambdas, eigvals, rvals, gaps):
    n_levels = eigvals.shape[1]
    x_levels = np.arange(1, n_levels + 1)

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
    ax1, ax2 = axes

    sc = ax1.scatter(x_levels, eigvals[0], s=15, color="#1D3557")
    ax1.axhline(0, color="black", lw=1)
    ax1.set_ylabel("Many-body energy")
    ax1.set_xlabel("Level index")
    ax1.set_title("SYK-chain many-body spectrum while boundary closes")
    ax1.grid(alpha=0.2)

    ax2.plot(lambdas, rvals, color="#2A9D8F", lw=2, label="mean adjacent-gap ratio r")
    ax2.plot(lambdas, np.abs(gaps), color="#E76F51", lw=2, label="|E1 - E0|")
    point_r, = ax2.plot([lambdas[0]], [rvals[0]], "o", color="#2A9D8F")
    point_g, = ax2.plot([lambdas[0]], [np.abs(gaps[0])], "o", color="#E76F51")
    cursor = ax2.axvline(lambdas[0], color="#F4A261", lw=2)
    ax2.axhline(0.386, ls="--", color="#6C757D", lw=1, label="Poisson ~0.386")
    ax2.axhline(0.536, ls="--", color="#495057", lw=1, label="GOE ~0.536")
    ax2.set_xlabel("Boundary coupling lambda_b (0=open, 1=closed)")
    ax2.set_ylabel("Spectral diagnostics")
    ax2.set_ylim(0, max(np.nanmax(rvals), np.max(np.abs(gaps)), 0.6) * 1.1)
    ax2.grid(alpha=0.2)
    ax2.legend(loc="upper right")

    head = fig.suptitle("", fontsize=12)

    def update(frame):
        lam = lambdas[frame]
        sc.set_offsets(np.column_stack([x_levels, eigvals[frame]]))
        cursor.set_xdata([lam, lam])
        point_r.set_data([lam], [rvals[frame]])
        point_g.set_data([lam], [np.abs(gaps[frame])])
        phase = "open chain" if lam < 0.5 else "closed chain"
        head.set_text(f"lambda_b={lam:.2f} ({phase})")
        return sc, cursor, point_r, point_g, head

    ani = FuncAnimation(fig, update, frames=len(lambdas), interval=100, blit=False)
    ani.save(os.path.join(OUT_DIR, "02_syk_spectrum_boundary_sweep.gif"), writer=PillowWriter(fps=10))
    plt.close(fig)


def animate_correlations(lambdas, corr_mats, edge_corr):
    l_sites = corr_mats.shape[1]

    fig = plt.figure(figsize=(10.5, 5.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    ax_open = fig.add_subplot(gs[0, 0])
    ax_curr = fig.add_subplot(gs[0, 1])
    ax_line = fig.add_subplot(gs[1, :])

    im_open = ax_open.imshow(corr_mats[0], cmap="viridis", vmin=0, vmax=np.max(corr_mats))
    im_curr = ax_curr.imshow(corr_mats[0], cmap="viridis", vmin=0, vmax=np.max(corr_mats))
    ax_open.set_title("Open-chain correlations (lambda_b=0)")
    ax_curr.set_title("Current correlations")

    for ax in (ax_open, ax_curr):
        ax.set_xlabel("Site y")
        ax.set_ylabel("Site x")
        ax.set_xticks(np.arange(l_sites))
        ax.set_yticks(np.arange(l_sites))

    cbar = fig.colorbar(im_curr, ax=[ax_open, ax_curr], shrink=0.85)
    cbar.set_label(r"$| \langle i \chi_{x,0}\chi_{y,0} \rangle |$")

    ax_line.plot(lambdas, edge_corr, color="#1D3557", lw=2)
    point, = ax_line.plot([lambdas[0]], [edge_corr[0]], "o", color="#E76F51")
    cursor = ax_line.axvline(lambdas[0], color="#F4A261", lw=2)
    ax_line.set_xlabel("Boundary coupling lambda_b")
    ax_line.set_ylabel("Edge-to-edge correlation |C(0,L-1)|")
    ax_line.grid(alpha=0.25)

    head = fig.suptitle("", fontsize=12)

    def update(frame):
        lam = lambdas[frame]
        im_curr.set_data(corr_mats[frame])
        cursor.set_xdata([lam, lam])
        point.set_data([lam], [edge_corr[frame]])
        head.set_text(f"Ground-state correlation flow | lambda_b={lam:.2f}")
        return im_curr, cursor, point, head

    ani = FuncAnimation(fig, update, frames=len(lambdas), interval=100, blit=False)
    ani.save(os.path.join(OUT_DIR, "03_syk_groundstate_correlations.gif"), writer=PillowWriter(fps=10))
    plt.close(fig)


def save_static_summary(lambdas, eigvals, rvals, gaps, edge_corr):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    ax1, ax2, ax3 = axes

    ax1.plot(eigvals[0], ".", ms=4, color="#1D3557", label="open")
    ax1.plot(eigvals[-1], ".", ms=4, color="#E76F51", label="closed")
    ax1.axhline(0, color="black", lw=1)
    ax1.set_title("Spectrum: open vs closed")
    ax1.set_xlabel("Level index")
    ax1.set_ylabel("Energy")
    ax1.legend()
    ax1.grid(alpha=0.2)

    ax2.plot(lambdas, rvals, color="#2A9D8F", lw=2, label="r")
    ax2.plot(lambdas, np.abs(gaps), color="#E76F51", lw=2, label="|E1-E0|")
    ax2.set_title("Spectral diagnostics")
    ax2.set_xlabel("lambda_b")
    ax2.grid(alpha=0.2)
    ax2.legend()

    ax3.plot(lambdas, edge_corr, color="#1D3557", lw=2)
    ax3.set_title("Edge correlation flow")
    ax3.set_xlabel("lambda_b")
    ax3.set_ylabel("|C(0,L-1)|")
    ax3.grid(alpha=0.2)

    fig.savefig(os.path.join(OUT_DIR, "04_syk_open_closed_summary.png"), dpi=180)
    plt.close(fig)


def write_readme(l_sites, m_per_site):
    text = f"""# SYK Open vs Closed Chain Animations

This folder contains a small exact-diagonalization toy model for a **q=4 SYK chain**:
- `L = {l_sites}` SYK dots
- `M = {m_per_site}` Majoranas per dot
- random on-site q=4 couplings
- random nearest-neighbor (2+2) q=4 couplings
- boundary coupling `lambda_b` interpolates:
  - `lambda_b = 0` -> open chain (OBC)
  - `lambda_b = 1` -> closed/periodic chain (PBC)

Outputs:
- `01_syk_geometry_open_to_closed.gif`
- `02_syk_spectrum_boundary_sweep.gif`
- `03_syk_groundstate_correlations.gif`
- `04_syk_open_closed_summary.png`

Main script:
- `syk_open_closed_animations.py`

Run:

```powershell
python .\\syk_open_closed_animations.py
```
"""
    with open(os.path.join(OUT_DIR, "README.md"), "w", encoding="utf-8") as f:
        f.write(text)


def main():
    l_sites = 3
    m_per_site = 4
    lambdas = np.linspace(0.0, 1.0, 60)

    model = SYKChainToy(l_sites=l_sites, m_per_site=m_per_site, seed=17)
    eigvals, rvals, gaps, corr_mats, edge_corr = model.spectrum_data(lambdas)

    animate_geometry(l_sites=l_sites, m_per_site=m_per_site)
    animate_spectrum(lambdas, eigvals, rvals, gaps)
    animate_correlations(lambdas, corr_mats, edge_corr)
    save_static_summary(lambdas, eigvals, rvals, gaps, edge_corr)
    write_readme(l_sites=l_sites, m_per_site=m_per_site)

    print(f"Saved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
