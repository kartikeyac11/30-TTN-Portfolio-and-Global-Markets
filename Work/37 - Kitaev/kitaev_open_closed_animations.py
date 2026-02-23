import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


# Output folder for generated animations.
OUT_DIR = r"c:\Users\Admin\Downloads\Work\37 - Kitaev\open_closed_animations"
os.makedirs(OUT_DIR, exist_ok=True)


def kitaev_bdg(n_sites, t=1.0, delta=1.0, mu=0.0, periodic=False):
    """
    Real-space BdG Hamiltonian in Nambu basis:
    Psi = (c_1,...,c_N, c_1^dagger,...,c_N^dagger)^T
    """
    a = np.zeros((n_sites, n_sites), dtype=float)
    b = np.zeros((n_sites, n_sites), dtype=float)

    for i in range(n_sites):
        a[i, i] = -mu

    for i in range(n_sites - 1):
        a[i, i + 1] = -t
        a[i + 1, i] = -t
        b[i, i + 1] = delta
        b[i + 1, i] = -delta

    if periodic and n_sites > 2:
        a[n_sites - 1, 0] = -t
        a[0, n_sites - 1] = -t
        b[n_sites - 1, 0] = delta
        b[0, n_sites - 1] = -delta

    top = np.hstack((a, b))
    bottom = np.hstack((-b, -a))
    return np.vstack((top, bottom))


def mode_density(eigvec, n_sites):
    u = eigvec[:n_sites]
    v = eigvec[n_sites:]
    dens = np.abs(u) ** 2 + np.abs(v) ** 2
    total = dens.sum()
    if total > 0:
        dens = dens / total
    return dens


def sweep_spectra(n_sites=36, t=1.0, delta=1.0, mu_vals=None):
    if mu_vals is None:
        mu_vals = np.linspace(-3.2, 3.2, 100)

    open_eigs = []
    closed_eigs = []
    open_minabs = []
    closed_minabs = []

    for mu in mu_vals:
        h_open = kitaev_bdg(n_sites, t=t, delta=delta, mu=mu, periodic=False)
        h_closed = kitaev_bdg(n_sites, t=t, delta=delta, mu=mu, periodic=True)

        eo = np.linalg.eigvalsh(h_open)
        ec = np.linalg.eigvalsh(h_closed)

        open_eigs.append(eo)
        closed_eigs.append(ec)
        open_minabs.append(np.min(np.abs(eo)))
        closed_minabs.append(np.min(np.abs(ec)))

    return (
        np.array(mu_vals),
        np.array(open_eigs),
        np.array(closed_eigs),
        np.array(open_minabs),
        np.array(closed_minabs),
    )


def animate_majorana_geometry(n_sites=10, frames=80):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    ax_open, ax_closed = axes

    x = np.arange(1, n_sites + 1)
    y_a = np.full(n_sites, 0.65)
    y_b = np.full(n_sites, -0.65)

    # Open-chain layout.
    ax_open.scatter(x, y_a, s=70, color="#1D3557", zorder=3)
    ax_open.scatter(x, y_b, s=70, color="#9B2226", zorder=3)
    open_onsite = []
    open_inter = []
    for i in range(n_sites):
        ln, = ax_open.plot([x[i], x[i]], [y_a[i], y_b[i]], lw=3, color="#6C757D", alpha=1.0)
        open_onsite.append(ln)
    for i in range(n_sites - 1):
        ln, = ax_open.plot([x[i], x[i + 1]], [y_b[i], y_a[i + 1]], lw=3, color="#2A9D8F", alpha=0.0)
        open_inter.append(ln)
    open_left = ax_open.scatter([x[0]], [y_a[0]], s=210, facecolors="none", edgecolors="#F4A261", linewidths=2, alpha=0.0)
    open_right = ax_open.scatter([x[-1]], [y_b[-1]], s=210, facecolors="none", edgecolors="#F4A261", linewidths=2, alpha=0.0)

    ax_open.set_title("Open Chain (OBC)")
    ax_open.set_xlim(0.2, n_sites + 0.8)
    ax_open.set_ylim(-1.2, 1.2)
    ax_open.set_xticks(x)
    ax_open.set_yticks([])
    ax_open.set_xlabel("Site")
    ax_open.grid(axis="x", alpha=0.15)

    # Closed-chain layout on a ring.
    th = np.linspace(0, 2 * np.pi, n_sites, endpoint=False)
    r_a = 1.05
    r_b = 0.80
    xa = r_a * np.cos(th)
    ya = r_a * np.sin(th)
    xb = r_b * np.cos(th)
    yb = r_b * np.sin(th)

    ax_closed.scatter(xa, ya, s=60, color="#1D3557", zorder=3)
    ax_closed.scatter(xb, yb, s=60, color="#9B2226", zorder=3)
    closed_onsite = []
    closed_inter = []
    for i in range(n_sites):
        ln, = ax_closed.plot([xa[i], xb[i]], [ya[i], yb[i]], lw=3, color="#6C757D", alpha=1.0)
        closed_onsite.append(ln)
    for i in range(n_sites):
        j = (i + 1) % n_sites
        ln, = ax_closed.plot([xb[i], xa[j]], [yb[i], ya[j]], lw=3, color="#2A9D8F", alpha=0.0)
        closed_inter.append(ln)

    circle = plt.Circle((0, 0), 1.2, fill=False, ls="--", lw=1, color="#ADB5BD", alpha=0.6)
    ax_closed.add_patch(circle)
    ax_closed.set_title("Closed Chain (PBC)")
    ax_closed.set_aspect("equal")
    ax_closed.set_xlim(-1.45, 1.45)
    ax_closed.set_ylim(-1.45, 1.45)
    ax_closed.set_xticks([])
    ax_closed.set_yticks([])

    title = fig.suptitle("", fontsize=13)

    def update(frame):
        s = frame / (frames - 1)
        for ln in open_onsite:
            ln.set_alpha(1.0 - s)
        for ln in open_inter:
            ln.set_alpha(s)
        for ln in closed_onsite:
            ln.set_alpha(1.0 - s)
        for ln in closed_inter:
            ln.set_alpha(s)

        open_left.set_alpha(s)
        open_right.set_alpha(s)

        if s < 0.5:
            title.set_text("Trivial pairing: Majoranas pair locally (both OBC and PBC)")
        else:
            title.set_text("Topological pairing: OBC leaves edge Majoranas, PBC leaves none")

        artists = open_onsite + open_inter + closed_onsite + closed_inter
        artists.extend([open_left, open_right, title])
        return artists

    ani = FuncAnimation(fig, update, frames=frames, interval=90, blit=False)
    out = os.path.join(OUT_DIR, "01_geometry_obc_vs_pbc.gif")
    ani.save(out, writer=PillowWriter(fps=12))
    plt.close(fig)


def animate_spectrum_comparison():
    n_sites = 36
    mu_vals, open_eigs, closed_eigs, open_minabs, closed_minabs = sweep_spectra(n_sites=n_sites)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7), constrained_layout=True)
    ax_o_spec, ax_c_spec = axes[0]
    ax_o_gap, ax_c_gap = axes[1]

    idx = np.arange(1, 2 * n_sites + 1)
    sc_o = ax_o_spec.scatter(idx, open_eigs[0], s=12, color="#1D3557")
    sc_c = ax_c_spec.scatter(idx, closed_eigs[0], s=12, color="#1D3557")

    for ax, title in [(ax_o_spec, "Open Chain Spectrum (OBC)"), (ax_c_spec, "Closed Chain Spectrum (PBC)")]:
        ax.set_title(title)
        ax.set_xlabel("BdG level index")
        ax.set_ylabel("Energy")
        ax.axhline(0, color="black", lw=1)
        ax.set_ylim(-4.2, 4.2)
        ax.grid(alpha=0.2)

    ax_o_gap.plot(mu_vals, open_minabs, color="#2A9D8F", lw=2)
    ax_c_gap.plot(mu_vals, closed_minabs, color="#2A9D8F", lw=2)
    cursor_o = ax_o_gap.axvline(mu_vals[0], color="#F4A261", lw=2)
    cursor_c = ax_c_gap.axvline(mu_vals[0], color="#F4A261", lw=2)
    point_o, = ax_o_gap.plot([mu_vals[0]], [open_minabs[0]], "o", color="#E76F51")
    point_c, = ax_c_gap.plot([mu_vals[0]], [closed_minabs[0]], "o", color="#E76F51")

    for ax, title in [(ax_o_gap, "OBC: min |E| vs mu"), (ax_c_gap, "PBC: min |E| vs mu")]:
        ax.set_title(title)
        ax.set_xlabel("mu")
        ax.set_ylabel("min |E|")
        ax.axvline(-2, ls="--", color="#9B2226", lw=1)
        ax.axvline(2, ls="--", color="#9B2226", lw=1)
        ax.set_xlim(mu_vals[0], mu_vals[-1])
        ax.set_ylim(0, max(open_minabs.max(), closed_minabs.max()) * 1.05)
        ax.grid(alpha=0.2)

    label = fig.suptitle("", fontsize=13)

    def update(frame):
        mu = mu_vals[frame]
        eo = open_eigs[frame]
        ec = closed_eigs[frame]
        sc_o.set_offsets(np.column_stack([idx, eo]))
        sc_c.set_offsets(np.column_stack([idx, ec]))

        cursor_o.set_xdata([mu, mu])
        cursor_c.set_xdata([mu, mu])
        point_o.set_data([mu], [open_minabs[frame]])
        point_c.set_data([mu], [closed_minabs[frame]])

        phase = "topological" if abs(mu) < 2 else "trivial"
        label.set_text(f"mu={mu:+.2f} | phase by bulk criterion: {phase} (for t=Delta=1)")
        return sc_o, sc_c, cursor_o, cursor_c, point_o, point_c, label

    ani = FuncAnimation(fig, update, frames=len(mu_vals), interval=85, blit=False)
    out = os.path.join(OUT_DIR, "02_spectrum_obc_vs_pbc.gif")
    ani.save(out, writer=PillowWriter(fps=14))
    plt.close(fig)


def animate_lowest_mode_density():
    n_sites = 56
    mu_vals = np.linspace(-2.8, 2.8, 90)
    x = np.arange(1, n_sites + 1)

    # Precompute densities for smooth animation.
    d_open = []
    d_closed = []
    e_open = []
    e_closed = []
    for mu in mu_vals:
        h_o = kitaev_bdg(n_sites, t=1.0, delta=1.0, mu=mu, periodic=False)
        h_c = kitaev_bdg(n_sites, t=1.0, delta=1.0, mu=mu, periodic=True)

        vals_o, vecs_o = np.linalg.eigh(h_o)
        vals_c, vecs_c = np.linalg.eigh(h_c)

        io = np.argmin(np.abs(vals_o))
        ic = np.argmin(np.abs(vals_c))

        d_open.append(mode_density(vecs_o[:, io], n_sites))
        d_closed.append(mode_density(vecs_c[:, ic], n_sites))
        e_open.append(np.abs(vals_o[io]))
        e_closed.append(np.abs(vals_c[ic]))

    d_open = np.array(d_open)
    d_closed = np.array(d_closed)
    e_open = np.array(e_open)
    e_closed = np.array(e_closed)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)
    ax_o, ax_c = axes
    line_o, = ax_o.plot(x, d_open[0], color="#1D3557", lw=2)
    line_c, = ax_c.plot(x, d_closed[0], color="#1D3557", lw=2)

    for ax, title in [(ax_o, "OBC: Lowest-|E| Mode Density"), (ax_c, "PBC: Lowest-|E| Mode Density")]:
        ax.set_title(title)
        ax.set_xlabel("Site")
        ax.set_ylabel(r"$|u_j|^2 + |v_j|^2$")
        ax.set_yscale("log")
        ax.set_ylim(1e-6, 1)
        ax.grid(alpha=0.2)

    text_o = ax_o.text(0.02, 0.92, "", transform=ax_o.transAxes, fontsize=10)
    text_c = ax_c.text(0.02, 0.92, "", transform=ax_c.transAxes, fontsize=10)
    head = fig.suptitle("", fontsize=13)

    def update(frame):
        mu = mu_vals[frame]
        line_o.set_ydata(d_open[frame])
        line_c.set_ydata(d_closed[frame])
        text_o.set_text(f"mu={mu:+.2f}, min|E|={e_open[frame]:.2e}")
        text_c.set_text(f"mu={mu:+.2f}, min|E|={e_closed[frame]:.2e}")
        phase = "topological window" if abs(mu) < 2 else "trivial window"
        head.set_text(f"Localization contrast in {phase}")
        return line_o, line_c, text_o, text_c, head

    ani = FuncAnimation(fig, update, frames=len(mu_vals), interval=95, blit=False)
    out = os.path.join(OUT_DIR, "03_lowest_mode_density_obc_vs_pbc.gif")
    ani.save(out, writer=PillowWriter(fps=12))
    plt.close(fig)


def write_readme():
    text = """# Open vs Closed Kitaev Chain Animations

This script generates three GIFs to explain the Kitaev chain under:
- OBC (open boundary conditions)
- PBC (closed/periodic boundary conditions)

Files:
- `01_geometry_obc_vs_pbc.gif`:
  Pairing pattern morph from trivial to topological in OBC and PBC.
  OBC leaves edge Majoranas; PBC leaves no edges.
- `02_spectrum_obc_vs_pbc.gif`:
  Spectrum snapshots and min|E| versus chemical potential `mu`.
  OBC shows near-zero edge modes in `|mu| < 2t` (finite-size splitting),
  while PBC does not produce edge-zero modes.
- `03_lowest_mode_density_obc_vs_pbc.gif`:
  Spatial density of the lowest-|E| mode for OBC vs PBC.

Run:

```powershell
python .\\kitaev_open_closed_animations.py
```
"""
    with open(os.path.join(OUT_DIR, "README.md"), "w", encoding="utf-8") as f:
        f.write(text)


def main():
    animate_majorana_geometry()
    animate_spectrum_comparison()
    animate_lowest_mode_density()
    write_readme()
    print(f"Saved animations to: {OUT_DIR}")


if __name__ == "__main__":
    main()
