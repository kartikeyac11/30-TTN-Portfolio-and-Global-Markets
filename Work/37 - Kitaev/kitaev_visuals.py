import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


OUT_DIR = r"c:\Users\Admin\Downloads\Work\37 - Kitaev"
os.makedirs(OUT_DIR, exist_ok=True)


def kitaev_bdg_open(n_sites, t, delta, mu):
    """Build real-space BdG Hamiltonian for open Kitaev chain in Nambu basis [c, c^dagger]."""
    a = np.zeros((n_sites, n_sites), dtype=float)
    b = np.zeros((n_sites, n_sites), dtype=float)

    for i in range(n_sites):
        a[i, i] = -mu

    for i in range(n_sites - 1):
        a[i, i + 1] = -t
        a[i + 1, i] = -t
        b[i, i + 1] = delta
        b[i + 1, i] = -delta

    top = np.hstack([a, b])
    bot = np.hstack([-b, -a])
    h = np.vstack([top, bot])
    return h


def open_chain_spectrum_vs_mu(n_sites=40, t=1.0, delta=1.0, mu_values=None):
    if mu_values is None:
        mu_values = np.linspace(-3.5, 3.5, 161)

    all_eigs = []
    for mu in mu_values:
        h = kitaev_bdg_open(n_sites, t, delta, mu)
        eigs = np.linalg.eigvalsh(h)
        all_eigs.append(np.sort(eigs))

    return mu_values, np.array(all_eigs)


def bulk_dispersion(t=1.0, delta=1.0, mu=0.0, n_k=400):
    k = np.linspace(-np.pi, np.pi, n_k)
    ek = 2.0 * np.sqrt((t * np.cos(k) + mu / 2.0) ** 2 + (delta * np.sin(k)) ** 2)
    return k, ek


def edge_mode_density(n_sites=60, t=1.0, delta=1.0, mu=0.0):
    h = kitaev_bdg_open(n_sites, t, delta, mu)
    eigvals, eigvecs = np.linalg.eigh(h)
    idx = np.argmin(np.abs(eigvals))
    vec = eigvecs[:, idx]
    u = vec[:n_sites]
    v = vec[n_sites:]
    dens = np.abs(u) ** 2 + np.abs(v) ** 2
    dens /= dens.sum()
    return eigvals[idx], dens


def plot_bulk_dispersion():
    params = [(-2.6, "Trivial (|mu| > 2t)"), (0.0, "Topological (|mu| < 2t)")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)

    for ax, (mu, title) in zip(axes, params):
        k, ek = bulk_dispersion(mu=mu)
        ax.plot(k, ek, lw=2, color="#0B6E4F", label="+E(k)")
        ax.plot(k, -ek, lw=2, color="#C03221", label="-E(k)")
        ax.axhline(0, color="black", lw=1, alpha=0.6)
        ax.set_title(f"{title}\nmu = {mu:.1f}, t = Delta = 1")
        ax.set_xlabel("k")
        ax.set_ylabel("Energy")
        ax.set_xlim(-np.pi, np.pi)
        ax.grid(alpha=0.25)

    axes[0].legend(loc="upper right")
    fig.suptitle("Kitaev Chain Bulk Dispersion", fontsize=13)
    fig.savefig(os.path.join(OUT_DIR, "01_bulk_dispersion.png"), dpi=180)
    plt.close(fig)


def plot_open_spectrum_map():
    mu_values, eigs = open_chain_spectrum_vs_mu()
    fig, ax = plt.subplots(figsize=(8.8, 5), constrained_layout=True)

    for band in eigs.T:
        ax.plot(mu_values, band, color="#1F3A5F", alpha=0.23, lw=0.6)

    ax.axvline(-2.0, ls="--", color="#C03221", lw=1.2, label="Topological boundaries")
    ax.axvline(2.0, ls="--", color="#C03221", lw=1.2)
    ax.axhline(0, color="black", lw=1)
    ax.fill_betweenx([-4.5, 4.5], -2, 2, color="#87C38F", alpha=0.12, label="|mu| < 2t")
    ax.set_ylim(-4.5, 4.5)
    ax.set_xlabel("mu")
    ax.set_ylabel("BdG eigenenergies (open chain)")
    ax.set_title("Near-zero end modes appear in the topological phase")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)

    fig.savefig(os.path.join(OUT_DIR, "02_open_chain_spectrum_vs_mu.png"), dpi=180)
    plt.close(fig)


def plot_edge_localization():
    n_sites = 80
    mus = [0.0, 2.6]
    labels = ["Topological (mu=0.0)", "Trivial (mu=2.6)"]
    colors = ["#0B6E4F", "#C03221"]

    fig, ax = plt.subplots(figsize=(8.8, 4.8), constrained_layout=True)
    x = np.arange(1, n_sites + 1)

    for mu, lbl, col in zip(mus, labels, colors):
        e0, dens = edge_mode_density(n_sites=n_sites, mu=mu)
        ax.plot(x, dens, lw=2.2, color=col, label=f"{lbl}, |E0|={abs(e0):.3e}")

    ax.set_yscale("log")
    ax.set_xlabel("Site index")
    ax.set_ylabel("Mode weight |u_j|^2 + |v_j|^2 (log scale)")
    ax.set_title("Smallest-energy mode localization")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")

    fig.savefig(os.path.join(OUT_DIR, "03_edge_mode_localization.png"), dpi=180)
    plt.close(fig)


def animate_majorana_pairing(n_sites=8):
    fig, ax = plt.subplots(figsize=(10, 3.6), constrained_layout=True)
    x = np.arange(1, n_sites + 1)
    y_top = np.full_like(x, 0.7, dtype=float)   # gamma_A
    y_bot = np.full_like(x, -0.7, dtype=float)  # gamma_B

    ax.scatter(x, y_top, s=80, color="#134074", zorder=3)
    ax.scatter(x, y_bot, s=80, color="#8C2F39", zorder=3)

    for i in range(n_sites):
        ax.text(x[i], y_top[i] + 0.15, rf"$\gamma^A_{{{i+1}}}$", ha="center", fontsize=9)
        ax.text(x[i], y_bot[i] - 0.26, rf"$\gamma^B_{{{i+1}}}$", ha="center", fontsize=9)

    onsite_lines = []
    inter_lines = []

    for i in range(n_sites):
        line, = ax.plot([x[i], x[i]], [y_top[i], y_bot[i]], color="#666666", lw=3, alpha=1.0)
        onsite_lines.append(line)

    for i in range(n_sites - 1):
        line, = ax.plot([x[i], x[i + 1]], [y_bot[i], y_top[i + 1]], color="#00A896", lw=3, alpha=0.0)
        inter_lines.append(line)

    end_left = ax.scatter([x[0]], [y_top[0]], s=240, facecolors="none", edgecolors="#FF9F1C", linewidths=2, alpha=0)
    end_right = ax.scatter([x[-1]], [y_bot[-1]], s=240, facecolors="none", edgecolors="#FF9F1C", linewidths=2, alpha=0)

    title = ax.text(0.5, 1.05, "", transform=ax.transAxes, ha="center", fontsize=13)

    ax.set_xlim(0.2, n_sites + 0.8)
    ax.set_ylim(-1.35, 1.35)
    ax.set_xticks(x)
    ax.set_xlabel("Site")
    ax.set_yticks([])
    ax.grid(axis="x", alpha=0.15)

    n_frames = 80

    def update(frame):
        s = frame / (n_frames - 1)
        for ln in onsite_lines:
            ln.set_alpha(1.0 - s)
        for ln in inter_lines:
            ln.set_alpha(s)

        end_left.set_alpha(s)
        end_right.set_alpha(s)

        if s < 0.5:
            title.set_text("Trivial pairing: on-site Majorana pairing")
        else:
            title.set_text("Topological pairing: unpaired edge Majoranas (zero modes)")

        return onsite_lines + inter_lines + [end_left, end_right, title]

    ani = FuncAnimation(fig, update, frames=n_frames, interval=90, blit=False)
    out = os.path.join(OUT_DIR, "04_majorana_pairing_transition.gif")
    ani.save(out, writer=PillowWriter(fps=12))
    plt.close(fig)


def animate_gap_and_zero_modes():
    n_sites = 50
    mu_values = np.linspace(-3.2, 3.2, 100)

    smallest = []
    spectra = []
    for mu in mu_values:
        h = kitaev_bdg_open(n_sites, t=1.0, delta=1.0, mu=mu)
        eigs = np.linalg.eigvalsh(h)
        spectra.append(eigs)
        smallest.append(np.min(np.abs(eigs)))

    spectra = np.array(spectra)
    smallest = np.array(smallest)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.8, 7.0), constrained_layout=True)

    for i in range(0, spectra.shape[1], 3):
        ax1.plot(mu_values, spectra[:, i], color="#1F3A5F", alpha=0.12, lw=0.7)

    cursor = ax1.axvline(mu_values[0], color="#FF9F1C", lw=2)
    point_top, = ax1.plot([mu_values[0]], [0], "o", color="#FF9F1C")
    ax1.axhline(0, color="black", lw=1)
    ax1.axvline(-2.0, ls="--", color="#C03221", lw=1)
    ax1.axvline(2.0, ls="--", color="#C03221", lw=1)
    ax1.set_ylim(-4.2, 4.2)
    ax1.set_ylabel("Energy")
    ax1.set_title("Spectrum and finite-size zero-mode splitting vs mu")
    ax1.grid(alpha=0.2)

    line2, = ax2.plot(mu_values, smallest, color="#0B6E4F", lw=2)
    point2, = ax2.plot([mu_values[0]], [smallest[0]], "o", color="#FF9F1C")
    ax2.axvline(-2.0, ls="--", color="#C03221", lw=1)
    ax2.axvline(2.0, ls="--", color="#C03221", lw=1)
    ax2.set_xlabel("mu")
    ax2.set_ylabel("min |E|")
    ax2.grid(alpha=0.2)

    txt = ax2.text(0.02, 0.9, "", transform=ax2.transAxes, fontsize=11)

    def update(frame):
        mu = mu_values[frame]
        e = smallest[frame]
        cursor.set_xdata([mu, mu])
        point2.set_data([mu], [e])
        point_top.set_data([mu], [0])
        phase = "Topological" if abs(mu) < 2 else "Trivial"
        txt.set_text(f"mu={mu:+.2f}, min|E|={e:.3e}, phase: {phase}")
        return cursor, point2, point_top, txt, line2

    ani = FuncAnimation(fig, update, frames=len(mu_values), interval=80, blit=False)
    out = os.path.join(OUT_DIR, "05_gap_closing_and_zero_mode_splitting.gif")
    ani.save(out, writer=PillowWriter(fps=14))
    plt.close(fig)


def write_readme():
    text = """# Kitaev Chain Visual Guide

Generated figures and animations:

- `01_bulk_dispersion.png`:
  Bulk BdG bands E(k) in trivial vs topological parameter choices.
- `02_open_chain_spectrum_vs_mu.png`:
  Open-chain eigenvalue spectrum versus chemical potential mu.
  Near-zero modes appear for |mu| < 2t.
- `03_edge_mode_localization.png`:
  Spatial weight of the smallest-energy mode in topological vs trivial regimes.
- `04_majorana_pairing_transition.gif`:
  Pairing pattern animation from on-site (trivial) to inter-site (topological),
  highlighting unpaired edge Majoranas.
- `05_gap_closing_and_zero_mode_splitting.gif`:
  Animated sweep in mu showing bulk gap closing near phase boundaries and
  finite-size splitting of the zero modes.

Run again:

```powershell
python .\\kitaev_visuals.py
```
"""
    with open(os.path.join(OUT_DIR, "README.md"), "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    plot_bulk_dispersion()
    plot_open_spectrum_map()
    plot_edge_localization()
    animate_majorana_pairing()
    animate_gap_and_zero_modes()
    write_readme()
    print(f"Saved outputs to: {OUT_DIR}")
