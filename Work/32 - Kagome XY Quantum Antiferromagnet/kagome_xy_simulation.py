"""
2D XY Quantum Antiferromagnet on the Kagome Lattice
====================================================
Mean-field spinon band structure via Abrikosov fermion decomposition.

The XY Hamiltonian  H = J sum_{<ij>} (S^x_i S^x_j + S^y_i S^y_j)
is decomposed using fermionic spinons, yielding a tight-binding model
on the kagome lattice whose band structure reveals the U(1) Dirac
spin liquid state.

Author: Computational Condensed Matter Physics Simulation
Date  : February 2026
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d import Axes3D
import os, sys

# ====================================================================
# Output directory
# ====================================================================
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ====================================================================
# Physical Parameters
# ====================================================================
J = 1.0    # AFM exchange coupling
t = J      # Effective spinon hopping (uniform RVB mean-field ansatz)

# ====================================================================
# Lattice Geometry
# ====================================================================
# Bravais lattice vectors (triangular lattice underlying kagome)
a1 = np.array([1.0, 0.0])
a2 = np.array([0.5, np.sqrt(3.0) / 2.0])

# Reciprocal lattice vectors  (b_i . a_j = 2 pi delta_ij)
b1 = 2.0 * np.pi * np.array([1.0, -1.0 / np.sqrt(3.0)])
b2 = 2.0 * np.pi * np.array([0.0,  2.0 / np.sqrt(3.0)])

# Sublattice positions within the unit cell
r_A = np.array([0.0, 0.0])
r_B = a1 / 2.0
r_C = a2 / 2.0

# High-symmetry points in the first Brillouin zone
Gamma   = np.array([0.0, 0.0])
K_pt    = (2.0 * b1 + b2) / 3.0          # Dirac point
Kp_pt   = (b1 + 2.0 * b2) / 3.0          # Dirac point (inequivalent)
M_pt    = b1 / 2.0                        # Saddle point

# Brillouin zone corners (hexagonal)
BZ_corners = np.array([
    (2*b1 + b2)/3,   (b1 + 2*b2)/3,  (-b1 + b2)/3,
    (-2*b1 - b2)/3, (-b1 - 2*b2)/3,  (b1 - b2)/3
])


# ====================================================================
# Bloch Hamiltonian
# ====================================================================
def bloch_hamiltonian(kx, ky):
    """Construct the 3x3 Bloch Hamiltonian for the kagome lattice."""
    k = np.array([kx, ky])
    h_AB = t * (1.0 + np.exp(-1j * np.dot(k, a1)))
    h_AC = t * (1.0 + np.exp(-1j * np.dot(k, a2)))
    h_BC = t * (1.0 + np.exp( 1j * np.dot(k, a1 - a2)))
    return np.array([
        [0.0,           h_AB,          h_AC         ],
        [np.conj(h_AB), 0.0,           h_BC         ],
        [np.conj(h_AC), np.conj(h_BC), 0.0          ]
    ])


def eigenvalues(kx, ky):
    """Sorted eigenvalues at momentum (kx, ky)."""
    return np.sort(np.linalg.eigvalsh(bloch_hamiltonian(kx, ky)))


# ====================================================================
# k-path helper
# ====================================================================
def make_kpath(waypoints, labels, npts=400):
    """Build a k-space path through a list of high-symmetry points."""
    kpts, dists = [], []
    ticks, tlabs = [0.0], [labels[0]]
    cum = 0.0
    for i in range(len(waypoints) - 1):
        seg = np.linalg.norm(waypoints[i+1] - waypoints[i])
        for j in range(npts):
            a = j / npts
            kpts.append(waypoints[i] + a * (waypoints[i+1] - waypoints[i]))
            dists.append(cum + a * seg)
        cum += seg
        ticks.append(cum)
        tlabs.append(labels[i+1])
    kpts.append(waypoints[-1]); dists.append(cum)
    return np.array(kpts), np.array(dists), ticks, tlabs


# ====================================================================
# Compute band structure along  Gamma -> M -> K -> Gamma
# ====================================================================
print("Computing band structure along high-symmetry path...")
path_wp   = [Gamma, M_pt, K_pt, Gamma]
path_labs = [r'$\Gamma$', r'$M$', r'$K$', r'$\Gamma$']
kpath, kdist, ticks, tlabels = make_kpath(path_wp, path_labs, npts=500)
bands = np.array([eigenvalues(k[0], k[1]) for k in kpath])

# ====================================================================
# Compute 2D dispersion on a grid
# ====================================================================
print("Computing 2D dispersion on momentum grid...")
Ngrid = 250
kx_arr = np.linspace(-2*np.pi, 2*np.pi, Ngrid)
ky_arr = np.linspace(-2*np.pi, 2*np.pi, Ngrid)
KX, KY = np.meshgrid(kx_arr, ky_arr)
E1 = np.zeros_like(KX); E2 = np.zeros_like(KX); E3 = np.zeros_like(KX)
for i in range(Ngrid):
    for j in range(Ngrid):
        ev = eigenvalues(KX[i,j], KY[i,j])
        E1[i,j], E2[i,j], E3[i,j] = ev

# ====================================================================
# Compute Dirac-cone zoom near K point
# ====================================================================
print("Computing Dirac cone zoom...")
delta_k = 0.8
Nzoom   = 180
kxz = np.linspace(K_pt[0]-delta_k, K_pt[0]+delta_k, Nzoom)
kyz = np.linspace(K_pt[1]-delta_k, K_pt[1]+delta_k, Nzoom)
KXz, KYz = np.meshgrid(kxz, kyz)
E2z = np.zeros_like(KXz); E3z = np.zeros_like(KXz)
for i in range(Nzoom):
    for j in range(Nzoom):
        ev = eigenvalues(KXz[i,j], KYz[i,j])
        E2z[i,j], E3z[i,j] = ev[1], ev[2]

# ====================================================================
# Compute Fermi velocity at Dirac point
# ====================================================================
# The Dirac cone is E = t +/- v_F |q|.  Since the cone is symmetric,
# the centered finite difference vanishes.  Use a one-sided estimate:
dq = 1e-6
E_at_K = eigenvalues(K_pt[0], K_pt[1])[2]        # should be t
E_shifted = eigenvalues(K_pt[0]+dq, K_pt[1])[2]
v_Fx = abs(E_shifted - E_at_K) / dq
E_shifted_y = eigenvalues(K_pt[0], K_pt[1]+dq)[2]
v_Fy = abs(E_shifted_y - E_at_K) / dq
v_F = (v_Fx + v_Fy) / 2.0       # average (should be isotropic)
print(f"  Fermi velocity  v_F = {v_F:.4f} J a")

# ====================================================================
# FIGURE 1 – Kagome Lattice + Brillouin Zone
# ====================================================================
print("Plotting Figure 1: lattice + BZ ...")
fig, (ax_lat, ax_bz) = plt.subplots(1, 2, figsize=(15, 6.5))

# --- Lattice ---
sc = {'A': '#E53935', 'B': '#1976D2', 'C': '#388E3C'}
sites = {k: [] for k in sc}
bond_segs = []
Nc = 5
for m in range(-1, Nc):
    for n in range(-1, Nc):
        o = m*a1 + n*a2
        pA, pB, pC = o+r_A, o+r_B, o+r_C
        sites['A'].append(pA); sites['B'].append(pB); sites['C'].append(pC)
        bond_segs += [[pA, pB], [pA, pC], [pB, pC]]

ax_lat.add_collection(LineCollection(bond_segs, colors='#78909C', lw=0.9, alpha=0.6))
for key, col in sc.items():
    xs, ys = zip(*sites[key])
    ax_lat.scatter(xs, ys, c=col, s=40, zorder=5, edgecolors='k', lw=0.4,
                   label=f'Sublattice {key}')

# Draw unit cell
uc = [r_A, r_A+a1, r_A+a1+a2, r_A+a2, r_A]
uc_x, uc_y = zip(*uc)
ax_lat.plot(uc_x, uc_y, 'k--', lw=1.8, label='Unit cell')

ax_lat.set_xlim(-0.3, 4.8); ax_lat.set_ylim(-0.3, 3.8)
ax_lat.set_aspect('equal')
ax_lat.set_title('Kagome Lattice', fontsize=14, fontweight='bold')
ax_lat.legend(fontsize=9, loc='upper left', framealpha=0.9)
ax_lat.set_xlabel('$x / a$', fontsize=12); ax_lat.set_ylabel('$y / a$', fontsize=12)

# --- Brillouin zone ---
bz_poly = Polygon(BZ_corners, closed=True, fill=True,
                  fc='#E3F2FD', ec='#0D47A1', lw=2.2)
ax_bz.add_patch(bz_poly)

hs = {r'$\Gamma$': Gamma, r'$K$': K_pt, r"$K'$": Kp_pt, r'$M$': M_pt}
offsets = {r'$\Gamma$': (-0.45,-0.55), r'$K$': (0.2,0.2),
           r"$K'$": (0.2,0.2), r'$M$': (0.2,0.2)}
for lab, pt in hs.items():
    ax_bz.plot(*pt, 'o', color='#C62828', ms=9, zorder=10)
    dx, dy = offsets[lab]
    ax_bz.annotate(lab, pt, xytext=(pt[0]+dx, pt[1]+dy),
                   fontsize=14, fontweight='bold', color='#B71C1C')

# path arrows
arrow_kw = dict(arrowstyle='->', color='#E65100', lw=2.0)
for i in range(len(path_wp)-1):
    ax_bz.annotate('', xy=path_wp[i+1], xytext=path_wp[i], arrowprops=arrow_kw)

ax_bz.set_xlim(-5.5, 5.5); ax_bz.set_ylim(-5, 5)
ax_bz.set_aspect('equal')
ax_bz.set_title('First Brillouin Zone (Hexagonal)', fontsize=14, fontweight='bold')
ax_bz.set_xlabel(r'$k_x$', fontsize=12); ax_bz.set_ylabel(r'$k_y$', fontsize=12)
ax_bz.grid(True, alpha=0.15)

plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'kagome_lattice_bz.png'),
            dpi=300, bbox_inches='tight')
plt.close(fig)
print("  -> kagome_lattice_bz.png")


# ====================================================================
# FIGURE 2 – Band Structure  Gamma-M-K-Gamma
# ====================================================================
print("Plotting Figure 2: band structure ...")
fig, ax = plt.subplots(figsize=(11, 7))
bcols = ['#0D47A1', '#E65100', '#1B5E20']
bnames = [r'Flat band  ($E = -2t$)', 'Lower Dirac band', 'Upper Dirac band']
for i in range(3):
    ax.plot(kdist, bands[:,i], color=bcols[i], lw=2.3, label=bnames[i])

# Dirac point marker
ax.plot(ticks[2], t, 'r*', ms=20, zorder=10,
        label=f'Dirac point  $E = t = {t:.0f}\\,J$')
# Quadratic touching marker
ax.plot(ticks[0], -2*t, 'ko', ms=11, zorder=10, fillstyle='none', lw=2.2,
        label=r'Quadratic touching  $E = -2t$')

for tp in ticks:
    ax.axvline(tp, color='gray', lw=0.7, ls='--', alpha=0.5)
ax.axhline(0, color='gray', lw=0.3, alpha=0.3)
ax.set_xlim(kdist[0], kdist[-1])
ax.set_xticks(ticks); ax.set_xticklabels(tlabels, fontsize=15)
ax.set_ylabel(r'$E(\mathbf{k})\;/\;J$', fontsize=14)
ax.set_title('Spinon Band Structure: 2D XY Quantum AFM on Kagome Lattice',
             fontsize=14, fontweight='bold')
ax.legend(fontsize=11, loc='upper right', framealpha=0.92)
ax.grid(True, alpha=0.12)
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'band_structure.png'),
            dpi=300, bbox_inches='tight')
plt.close(fig)
print("  -> band_structure.png")


# ====================================================================
# FIGURE 3 – 3D Dispersion Surface
# ====================================================================
print("Plotting Figure 3: 3D dispersion ...")
fig = plt.figure(figsize=(14, 10))
ax3 = fig.add_subplot(111, projection='3d')
ax3.plot_surface(KX, KY, E1, cmap='Blues',   alpha=0.55, rstride=3, cstride=3, edgecolor='none')
ax3.plot_surface(KX, KY, E2, cmap='Oranges', alpha=0.55, rstride=3, cstride=3, edgecolor='none')
ax3.plot_surface(KX, KY, E3, cmap='Greens',  alpha=0.55, rstride=3, cstride=3, edgecolor='none')
ax3.scatter([K_pt[0]], [K_pt[1]], [t], color='red', s=120, zorder=10,
            label='Dirac point at $K$')
ax3.set_xlabel(r'$k_x$', fontsize=12, labelpad=10)
ax3.set_ylabel(r'$k_y$', fontsize=12, labelpad=10)
ax3.set_zlabel(r'$E\;/\;J$', fontsize=12, labelpad=10)
ax3.set_title('3D Spinon Dispersion Relation on Kagome Lattice',
              fontsize=14, fontweight='bold')
ax3.legend(fontsize=11, loc='upper left')
ax3.view_init(elev=22, azim=130)
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'dispersion_3d.png'),
            dpi=300, bbox_inches='tight')
plt.close(fig)
print("  -> dispersion_3d.png")


# ====================================================================
# FIGURE 4 – 2D Contour Plots of Each Band
# ====================================================================
print("Plotting Figure 4: contour plots ...")
fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))
band_data   = [E1, E2, E3]
band_titles = ['Flat Band (Band 1)', 'Lower Dirac Band (Band 2)', 'Upper Dirac Band (Band 3)']
cmaps       = ['Blues_r', 'RdYlBu_r', 'RdYlGn_r']

for ax, data, ttl, cm in zip(axes, band_data, band_titles, cmaps):
    im = ax.contourf(KX, KY, data, levels=60, cmap=cm)
    ax.contour(KX, KY, data, levels=20, colors='k', linewidths=0.25, alpha=0.45)
    plt.colorbar(im, ax=ax, label=r'$E/J$', shrink=0.82)
    # BZ overlay
    bz_line = Polygon(BZ_corners, closed=True, fill=False, ec='white', lw=1.5, ls='--')
    ax.add_patch(bz_line)
    for lab, pt in [(r'$\Gamma$', Gamma), (r'$K$', K_pt), (r"$K'$", Kp_pt)]:
        ax.plot(*pt, 'w*', ms=9, markeredgecolor='k', markeredgewidth=0.6)
    ax.set_xlabel(r'$k_x$', fontsize=11); ax.set_ylabel(r'$k_y$', fontsize=11)
    ax.set_title(ttl, fontsize=12, fontweight='bold')
    ax.set_aspect('equal')

plt.suptitle('2D Dispersion Contours: XY Quantum AFM on Kagome',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'dispersion_contours.png'),
            dpi=300, bbox_inches='tight')
plt.close(fig)
print("  -> dispersion_contours.png")


# ====================================================================
# FIGURE 5 – Dirac-Cone Zoom + Linear Cuts
# ====================================================================
print("Plotting Figure 5: Dirac cone analysis ...")
fig = plt.figure(figsize=(15, 6.5))

# Left panel: 3D zoom
ax5a = fig.add_subplot(121, projection='3d')
ax5a.plot_surface(KXz, KYz, E2z, cmap='coolwarm', alpha=0.65,
                  rstride=2, cstride=2, edgecolor='none')
ax5a.plot_surface(KXz, KYz, E3z, cmap='coolwarm', alpha=0.65,
                  rstride=2, cstride=2, edgecolor='none')
ax5a.scatter([K_pt[0]], [K_pt[1]], [t], color='red', s=180, zorder=10,
             label='Dirac point')
ax5a.set_xlabel(r'$k_x$', fontsize=11)
ax5a.set_ylabel(r'$k_y$', fontsize=11)
ax5a.set_zlabel(r'$E/J$', fontsize=11)
ax5a.set_title('Dirac Cone at $K$', fontsize=13, fontweight='bold')
ax5a.legend(fontsize=10)
ax5a.view_init(elev=18, azim=140)

# Right panel: 1D cuts
ax5b = fig.add_subplot(122)
ncut = 400
qr = np.linspace(-delta_k, delta_k, ncut)
E_kx = np.array([eigenvalues(K_pt[0]+q, K_pt[1]) for q in qr])
E_ky = np.array([eigenvalues(K_pt[0], K_pt[1]+q) for q in qr])

ax5b.plot(qr, E_kx[:,1], 'b-',  lw=2.2, label=r'Band 2 ($k_x$ cut)')
ax5b.plot(qr, E_kx[:,2], 'r-',  lw=2.2, label=r'Band 3 ($k_x$ cut)')
ax5b.plot(qr, E_ky[:,1], 'b--', lw=1.6, label=r'Band 2 ($k_y$ cut)')
ax5b.plot(qr, E_ky[:,2], 'r--', lw=1.6, label=r'Band 3 ($k_y$ cut)')

# Linear guide
ax5b.plot(qr, t + abs(v_F)*qr, 'k:', lw=1.0, alpha=0.5,
          label=rf'Linear: $v_F = {abs(v_F):.2f}\;J\,a$')
ax5b.plot(qr, t - abs(v_F)*qr, 'k:', lw=1.0, alpha=0.5)

ax5b.axvline(0, color='gray', lw=0.5, alpha=0.4)
ax5b.axhline(t, color='gray', lw=0.5, alpha=0.4)
ax5b.plot(0, t, 'k*', ms=16, zorder=10, label='Dirac point')
ax5b.set_xlabel(r'$\delta k$ from $K$', fontsize=12)
ax5b.set_ylabel(r'$E\;/\;J$', fontsize=12)
ax5b.set_title('Linear Dispersion Near Dirac Point', fontsize=13, fontweight='bold')
ax5b.legend(fontsize=9, loc='best', framealpha=0.9)
ax5b.grid(True, alpha=0.15)

plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'dirac_point_analysis.png'),
            dpi=300, bbox_inches='tight')
plt.close(fig)
print("  -> dirac_point_analysis.png")


# ====================================================================
# FIGURE 6 – Density of States
# ====================================================================
print("Plotting Figure 6: density of states ...")
all_E = np.concatenate([E1.ravel(), E2.ravel(), E3.ravel()])

fig, ax = plt.subplots(figsize=(10, 6.5))
bins = np.linspace(all_E.min()-0.3, all_E.max()+0.3, 500)
ax.hist(all_E, bins=bins, density=True, color='#5C6BC0', alpha=0.75, edgecolor='none')
ax.axvline(-2*t, color='#C62828', lw=2.2, ls='--',
           label=r'Flat band  $E = -2t$  (van Hove singularity)')
ax.axvline(t, color='#2E7D32', lw=2.2, ls='--',
           label=r'Dirac point  $E = t$  (vanishing DOS)')
ax.set_xlabel(r'$E\;/\;J$', fontsize=13)
ax.set_ylabel('Density of States  (arb. units)', fontsize=13)
ax.set_title('Spinon Density of States: XY Quantum AFM on Kagome',
             fontsize=14, fontweight='bold')
ax.legend(fontsize=11, framealpha=0.9)
ax.grid(True, alpha=0.15)
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'density_of_states.png'),
            dpi=300, bbox_inches='tight')
plt.close(fig)
print("  -> density_of_states.png")


# ====================================================================
# Summary
# ====================================================================
print("\n" + "="*60)
print("  SIMULATION COMPLETE")
print("="*60)
print(f"  Output directory : {OUTPUT_DIR}")
print(f"  Exchange coupling: J = {J}")
print(f"  Hopping parameter: t = {t}")
print(f"  Fermi velocity   : v_F = {abs(v_F):.4f} J*a")
print(f"  Flat band energy : E_flat = {-2*t:.1f} J")
print(f"  Dirac point      : K = ({K_pt[0]:.4f}, {K_pt[1]:.4f}),  E = {t:.1f} J")
print(f"  Figures generated: 6")
print("="*60)
