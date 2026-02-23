"""
Free Energy Analysis: 2D XY Quantum Antiferromagnet on Kagome Lattice
=====================================================================

Computes from the mean-field spinon band structure:
  (1) Thermodynamic potentials  F(T), U(T), S(T), C_v(T)
  (2) Mean-field free energy landscape  F_MF(chi, T)
  (3) Self-consistent order parameter  chi*(T)  and  T_c

The spinon band structure at effective hopping  t = J chi  is:
    E_n(k; chi) = chi * E_n(k; t=1)        (linear scaling)
so all chi-dependent quantities can be obtained from the t=1 spectrum.

Author: Computational Condensed Matter Physics
Date  : February 2026
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import brentq, minimize_scalar
import os

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
J = 1.0

# ====================================================================
# Lattice geometry
# ====================================================================
a1 = np.array([1.0, 0.0])
a2 = np.array([0.5, np.sqrt(3.0) / 2.0])
b1 = 2 * np.pi * np.array([1.0, -1.0 / np.sqrt(3.0)])
b2 = 2 * np.pi * np.array([0.0,  2.0 / np.sqrt(3.0)])


def bloch_evals(kx, ky, t=1.0):
    """Sorted eigenvalues of the 3x3 kagome Bloch Hamiltonian."""
    k = np.array([kx, ky])
    h_AB = t * (1.0 + np.exp(-1j * np.dot(k, a1)))
    h_AC = t * (1.0 + np.exp(-1j * np.dot(k, a2)))
    h_BC = t * (1.0 + np.exp( 1j * np.dot(k, a1 - a2)))
    H = np.array([[0.0,           h_AB,          h_AC],
                   [np.conj(h_AB), 0.0,           h_BC],
                   [np.conj(h_AC), np.conj(h_BC), 0.0]])
    return np.sort(np.linalg.eigvalsh(H))


# ====================================================================
# Build dimensionless eigenvalue table  e_n(k)  at  t = 1
# ====================================================================
print("Building eigenvalue table on BZ grid ...")
Nk = 120
s_vals = np.linspace(0, 1, Nk, endpoint=False)
e_dim = np.zeros((Nk * Nk, 3))
idx = 0
for i in range(Nk):
    for j in range(Nk):
        k = s_vals[i] * b1 + s_vals[j] * b2
        e_dim[idx] = bloch_evals(k[0], k[1], t=1.0)
        idx += 1

Ntot = Nk * Nk
TARGET = 1.5        # filling per unit cell per spin (half filling)
N_b = 2.0           # bonds per site on kagome  (z=4, z/2=2)

print(f"  Grid points: {Ntot},  Bands: 3")
print(f"  E_min = {e_dim.min():.4f},  E_max = {e_dim.max():.4f}")


# ====================================================================
# Fermi-Dirac helpers
# ====================================================================
def fermi(E, mu, T):
    x = np.clip((E - mu) / max(T, 1e-15), -500, 500)
    return 1.0 / (1.0 + np.exp(x))


def filling(mu, T, evals):
    return np.mean(np.sum(fermi(evals, mu, T), axis=1))


def find_mu(T, evals):
    lo = evals.min() - 20 * max(T, 0.01)
    hi = evals.max() + 20 * max(T, 0.01)
    return brentq(lambda m: filling(m, T, evals) - TARGET, lo, hi, xtol=1e-12)


# ====================================================================
# Thermodynamic quantities  (per site, both spins)
# ====================================================================
def thermo(T, evals):
    """Return (U, S, F, Cv) per site, including both spin species."""
    mu = find_mu(T, evals)
    f  = fermi(evals, mu, T)
    fc = np.clip(f, 1e-15, 1 - 1e-15)

    # Per unit cell, one spin
    U_uc  = np.mean(np.sum(evals * f, axis=1))
    S_uc  = -np.mean(np.sum(fc * np.log(fc) + (1 - fc) * np.log(1 - fc),
                            axis=1))
    Cv_uc = np.mean(np.sum((evals - mu)**2 * f * (1 - f), axis=1)) \
            / max(T**2, 1e-30)
    F_uc  = U_uc - T * S_uc

    c = 2.0 / 3.0          # x2 spins / 3 sites per UC
    return U_uc * c, S_uc * c, F_uc * c, Cv_uc * c


# ====================================================================
# (A)  Temperature sweep at chi = 1  (t = J)
# ====================================================================
print("\n(A) Temperature sweep ...")
T_arr = np.concatenate([
    np.linspace(0.005, 0.10, 30),
    np.linspace(0.12,  0.50, 20),
    np.linspace(0.55,  2.00, 30),
    np.linspace(2.20,  5.00, 15),
    np.linspace(5.50, 10.00, 10),
])
U_arr  = np.zeros_like(T_arr)
S_arr  = np.zeros_like(T_arr)
F_arr  = np.zeros_like(T_arr)
Cv_arr = np.zeros_like(T_arr)

for n, T in enumerate(T_arr):
    U_arr[n], S_arr[n], F_arr[n], Cv_arr[n] = thermo(T, e_dim)

# T=0 chemical potential (Fermi energy)
mu0 = find_mu(1e-7, e_dim)
print(f"  E_F (T->0) = {mu0:.6f} J")
# Sommerfeld coefficient  gamma = Cv / T  at low T
mask_low = T_arr < 0.08
gamma_eff = np.mean(Cv_arr[mask_low] / T_arr[mask_low])
print(f"  Sommerfeld coefficient  gamma ~ {gamma_eff:.4f} k_B / J")


# ====================================================================
# FIGURE 7:  F(T), U(T), S(T), C_v(T)
# ====================================================================
print("\nPlotting Figure 7 ...")
fig, axes = plt.subplots(2, 2, figsize=(14, 11))

# (a) Free energy
ax = axes[0, 0]
ax.plot(T_arr, F_arr, color='#1565C0', lw=2.3)
ax.set_xlabel(r'$T\;/\;J$', fontsize=13)
ax.set_ylabel(r'$F(T)\;/\;J$ per site', fontsize=13)
ax.set_title('(a)  Helmholtz Free Energy', fontsize=13, fontweight='bold')
ax.grid(True, alpha=0.2)

# (b) Internal energy
ax = axes[0, 1]
ax.plot(T_arr, U_arr, color='#C62828', lw=2.3)
ax.set_xlabel(r'$T\;/\;J$', fontsize=13)
ax.set_ylabel(r'$U(T)\;/\;J$ per site', fontsize=13)
ax.set_title('(b)  Internal Energy', fontsize=13, fontweight='bold')
ax.grid(True, alpha=0.2)

# (c) Entropy
ax = axes[1, 0]
ax.plot(T_arr, S_arr, color='#2E7D32', lw=2.3)
ax.axhline(np.log(2), color='gray', ls='--', lw=1.2, alpha=0.6,
           label=r'$\ln 2$ (free-spin limit)')
ax.set_xlabel(r'$T\;/\;J$', fontsize=13)
ax.set_ylabel(r'$S(T)\;/\;k_B$ per site', fontsize=13)
ax.set_title('(c)  Entropy', fontsize=13, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.2)

# (d) Specific heat
ax = axes[1, 1]
ax.plot(T_arr, Cv_arr, color='#E65100', lw=2.3)
# Low-T inset
ax_in = ax.inset_axes([0.45, 0.45, 0.50, 0.48])
ml = T_arr < 0.5
ax_in.plot(T_arr[ml], Cv_arr[ml], color='#E65100', lw=1.8)
ax_in.plot(T_arr[ml], gamma_eff * T_arr[ml], 'k--', lw=1.0, alpha=0.6,
           label=rf'$\gamma T$, $\gamma={gamma_eff:.2f}$')
ax_in.set_xlabel(r'$T/J$', fontsize=9)
ax_in.set_ylabel(r'$C_v$', fontsize=9)
ax_in.set_title(r'Low-$T$ regime', fontsize=9)
ax_in.legend(fontsize=8)
ax_in.grid(True, alpha=0.2)

ax.set_xlabel(r'$T\;/\;J$', fontsize=13)
ax.set_ylabel(r'$C_v(T)\;/\;k_B$ per site', fontsize=13)
ax.set_title('(d)  Specific Heat', fontsize=13, fontweight='bold')
ax.grid(True, alpha=0.2)

plt.suptitle(
    'Spinon Free Energy Thermodynamics: 2D XY Quantum AFM on Kagome',
    fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'free_energy_thermodynamics.png'),
            dpi=300, bbox_inches='tight')
plt.close(fig)
print("  -> free_energy_thermodynamics.png")


# ====================================================================
# (B)  Mean-field free energy landscape  F_MF(chi, T)
# ====================================================================
print("\n(B) Mean-field free energy landscape ...")

chi_arr = np.linspace(0.02, 2.0, 55)
T_land  = [0.01, 0.3, 0.7, 1.2, 2.0, 3.5, 5.0]
cmap_l  = plt.cm.coolwarm(np.linspace(0, 1, len(T_land)))

F_MF = np.zeros((len(T_land), len(chi_arr)))

for ti, T in enumerate(T_land):
    for ci, chi in enumerate(chi_arr):
        evals_s = chi * e_dim          # scale eigenvalues
        mu = find_mu(T, evals_s)
        f  = fermi(evals_s, mu, T)
        fc = np.clip(f, 1e-15, 1 - 1e-15)

        U_uc = np.mean(np.sum(evals_s * f, axis=1))
        S_uc = -np.mean(np.sum(fc * np.log(fc)
                                + (1 - fc) * np.log(1 - fc), axis=1))
        F_band = (U_uc - T * S_uc) * 2.0 / 3.0     # per site, both spins
        F_MF[ti, ci] = F_band + N_b * J * chi**2
    print(f"  T = {T:.2f} J  done")


# ====================================================================
# (C)  Self-consistent  chi*(T)
# ====================================================================
print("\n(C) Self-consistent chi*(T) ...")

T_sc   = np.linspace(0.01, 6.0, 100)
chi_sc = np.zeros_like(T_sc)

for ti, T in enumerate(T_sc):
    def fmf(chi):
        if chi < 0.005:
            return N_b * J * chi**2          # band part -> 0
        ev = chi * e_dim
        try:
            mu = find_mu(T, ev)
        except Exception:
            return 1e10
        f  = fermi(ev, mu, T)
        fc = np.clip(f, 1e-15, 1 - 1e-15)
        U_uc = np.mean(np.sum(ev * f, axis=1))
        S_uc = -np.mean(np.sum(fc * np.log(fc)
                                + (1 - fc) * np.log(1 - fc), axis=1))
        return (U_uc - T * S_uc) * 2.0 / 3.0 + N_b * J * chi**2

    res = minimize_scalar(fmf, bounds=(0.005, 3.0), method='bounded')
    chi_sc[ti] = res.x

# Estimate T_c
for i in range(len(T_sc) - 1):
    if chi_sc[i] > 0.03 and chi_sc[i+1] < 0.03:
        T_c = 0.5 * (T_sc[i] + T_sc[i+1])
        break
else:
    T_c = None

if T_c:
    print(f"  Mean-field T_c ~ {T_c:.2f} J")
else:
    T_c_display = T_sc[-1]
    print(f"  chi* remains > 0 up to T = {T_c_display:.1f} J")
    print(f"  chi* at highest T: {chi_sc[-1]:.4f}")


# ====================================================================
# FIGURE 8:  Landscape  +  chi*(T)
# ====================================================================
print("\nPlotting Figure 8 ...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# ── Left: landscape ──
for ti, T in enumerate(T_land):
    Fsh = F_MF[ti] - F_MF[ti].min()
    ax1.plot(chi_arr, Fsh, color=cmap_l[ti], lw=2.2,
             label=rf'$T = {T:.2f}\;J$')
    imin = np.argmin(F_MF[ti])
    ax1.plot(chi_arr[imin], 0, 'o', color=cmap_l[ti], ms=8, zorder=10)

ax1.set_xlabel(r'Mean-field parameter $\chi$', fontsize=13)
ax1.set_ylabel(r'$F_{\mathrm{MF}}(\chi, T) - F_{\min}$  (per site)',
               fontsize=13)
ax1.set_title('(a)  Mean-Field Free Energy Landscape',
              fontsize=13, fontweight='bold')
ax1.legend(fontsize=9, loc='upper right', framealpha=0.9)
ax1.grid(True, alpha=0.2)
ax1.set_ylim(-0.05, F_MF[0, -1] - F_MF[0].min() + 0.5)

# ── Right: chi*(T) ──
ax2.plot(T_sc, chi_sc, color='#1565C0', lw=2.5)
if T_c:
    ax2.axvline(T_c, color='#C62828', ls='--', lw=1.8, alpha=0.7,
                label=rf'$T_c^{{\mathrm{{MF}}}} \approx {T_c:.2f}\;J$')
ax2.axhline(0, color='gray', lw=0.5, alpha=0.4)
ax2.set_xlabel(r'$T\;/\;J$', fontsize=13)
ax2.set_ylabel(r'$\chi^*(T)$', fontsize=13)
ax2.set_title('(b)  Self-Consistent Order Parameter',
              fontsize=13, fontweight='bold')
if T_c:
    ax2.legend(fontsize=12)
ax2.grid(True, alpha=0.2)

plt.suptitle(
    'Mean-Field Free Energy Analysis: Kagome XY Quantum AFM',
    fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'free_energy_landscape.png'),
            dpi=300, bbox_inches='tight')
plt.close(fig)
print("  -> free_energy_landscape.png")


# ====================================================================
# Summary
# ====================================================================
print("\n" + "=" * 60)
print("  FREE ENERGY ANALYSIS COMPLETE")
print("=" * 60)
print(f"  Fermi energy (T->0) : E_F = {mu0:.4f} J")
print(f"  Sommerfeld coeff.   : gamma = {gamma_eff:.4f} k_B/J")
if T_c:
    print(f"  Mean-field T_c      : {T_c:.2f} J")
print(f"  Figures generated   : 2 (free_energy_thermodynamics.png,")
print(f"                            free_energy_landscape.png)")
print("=" * 60)
