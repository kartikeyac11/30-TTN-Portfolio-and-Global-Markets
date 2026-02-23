"""
Ground state estimation of a 1D Transverse-Field Ising Model
using multiple tensor network methods in Quimb:

1. MPS + DMRG
2. MPS + Imaginary Time Evolution (TEBD)
3. Tree Tensor Network (TTN)
4. MERA

Author: You
"""

import time

import quimb.tensor as qtn
import numpy as np

# ============================================================
# MODEL PARAMETERS
# ============================================================
L = 16          # number of spins
J = 1.0         # Ising coupling
h = 1.0         # transverse field
chi = 32        # MPS bond dimension
tol = 1e-8
tebd_dt = 0.05
tebd_steps = 80
ttn_bond = 4
mera_bond = 4

print("=" * 60)
print(f"Transverse Field Ising Model")
print(f"L={L}, J={J}, h={h}")
print("=" * 60)

# ============================================================
# BUILD HAMILTONIAN (shared by all methods)
# ============================================================
H_local = qtn.ham_1d_ising(L, j=J, bx=h)
H_mpo = qtn.MPO_ham_ising(L, j=J, bx=h)


def _time_call(fn):
    start = time.perf_counter()
    out = fn()
    elapsed = time.perf_counter() - start
    return out, elapsed


def _print_method_header(name):
    print(f"\n[{name}]")


def _energy_per_site(energy):
    return energy / L

# ============================================================
# 1. MPS + DMRG
# ============================================================
results = []

_print_method_header("1) MPS + DMRG")

psi_dmrg = qtn.MPS_rand_state(
    L,
    bond_dim=chi,
    phys_dim=2,
    seed=1
)

dmrg = qtn.DMRG2(
    H_mpo,
    bond_dims=chi,
    cutoffs=tol,
    p0=psi_dmrg
)

def _run_dmrg():
    return dmrg.solve(max_sweeps=20, tol=tol, verbosity=0)

(E_dmrg, dmrg_time) = _time_call(_run_dmrg)
print(f"DMRG ground state energy: {E_dmrg:.10f}")
print(f"DMRG energy per site   : {_energy_per_site(E_dmrg):.10f}")
print(f"DMRG wall time (s)     : {dmrg_time:.3f}")
results.append(("DMRG", E_dmrg, dmrg_time))

# ============================================================
# 2. MPS + Imaginary Time Evolution (TEBD)
# ============================================================
_print_method_header("2) MPS + Imaginary Time Evolution (TEBD)")

psi_tebd = qtn.MPS_computational_state('0' * L)
psi_tebd.normalize()

tebd = qtn.TEBD(
    psi_tebd,
    H_local,
    dt=tebd_dt,
    progbar=False,
    imag=True
)

def _run_tebd():
    for _ in range(tebd_steps):
        tebd.update_to(tebd.t + tebd_dt, dt=tebd_dt, order=2, progbar=False)
    return tebd.pt

(psi_tebd_gs, tebd_time) = _time_call(_run_tebd)
E_tebd = qtn.expec_TN_1D(psi_tebd_gs.H, H_mpo, psi_tebd_gs)

print(f"TEBD ground state energy: {E_tebd:.10f}")
print(f"TEBD energy per site   : {_energy_per_site(E_tebd):.10f}")
print(f"TEBD wall time (s)     : {tebd_time:.3f}")
results.append(("TEBD", E_tebd, tebd_time))

# ============================================================
# 3. Tree Tensor Network (TTN)
# ============================================================
_print_method_header("3) Tree Tensor Network (TTN)")
if hasattr(qtn, "TTN_rand") and hasattr(qtn, "TTNOptimizer"):
    ttn = qtn.TTN_rand(
        L,
        bond_dim=ttn_bond,
        phys_dim=2,
        structure='binary',
        seed=2
    )

    opt_ttn = qtn.TTNOptimizer(
        ttn,
        H_local,
        method='eig',
        tol=tol
    )

    (E_ttn, ttn_time) = _time_call(opt_ttn.optimize)
    print(f"TTN ground state energy: {E_ttn:.10f}")
    print(f"TTN energy per site   : {_energy_per_site(E_ttn):.10f}")
    print(f"TTN wall time (s)     : {ttn_time:.3f}")
    results.append(("TTN", E_ttn, ttn_time))
else:
    print("TTN not available in this quimb version; skipping.")

# ============================================================
# 4. MERA
# ============================================================
_print_method_header("4) MERA (slow but scale-aware)")
if hasattr(qtn, "MERA") and hasattr(qtn, "MERAOptimizer"):
    mera = qtn.MERA.rand(
        L=L,
        bond_dim=mera_bond,
        phys_dim=2,
        seed=3
    )

    opt_mera = qtn.MERAOptimizer(
        mera,
        H_local,
        tol=1e-6
    )

    (E_mera, mera_time) = _time_call(opt_mera.optimize)
    print(f"MERA ground state energy: {E_mera:.10f}")
    print(f"MERA energy per site   : {_energy_per_site(E_mera):.10f}")
    print(f"MERA wall time (s)     : {mera_time:.3f}")
    results.append(("MERA", E_mera, mera_time))
else:
    print("MERA optimizer not available in this quimb version; skipping.")

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("GROUND STATE ENERGY COMPARISON")
print("=" * 60)

if results:
    best_energy = min(r[1] for r in results)

    print(f"{'METHOD':<6} {'ENERGY':>14} {'E/L':>14} {'DELTA':>14} {'TIME(s)':>10}")
    for name, energy, elapsed in results:
        delta = energy - best_energy
        print(
            f"{name:<6} "
            f"{energy:>14.10f} "
            f"{_energy_per_site(energy):>14.10f} "
            f"{delta:>14.10f} "
            f"{elapsed:>10.3f}"
        )
else:
    print("No results to compare.")
print("=" * 60)
