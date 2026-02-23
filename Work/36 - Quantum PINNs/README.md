# Quantum PINNs

CUDA-enabled PyTorch PINNs for the first 3 energy levels of:

1. 1D Quantum Harmonic Oscillator
2. 2D Quantum Harmonic Oscillator
3. Anharmonic Oscillator
4. 3D Particle in a Box
5. Hydrogen Atom (radial s-states)

## Folder layout

- `qpinn/`: shared model, autodiff, losses, systems, trainer
- `1D Quantum Harmonic Oscillator/`
- `2D Quantum Harmonic Oscillator/`
- `Anharmonic oscillator/`
- `3D particle in a box/`
- `Hydrogen atom/`

Each system folder has `train.py` and writes outputs to its local `outputs/`.

## Loss function

For 3 states \( \psi_n \), the objective combines:

- Schrodinger residual:
  - `L_pde = mean(|H psi_n - E_n psi_n|^2)`
- Normalization:
  - `L_norm = mean((<psi_n|psi_n> - 1)^2)`
- Orthogonality:
  - `L_orth = mean(|<psi_m|psi_n>|^2, m != n)`
- Boundary conditions:
  - `L_bc = mean(|psi(boundary)|^2)`
- Kahler structure (from overlap matrix \(S\)):
  - Kahler potential: `K = log det(S)`
  - Metric regularization: `|| (S + eps I)^(-1) - I ||_F^2`
  - `L_kahler = K^2 + metric_regularization`
- Anchor constraints:
  - `L_anchor` enforces non-zero gauge values at system-specific anchor points
- Degeneracy and ordering:
  - `L_deg` penalizes energy splitting inside known degenerate manifolds
  - `L_order` enforces monotone order only for non-degenerate neighboring levels

Total:

`L = w_pde*L_pde + w_norm*L_norm + w_orth*L_orth + w_bc*L_bc + w_kahler*L_kahler + w_anchor*L_anchor + w_deg*L_deg + w_order*L_order`

## Install

```bash
pip install -r requirements.txt
```

## Run

From project root:

```bash
python run_system.py --system ho_1d --device cuda
python run_system.py --system ho_2d --device cuda
python run_system.py --system anharmonic_1d --device cuda
python run_system.py --system box_3d --device cuda
python run_system.py --system hydrogen --device cuda
```

Or run each folder entry script:

```bash
python "1D Quantum Harmonic Oscillator/train.py"
python "2D Quantum Harmonic Oscillator/train.py"
python "Anharmonic oscillator/train.py"
python "3D particle in a box/train.py"
python "Hydrogen atom/train.py"
```

## Outputs per system

- `outputs/model.pt`: trained model + config + metrics
- `outputs/history.json`: logged losses and energies during training
- `outputs/metrics.json`: per-level and manifold metrics
- `outputs/energy_comparison.csv`: per-level energy/fidelity summary
- `outputs/manifold_comparison.csv`: degeneracy-aware manifold summary
- `outputs/losses.png`: training loss curves
- `outputs/eigenfunctions_comparison.png`: learned vs exact eigenfunction overlays
