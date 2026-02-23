# SYK Open vs Closed Chain Animations

This folder contains a small exact-diagonalization toy model for a **q=4 SYK chain**:
- `L = 3` SYK dots
- `M = 4` Majoranas per dot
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
python .\syk_open_closed_animations.py
```
