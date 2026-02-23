# Open vs Closed Kitaev Chain Animations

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
python .\kitaev_open_closed_animations.py
```
