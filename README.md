# Hydrogen Orbital Visualizer

A Python toolkit for simulating and visualizing hydrogenic atomic orbitals and hybridized wavefunctions in 2D and 3D.

![xz slices of 2p_z, 3d_z2 and 3p_z](docs/slices_2d.png)

## Features
- Computes hydrogen atom orbitals from quantum numbers.
- Converts wavefunctions to real representations and probability densities.
- Supports linear combinations for hybrid orbitals (e.g., sp3, d-orbital mixing).
- Visualizes orbitals as 2D slices or 3D volumetric scatter plots.

## Installation
```bash
pip install -r requirements.txt   # numpy, scipy, sympy, matplotlib
pip install -e .                  # optional: install the package itself
```
Works with SciPy both before and after the `sph_harm` → `sph_harm_y` change (SciPy 1.15+).

## Usage
All lengths are in ångströms (Å); the Bohr radius is `a0 = 0.529177 Å`, so `|ψ|²` is in Å⁻³.

```python
import numpy as np
from wavefunction import PSI_nlm, PSI_real, graphing_2D, graphing_3D
from wavefunction.wavefunction import make_psi

# complex eigenfunction ψ_nlm at a point
PSI_nlm(np.array(1.0), np.array(0.0), np.array(0.0), n=2, l=1, m=1)

# real orbital (m=+1 → p_x, m=-1 → p_y, m=0 → p_z)
psi = make_psi(3, 2, 0)          # 3d_z²
graphing_2D(psi)                 # xz slice with a y-slider (signed ψ, red > 0, blue < 0)
graphing_2D(psi, type='density') # |ψ|²
graphing_3D(psi)                 # Monte-Carlo 3D scatter of |ψ|²
```

### Hybrid orbitals
`hybrid_psi` mixes the fixed basis `[2s, 2p_y, 2p_x, 2p_z, 3d_z², 3d_x²−y²]`.
The basis is orthonormal, so a hybrid is normalized exactly when `Σ cᵢ² = 1`.

```python
from wavefunction import hybrid_psi, graphing_3D
sp3 = [0.5, 0.5, 0.5, 0.5, 0, 0]
graphing_3D(hybrid_psi, list=sp3, size=8)
```

<img src="docs/sp3_3d.png" width="320" alt="sp3 hybrid density">

## Tests
```bash
pip install pytest
python -m pytest
```
The tests check, by spherical quadrature, that every ψ_nlm up to n = 4 is normalized,
that the real orbitals are real and mutually orthonormal, that ψ is finite at the nucleus,
and that the 2D slice is drawn with +z pointing up.
