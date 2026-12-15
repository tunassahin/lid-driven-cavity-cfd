# Lid-Driven Cavity CFD Solver

![tests](https://github.com/tunassahin/lid-driven-cavity-cfd/actions/workflows/tests.yml/badge.svg)

A compact 2D incompressible Navier–Stokes solver for the classic **lid-driven cavity** benchmark, written from scratch in Python/NumPy and **validated against Ghia, Ghia & Shin (1982)**.

![Re=100 result](docs/cavity_re100.png)

*Figure regenerated automatically by GitHub Actions on every change to the solver.*

## Results (Re = 100, 65 × 65 grid)

| Quantity | This solver | Ghia et al. (1982) |
|---|---|---|
| Max deviation of centerline *u* | **0.017 U** | — |
| Primary vortex centre | ≈ (0.62, 0.74) | (0.6172, 0.7344) |
| Steps to steady state (residual < 1e-6) | 13 232 | — |

The remaining ~2 % deviation comes mostly from the first-order upwind advection scheme and drops with grid refinement (0.040 U at 33 × 33 → 0.017 U at 65 × 65).

## Method

- **Governing equations:** incompressible Navier–Stokes, constant density, unit square, top wall moving at speed *U*
- **Discretisation:** uniform collocated finite-difference grid
- **Time integration:** explicit Euler, pseudo-time marching to steady state
- **Advection:** first-order upwind (robust, no wiggles) · **Diffusion:** second-order central
- **Pressure–velocity coupling:** Chorin projection — solve ∇²p = (ρ/Δt) ∇·u\*, then correct u = u\* − (Δt/ρ) ∇p
- **Boundary conditions:** no-slip walls, moving lid, ∂p/∂n = 0
- **Time step:** limited by both the diffusive (Δx²/4ν) and convective (Δx/U) stability criteria

## Usage

```bash
pip install -r requirements.txt
python cavity.py                      # Re=100, 65x65, writes cavity.png
python cavity.py --re 400 --n 81      # other Reynolds numbers / grids
pytest                                # validation tests
```

```python
import cavity
res = cavity.solve(re=100, n=65)
print(cavity.ghia_error(res))          # max |u - u_Ghia| on the centerline
```

## Tests

`tests/test_cavity.py` checks the boundary conditions, the location of the primary vortex, and agreement with the Ghia benchmark on a coarse grid. They run automatically on every push via GitHub Actions.

## Possible extensions

- Second-order (QUICK / central with deferred correction) advection
- Staggered (MAC) grid to remove the collocated checkerboard risk
- Conjugate-gradient or multigrid pressure solver for finer grids
- Higher Reynolds numbers (400, 1000) with the matching Ghia tables

## Reference

U. Ghia, K. N. Ghia, C. T. Shin, *High-Re solutions for incompressible flow using the Navier–Stokes equations and a multigrid method*, J. Comput. Phys. 48 (1982) 387–411.
