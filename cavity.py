"""
Lid-driven cavity flow solver (2D, incompressible, laminar).

Solves the incompressible Navier-Stokes equations in a unit square cavity
whose top wall slides at constant speed U, using a finite-difference
projection (Chorin) method on a uniform collocated grid:

    1. predict velocity from advection + diffusion (explicit Euler,
       first-order upwind advection, central diffusion)
    2. solve a pressure Poisson equation so the corrected field is
       divergence-free
    3. correct the velocity with the pressure gradient

The steady-state centerline profiles are validated against the benchmark
data of Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, 387-411.

Usage:
    python cavity.py                 # Re=100, 65x65 grid, writes plots
    python cavity.py --re 400 --n 81
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

# Ghia et al. (1982), Re = 100: u-velocity along the vertical centerline x = 0.5
GHIA_RE100_Y = np.array([1.0000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344,
                         0.6172, 0.5000, 0.4531, 0.2813, 0.1719, 0.1016, 0.0703,
                         0.0625, 0.0547, 0.0000])
GHIA_RE100_U = np.array([1.00000, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151,
                         0.00332, -0.13641, -0.20581, -0.21090, -0.15662,
                         -0.10150, -0.06434, -0.04775, -0.04192, -0.03717,
                         0.00000])


@dataclass
class Result:
    x: np.ndarray
    y: np.ndarray
    u: np.ndarray  # shape (ny, nx), u[j, i] at (x[i], y[j])
    v: np.ndarray
    p: np.ndarray
    iterations: int
    residual: float


def pressure_poisson(p: np.ndarray, rhs: np.ndarray, dx: float, dy: float,
                     n_iter: int) -> np.ndarray:
    """Jacobi iterations for lap(p) = rhs with dp/dn = 0 on walls."""
    dx2, dy2 = dx * dx, dy * dy
    for _ in range(n_iter):
        pn = p.copy()
        p[1:-1, 1:-1] = ((pn[1:-1, 2:] + pn[1:-1, :-2]) * dy2
                         + (pn[2:, 1:-1] + pn[:-2, 1:-1]) * dx2
                         - rhs[1:-1, 1:-1] * dx2 * dy2) / (2.0 * (dx2 + dy2))
        p[:, -1] = p[:, -2]
        p[:, 0] = p[:, 1]
        p[0, :] = p[1, :]
        p[-1, :] = p[-2, :]
        p -= p.mean()  # pressure is defined up to a constant
    return p


def solve(re: float = 100.0, n: int = 65, lid_speed: float = 1.0,
          tol: float = 1e-6, max_steps: int = 50_000,
          poisson_iters: int = 50, rho: float = 1.0) -> Result:
    """Run the cavity to steady state and return the fields."""
    nu = lid_speed * 1.0 / re
    x = np.linspace(0.0, 1.0, n)
    y = np.linspace(0.0, 1.0, n)
    dx = dy = x[1] - x[0]

    # stable explicit time step (diffusion and CFL limits, with margin)
    dt = 0.25 * min(dx * dx / nu / 4.0, dx / lid_speed)

    u = np.zeros((n, n))
    v = np.zeros((n, n))
    p = np.zeros((n, n))
    u[-1, :] = lid_speed

    residual = np.inf
    step = 0
    for step in range(1, max_steps + 1):
        un, vn = u.copy(), v.copy()
        uc, vc = un[1:-1, 1:-1], vn[1:-1, 1:-1]

        # first-order upwind advection
        dudx = np.where(uc > 0, (uc - un[1:-1, :-2]) / dx, (un[1:-1, 2:] - uc) / dx)
        dudy = np.where(vc > 0, (uc - un[:-2, 1:-1]) / dy, (un[2:, 1:-1] - uc) / dy)
        dvdx = np.where(uc > 0, (vc - vn[1:-1, :-2]) / dx, (vn[1:-1, 2:] - vc) / dx)
        dvdy = np.where(vc > 0, (vc - vn[:-2, 1:-1]) / dy, (vn[2:, 1:-1] - vc) / dy)

        lap_u = ((un[1:-1, 2:] - 2 * uc + un[1:-1, :-2]) / dx**2
                 + (un[2:, 1:-1] - 2 * uc + un[:-2, 1:-1]) / dy**2)
        lap_v = ((vn[1:-1, 2:] - 2 * vc + vn[1:-1, :-2]) / dx**2
                 + (vn[2:, 1:-1] - 2 * vc + vn[:-2, 1:-1]) / dy**2)

        us = un.copy()
        vs = vn.copy()
        us[1:-1, 1:-1] = uc + dt * (-uc * dudx - vc * dudy + nu * lap_u)
        vs[1:-1, 1:-1] = vc + dt * (-uc * dvdx - vc * dvdy + nu * lap_v)

        # pressure Poisson: lap(p) = rho/dt * div(u*)
        rhs = np.zeros_like(p)
        rhs[1:-1, 1:-1] = rho / dt * (
            (us[1:-1, 2:] - us[1:-1, :-2]) / (2 * dx)
            + (vs[2:, 1:-1] - vs[:-2, 1:-1]) / (2 * dy))
        p = pressure_poisson(p, rhs, dx, dy, poisson_iters)

        # projection
        u[1:-1, 1:-1] = us[1:-1, 1:-1] - dt / rho * (p[1:-1, 2:] - p[1:-1, :-2]) / (2 * dx)
        v[1:-1, 1:-1] = vs[1:-1, 1:-1] - dt / rho * (p[2:, 1:-1] - p[:-2, 1:-1]) / (2 * dy)

        # no-slip walls, moving lid
        u[0, :] = u[:, 0] = u[:, -1] = 0.0
        v[0, :] = v[-1, :] = v[:, 0] = v[:, -1] = 0.0
        u[-1, :] = lid_speed

        residual = max(np.abs(u - un).max(), np.abs(v - vn).max()) / dt
        if residual < tol:
            break

    return Result(x, y, u, v, p, step, residual)


def centerline_u(res: Result) -> tuple[np.ndarray, np.ndarray]:
    """u along the vertical centerline x = 0.5 (between two columns if n is even)."""
    n = len(res.x)
    return res.y, 0.5 * (res.u[:, (n - 1) // 2] + res.u[:, n // 2])


def ghia_error(res: Result) -> float:
    """Max abs deviation from Ghia et al. (Re=100) centerline u, interpolated."""
    y, u = centerline_u(res)
    return float(np.max(np.abs(np.interp(GHIA_RE100_Y, y, u) - GHIA_RE100_U)))


def plot(res: Result, re: float, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    speed = np.hypot(res.u, res.v)
    X, Y = np.meshgrid(res.x, res.y)
    cf = ax1.contourf(X, Y, speed, levels=30, cmap="viridis")
    cf.set_rasterized(True)
    ax1.streamplot(res.x, res.y, res.u, res.v, color="white", density=0.9,
                   linewidth=0.6, arrowsize=0.6)
    fig.colorbar(cf, ax=ax1, label="|u| / U")
    ax1.set_title(f"Lid-driven cavity, Re = {re:g}")
    ax1.set_aspect("equal")
    ax1.set_xlabel("x / L")
    ax1.set_ylabel("y / L")

    y, u = centerline_u(res)
    ax2.plot(u, y, label="this solver", lw=2)
    if re == 100:
        ax2.plot(GHIA_RE100_U, GHIA_RE100_Y, "o", mfc="none",
                 label="Ghia et al. (1982)")
    ax2.set_xlabel("u / U at x = 0.5")
    ax2.set_ylabel("y / L")
    ax2.set_title("Vertical centerline velocity")
    ax2.grid(alpha=0.3)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--re", type=float, default=100.0, help="Reynolds number")
    ap.add_argument("--n", type=int, default=65, help="grid points per side")
    ap.add_argument("--tol", type=float, default=1e-6, help="steady-state tolerance")
    ap.add_argument("--out", default="cavity.png", help="output figure")
    args = ap.parse_args()

    res = solve(re=args.re, n=args.n, tol=args.tol)
    print(f"Re={args.re:g}  grid={args.n}x{args.n}  steps={res.iterations}  "
          f"residual={res.residual:.2e}")
    if args.re == 100:
        print(f"max |u - u_Ghia| on centerline: {ghia_error(res):.4f}")
    plot(res, args.re, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
