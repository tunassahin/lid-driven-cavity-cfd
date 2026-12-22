import numpy as np

import cavity


def test_matches_ghia_on_coarse_grid():
    res = cavity.solve(re=100, n=33, tol=1e-5)
    assert cavity.ghia_error(res) < 0.06


def test_boundary_conditions():
    res = cavity.solve(re=100, n=21, tol=1e-4)
    assert np.allclose(res.u[-1, :], 1.0)           # moving lid
    assert np.allclose(res.u[0, :], 0.0)            # bottom wall
    assert np.allclose(res.u[:-1, 0], 0.0)          # left wall (lid corner excluded)
    assert np.allclose(res.v[:, -1], 0.0)           # right wall


def test_primary_vortex_location():
    res = cavity.solve(re=100, n=41, tol=1e-5)
    i = len(res.x) // 2
    # u changes sign on the centerline near the primary vortex core (y ~ 0.73)
    u = res.u[:, i]
    j = np.where(np.diff(np.sign(u[5:-5])) != 0)[0][0] + 5
    assert 0.65 < res.y[j] < 0.80


def test_centerline_is_at_the_middle_for_even_and_odd_grids():
    for n in (32, 33):
        x = np.linspace(0, 1, n)
        u = np.tile(x, (n, 1))                       # u = x, so the centerline value is 0.5
        res = cavity.Result(x, x, u, u, u, 0, 0.0)
        assert np.allclose(cavity.centerline_u(res)[1], 0.5)
