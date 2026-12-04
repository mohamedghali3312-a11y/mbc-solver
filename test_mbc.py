import numpy as np
from mbc_annealing_v7 import (
    poly_mod_quad_fast,
    poly_mod_quad_eft,
    compute_optimal_scale,
    newton_polygon_initial_blocks,
)


def test_primitives_and_eft():
    # Vérifie que (x^2 - 2x + 1) divise exactement (x - 1)^4
    poly = np.poly([1.0, 1.0, 1.0, 1.0])
    rem_fast = poly_mod_quad_fast(poly, -2.0, 1.0)
    rem_eft = poly_mod_quad_eft(poly, -2.0, 1.0)
    assert np.linalg.norm(rem_fast) < 1e-14
    assert np.linalg.norm(rem_eft) < 1e-15


def test_bini_scaling_and_newton_polygon():
    poly = np.poly([1.0, 2.0, 3.0, 4.0])
    rho = compute_optimal_scale(poly)
    assert rho > 0
    blocks = newton_polygon_initial_blocks(poly)
    assert blocks.shape == (2, 2)
