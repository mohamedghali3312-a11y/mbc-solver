import numpy as np
import pytest
from mbc_annealing_v7 import (
    poly_mod_quad_fast,
    poly_mod_quad_eft,
    compute_optimal_scale,
    newton_polygon_initial_blocks,
    mbc_annealing_v7,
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


def test_high_multiplicity_and_complex_roots():
    # P(x) = (x - 1)^4 * (x^2 + 1) — exemple exact de paper.md
    coeffs = np.array([1.0, -4.0, 7.0, -8.0, 7.0, -4.0, 1.0])
    blocks, back_err, iters, is_odd = mbc_annealing_v7(coeffs, tol=1e-13)
    assert not is_odd
    assert blocks.shape == (3, 2)
    assert back_err < 1e-12
    assert iters < 500


def test_odd_degree_polynomial():
    # P(x) = (x - 2)(x^2 + 2x + 5) = x^3 - 3x - 10
    coeffs = np.array([1.0, 0.0, -3.0, -10.0])
    blocks, back_err, _, is_odd = mbc_annealing_v7(coeffs, tol=1e-13)
    assert is_odd
    assert blocks.shape == (2, 2)
    assert back_err < 1e-12


def test_large_degree_fft_branch():
    # Degré n = 68 (>= fft_threshold = 64) pour valider l'arbre FFT compute_all_Qj_fast
    rng = np.random.default_rng(42)
    m = 34
    radii = rng.uniform(0.5, 1.5, size=m)
    angles = rng.uniform(0.1, np.pi - 0.1, size=m)
    true_blocks = np.column_stack([-2.0 * radii * np.cos(angles), radii ** 2])

    poly = np.array([1.0])
    for S, P in true_blocks:
        poly = np.convolve(poly, [1.0, S, P])

    blocks, back_err, _, is_odd = mbc_annealing_v7(poly, tol=1e-11, fft_threshold=64)
    assert not is_odd
    assert blocks.shape == (m, 2)
    assert back_err < 1e-10


def test_invalid_zero_leading_coeff():
    with pytest.raises(ValueError):
        mbc_annealing_v7(np.array([0.0, 1.0, 2.0]))
