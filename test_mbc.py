import numpy as np
from mbc_annealing_v7 import mbc_annealing_v7


def test_quadruple_root():
    poly = np.poly([1.0, 1.0, 1.0, 1.0])
    blocks, back_err, _, _ = mbc_annealing_v7(poly)
    assert back_err < 1e-12
    assert np.allclose(blocks, [[-2.0, 1.0], [-2.0, 1.0]], atol=1e-6)


def test_complex_triple_blocks():
    poly = np.poly([1j, -1j] * 3).real
    blocks, back_err, _, _ = mbc_annealing_v7(poly)
    assert back_err < 1e-12
    assert np.allclose(blocks, [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], atol=1e-6)


def test_random_kac_fft():
    rng = np.random.default_rng(42)
    poly = rng.standard_normal(129)
    poly[0] = 1.0
    _, back_err, _, _ = mbc_annealing_v7(poly)
    assert back_err < 1e-11
