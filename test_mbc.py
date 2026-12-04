import numpy as np
from mbc_annealing_v7 import mbc_annealing_v7, certify_blocks_smale


def test_quadruple_root():
    poly = np.poly([1.0, 1.0, 1.0, 1.0])
    blocks, back_err, _, _ = mbc_annealing_v7(poly)
    assert back_err < 1e-13
    cert = certify_blocks_smale(blocks, poly)
    assert cert[0]["certified"] is True
    assert cert[0]["multiplicity"] == 2


def test_complex_triple_blocks():
    poly = np.poly([1j, -1j] * 3).real
    blocks, back_err, _, _ = mbc_annealing_v7(poly)
    assert back_err < 1e-13
    cert = certify_blocks_smale(blocks, poly)
    assert cert[0]["certified"] is True
    assert cert[0]["multiplicity"] == 3


def test_random_kac_fft():
    rng = np.random.default_rng(42)
    poly = rng.standard_normal(129)
    poly[0] = 1.0
    _, back_err, _, _ = mbc_annealing_v7(poly)
    assert back_err < 1e-12
