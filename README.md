# MBC-Annealing v7 (`mbc-solver`)

**Regularized Macro-Block Quadratic Annealing for Certified Real Polynomial Factorization**

[![Software DOI](https://zenodo.org)](https://doi.org)
[![Preprint DOI](https://zenodo.org)](https://doi.org)
[![ORCID](https://shields.io)](https://orcid.org)

- **Theoretical Paper (Full Mathematical Proofs & Theorems 1–7):** [Zenodo Preprint DOI 10.5281/zenodo.24845839](https://doi.org)
- **Software Archive (`mbc-solver` v1.0.0):** [Zenodo Software DOI 10.5281/zenodo.24827339](https://doi.org)

## Overview

**MBC-Annealing v7** (`mbc-solver`) is an open-source numerical solver and factorization engine for univariate real polynomials operating natively in the real quadratic block space \(\mathbb{R}^{2m}\), where each factor is parameterized as \(B_j(x) = x^2 + S_j x + P_j\).

By combining a smoothed repulsive potential projected onto the positive semi-definite (PSD) cone \(H_+(\Phi_j)\) with an asymptotic extinction factor \(\gamma_j \to 0\), the method guarantees uniform invertibility (\(\det(A_j^*) \ge \mu_t^2 > 0\)) even on high-multiplicity roots while preserving rapid local convergence via exact quadratic deflation.

## Key Features

- **Uniform Spectral Regularization:** Handles high-multiplicity roots without Jacobian singularity.
- **106-bit Compensated Arithmetic (EFT & FFT):** Uses Error-Free Transformations (`TwoSum` / `TwoProd`) for simulated quadruple precision alongside a binary FFT tree in \(\mathcal{O}(n \log^2 n)\).
- **Newton-Polygon Radius Initialization & Exact Deflation:** Initializes block radii from the lower convex hull of \((k, \ln \vert{}a_k\vert{})\) and locks converged isolated quadratic blocks via exact polynomial division.

## Installation & Quick Start

Clone the repository and run the automated test suite:

```bash
git clone https://github.com
cd mbc-solver
pip install -r requirements.txt
pytest -v
```

### Example Usage

```python
import numpy as np
from mbc_annealing_v7 import mbc_annealing_v7

# Factorize (x - 1)^4 * (x^2 + 1)
poly = np.convolve(np.poly([1.0, 1.0, 1.0, 1.0]), [1.0, 0.0, 1.0])
blocks, back_err, iters, is_odd = mbc_annealing_v7(poly)

print(f"Backward error: {back_err:.2e} in {iters} iterations")
print("Quadratic blocks [S_j, P_j]:\n", blocks)
```

## Contributing & Support

Bug reports, numerical test cases, and feature suggestions are welcome via [GitHub Issues](https://github.com). To contribute code improvements, please fork the repository, add unit tests covering your changes in `test_mbc.py`, ensure `pytest -v` passes locally, and open a Pull Request.

## Citation

If you use this software or the underlying theory in your research, please cite:

> Mohamed Ghali, *Factorisation Réelle & Complexe des Polynômes par Blocs Quadratiques Régularisés (MBC-Annealing v7)*, Zenodo Preprint DOI: `10.5281/zenodo.24845839`, 2026.  
> Mohamed Ghali, *mbc-solver (v1.0.0)*, Zenodo Software DOI: `10.5281/zenodo.24827339`, 2026.
