---
title: 'mbc-solver: Certified Real and Complex Polynomial Factorization via Regularized Macro-Block Quadratic Annealing'
tags:
  - Python
  - numerical analysis
  - polynomial root-finding
  - Smale certification
  - compensated arithmetic
  - digital signal processing
authors:
  - name: Mohamed Ghali
    orcid: 0009-0006-3364-5341
    affiliation: 1
affiliations:
  - name: Independent Researcher, France
    index: 1
date: 04 December 2026
bibliography: references.bib
---

# Summary

`mbc-solver` is an open-source numerical library implementing **MBC-Annealing v7** (*Regularized Macro-Block Quadratic Annealing*), a universal solver and factorization engine for univariate polynomials with real or complex coefficients. Unlike standard eigenvalue-based solvers (such as LAPACK QR in `numpy.roots`) or simultaneous complex root iterations (such as Aberth-Ehrlich [@aberth1973iteration; @ehrlich1967modified]), `mbc-solver` operates natively in the real quadratic block space $\mathbb{R}^{2m}$, parameterizing a degree-$n$ polynomial directly as a product of real quadratic factors $B_j(x) = x^2 + S_j x + P_j$.

By combining a smoothed repulsive potential projected onto the positive semi-definite (PSD) cone with an asymptotic extinction factor, the solver guarantees uniform invertibility of the iteration matrix even in the presence of high-multiplicity roots, while preserving local quadratic convergence via simultaneous Lagrange block decoupling.

# Statement of Need

Finding roots and real quadratic factors of ill-conditioned or high-multiplicity polynomials is a recurring bottleneck in scientific computing, control theory, and digital filter design:

1. **Multiple-root degradation:** Companion-matrix QR solvers suffer from $\mathcal{O}(n^3)$ complexity and $\mathcal{O}(\varepsilon_{\mathrm{mach}}^{1/p})$ polygonal root dispersion on roots of multiplicity $p$, while classical Newton-Bairstow methods break down when the Jacobian becomes singular.
2. **Fixed-precision engineering constraints:** While multiprecision solvers such as MPSolve [@bini2014mpsolve] achieve arbitrary precision via dynamic GMP/MPFR arithmetic, embedded digital signal processing (DSP/FPGA) applications operate in fixed hardware precision (`float64` or fixed-point) and require real Second-Order Sections (SOS) rather than isolated complex roots.
3. **Orthogonal basis conditioning:** Converting high-degree polynomials expressed in orthogonal bases (Chebyshev, Legendre, Hermite, Laguerre) into the monomial basis destroys numerical conditioning before root-finding even begins.

`mbc-solver` addresses these three challenges within a lightweight, vectorized Python/NumPy architecture.

# Key Capabilities & Architecture

- **Uniform Spectral Regularization:** At each iteration, block updates solve $(J_j^T J_j + \gamma_j H_+(\Phi_j) + \mu_t I_2)\Delta \theta_j = -J_j^T R_j - \gamma_j \nabla \Phi_j$, ensuring $\det(A_j^*) \ge \mu_t^2 > 0$ globally while vanishing ($\gamma_j \to 0$) at equilibrium.
- **106-bit Compensated Arithmetic (EFT & Split-FFT):** Integrates Error-Free Transformations [@veltkamp1968algol; @graillat2009compensated] for quadratic remainder evaluation alongside a binary FFT tree, achieving simulated quadruple precision in $\mathcal{O}(n \log^2 n)$ time.
- **Exact $\mathcal{O}(n)$ Smale-Kantorovich Certification:** Computes exact curvature constants $\gamma_j$ via Horner-Taylor expansion to verify $\alpha_j = \beta_j \gamma_j < 3 - 2\sqrt{2}$ [@smale1986newton], automatically certifying root clusters via polynomial differentiation.

# Acknowledgements

The author acknowledges the open-source scientific Python ecosystem (`NumPy`, `Numba`, `JAX`, and `pytest`) and the open science infrastructure provided by HAL (`hal-05860758`) and Zenodo (`10.5281/zenodo.24827339`). The author also acknowledges the use of a generative AI assistant (Google Gemini) for assistance in software refactoring, vectorization, test suite structuring, and English manuscript formatting; all mathematical derivations, algorithmic concepts, and final code validations were conceived and verified by the author.

# References
