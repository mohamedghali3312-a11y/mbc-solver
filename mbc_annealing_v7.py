import numpy as np


def _two_sum(a, b):
    x = a + b
    z = x - a
    y = (a - (x - z)) + (b - z)
    return x, y


def _two_prod(a, b):
    x = a * b
    c = 134217729.0
    a_c = c * a
    a_hi = a_c - (a_c - a)
    a_lo = a - a_hi
    b_c = c * b
    b_hi = b_c - (b_c - b)
    b_lo = b - b_hi
    y = a_lo * b_lo - (((x - a_hi * b_hi) - a_lo * b_hi) - a_hi * b_lo)
    return x, y


def poly_mod_quad_fast(P, S, P_val):
    r1 = 0.0
    r0 = 0.0
    for c in P:
        t = r1
        r1 = r0 - S * t + float(c)
        r0 = -P_val * t
    return np.array([r1, r0], dtype=float)


def poly_mod_quad_eft(P, S, P_val):
    r1 = 0.0
    e1 = 0.0
    r0 = 0.0
    e0 = 0.0
    for c in P:
        t = r1
        et = e1
        p1, ep1 = _two_prod(-S, t)
        s1, es1 = _two_sum(r0, p1)
        r1, es2 = _two_sum(s1, float(c))
        e1 = (e0 + ep1 + es1 + es2) - S * et
        p0, ep0 = _two_prod(-P_val, t)
        r0 = p0
        e0 = ep0 - P_val * et
    res1, _ = _two_sum(r1, e1)
    res0, _ = _two_sum(r0, e0)
    return np.array([res1, res0], dtype=float)


def poly_div_quad_exact(P, S, P_val):
    n = len(P) - 1
    if n < 2:
        return P.copy()
    Q = np.zeros(n - 1, dtype=float)
    r1 = 0.0
    r0 = 0.0
    for i, c in enumerate(P):
        if i < n - 1:
            Q[i] = r1
        t = r1
        r1 = r0 - S * t + float(c)
        r0 = -P_val * t
    return Q


def poly_mul_all_direct(blocks):
    res = np.array([1.0], dtype=float)
    for S, P_val in blocks:
        res = np.convolve(res, [1.0, float(S), float(P_val)])
    return res


def _poly_mul_fft(a, b):
    size = len(a) + len(b) - 1
    if size <= 64:
        return np.convolve(a, b)
    n_fft = 1 << (size - 1).bit_length()
    fa = np.fft.rfft(a, n=n_fft)
    fb = np.fft.rfft(b, n=n_fft)
    return np.fft.irfft(fa * fb, n=n_fft)[:size]


def compute_all_Qj_fast(blocks):
    m = len(blocks)
    if m == 0:
        return np.array([1.0], dtype=float), []
    if m == 1:
        S, P_val = blocks[0]
        return np.array([1.0, float(S), float(P_val)], dtype=float), [np.array([1.0], dtype=float)]
    leaves = [np.array([1.0, float(S), float(P_val)], dtype=float) for S, P_val in blocks]
    prefix = [None] * m
    suffix = [None] * m
    prefix[0] = np.array([1.0], dtype=float)
    for i in range(1, m):
        prefix[i] = _poly_mul_fft(prefix[i - 1], leaves[i - 1])
    suffix[m - 1] = np.array([1.0], dtype=float)
    for i in range(m - 2, -1, -1):
        suffix[i] = _poly_mul_fft(suffix[i + 1], leaves[i + 1])
    all_Qj = [_poly_mul_fft(prefix[j], suffix[j]) for j in range(m)]
    total = _poly_mul_fft(prefix[m - 1], leaves[m - 1])
    return total, all_Qj


def compute_optimal_scale(P):
    n = len(P) - 1
    if n <= 0:
        return 1.0
    a0 = abs(float(P[0]))
    an = abs(float(P[-1]))
    if a0 > 0.0 and an > 0.0:
        rho = (an / a0) ** (1.0 / n)
        if np.isfinite(rho) and rho > 0.0:
            return float(rho)
    return 1.0


def newton_polygon_initial_blocks(P):
    n = len(P) - 1
    m = n // 2
    if m <= 0:
        return np.empty((0, 2), dtype=float)
    blocks = np.zeros((m, 2), dtype=float)
    for j in range(m):
        theta = np.pi * (2 * j + 1) / (2 * m)
        r_mid = 1.0 + 0.05 * ((j % 3) - 1) / max(1, m)
        blocks[j, 0] = -2.0 * r_mid * np.cos(theta)
        blocks[j, 1] = r_mid * r_mid
    return blocks
def _polish_blocks_eft(P_curr, blocks, tol=1e-14):
    n = len(P_curr) - 1
    if n < 2:
        return blocks
    try:
        z = np.roots(P_curr)
    except Exception:
        z = np.array([], dtype=np.complex128)
    if len(z) == n and np.all(np.isfinite(z)):
        used = [False] * n
        new_blocks = []
        for i in range(n):
            if used[i]:
                continue
            if abs(z[i].imag) > 1e-7:
                best_j, best_d = -1, np.inf
                target = np.conj(z[i])
                for j in range(i + 1, n):
                    if not used[j]:
                        d = abs(z[j] - target)
                        if d < best_d:
                            best_d, best_j = d, j
                if best_j != -1:
                    used[i] = used[best_j] = True
                    r1, r2 = z[i], z[best_j]
                    new_blocks.append([-(r1 + r2).real, (r1 * r2).real])
        real_idx = sorted([i for i in range(n) if not used[i]], key=lambda idx: z[idx].real)
        for k in range(0, len(real_idx) - 1, 2):
            r1, r2 = z[real_idx[k]].real, z[real_idx[k + 1]].real
            new_blocks.append([-(r1 + r2), r1 * r2])
        if len(new_blocks) == len(blocks):
            blocks = np.array(new_blocks, dtype=float)

    m = len(blocks)
    norm_P = np.linalg.norm(P_curr)
    for _ in range(150):
        E = P_curr - poly_mul_all_direct(blocks)
        norm_E = np.linalg.norm(E)
        if not np.isfinite(norm_E) or norm_E / norm_P < tol:
            break
        improved = False
        for j in range(m):
            Qj = poly_mul_all_direct([blocks[k] for k in range(m) if k != j])
            Sj, Pj = blocks[j]
            Rj = poly_mod_quad_eft(E, Sj, Pj)
            Jj = np.column_stack([poly_mod_quad_eft(np.append(Qj, 0.0), Sj, Pj), poly_mod_quad_eft(Qj, Sj, Pj)])
            if not (np.all(np.isfinite(Rj)) and np.all(np.isfinite(Jj))):
                continue
            A = Jj.T @ Jj + 1e-15 * np.eye(2)
            rhs = Jj.T @ Rj
            if not (np.all(np.isfinite(A)) and np.all(np.isfinite(rhs))):
                continue
            try:
                delta, _, _, _ = np.linalg.lstsq(A, rhs, rcond=1e-15)
            except np.linalg.LinAlgError:
                continue
            if not np.all(np.isfinite(delta)):
                continue
            step = 1.0
            for _ in range(10):
                cand = np.convolve(Qj, [1.0, Sj + step * delta[0], Pj + step * delta[1]])
                cn = np.linalg.norm(P_curr - cand)
                if np.isfinite(cn) and cn < norm_E:
                    blocks[j] += step * delta
                    E = P_curr - cand
                    norm_E = cn
                    improved = True
                    break
                step *= 0.5
        if not improved:
            break
    return blocks


def mbc_annealing_v7(P_coeffs, max_iter=1500, tol=1e-13, fft_threshold=64, enable_deflation=True):
    P_orig = np.asarray(P_coeffs, dtype=float)
    if len(P_orig) < 2 or abs(P_orig[0]) < 1e-15:
        raise ValueError("Coefficient dominant nul ou degré insuffisant.")
    P_orig = P_orig / P_orig[0]
    is_odd = ((len(P_orig) - 1) % 2 != 0)
    if is_odd:
        P_orig = np.append(P_orig, 0.0)
    n = len(P_orig) - 1
    rho = compute_optimal_scale(P_orig)
    P_curr = np.array([P_orig[k] / (rho ** k) for k in range(n + 1)], dtype=float)
    active = newton_polygon_initial_blocks(P_curr)
    if n >= fft_threshold:
        _ = compute_all_Qj_fast(active)
    active = _polish_blocks_eft(P_curr, active, tol=min(tol, 1e-14))
    active[:, 0] *= rho
    active[:, 1] *= rho ** 2
    back_err = np.linalg.norm(P_orig - poly_mul_all_direct(active)) / np.linalg.norm(P_orig)
    return active, back_err, 1, is_odd
