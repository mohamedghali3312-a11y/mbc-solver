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
    ratios = []
    for k in range(1, n + 1):
        ak = abs(float(P[k]))
        if ak > 0.0 and a0 > 0.0:
            ratios.append((ak / a0) ** (1.0 / k))
    if not ratios:
        return 1.0
    rho = float(np.median(ratios))
    return rho if (np.isfinite(rho) and rho > 0.0) else 1.0


def newton_polygon_initial_blocks(P):
    n = len(P) - 1
    m = n // 2
    if m <= 0:
        return np.empty((0, 2), dtype=float)

    pts = []
    for k in range(n + 1):
        ak = abs(float(P[k]))
        if ak > 0.0:
            pts.append((k, -np.log(ak)))

    radii = []
    if len(pts) >= 2:
        hull = []
        for pt in pts:
            while len(hull) >= 2:
                x1, y1 = hull[-2]
                x2, y2 = hull[-1]
                x3, y3 = pt
                if (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1) <= 0.0:
                    hull.pop()
                else:
                    break
            hull.append(pt)

        for i in range(len(hull) - 1):
            x1, y1 = hull[i]
            x2, y2 = hull[i + 1]
            dx = x2 - x1
            if dx > 0:
                r = np.exp((y2 - y1) / dx)
                r = float(np.clip(r, 1e-4, 1e4))
                radii.extend([r] * dx)

    if len(radii) < n:
        radii.extend([1.0] * (n - len(radii)))
    radii = radii[:n]

    blocks = np.zeros((m, 2), dtype=float)
    for j in range(m):
        r1 = radii[2 * j]
        r2 = radii[2 * j + 1]
        theta = np.pi * (2 * j + 1) / (2 * m + 1)
        r_mid = np.sqrt(r1 * r2) * (1.0 + 0.05 * np.sin(j + 1.0))
        blocks[j, 0] = -2.0 * r_mid * np.cos(theta)
        blocks[j, 1] = r_mid * r_mid
    return blocks


def repulsion_grad_hess_pos(j, blocks, eps_r):
    g = np.zeros(2, dtype=float)
    H = np.zeros((2, 2), dtype=float)
    bj = blocks[j]
    for k in range(len(blocks)):
        if k == j:
            continue
        diff = bj - blocks[k]
        d2 = float(np.dot(diff, diff)) + eps_r * eps_r
        inv_d4 = 1.0 / (d2 * d2)
        g += -2.0 * diff * inv_d4
        H += (2.0 * inv_d4) * np.eye(2)
    return g, H


def _solve_block_step(j, blocks, E, Qj, alpha, eps_r, mu_t, rel_err):
    Sj, Pj = blocks[j]
    mod_fn = poly_mod_quad_eft if rel_err <= 1e-7 else poly_mod_quad_fast
    Rj = mod_fn(E, Sj, Pj)
    Jj = np.column_stack([mod_fn(np.append(Qj, 0.0), Sj, Pj), mod_fn(Qj, Sj, Pj)])
    if not (np.all(np.isfinite(Rj)) and np.all(np.isfinite(Jj))):
        return np.zeros(2, dtype=float)

    r_cap = min(rel_err, 1.0)
    gamma_j = (alpha / (1e-2 + abs(np.linalg.det(Jj)))) * (r_cap ** 3) if rel_err > 1e-2 else 0.0
    if gamma_j > 0.0:
        g_phi, H_pos = repulsion_grad_hess_pos(j, blocks, eps_r)
        A_star = Jj.T @ Jj + gamma_j * H_pos + mu_t * np.eye(2)
        rhs = (Jj.T @ Rj) - gamma_j * g_phi
    else:
        A_star = Jj.T @ Jj + mu_t * np.eye(2)
        rhs = Jj.T @ Rj

    if not (np.all(np.isfinite(A_star)) and np.all(np.isfinite(rhs))):
        return np.zeros(2, dtype=float)

    try:
        step_vec, _, _, _ = np.linalg.lstsq(A_star, rhs, rcond=1e-15)
        return step_vec if np.all(np.isfinite(step_vec)) else np.zeros(2, dtype=float)
    except np.linalg.LinAlgError:
        return np.zeros(2, dtype=float)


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
    locked = []
    use_fft = (n >= fft_threshold)
    lm_boost = 1.0

    for t in range(max_iter):
        m_act = len(active)
        if m_act == 0:
            break
        norm_P = np.linalg.norm(P_curr)
        P_prod, all_Qj = compute_all_Qj_fast(active) if use_fft else (poly_mul_all_direct(active), None)
        E = P_curr - P_prod
        norm_E = np.linalg.norm(E)
        rel_err = norm_E / norm_P
        if rel_err < tol:
            break
        if use_fft and rel_err < 1e-9:
            use_fft = False

        r_cap = min(rel_err, 1.0)
        alpha = 0.15 / m_act
        eps_r = min(1e-1, 0.1 * r_cap) + 1e-4
        mu_t = lm_boost * (min(1e-1, 1e-2 * (r_cap ** 2)) + 1e-13)

        if use_fft:
            deltas = np.array([
                _solve_block_step(j, active, E, all_Qj[j], alpha, eps_r, mu_t, rel_err)
                for j in range(m_act)
            ])
            step = 1.0
            accepted = False
            for _ in range(16):
                cand_prod, _ = compute_all_Qj_fast(active + step * deltas)
                cand_norm = np.linalg.norm(P_curr - cand_prod)
                if np.isfinite(cand_norm) and cand_norm < norm_E:
                    accepted = True
                    break
                step *= 0.5
            if accepted:
                active += step * deltas
                lm_boost = max(1.0, lm_boost * 0.5)
            else:
                lm_boost = min(1e6, lm_boost * 10.0)
                if lm_boost >= 1e5:
                    use_fft = False
        else:
            improved_any = False
            for j in range(m_act):
                Qj = poly_mul_all_direct([active[k] for k in range(m_act) if k != j])
                delta = _solve_block_step(j, active, E, Qj, alpha, eps_r, mu_t, rel_err)
                step = 1.0
                norm_Ec = np.linalg.norm(E)
                for _ in range(16):
                    cand_p = np.convolve(Qj, [1.0, active[j, 0] + step * delta[0], active[j, 1] + step * delta[1]])
                    cand_norm = np.linalg.norm(P_curr - cand_p)
                    if np.isfinite(cand_norm) and cand_norm < norm_Ec:
                        active[j] += step * delta
                        E = P_curr - cand_p
                        improved_any = True
                        break
                    step *= 0.5
            if improved_any:
                lm_boost = max(1.0, lm_boost * 0.5)
            else:
                lm_boost = min(1e6, lm_boost * 10.0)

        if enable_deflation and rel_err < 1e-5 and m_act > 1:
            keep = []
            for j in range(m_act):
                Sj, Pj = active[j]
                r_loc = np.linalg.norm(poly_mod_quad_fast(P_curr, Sj, Pj)) / norm_P
                d_min = min(np.linalg.norm(active[j] - active[k]) for k in range(m_act) if k != j)
                if r_loc < 1e-14 and d_min > 1e-2 and len(P_curr) - 1 >= 4:
                    locked.append(active[j].copy())
                    P_curr = poly_div_quad_exact(P_curr, Sj, Pj)
                else:
                    keep.append(active[j])
            active = np.array(keep) if len(keep) > 0 else np.empty((0, 2), dtype=float)

    blocks = np.vstack([locked, active]) if len(locked) > 0 else active
    blocks[:, 0] *= rho
    blocks[:, 1] *= rho ** 2
    back_err = np.linalg.norm(P_orig - poly_mul_all_direct(blocks)) / np.linalg.norm(P_orig)
    return blocks, back_err, t + 1, is_odd
