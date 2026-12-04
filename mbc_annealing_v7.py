import time
import platform
import numpy as np

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

_SPLIT = 134217729.0  # Constante de Veltkamp (2^27 + 1)


@njit(cache=True)
def _two_sum_scalar(a, b):
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


@njit(cache=True)
def _two_prod_scalar(a, b):
    p = a * b
    ca = _SPLIT * a
    ah = ca - (ca - a)
    al = a - ah
    cb = _SPLIT * b
    bh = cb - (cb - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def _two_sum_vec(a, b):
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


@njit(cache=True)
def poly_mod_quad_fast(poly, S, P):
    r0, r1 = 0.0, 0.0
    for i in range(len(poly)):
        new_r0 = poly[i] - S * r0 - P * r1
        r1 = r0
        r0 = new_r0
    out = np.empty(2, dtype=np.float64)
    out[0], out[1] = r1, r0
    return out


@njit(cache=True)
def poly_mod_quad_eft(poly, S, P):
    r0, e0 = 0.0, 0.0
    r1, e1 = 0.0, 0.0
    for i in range(len(poly)):
        coeff = poly[i]
        p_s, err_ps = _two_prod_scalar(-S, r0)
        p_p, err_pp = _two_prod_scalar(-P, r1)
        s1, err_s1 = _two_sum_scalar(coeff, p_s)
        new_r0, err_s2 = _two_sum_scalar(s1, p_p)
        new_e0 = err_s1 + err_s2 + err_ps + err_pp - S * e0 - P * e1
        new_r0, new_e0 = _two_sum_scalar(new_r0, new_e0)
        r1, e1 = r0, e0
        r0, e0 = new_r0, new_e0
    out = np.empty(2, dtype=np.float64)
    out[0], out[1] = r1 + e1, r0 + e0
    return out


def poly_mul_all_direct(blocks):
    res = np.array([1.0])
    for S, P in blocks:
        res = np.convolve(res, [1.0, S, P])
    return res


def poly_div_quad_exact(poly, S, P):
    n = len(poly) - 1
    q = np.zeros(n - 1)
    rem = poly.copy()
    for i in range(n - 1):
        c = rem[i]
        q[i] = c
        rem[i + 1] -= S * c
        rem[i + 2] -= P * c
    return q


def poly_mul_fft(p1, p2):
    len1, len2 = len(p1), len(p2)
    n_out = len1 + len2 - 1
    if n_out < 64:
        return np.convolve(p1, p2)
    n_fft = 1 << (n_out - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(p1, n=n_fft) * np.fft.rfft(p2, n=n_fft), n=n_fft)[:n_out]


def compute_all_Qj_fast(blocks, need_quotients=True):
    levels = [[np.array([1.0, S, P]) for S, P in blocks]]
    while len(levels[-1]) > 1:
        curr = levels[-1]
        levels.append([
            poly_mul_fft(curr[i], curr[i + 1]) if i + 1 < len(curr) else curr[i]
            for i in range(0, len(curr), 2)
        ])
    P_prod = levels[-1][0]
    if not need_quotients:
        return P_prod, None
    ext = [np.array([1.0])]
    for lvl_idx in range(len(levels) - 2, -1, -1):
        curr = levels[lvl_idx]
        nxt_ext = []
        for i, p_ext in enumerate(ext):
            if 2 * i + 1 < len(curr):
                nxt_ext.append(poly_mul_fft(p_ext, curr[2 * i + 1]))
                nxt_ext.append(poly_mul_fft(p_ext, curr[2 * i]))
            else:
                nxt_ext.append(p_ext)
        ext = nxt_ext
    return P_prod, ext


def compute_all_Qj_direct(blocks):
    m = len(blocks)
    polys = [np.array([1.0, S, P]) for S, P in blocks]
    pref = [np.array([1.0])]
    for j in range(m - 1):
        pref.append(np.convolve(pref[-1], polys[j]))
    suff = [np.array([1.0])] * m
    for j in range(m - 2, -1, -1):
        suff[j] = np.convolve(suff[j + 1], polys[j + 1])
    all_Qj = [np.convolve(pref[j], suff[j]) for j in range(m)]
    P_prod = np.convolve(pref[-1], polys[-1])
    return P_prod, all_Qj


def compute_optimal_scale(P_unitaire):
    n = len(P_unitaire) - 1
    ratios = [abs(P_unitaire[k]) ** (1.0 / k) for k in range(1, n + 1) if abs(P_unitaire[k]) > 1e-30]
    if not ratios:
        return 1.0
    return float(np.clip(np.exp(np.mean(np.log(ratios))), 1e-8, 1e8))


def newton_polygon_initial_blocks(P_unitaire):
    n = len(P_unitaire) - 1
    m = n // 2
    pts = []
    for k in range(n + 1):
        val = abs(P_unitaire[k])
        if val > 1e-300:
            pts.append((k, np.log(val)))
        elif k == 0 or k == n:
            pts.append((k, -700.0))
    hull = []
    for p in pts:
        while len(hull) >= 2:
            x1, y1 = hull[-2]
            x2, y2 = hull[-1]
            x3, y3 = p
            if (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1) >= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    radii = []
    for i in range(len(hull) - 1):
        k1, y1 = hull[i]
        k2, y2 = hull[i + 1]
        count = k2 - k1
        r_seg = np.exp((y2 - y1) / count)
        radii.extend([r_seg] * count)
    j_idx = np.arange(m, dtype=float)
    r_avg = np.sqrt(np.array(radii[0::2]) * np.array(radii[1::2]))
    r_j = r_avg * (1.0 + 0.08 * np.cos(2.0 * np.pi * j_idx / m))
    theta_j = np.pi * (j_idx + 0.5) / m + 0.13 / m
    blocks = np.empty((m, 2), dtype=float)
    blocks[:, 0] = -2.0 * r_j * np.cos(theta_j)
    blocks[:, 1] = r_j ** 2
    return blocks


def repulsion_grad_hess_pos_vec(blocks, eps_r):
    m = len(blocks)
    if m <= 1:
        return np.zeros((m, 2)), np.zeros((m, 2, 2))
    diff = blocks[:, None, :] - blocks[None, :, :]
    dist_sq = np.sum(diff ** 2, axis=-1) + eps_r
    np.fill_diagonal(dist_sq, np.inf)
    inv_d2 = 1.0 / (dist_sq ** 2)
    inv_d3 = 1.0 / (dist_sq ** 3)
    grad = -2.0 * np.sum(diff * inv_d2[:, :, None], axis=1)
    dx, dy = diff[:, :, 0], diff[:, :, 1]
    H00 = np.sum(-2.0 * inv_d2 + 8.0 * (dx ** 2) * inv_d3, axis=1)
    H01 = np.sum(8.0 * dx * dy * inv_d3, axis=1)
    H11 = np.sum(-2.0 * inv_d2 + 8.0 * (dy ** 2) * inv_d3, axis=1)

    tr = H00 + H11
    disc = np.sqrt(np.maximum(0.0, (H00 - H11) ** 2 + 4.0 * (H01 ** 2)))
    l1 = np.maximum(0.0, 0.5 * (tr + disc))
    l2 = np.maximum(0.0, 0.5 * (tr - disc))

    H_pos = np.zeros((m, 2, 2))
    mask_iso = disc < 1e-30
    H_pos[mask_iso, 0, 0] = l1[mask_iso]
    H_pos[mask_iso, 1, 1] = l1[mask_iso]
    idx = ~mask_iso
    if np.any(idx):
        l2_raw = 0.5 * (tr[idx] - disc[idx])
        inv_span = 1.0 / disc[idx]
        p00 = (H00[idx] - l2_raw) * inv_span
        p01 = H01[idx] * inv_span
        p11 = (H11[idx] - l2_raw) * inv_span
        w_diff = l1[idx] - l2[idx]
        H_pos[idx, 0, 0] = l2[idx] + w_diff * p00
        H_pos[idx, 0, 1] = w_diff * p01
        H_pos[idx, 1, 0] = w_diff * p01
        H_pos[idx, 1, 1] = l2[idx] + w_diff * p11
    return grad, H_pos


def _solve_all_blocks_vec(blocks, E, all_Qj, alpha, eps_r, mu_t, rel_err):
    m = len(blocks)
    mod_fn = poly_mod_quad_eft if rel_err <= 1e-8 else poly_mod_quad_fast
    R = np.empty((m, 2))
    J = np.empty((m, 2, 2))
    for j in range(m):
        Sj, Pj = blocks[j, 0], blocks[j, 1]
        Qj = all_Qj[j]
        R[j] = mod_fn(E, Sj, Pj)
        J[j, :, 0] = mod_fn(np.append(Qj, 0.0), Sj, Pj)
        J[j, :, 1] = mod_fn(Qj, Sj, Pj)

    det_J = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
    gamma = (alpha / (1e-4 + np.abs(det_J))) * np.tanh(rel_err ** 2)
    g_phi, H_pos = repulsion_grad_hess_pos_vec(blocks, eps_r)

    JtJ = np.einsum("mki,mkj->mij", J, J)
    A00 = JtJ[:, 0, 0] + gamma * H_pos[:, 0, 0] + mu_t
    A01 = JtJ[:, 0, 1] + gamma * H_pos[:, 0, 1]
    A11 = JtJ[:, 1, 1] + gamma * H_pos[:, 1, 1] + mu_t

    rhs0 = -(J[:, 0, 0] * R[:, 0] + J[:, 1, 0] * R[:, 1]) - gamma * g_phi[:, 0]
    rhs1 = -(J[:, 0, 1] * R[:, 0] + J[:, 1, 1] * R[:, 1]) - gamma * g_phi[:, 1]

    det_A = A00 * A11 - A01 * A01
    deltas = np.empty((m, 2))
    deltas[:, 0] = (rhs0 * A11 - rhs1 * A01) / det_A
    deltas[:, 1] = (A00 * rhs1 - A01 * rhs0) / det_A
    return deltas


def mbc_annealing_v7(P_coeffs, max_iter=1500, tol=1e-13, fft_threshold=64, enable_deflation=True):
    P_orig = np.asarray(P_coeffs, dtype=float)
    P_orig = P_orig / P_orig[0]
    is_odd = ((len(P_orig) - 1) % 2 != 0)
    if is_odd:
        P_orig = np.append(P_orig, 0.0)
    n = len(P_orig) - 1
    rho = compute_optimal_scale(P_orig)
    P_curr = np.array([P_orig[k] / (rho ** k) for k in range(n + 1)])
    active = newton_polygon_initial_blocks(P_curr)
    locked = []
    use_fft = (n >= fft_threshold)
    fft_floor = 5e-15 * max(1.0, np.log2(max(n, 2))) if use_fft else 1e-15
    eff_tol = max(tol, fft_floor)

    for t in range(max_iter):
        m_act = len(active)
        if m_act == 0:
            break
        norm_P = np.linalg.norm(P_curr)
        P_prod, all_Qj = compute_all_Qj_fast(active, True) if use_fft else compute_all_Qj_direct(active)
        E, E_err = _two_sum_vec(P_curr, -P_prod)
        E = E + E_err
        norm_E = np.linalg.norm(E)
        rel_err = norm_E / norm_P
        if rel_err < eff_tol:
            break

        alpha = 1.0 / m_act
        eps_r = min(1e-2, 0.1 * rel_err) + 1e-9
        mu_t = min(1e-1, 0.1 * (rel_err ** 2)) + 1e-15
        deltas = _solve_all_blocks_vec(active, E, all_Qj, alpha, eps_r, mu_t, rel_err)

        step = 1.0
        accepted = False
        for _ in range(8):
            cand = active + step * deltas
            cand_prod = compute_all_Qj_fast(cand, False)[0] if use_fft else poly_mul_all_direct(cand)
            if np.linalg.norm(P_curr - cand_prod) < norm_E:
                accepted = True
                break
            step *= 0.5
        if not accepted and rel_err < 1e-12:
            break
        active += step * deltas

        if enable_deflation and rel_err < 1e-5 and m_act > 1:
            keep = []
            for j in range(m_act):
                Sj, Pj = active[j]
                r_loc = np.linalg.norm(poly_mod_quad_eft(P_curr, Sj, Pj)) / norm_P
                d_min = min(np.linalg.norm(active[j] - active[k]) for k in range(m_act) if k != j)
                if r_loc < 1e-14 and d_min > 1e-2 and len(P_curr) - 1 >= 4:
                    locked.append(active[j].copy())
