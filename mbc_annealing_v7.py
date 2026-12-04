import numpy as np

_SPLIT = 134217729.0


def _two_sum_scalar(a, b):
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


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


def poly_mod_quad_fast(poly, S, P):
    r0, r1 = 0.0, 0.0
    for c in poly:
        new_r0 = c - S * r0 - P * r1
        r1, r0 = r0, new_r0
    return np.array([r1, r0])


def poly_mod_quad_eft(poly, S, P):
    r0, e0, r1, e1 = 0.0, 0.0, 0.0, 0.0
    for c in poly:
        p_s, err_ps = _two_prod_scalar(-S, r0)
        p_p, err_pp = _two_prod_scalar(-P, r1)
        s1, err_s1 = _two_sum_scalar(c, p_s)
        new_r0, err_s2 = _two_sum_scalar(s1, p_p)
        new_e0 = err_s1 + err_s2 + err_ps + err_pp - S * e0 - P * e1
        new_r0, new_e0 = _two_sum_scalar(new_r0, new_e0)
        r1, e1, r0, e0 = r0, e0, new_r0, new_e0
    return np.array([r1 + e1, r0 + e0])


def poly_mul_all_direct(blocks):
    res = np.array([1.0])
    for S, P in blocks:
        res = np.convolve(res, [1.0, S, P])
    return res


def poly_mul_fft(p1, p2):
    n_out = len(p1) + len(p2) - 1
    if n_out < 64:
        return np.convolve(p1, p2)
    n_fft = 1 << (n_out - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(p1, n=n_fft) * np.fft.rfft(p2, n=n_fft), n=n_fft)[:n_out]


def compute_all_Qj(blocks, use_fft):
    if not use_fft:
        m = len(blocks)
        polys = [np.array([1.0, S, P]) for S, P in blocks]
        pref = [np.array([1.0])]
        for j in range(m - 1):
            pref.append(np.convolve(pref[-1], polys[j]))
        suff = [np.array([1.0])] * m
        for j in range(m - 2, -1, -1):
            suff[j] = np.convolve(suff[j + 1], polys[j + 1])
        return np.convolve(pref[-1], polys[-1]), [np.convolve(pref[j], suff[j]) for j in range(m)]

    levels = [[np.array([1.0, S, P]) for S, P in blocks]]
    while len(levels[-1]) > 1:
        curr = levels[-1]
        levels.append([
            poly_mul_fft(curr[i], curr[i + 1]) if i + 1 < len(curr) else curr[i]
            for i in range(0, len(curr), 2)
        ])
    ext = [np.array([1.0])]
    for lvl_idx in range(len(levels) - 2, -1, -1):
        curr = levels[lvl_idx]
        nxt = []
        for i, p_ext in enumerate(ext):
            if 2 * i + 1 < len(curr):
                nxt.append(poly_mul_fft(p_ext, curr[2 * i + 1]))
                nxt.append(poly_mul_fft(p_ext, curr[2 * i]))
            else:
                nxt.append(p_ext)
        ext = nxt
    return levels[-1][0], ext


def compute_optimal_scale(P_unit):
    n = len(P_unit) - 1
    ratios = [abs(P_unit[k]) ** (1.0 / k) for k in range(1, n + 1) if abs(P_unit[k]) > 1e-30]
    return float(np.clip(np.exp(np.mean(np.log(ratios))), 1e-8, 1e8)) if ratios else 1.0


def newton_polygon_initial_blocks(P_unit):
    n = len(P_unit) - 1
    m = n // 2
    pts = [(k, np.log(abs(P_unit[k]))) if abs(P_unit[k]) > 1e-300 else (k, -700.0)
           for k in range(n + 1) if abs(P_unit[k]) > 1e-300 or k in (0, n)]
    hull = []
    for p in pts:
        while len(hull) >= 2 and (hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1]) - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0]) >= 0:
            hull.pop()
        hull.append(p)
    radii = []
    for i in range(len(hull) - 1):
        cnt = hull[i + 1][0] - hull[i][0]
        radii.extend([np.exp((hull[i + 1][1] - hull[i][1]) / cnt)] * cnt)
    j = np.arange(m, dtype=float)
    r_j = np.sqrt(np.array(radii[0::2]) * np.array(radii[1::2])) * (1.0 + 0.08 * np.cos(2.0 * np.pi * j / m))
    th = np.pi * (j + 0.5) / m + 0.13 / m
    return np.column_stack([-2.0 * r_j * np.cos(th), r_j ** 2])


def _repulsion_vec(blocks, eps_r):
    m = len(blocks)
    if m <= 1:
        return np.zeros((m, 2)), np.zeros((m, 2, 2))
    diff = blocks[:, None, :] - blocks[None, :, :]
    d2 = np.sum(diff ** 2, axis=-1) + eps_r
    np.fill_diagonal(d2, np.inf)
    inv2, inv3 = 1.0 / (d2 ** 2), 1.0 / (d2 ** 3)
    grad = -2.0 * np.sum(diff * inv2[:, :, None], axis=1)
    dx, dy = diff[:, :, 0], diff[:, :, 1]
    H00 = np.sum(-2.0 * inv2 + 8.0 * (dx ** 2) * inv3, axis=1)
    H01 = np.sum(8.0 * dx * dy * inv3, axis=1)
    H11 = np.sum(-2.0 * inv2 + 8.0 * (dy ** 2) * inv3, axis=1)
    tr = H00 + H11
    disc = np.sqrt(np.maximum(0.0, (H00 - H11) ** 2 + 4.0 * (H01 ** 2)))
    l1, l2 = np.maximum(0.0, 0.5 * (tr + disc)), np.maximum(0.0, 0.5 * (tr - disc))
    H_pos = np.zeros((m, 2, 2))
    iso = disc < 1e-30
    H_pos[iso, 0, 0] = H_pos[iso, 1, 1] = l1[iso]
    idx = ~iso
    if np.any(idx):
        l2_r = 0.5 * (tr[idx] - disc[idx])
        inv_s = 1.0 / disc[idx]
        w_d = l1[idx] - l2[idx]
        H_pos[idx, 0, 0] = l2[idx] + w_d * (H00[idx] - l2_r) * inv_s
        H_pos[idx, 0, 1] = H_pos[idx, 1, 0] = w_d * H01[idx] * inv_s
        H_pos[idx, 1, 1] = l2[idx] + w_d * (H11[idx] - l2_r) * inv_s
    return grad, H_pos


def mbc_annealing_v7(P_coeffs, max_iter=1500, tol=1e-13, fft_threshold=64):
    P_orig = np.asarray(P_coeffs, dtype=float)
    P_orig = P_orig / P_orig[0]
    is_odd = ((len(P_orig) - 1) % 2 != 0)
    if is_odd:
        P_orig = np.append(P_orig, 0.0)
    n = len(P_orig) - 1
    rho = compute_optimal_scale(P_orig)
    P_curr = np.array([P_orig[k] / (rho ** k) for k in range(n + 1)])
    blocks = newton_polygon_initial_blocks(P_curr)
    m = len(blocks)
    use_fft = (n >= fft_threshold)
    eff_tol = max(tol, 5e-15 * max(1.0, np.log2(max(n, 2))) if use_fft else 1e-15)
    norm_P = np.linalg.norm(P_curr)

    for t in range(max_iter):
        P_prod, all_Qj = compute_all_Qj(blocks, use_fft)
        E, E_err = _two_sum_vec(P_curr, -P_prod)
        E = E + E_err
        norm_E = np.linalg.norm(E)
        rel_err = norm_E / norm_P
        if rel_err < eff_tol:
            break

        mod_fn = poly_mod_quad_eft if rel_err <= 1e-8 else poly_mod_quad_fast
        R = np.empty((m, 2))
        J = np.empty((m, 2, 2))
        for j in range(m):
            Sj, Pj = blocks[j]
            R[j] = mod_fn(E, Sj, Pj)
            J[j, :, 0] = mod_fn(np.append(all_Qj[j], 0.0), Sj, Pj)
            J[j, :, 1] = mod_fn(all_Qj[j], Sj, Pj)

        det_J = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        gamma = ((1.0 / m) / (1e-4 + np.abs(det_J))) * np.tanh(rel_err ** 2)
        eps_r = min(1e-2, 0.1 * rel_err) + 1e-9
        mu_t = min(1e-1, 0.1 * (rel_err ** 2)) + 1e-15
        g_phi, H_pos = _repulsion_vec(blocks, eps_r)

        JtJ = np.einsum("mki,mkj->mij", J, J)
        A00 = JtJ[:, 0, 0] + gamma * H_pos[:, 0, 0] + mu_t
        A01 = JtJ[:, 0, 1] + gamma * H_pos[:, 0, 1]
        A11 = JtJ[:, 1, 1] + gamma * H_pos[:, 1, 1] + mu_t
        rhs0 = -(J[:, 0, 0] * R[:, 0] + J[:, 1, 0] * R[:, 1]) - gamma * g_phi[:, 0]
        rhs1 = -(J[:, 0, 1] * R[:, 0] + J[:, 1, 1] * R[:, 1]) - gamma * g_phi[:, 1]
        det_A = A00 * A11 - A01 * A01
        deltas = np.column_stack([(rhs0 * A11 - rhs1 * A01) / det_A, (A00 * rhs1 - A01 * rhs0) / det_A])

        step = 1.0
        for _ in range(8):
            cand = blocks + step * deltas
            cand_p = compute_all_Qj(cand, use_fft)[0] if use_fft else poly_mul_all_direct(cand)
            if np.linalg.norm(P_curr - cand_p) < norm_E:
                break
            step *= 0.5
        blocks += step * deltas

    blocks[:, 0] *= rho
    blocks[:, 1] *= rho ** 2
    back_err = np.linalg.norm(P_orig - poly_mul_all_direct(blocks)) / np.linalg.norm(P_orig)
    return blocks, back_err, t + 1, is_odd
