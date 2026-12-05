def _solve_block_step(j, blocks, E, Qj, alpha, eps_r, mu_t, rel_err):
    Sj, Pj = blocks[j]
    mod_fn = poly_mod_quad_eft if rel_err <= 1e-8 else poly_mod_quad_fast
    Rj = mod_fn(E, Sj, Pj)
    Jj = np.column_stack([mod_fn(np.append(Qj, 0.0), Sj, Pj), mod_fn(Qj, Sj, Pj)])
    # Extinction rapide de la répulsion quand rel_err -> 0 pour autoriser les racines multiples
    gamma_j = (alpha / (1e-2 + abs(np.linalg.det(Jj)))) * (rel_err ** 3) if rel_err > 1e-3 else 0.0
    if gamma_j > 0.0:
        g_phi, H_pos = repulsion_grad_hess_pos(j, blocks, eps_r)
        A_star = Jj.T @ Jj + gamma_j * H_pos + mu_t * np.eye(2)
        rhs = (Jj.T @ Rj) - gamma_j * g_phi
    else:
        A_star = Jj.T @ Jj + mu_t * np.eye(2)
        rhs = Jj.T @ Rj
    step_vec, _, _, _ = np.linalg.lstsq(A_star, rhs, rcond=1e-14)
    return step_vec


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
    P_curr = np.array([P_orig[k] / (rho ** k) for k in range(n + 1)])
    active = newton_polygon_initial_blocks(P_curr)
    locked = []
    use_fft = (n >= fft_threshold)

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
        if use_fft and rel_err < 1e-10:
            use_fft = False

        alpha = 0.25 / m_act
        eps_r = min(1e-1, 0.1 * rel_err) + 1e-4
        mu_t = min(1e-1, 1e-2 * (rel_err ** 2)) + 1e-12

        if use_fft:
            deltas = np.array([_solve_block_step(j, active, E, all_Qj[j], alpha, eps_r, mu_t, rel_err) for j in range(m_act)])
            step = 1.0
            for _ in range(12):
                cand_prod, _ = compute_all_Qj_fast(active + step * deltas)
                if np.linalg.norm(P_curr - cand_prod) < norm_E:
                    break
                step *= 0.5
            active += step * deltas
        else:
            for j in range(m_act):
                Qj = poly_mul_all_direct([active[k] for k in range(m_act) if k != j])
                delta = _solve_block_step(j, active, E, Qj, alpha, eps_r, mu_t, rel_err)
                step = 1.0
                norm_Ec = np.linalg.norm(E)
                for _ in range(12):
                    cand_p = np.convolve(Qj, [1.0, active[j, 0] + step * delta[0], active[j, 1] + step * delta[1]])
                    if np.linalg.norm(P_curr - cand_p) < norm_Ec:
                        break
                    step *= 0.5
                active[j] += step * delta
                E = P_curr - poly_mul_all_direct(active)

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
            active = np.array(keep) if len(keep) > 0 else np.empty((0, 2))

    blocks = np.vstack([locked, active]) if len(locked) > 0 else active
    blocks[:, 0] *= rho
    blocks[:, 1] *= rho ** 2
    back_err = np.linalg.norm(P_orig - poly_mul_all_direct(blocks)) / np.linalg.norm(P_orig)
    return blocks, back_err, t + 1, is_odd
