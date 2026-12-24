#include "cbf_shield.h"

#include <math.h>

static double clamp_d(double val, double lo, double hi) {
    if (val < lo) {
        return lo;
    }
    if (val > hi) {
        return hi;
    }
    return val;
}

CbfRobotParams cbf_default_robot_params(void) {
    CbfRobotParams p;
    p.radius = 0.25;
    p.lookahead = 0.20;
    p.safety_margin = 0.14;
    p.v_min = -0.60;
    p.v_max = 1.50;
    p.omega_max = 2.60;
    p.dt = 0.02;
    return p;
}

CbfFilterParams cbf_default_filter_params(void) {
    CbfFilterParams p;
    p.alpha_obs = 2.2;
    p.alpha_wall = 2.0;
    p.w_v = 1.0;
    p.w_omega = 0.25;
    p.p_slack = 5000.0;
    p.swirl_gain = 1.35;
    p.swirl_h_thresh = 0.45;
    p.use_time_varying = 1;
    p.max_iter = 40;
    return p;
}

static int solve_spd_small(const double S[3][3], const double r[3], int k, double x[3]) {
    if (k == 1) {
        if (fabs(S[0][0]) < 1e-15) {
            return 0;
        }
        x[0] = r[0] / S[0][0];
        return 1;
    }
    if (k == 2) {
        double det = S[0][0] * S[1][1] - S[0][1] * S[1][0];
        if (fabs(det) < 1e-15) {
            return 0;
        }
        double inv_det = 1.0 / det;
        x[0] = (S[1][1] * r[0] - S[0][1] * r[1]) * inv_det;
        x[1] = (-S[1][0] * r[0] + S[0][0] * r[1]) * inv_det;
        return 1;
    }
    if (k == 3) {
        double M[3][4];
        for (int i = 0; i < 3; ++i) {
            M[i][0] = S[i][0];
            M[i][1] = S[i][1];
            M[i][2] = S[i][2];
            M[i][3] = r[i];
        }
        for (int col = 0; col < 3; ++col) {
            int piv = col;
            double max_val = fabs(M[col][col]);
            for (int row = col + 1; row < 3; ++row) {
                double val = fabs(M[row][col]);
                if (val > max_val) {
                    max_val = val;
                    piv = row;
                }
            }
            if (max_val < 1e-14) {
                return 0;
            }
            if (piv != col) {
                for (int c = 0; c < 4; ++c) {
                    double tmp = M[col][c];
                    M[col][c] = M[piv][c];
                    M[piv][c] = tmp;
                }
            }
            double diag = M[col][col];
            for (int row = col + 1; row < 3; ++row) {
                double factor = M[row][col] / diag;
                for (int c = col; c < 4; ++c) {
                    M[row][c] -= factor * M[col][c];
                }
            }
        }
        for (int row = 2; row >= 0; --row) {
            double acc = M[row][3];
            for (int c = row + 1; c < 3; ++c) {
                acc -= M[row][c] * x[c];
            }
            x[row] = acc / M[row][row];
        }
        return 1;
    }
    return 0;
}

static void solve_qp_3d(
    const double H_diag[3],
    const double z_nom[3],
    const double A[CBF_MAX_CONSTRAINTS][3],
    const double b[CBF_MAX_CONSTRAINTS],
    int m,
    const double z_init[3],
    int max_iter,
    double z_out[3],
    int32_t *iters_out,
    int32_t *active_out
) {
    double H_inv[3] = {1.0 / H_diag[0], 1.0 / H_diag[1], 1.0 / H_diag[2]};

    /* Fast path: check if z_nom is already feasible */
    double max_viol = -1e30;
    for (int i = 0; i < m; ++i) {
        double viol = A[i][0] * z_nom[0] + A[i][1] * z_nom[1] + A[i][2] * z_nom[2] - b[i];
        if (viol > max_viol) {
            max_viol = viol;
        }
    }
    if (m == 0 || max_viol <= 1e-12) {
        z_out[0] = z_nom[0];
        z_out[1] = z_nom[1];
        z_out[2] = z_nom[2];
        *iters_out = 0;
        *active_out = 0;
        return;
    }

    double z[3] = {z_init[0], z_init[1], z_init[2]};
    int W[3] = {0, 0, 0};
    int k = 0;
    int it_used = 0;

    for (int it = 1; it <= max_iter; ++it) {
        it_used = it;
        double g[3] = {
            H_diag[0] * (z[0] - z_nom[0]),
            H_diag[1] * (z[1] - z_nom[1]),
            H_diag[2] * (z[2] - z_nom[2])
        };

        double p[3] = {0.0, 0.0, 0.0};
        double lam[3] = {0.0, 0.0, 0.0};

        if (k == 0) {
            p[0] = -H_inv[0] * g[0];
            p[1] = -H_inv[1] * g[1];
            p[2] = -H_inv[2] * g[2];
        } else {
            double S[3][3] = {{0.0}};
            double rhs[3] = {0.0, 0.0, 0.0};
            for (int r = 0; r < k; ++r) {
                int wr = W[r];
                double ah0 = A[wr][0] * H_inv[0];
                double ah1 = A[wr][1] * H_inv[1];
                double ah2 = A[wr][2] * H_inv[2];
                rhs[r] = -(ah0 * g[0] + ah1 * g[1] + ah2 * g[2]);
                for (int c = 0; c < k; ++c) {
                    int wc = W[c];
                    S[r][c] = ah0 * A[wc][0] + ah1 * A[wc][1] + ah2 * A[wc][2];
                }
            }
            if (!solve_spd_small(S, rhs, k, lam)) {
                k -= 1;
                continue;
            }
            double at_lam[3] = {0.0, 0.0, 0.0};
            for (int r = 0; r < k; ++r) {
                int wr = W[r];
                at_lam[0] += A[wr][0] * lam[r];
                at_lam[1] += A[wr][1] * lam[r];
                at_lam[2] += A[wr][2] * lam[r];
            }
            p[0] = -H_inv[0] * (g[0] + at_lam[0]);
            p[1] = -H_inv[1] * (g[1] + at_lam[1]);
            p[2] = -H_inv[2] * (g[2] + at_lam[2]);
        }

        double p_norm = fabs(p[0]);
        if (fabs(p[1]) > p_norm) {
            p_norm = fabs(p[1]);
        }
        if (fabs(p[2]) > p_norm) {
            p_norm = fabs(p[2]);
        }

        if (p_norm <= 1e-11) {
            if (k == 0) {
                break;
            }
            int min_idx = 0;
            for (int r = 1; r < k; ++r) {
                if (lam[r] < lam[min_idx]) {
                    min_idx = r;
                }
            }
            if (lam[min_idx] >= -1e-11) {
                break;
            }
            for (int r = min_idx; r < k - 1; ++r) {
                W[r] = W[r + 1];
            }
            k -= 1;
        } else {
            double alpha_step = 1.0;
            int block_idx = -1;
            for (int i = 0; i < m; ++i) {
                int in_w = 0;
                for (int r = 0; r < k; ++r) {
                    if (W[r] == i) {
                        in_w = 1;
                        break;
                    }
                }
                if (in_w) {
                    continue;
                }
                double ap = A[i][0] * p[0] + A[i][1] * p[1] + A[i][2] * p[2];
                if (ap > 1e-12) {
                    double slack_i = b[i] - (A[i][0] * z[0] + A[i][1] * z[1] + A[i][2] * z[2]);
                    if (slack_i < 0.0) {
                        slack_i = 0.0;
                    }
                    double ratio = slack_i / ap;
                    if (ratio < alpha_step - 1e-14) {
                        alpha_step = ratio;
                        block_idx = i;
                    }
                }
            }
            z[0] += alpha_step * p[0];
            z[1] += alpha_step * p[1];
            z[2] += alpha_step * p[2];
            if (block_idx >= 0 && k < 3) {
                W[k] = block_idx;
                k += 1;
            }
        }
    }

    z_out[0] = z[0];
    z_out[1] = z[1];
    z_out[2] = z[2];
    *iters_out = (int32_t)it_used;
    *active_out = (int32_t)k;
}

int cbf_safety_filter(
    const double state[3],
    const double u_nom[2],
    const CbfObstacle *obstacles,
    size_t n_obstacles,
    const CbfWorkspaceBounds *bounds,
    const CbfRobotParams *robot,
    const CbfFilterParams *cbf,
    CbfWorkspace *ws,
    CbfFilterOutput *out
) {
    if (!state || !u_nom || !bounds || !robot || !cbf || !ws || !out) {
        return -1;
    }
    if (n_obstacles > CBF_MAX_OBSTACLES) {
        return -2;
    }

    const double px = state[0];
    const double py = state[1];
    const double theta = state[2];
    const double c_th = cos(theta);
    const double s_th = sin(theta);
    const double l = robot->lookahead;
    const double pLx = px + l * c_th;
    const double pLy = py + l * s_th;
    const double r_eff = robot->radius + robot->lookahead + robot->safety_margin;

    /* J(theta) = [[c_th, -l*s_th], [s_th, l*c_th]] */
    const double J00 = c_th;
    const double J01 = -l * s_th;
    const double J10 = s_th;
    const double J11 = l * c_th;

    const int m = 9 + (int)n_obstacles;
    for (int i = 0; i < m; ++i) {
        ws->A[i][0] = 0.0;
        ws->A[i][1] = 0.0;
        ws->A[i][2] = 0.0;
        ws->b[i] = 0.0;
    }

    /* 0..3: actuator box bounds */
    ws->A[0][0] = 1.0;  ws->b[0] = robot->v_max;
    ws->A[1][0] = -1.0; ws->b[1] = -robot->v_min;
    ws->A[2][1] = 1.0;  ws->b[2] = robot->omega_max;
    ws->A[3][1] = -1.0; ws->b[3] = robot->omega_max;
    /* 4: delta >= 0 */
    ws->A[4][2] = -1.0; ws->b[4] = 0.0;

    /* 5..8: workspace geofence wall CBFs */
    const double wall_h[4] = {
        pLx - (bounds->x_min + r_eff),
        (bounds->x_max - r_eff) - pLx,
        pLy - (bounds->y_min + r_eff),
        (bounds->y_max - r_eff) - pLy
    };
    const double wall_nx[4] = {1.0, -1.0, 0.0, 0.0};
    const double wall_ny[4] = {0.0, 0.0, 1.0, -1.0};

    double h_wall_min = 1e30;
    for (int w = 0; w < 4; ++w) {
        if (wall_h[w] < h_wall_min) {
            h_wall_min = wall_h[w];
        }
        double lg0 = wall_nx[w] * J00 + wall_ny[w] * J10;
        double lg1 = wall_nx[w] * J01 + wall_ny[w] * J11;
        ws->A[5 + w][0] = -lg0;
        ws->A[5 + w][1] = -lg1;
        ws->A[5 + w][2] = -1.0;
        ws->b[5 + w] = cbf->alpha_wall * wall_h[w];
    }

    /* 9..: circular obstacle CBFs */
    double h_obs_min = 1e30;
    for (size_t i = 0; i < n_obstacles; ++i) {
        const CbfObstacle *obs = &obstacles[i];
        double dx = pLx - obs->x;
        double dy = pLy - obs->y;
        double d_safe = r_eff + obs->radius;
        double h_i = (dx * dx + dy * dy) - (d_safe * d_safe);
        if (h_i < h_obs_min) {
            h_obs_min = h_i;
        }
        double lg0 = 2.0 * (dx * J00 + dy * J10);
        double lg1 = 2.0 * (dx * J01 + dy * J11);
        double dh_dt = cbf->use_time_varying ? (-2.0 * (dx * obs->vx + dy * obs->vy)) : 0.0;
        int row = 9 + (int)i;
        ws->A[row][0] = -lg0;
        ws->A[row][1] = -lg1;
        ws->A[row][2] = -1.0;
        ws->b[row] = cbf->alpha_obs * h_i + dh_dt;
    }

    const double v_nom = u_nom[0];
    const double w_nom = u_nom[1];

    /* Smooth tangential deadlock-breaking yaw bias (objective only, never relaxes CBFs) */
    double w_ref = w_nom;
    if (cbf->swirl_gain > 0.0 && n_obstacles > 0) {
        double best_h = cbf->swirl_h_thresh;
        int best_idx = -1;
        for (size_t i = 0; i < n_obstacles; ++i) {
            const CbfObstacle *obs = &obstacles[i];
            double dx = pLx - obs->x;
            double dy = pLy - obs->y;
            double d_safe = r_eff + obs->radius;
            double h_i = (dx * dx + dy * dy) - (d_safe * d_safe);
            if (h_i < best_h) {
                int row = 9 + (int)i;
                if ((ws->A[row][0] * v_nom + ws->A[row][1] * w_nom) > (ws->b[row] - 0.20)) {
                    best_h = h_i;
                    best_idx = (int)i;
                }
            }
        }
        if (best_idx >= 0) {
            double rel_x = obstacles[best_idx].x - pLx;
            double rel_y = obstacles[best_idx].y - pLy;
            double cross = c_th * rel_y - s_th * rel_x;
            double turn_dir = (cross >= -0.06) ? -1.0 : 1.0;
            double weight = clamp_d(1.0 - best_h / cbf->swirl_h_thresh, 0.0, 1.0);
            w_ref = clamp_d(w_nom + turn_dir * cbf->swirl_gain * weight, -robot->omega_max, robot->omega_max);
        }
    }

    double z_nom[3] = {v_nom, w_ref, 0.0};
    double H_diag[3] = {cbf->w_v, cbf->w_omega, 2.0 * cbf->p_slack};

    double v0 = clamp_d(v_nom, robot->v_min, robot->v_max);
    double w0 = clamp_d(w_ref, -robot->omega_max, robot->omega_max);
    double delta0 = 0.0;
    for (int i = 5; i < m; ++i) {
        double viol = ws->A[i][0] * v0 + ws->A[i][1] * w0 - ws->b[i];
        if (viol > delta0) {
            delta0 = viol;
        }
    }
    double z_init[3] = {v0, w0, delta0};
    double z_opt[3] = {0.0, 0.0, 0.0};
    int32_t iters = 0;
    int32_t active_count = 0;

    solve_qp_3d(H_diag, z_nom, ws->A, ws->b, m, z_init, cbf->max_iter, z_opt, &iters, &active_count);

    double v_safe = clamp_d(z_opt[0], robot->v_min, robot->v_max);
    double w_safe = clamp_d(z_opt[1], -robot->omega_max, robot->omega_max);
    double slack = (z_opt[2] > 0.0) ? z_opt[2] : 0.0;
    double dev = hypot(v_safe - v_nom, w_safe - w_nom);

    out->v_safe = v_safe;
    out->omega_safe = w_safe;
    out->slack = slack;
    out->h_obs_min = h_obs_min;
    out->h_wall_min = h_wall_min;
    out->h_min = (h_obs_min < h_wall_min) ? h_obs_min : h_wall_min;
    out->intervened = (dev > 1e-3) ? 1 : 0;
    out->iterations = iters;
    out->active_count = active_count;
    return 0;
}
