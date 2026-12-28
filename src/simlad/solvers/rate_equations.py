"""Numba-compiled deterministic (ODE) and stochastic (SDE) rate equation solvers."""

from __future__ import annotations

import math

import numba as nb
import numpy as np


@nb.njit(fastmath=True)
def _regularize_power(p_val: float, q_floor_sq: float) -> float:
    """Smoothly clamp optical power variable to remain strictly positive."""
    return 0.5 * (p_val + math.sqrt(p_val * p_val + q_floor_sq))


@nb.njit(fastmath=True)
def _compute_drift(
    t: float,
    p_val: float,
    phi: float,
    n_val: float,
    d_ta: float,
    d_tj: float,
    pump_c_per_ns: float,
    p_m: float,
    phi_m: float,
    # Laser & physical parameters
    e_charge: float,
    tau_ph: float,
    tau_e: float,
    gamma_p: float,
    alpha: float,
    c_sp: float,
    lambda_nm: float,
    eta_in: float,
    tau_theta: float,
    r_theta: float,
    r_load: float,
    kappa_nu: float,
    tc_th: float,
    tc_tr: float,
    n_th: float,
    n_0: float,
    i_th_ma: float,
    cs_p: float,
    cs_n: float,
    k_inj: float,
    d_omega_inj: float,
    q_floor_sq: float,
    temp_on: bool,
    injection_on: bool,
) -> tuple[float, float, float, float, float]:
    """Evaluate the deterministic drift vector (dP/dt, dphi/dt, dN/dt, dDeltaTa/dt, dDeltaTJ/dt)."""
    q_p = _regularize_power(p_val, q_floor_sq)

    if temp_on:
        d_temp = d_ta + d_tj
        n0_t = n_0 * math.exp(d_temp / tc_tr)
        nth_t = n_th * math.exp(d_temp / tc_th)
        g0 = (n_val - n0_t) / (nth_t - n0_t)
    else:
        g0 = (n_val - n_0) / (n_th - n_0)

    g_tilde = g0 / math.sqrt(1.0 + 2.0e-3 * gamma_p * p_val)

    # Photon / power equation
    drift_p = (g_tilde - 1.0) * q_p / tau_ph + (c_sp * n_val / tau_e) * cs_p
    if injection_on:
        drift_p += 2.0 * k_inj * math.sqrt(q_p * p_m) * math.cos(d_omega_inj * t + phi_m - phi)

    # Optical phase equation
    drift_phi = 0.5 * alpha / tau_ph * (g0 - 1.0)
    if temp_on:
        drift_phi -= 2.0 * math.pi * kappa_nu * (d_ta + d_tj)
    if injection_on:
        drift_phi += k_inj * math.sqrt(p_m / q_p) * math.sin(d_omega_inj * t + phi_m - phi)

    # Carrier number equation
    drift_n = pump_c_per_ns / e_charge - n_val / tau_e - 2.0 * g_tilde * q_p * cs_n

    # Thermal transient equations (active-region non-radiative + Joule heating)
    if temp_on:
        pump_ma = 1.0e12 * pump_c_per_ns
        drift_ta = -d_ta / tau_theta + (
            1.0e-3
            * (r_theta / tau_theta)
            * (1.24 / (1.0e-3 * lambda_nm) * (pump_ma - i_th_ma) * (1.0 - eta_in))
        )
        drift_tj = -d_tj / (1.29 * tau_theta) + (
            1.0e-3
            * (r_theta / (1.29 * tau_theta))
            * 1.0e-3
            * r_load
            * (pump_ma * pump_ma - i_th_ma * i_th_ma)
        )
    else:
        drift_ta = 0.0
        drift_tj = 0.0

    return drift_p, drift_phi, drift_n, drift_ta, drift_tj


@nb.njit(fastmath=True, cache=True)
def solve_deterministic_rate_equations(
    t_grid: np.ndarray,
    pump_c_per_ns: np.ndarray,
    p_m_arr: np.ndarray,
    phi_m_arr: np.ndarray,
    dt: float,
    p0: float,
    phi0: float,
    n0_init: float,
    d_ta0: float,
    d_tj0: float,
    # Laser & physical constants
    e_charge: float,
    tau_ph: float,
    tau_e: float,
    gamma_p: float,
    alpha: float,
    c_sp: float,
    lambda_nm: float,
    eta_in: float,
    tau_theta: float,
    r_theta: float,
    r_load: float,
    kappa_nu: float,
    tc_th: float,
    tc_tr: float,
    n_th: float,
    n_0: float,
    i_th_ma: float,
    cs_p: float,
    cs_n: float,
    k_inj: float,
    d_omega_inj: float,
    q_floor: float,
    temp_on: bool,
    injection_on: bool,
    method_code: int,  # 1 = Explicit Euler, 2 = Classical RK4
) -> np.ndarray:
    """Integrate deterministic laser rate equations on a uniform time grid.

    Returns a 2D array of shape (n_steps + 1, 5) with columns:
    [P (mW), phi (rad), N, DeltaTa (K), DeltaTJ (K)].
    """
    n_pts = t_grid.size
    res = np.zeros((n_pts, 5), dtype=np.float64)
    res[0, 0] = p0
    res[0, 1] = phi0
    res[0, 2] = n0_init
    res[0, 3] = d_ta0
    res[0, 4] = d_tj0

    q_floor_sq = q_floor * q_floor
    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0

    for i in range(n_pts - 1):
        t = t_grid[i]
        pump = pump_c_per_ns[i]
        p_m = p_m_arr[i]
        phi_m = phi_m_arr[i]

        p_cur = res[i, 0]
        phi_cur = res[i, 1]
        n_cur = res[i, 2]
        ta_cur = res[i, 3]
        tj_cur = res[i, 4]

        k1_p, k1_phi, k1_n, k1_ta, k1_tj = _compute_drift(
            t, p_cur, phi_cur, n_cur, ta_cur, tj_cur,
            pump, p_m, phi_m,
            e_charge, tau_ph, tau_e, gamma_p, alpha, c_sp, lambda_nm,
            eta_in, tau_theta, r_theta, r_load, kappa_nu, tc_th, tc_tr,
            n_th, n_0, i_th_ma, cs_p, cs_n, k_inj, d_omega_inj,
            q_floor_sq, temp_on, injection_on,
        )

        if method_code == 1:
            # Explicit Euler (order 1)
            res[i + 1, 0] = p_cur + dt * k1_p
            res[i + 1, 1] = phi_cur + dt * k1_phi
            res[i + 1, 2] = n_cur + dt * k1_n
            res[i + 1, 3] = ta_cur + dt * k1_ta
            res[i + 1, 4] = tj_cur + dt * k1_tj
        else:
            # Classical Runge-Kutta 4th order (RK4)
            # Midpoint external signals (linear interpolation between i and i+1)
            pump_mid = 0.5 * (pump + pump_c_per_ns[i + 1])
            pm_mid = 0.5 * (p_m + p_m_arr[i + 1])
            phim_mid = 0.5 * (phi_m + phi_m_arr[i + 1])

            k2_p, k2_phi, k2_n, k2_ta, k2_tj = _compute_drift(
                t + half_dt,
                p_cur + half_dt * k1_p,
                phi_cur + half_dt * k1_phi,
                n_cur + half_dt * k1_n,
                ta_cur + half_dt * k1_ta,
                tj_cur + half_dt * k1_tj,
                pump_mid, pm_mid, phim_mid,
                e_charge, tau_ph, tau_e, gamma_p, alpha, c_sp, lambda_nm,
                eta_in, tau_theta, r_theta, r_load, kappa_nu, tc_th, tc_tr,
                n_th, n_0, i_th_ma, cs_p, cs_n, k_inj, d_omega_inj,
                q_floor_sq, temp_on, injection_on,
            )

            k3_p, k3_phi, k3_n, k3_ta, k3_tj = _compute_drift(
                t + half_dt,
                p_cur + half_dt * k2_p,
                phi_cur + half_dt * k2_phi,
                n_cur + half_dt * k2_n,
                ta_cur + half_dt * k2_ta,
                tj_cur + half_dt * k2_tj,
                pump_mid, pm_mid, phim_mid,
                e_charge, tau_ph, tau_e, gamma_p, alpha, c_sp, lambda_nm,
                eta_in, tau_theta, r_theta, r_load, kappa_nu, tc_th, tc_tr,
                n_th, n_0, i_th_ma, cs_p, cs_n, k_inj, d_omega_inj,
                q_floor_sq, temp_on, injection_on,
            )

            k4_p, k4_phi, k4_n, k4_ta, k4_tj = _compute_drift(
                t_grid[i + 1],
                p_cur + dt * k3_p,
                phi_cur + dt * k3_phi,
                n_cur + dt * k3_n,
                ta_cur + dt * k3_ta,
                tj_cur + dt * k3_tj,
                pump_c_per_ns[i + 1], p_m_arr[i + 1], phi_m_arr[i + 1],
                e_charge, tau_ph, tau_e, gamma_p, alpha, c_sp, lambda_nm,
                eta_in, tau_theta, r_theta, r_load, kappa_nu, tc_th, tc_tr,
                n_th, n_0, i_th_ma, cs_p, cs_n, k_inj, d_omega_inj,
                q_floor_sq, temp_on, injection_on,
            )

            res[i + 1, 0] = p_cur + sixth_dt * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
            res[i + 1, 1] = phi_cur + sixth_dt * (k1_phi + 2.0 * k2_phi + 2.0 * k3_phi + k4_phi)
            res[i + 1, 2] = n_cur + sixth_dt * (k1_n + 2.0 * k2_n + 2.0 * k3_n + k4_n)
            res[i + 1, 3] = ta_cur + sixth_dt * (k1_ta + 2.0 * k2_ta + 2.0 * k3_ta + k4_ta)
            res[i + 1, 4] = tj_cur + sixth_dt * (k1_tj + 2.0 * k2_tj + 2.0 * k3_tj + k4_tj)

    return res


@nb.njit(fastmath=True)
def _compute_diffusion(
    p_val: float,
    n_val: float,
    tau_e: float,
    c_sp: float,
    cs_p: float,
    q_floor_sq: float,
) -> tuple[float, float, float, float]:
    """Evaluate non-zero Langevin diffusion coefficients (B11, B22, B31, B33)."""
    q_p = _regularize_power(p_val, q_floor_sq)
    n_pos = max(n_val, 0.0)
    spont_rate = c_sp * n_pos / tau_e

    b11 = math.sqrt(max(cs_p * q_p * 2.0 * spont_rate, 0.0))
    b22 = math.sqrt(max(cs_p * spont_rate / (2.0 * q_p), 0.0))
    b31 = -math.sqrt(max(2.0 * spont_rate * q_p / cs_p, 0.0))
    b33 = math.sqrt(max(2.0 * n_pos / tau_e, 0.0))
    return b11, b22, b31, b33


@nb.njit(fastmath=True, cache=True)
def solve_stochastic_rate_equations(
    t_grid: np.ndarray,
    pump_c_per_ns: np.ndarray,
    p_m_arr: np.ndarray,
    phi_m_arr: np.ndarray,
    dw_mat: np.ndarray,
    dt: float,
    p0: float,
    phi0: float,
    n0_init: float,
    d_ta0: float,
    d_tj0: float,
    # Laser & physical constants
    e_charge: float,
    tau_ph: float,
    tau_e: float,
    gamma_p: float,
    alpha: float,
    c_sp: float,
    lambda_nm: float,
    eta_in: float,
    tau_theta: float,
    r_theta: float,
    r_load: float,
    kappa_nu: float,
    tc_th: float,
    tc_tr: float,
    n_th: float,
    n_0: float,
    i_th_ma: float,
    cs_p: float,
    cs_n: float,
    k_inj: float,
    d_omega_inj: float,
    q_floor: float,
    temp_on: bool,
    injection_on: bool,
    method_code: int,  # 1 = Euler-Maruyama, 2 = Stochastic RK (Platen Heun scheme)
) -> np.ndarray:
    """Integrate stochastic laser rate equations driven by Langevin noise.

    `dw_mat` must have shape (n_steps, 3) containing N(0, dt) Wiener increments.
    Returns a 2D array of shape (n_steps + 1, 5).
    """
    n_pts = t_grid.size
    res = np.zeros((n_pts, 5), dtype=np.float64)
    res[0, 0] = p0
    res[0, 1] = phi0
    res[0, 2] = n0_init
    res[0, 3] = d_ta0
    res[0, 4] = d_tj0

    q_floor_sq = q_floor * q_floor

    for i in range(n_pts - 1):
        t = t_grid[i]
        pump = pump_c_per_ns[i]
        p_m = p_m_arr[i]
        phi_m = phi_m_arr[i]

        dw1 = dw_mat[i, 0]
        dw2 = dw_mat[i, 1]
        dw3 = dw_mat[i, 2]

        p_cur = res[i, 0]
        phi_cur = res[i, 1]
        n_cur = res[i, 2]
        ta_cur = res[i, 3]
        tj_cur = res[i, 4]

        a1_p, a1_phi, a1_n, a1_ta, a1_tj = _compute_drift(
            t, p_cur, phi_cur, n_cur, ta_cur, tj_cur,
            pump, p_m, phi_m,
            e_charge, tau_ph, tau_e, gamma_p, alpha, c_sp, lambda_nm,
            eta_in, tau_theta, r_theta, r_load, kappa_nu, tc_th, tc_tr,
            n_th, n_0, i_th_ma, cs_p, cs_n, k_inj, d_omega_inj,
            q_floor_sq, temp_on, injection_on,
        )
        b11_1, b22_1, b31_1, b33_1 = _compute_diffusion(
            p_cur, n_cur, tau_e, c_sp, cs_p, q_floor_sq
        )

        y_pred_p = p_cur + a1_p * dt + b11_1 * dw1
        y_pred_phi = phi_cur + a1_phi * dt + b22_1 * dw2
        y_pred_n = n_cur + a1_n * dt + b31_1 * dw1 + b33_1 * dw3
        y_pred_ta = ta_cur + a1_ta * dt
        y_pred_tj = tj_cur + a1_tj * dt

        if method_code == 1:
            # Euler-Maruyama
            res[i + 1, 0] = y_pred_p
            res[i + 1, 1] = y_pred_phi
            res[i + 1, 2] = y_pred_n
            res[i + 1, 3] = y_pred_ta
            res[i + 1, 4] = y_pred_tj
        else:
            # Stochastic Runge-Kutta (Platen predictor-corrector)
            a2_p, a2_phi, a2_n, a2_ta, a2_tj = _compute_drift(
                t_grid[i + 1],
                y_pred_p, y_pred_phi, y_pred_n, y_pred_ta, y_pred_tj,
                pump_c_per_ns[i + 1], p_m_arr[i + 1], phi_m_arr[i + 1],
                e_charge, tau_ph, tau_e, gamma_p, alpha, c_sp, lambda_nm,
                eta_in, tau_theta, r_theta, r_load, kappa_nu, tc_th, tc_tr,
                n_th, n_0, i_th_ma, cs_p, cs_n, k_inj, d_omega_inj,
                q_floor_sq, temp_on, injection_on,
            )
            b11_2, b22_2, b31_2, b33_2 = _compute_diffusion(
                y_pred_p, y_pred_n, tau_e, c_sp, cs_p, q_floor_sq
            )

            res[i + 1, 0] = p_cur + 0.5 * (a1_p + a2_p) * dt + 0.5 * (b11_1 + b11_2) * dw1
            res[i + 1, 1] = phi_cur + 0.5 * (a1_phi + a2_phi) * dt + 0.5 * (b22_1 + b22_2) * dw2
            res[i + 1, 2] = (
                n_cur
                + 0.5 * (a1_n + a2_n) * dt
                + 0.5 * (b31_1 + b31_2) * dw1
                + 0.5 * (b33_1 + b33_2) * dw3
            )
            res[i + 1, 3] = ta_cur + 0.5 * (a1_ta + a2_ta) * dt
            res[i + 1, 4] = tj_cur + 0.5 * (a1_tj + a2_tj) * dt

    return res
