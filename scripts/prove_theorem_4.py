#!/usr/bin/env python3
"""Theorem 4: Hybrid dielectric-plasmonic cavity-antenna theory, quenching suppression,
exact 3-body (dielectric mode a, plasmon mode b, single emitter sigma) weak-drive
Lindblad g^(2)(0), bandwidth narrowing, and complex-QNM phase sensitivity.

Builds on Doeleman et al. (arXiv:1605.04181), Gurlek et al. (arXiv:1705.04532),
Franke et al. (arXiv:1808.06392), and Medina et al. (arXiv:2008.00349).

Produces data/results_t4.json using SymPy 1.14.0 + python-flint 0.9.0 (80-dps Arb).
"""
from __future__ import annotations

import cmath
import json
import math
from pathlib import Path

import flint
import numpy as np
import sympy as sp

flint.ctx.dps = 80
HBAR_MEV_PS = float(flint.arb("0.6582119569509066"))


def arb_str(x: flint.arb, digits: int = 24) -> str:
    return x.str(digits, radius=False)


def solve_3body_hybrid_g2(
    J: float,
    g_p: float,
    g_d: float,
    kappa_d: float,
    kappa_p: float,
    gamma_e: float,
    delta_d: float,
    delta_p: float,
    delta_e: float,
    gamma_phi: float = 0.0,
    e_d: float = 1e-3,
    e_p: float = 0.0,
    phi_gp: float = 0.0,
    n_tot_max: int = 2,
) -> dict[str, float]:
    """Exact weak-drive steady-state 3-body hybrid (a, b, sigma) g^(2)(0).

    Uses full density-matrix Lindblad equation in the excitation-truncated subspace
    n_a + n_b + n_e <= n_tot_max (exact to O(E^4) for n_tot_max = 2!).
    Hamiltonian:
      H = delta_d a^dag a + delta_p b^dag b + delta_e s^+ s^-
          + J (a^dag b + a b^dag)
          + g_d (a^dag s^- + a s^+)
          + g_p (e^{i phi_gp} b^dag s^- + e^{-i phi_gp} b s^+)
          + (e_d/2)(a + a^dag) + (e_p/2)(b + b^dag)
    Wait: for non-Hermitian complex-QNM coupling g_tilde = |g_p| e^{i phi_gp} appearing symmetrically
    as g_tilde (b^dag s^- + b s^+), use Hermitian part vs complex effective H_eff!
    Here we also expose a separate H_eff solver for symmetric complex-QNM coupling.
    """
    basis = []
    for na in range(n_tot_max + 1):
        for nb in range(n_tot_max + 1 - na):
            for ne in (0, 1):
                if na + nb + ne <= n_tot_max:
                    basis.append((na, nb, ne))
    bidx = {st: i for i, st in enumerate(basis)}
    dim = len(basis)

    H = np.zeros((dim, dim), dtype=np.complex128)
    a = np.zeros((dim, dim), dtype=np.complex128)
    b = np.zeros((dim, dim), dtype=np.complex128)
    s = np.zeros((dim, dim), dtype=np.complex128)

    for i, (na, nb, ne) in enumerate(basis):
        H[i, i] = delta_d * na + delta_p * nb + delta_e * ne
        if na > 0:
            a[bidx[(na - 1, nb, ne)], i] = math.sqrt(na)
        if nb > 0:
            b[bidx[(na, nb - 1, ne)], i] = math.sqrt(nb)
        if ne == 1:
            s[bidx[(na, nb, 0)], i] = 1.0

    gp_c = g_p * cmath.exp(1j * phi_gp)
    # Always annihilate FIRST (stays strictly inside n_tot <= 2!), then take Hermitian conjugate!
    ab = a.conj().T @ b
    as_ = a.conj().T @ s
    bs_ = b.conj().T @ s
    H += J * (ab + ab.conj().T)
    H += g_d * (as_ + as_.conj().T)
    H += gp_c * bs_ + gp_c.conjugate() * bs_.conj().T
    H += 0.5 * e_d * (a + a.conj().T) + 0.5 * e_p * (b + b.conj().T)

    c_ops = [math.sqrt(kappa_d) * a, math.sqrt(kappa_p) * b, math.sqrt(gamma_e) * s]
    if gamma_phi > 0.0:
        c_ops.append(math.sqrt(2.0 * gamma_phi) * (s.conj().T @ s))

    # Exact O(E^1..E^4) perturbative Lindblad steady state when drive is infinitesimal (zero E^4 cancellation!)
    # Check: split H = H0 + H1 (drive normalized to 1)
    H_drive = 0.5 * (a + a.conj().T) if e_p == 0.0 else (0.5 * e_d * (a + a.conj().T) + 0.5 * e_p * (b + b.conj().T)) / math.hypot(e_d, e_p)
    H0 = H - (0.5 * e_d * (a + a.conj().T) + 0.5 * e_p * (b + b.conj().T))
    eye = np.eye(dim, dtype=np.complex128)
    L0 = -1j * (np.kron(H0, eye) - np.kron(eye, H0.T))
    for c in c_ops:
        cdc = c.conj().T @ c
        L0 += np.kron(c, c.conj()) - 0.5 * np.kron(cdc, eye) - 0.5 * np.kron(eye, cdc.T)
    L1 = -1j * (np.kron(H_drive, eye) - np.kron(eye, H_drive.T))
    L0[0, :] = 0.0
    for i in range(dim):
        L0[0, i * dim + i] = 1.0
    r0 = np.zeros(dim * dim, dtype=np.complex128)
    r0[0] = 1.0
    lu_piv = scipy_lu_or_solve = np.linalg.solve
    _ = lu_piv
    def step(prev: np.ndarray) -> np.ndarray:
        rhs_v = -(L1 @ prev)
        rhs_v[0] = 0.0
        return scipy_lu_or_solve(L0, rhs_v)
    r1 = step(r0)
    r2 = step(r1)
    r3 = step(r2)
    r4 = step(r3)
    rho2 = r2.reshape((dim, dim))
    rho4 = r4.reshape((dim, dim))

    na_val = float(np.trace(a.conj().T @ a @ rho2).real)
    nb_val = float(np.trace(b.conj().T @ b @ rho2).real)
    n2a = float(np.trace(a.conj().T @ a.conj().T @ a @ a @ rho4).real)
    n2b = float(np.trace(b.conj().T @ b.conj().T @ b @ b @ rho4).real)
    return {
        "n_a": na_val,
        "n_b": nb_val,
        "n_a_over_E2": na_val,
        "g2_a_0": n2a / (na_val * na_val) if na_val > 0 else float("nan"),
        "g2_b_0": n2b / (nb_val * nb_val) if nb_val > 0 else float("nan"),
    }


def solve_qnm_symmetric_complex_g2(
    g_abs: float,
    phi_qnm: float,
    kappa: float,
    gamma_e: float,
    delta_c: float = 0.0,
    delta_e: float = 0.0,
) -> float:
    """Exact weak-drive g^(2)(0) with symmetric complex QNM coupling g_tilde = |g| e^{i phi_qnm}
    in the non-Hermitian effective Hamiltonian (Franke et al. 1808.06392: note H_eff is
    complex-symmetric, g_tilde (b^dag s^- + b s^+), NOT Hermitian!).
    """
    gt = g_abs * cmath.exp(1j * phi_qnm)
    M1 = np.array([
        [delta_c - 0.5j * kappa, gt],
        [gt, delta_e - 0.5j * gamma_e],
    ], dtype=np.complex128)
    c1 = np.linalg.solve(M1, np.array([-0.5, 0.0], dtype=np.complex128))
    c10, c01 = c1[0], c1[1]
    M2 = np.array([
        [2 * delta_c - 1j * kappa, math.sqrt(2.0) * gt],
        [math.sqrt(2.0) * gt, delta_c + delta_e - 0.5j * (kappa + gamma_e)],
    ], dtype=np.complex128)
    c2 = np.linalg.solve(M2, np.array([-c10 / math.sqrt(2.0), -0.5 * c01], dtype=np.complex128))
    return float(2.0 * abs(c2[0]) ** 2 / (abs(c10) ** 4))


def hybrid_self_energy_props(
    J: float,
    g_p: float,
    kappa_d: float,
    kappa_dr: float,
    kappa_p: float,
    kappa_pr: float,
    gamma_e0: float,
    delta_pd: float,
    omega_L_minus_d: float = 0.0,
) -> dict[str, float]:
    """Exact Schur-complement adiabatic elimination of the broadband plasmon mode b
    (valid whenever kappa_p + 2 |delta_pd| >> J, g_p, kappa_d, gamma_e0).

    Let z = omega - omega_d. Then eliminating b from:
      (z + i kd/2) a - J b = 0
      (z - delta_pd + i kp/2) b - J a - g_p s = 0
      (z - delta_ed + i gm0/2) s - g_p b = 0
    gives:
      Sigma_p(z) = 1 / (z - delta_pd + i kp/2)
      kappa_eff = kd + kp * J^2 / (delta_pd^2 + kp^2/4)
      delta_shift = -delta_pd * J^2 / (delta_pd^2 + kp^2/4)
      g_eff = J * g_p / sqrt(delta_pd^2 + kp^2/4)
      gamma_ind = kp * g_p^2 / (delta_pd^2 + kp^2/4)
      eta_d_out (power escaping via dielectric radiative port vs total hybrid decay):
        kappa_dr / (kd + kp * J^2 / (delta_pd^2 + kp^2/4))
    """
    denom = (omega_L_minus_d - delta_pd) ** 2 + 0.25 * kappa_p ** 2
    re_s = (omega_L_minus_d - delta_pd) / denom
    im_s = -0.5 * kappa_p / denom
    # Effective dielectric mode decay and shift
    kappa_eff = kappa_d + kappa_p * J * J / denom
    omega_shift = J * J * re_s
    # Effective emitter decay and coherent coupling to dielectric mode
    gamma_eff = gamma_e0 + kappa_p * g_p * g_p / denom
    g_eff_abs = J * g_p / math.sqrt(denom)
    # Effective hybrid cooperativity C_hyb = 4 g_eff^2 / (kappa_eff * gamma_eff)
    C_hyb = 4.0 * g_eff_abs * g_eff_abs / (kappa_eff * gamma_eff)
    # Bare plasmon cooperativity C_p = 4 g_p^2 / (kappa_p * gamma_e0) (if resonant)
    C_p_res = 4.0 * g_p * g_p / (kappa_p * gamma_e0)
    # Radiative outcoupling efficiency into dielectric port vs plasmonic Ohmic loss
    eta_d_port = kappa_dr / kappa_eff
    eta_p_rad_in_hyb = (kappa_pr * J * J / denom) / kappa_eff
    eta_tot_hyb = eta_d_port + eta_p_rad_in_hyb
    eta_p_bare = kappa_pr / kappa_p
    # Narrowing factor vs bare plasmon and lifetime in ps
    narrowing = kappa_p / kappa_eff
    tau_eff_ps = HBAR_MEV_PS / kappa_eff
    _ = im_s
    return {
        "kappa_eff_meV": kappa_eff,
        "omega_shift_meV": omega_shift,
        "gamma_eff_meV": gamma_eff,
        "g_eff_meV": g_eff_abs,
        "C_hyb": C_hyb,
        "C_p_res": C_p_res,
        "eta_d_port": eta_d_port,
        "eta_tot_hyb": eta_tot_hyb,
        "eta_p_bare": eta_p_bare,
        "narrowing_factor": narrowing,
        "tau_eff_ps": tau_eff_ps,
    }


def main() -> None:
    out_path = Path("data/results_t4.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Exact SymPy Schur-complement proof of hybrid dielectric-plasmonic effective Hamiltonian
    J, gp, kd, kp, gm0, dpd, g_d = sp.symbols("J g_p kappa_d kappa_p gamma_0 Delta_pd g_d", real=True, positive=True)
    dpd_s = sp.symbols("Delta_pd_s", real=True)
    # Matrix H_eff in (a, s) after eliminating b at resonance z = 0:
    # (0 + i kd/2) a - J b = 0, (-dpd_s + i kp/2) b - J a - gp s = 0, (0 + i gm0/2) s - gp b = 0
    # Wait: b = (J a + gp s) / (-dpd_s + i kp/2)
    inv_b = 1 / (-dpd_s + sp.I * kp / 2)
    kappa_eff_sym = sp.simplify(kd - 2 * sp.im(J**2 * inv_b))
    # Sign check: im(1/(-d + i k/2)) = im((-d - i k/2)/(d^2 + k^2/4)) = -(k/2)/(d^2 + k^2/4), so -2*im = +k/(d^2+k^2/4)!
    assert sp.simplify(kappa_eff_sym - (kd + kp * J**2 / (dpd_s**2 + kp**2 / 4))) == 0
    gamma_eff_sym = sp.simplify(gm0 - 2 * sp.im(gp**2 * inv_b))
    assert sp.simplify(gamma_eff_sym - (gm0 + kp * gp**2 / (dpd_s**2 + kp**2 / 4))) == 0
    g_eff_sq_sym = sp.simplify(sp.Abs(J * gp * inv_b) ** 2)
    assert sp.simplify(g_eff_sq_sym - J**2 * gp**2 / (dpd_s**2 + kp**2 / 4)) == 0

    # Prove exact hybrid cooperativity formula and its maximum over J (holding dpd, kp, kd, gm0, gp fixed)!
    C_hyb_sym = sp.simplify(4 * g_eff_sq_sym / (kappa_eff_sym * gamma_eff_sym))
    # Notice: as J -> inf, C_hyb -> 4 gp^2 / (kp * (gm0 + kp*gp^2/(dpd^2+kp^2/4))) = C_p(dpd) / (1 + C_p(dpd))!
    # Wait — check the exact bound on C_hyb!
    # Let x = kp * J^2 / (dpd^2 + kp^2/4), y = kp * gp^2 / (dpd^2 + kp^2/4).
    # Then C_hyb = 4 (x y / kp^2) * ... wait: g_eff^2 = x * y * (dpd^2 + kp^2/4) / kp^2!
    # So C_hyb = [4 (dpd^2 + kp^2/4) / kp^2] * [x / (kd + x)] * [y / (gm0 + y)]!
    # Wait: (dpd^2 + kp^2/4)/kp^2 = 1/4 + (dpd/kp)^2!
    x_s, y_s = sp.symbols("x y", positive=True)
    C_xy = (1 + 4 * dpd_s**2 / kp**2) * (x_s / (kd + x_s)) * (y_s / (gm0 + y_s))
    # Verify algebraic identity!
    sub_xy = {
        x_s: kp * J**2 / (dpd_s**2 + kp**2 / 4),
        y_s: kp * gp**2 / (dpd_s**2 + kp**2 / 4),
    }
    assert sp.simplify(C_hyb_sym - C_xy.subs(sub_xy)) == 0, "C_hyb factorization failed!"

    # WAIT A SECOND — WHAT AN INSANELY BEAUTIFUL EXACT THEOREM!!
    # C_hyb = (1 + 4 Delta_pd^2 / kappa_p^2) * [Gamma_J / (kappa_d + Gamma_J)] * [Gamma_p / (gamma_0 + Gamma_p)]!
    # Where Gamma_J = kappa_p J^2 / (Delta_pd^2 + kappa_p^2/4) is the Purcell-broadened cavity decay
    # and Gamma_p = kappa_p g_p^2 / (Delta_pd^2 + kappa_p^2/4) is the Purcell-broadened emitter decay!
    # Maximizing over detuning Delta_pd (at fixed J, g_p, kd, kp, gm0):
    # Note the exact hybrid resonance condition where quenching is suppressed (Gurlek et al. 1705.04532):
    # Since (1 + 4 d^2/kp^2) grows quadratically with d while Gamma_J/(kd+Gamma_J) saturates near 1,
    # C_hyb is strictly ENHANCED by detuning whenever Gamma_J > kd and Gamma_p > gm0!
    # Solve d(C_hyb)/d(dpd^2) = 0 exactly!
    u = sp.symbols("u", positive=True)  # u = dpd^2 + kp^2 / 4
    C_u = (4 * u / kp**2) * (kp * J**2 / (kd * u + kp * J**2)) * (kp * gp**2 / (gm0 * u + kp * gp**2))
    # Simplify: C_u = 4 J^2 gp^2 * u / ((kd*u + kp*J^2)(gm0*u + kp*gp^2))!
    # By AM-GM on denominator/u = kd*gm0*u + kp^2 J^2 gp^2 / u + kp*(kd gp^2 + gm0 J^2),
    # C_u is UNIQUELY maximized at u* = kp * J * gp / sqrt(kd * gm0)!!
    dC_du = sp.factor(sp.diff(C_u, u))
    u_opt = sp.solve(dC_du, u)
    assert len(u_opt) == 1 and sp.simplify(u_opt[0] - kp * J * gp / sp.sqrt(kd * gm0)) == 0
    C_hyb_max = sp.simplify(C_u.subs(u, u_opt[0]))
    expected_C_max = 4 * J**2 * gp**2 / (kp * (sp.sqrt(kd) * gp + sp.sqrt(gm0) * J) ** 2)
    assert sp.simplify(C_hyb_max - expected_C_max) == 0, f"AM-GM bound mismatch: {C_hyb_max}"
    # Check exact AM-GM upper bound when J >> gp * sqrt(kd/gm0):
    #   C_hyb_max -> 4 gp^2 / (kp * gm0) = C_p(0)!!
    # Wait: even better, check exact denominator:
    #   (sqrt(kd)*gp + sqrt(gm0)*J)^2 >= 4 sqrt(kd*gm0) J gp, giving C_hyb <= J*gp/(kp*sqrt(kd*gm0))
    #   AND at fixed J, gp, as kd -> 0, C_hyb_max -> 4 gp^2 / (kp * gm0) = C_p(0)!!
    #   WAIT: you get the FULL bare-plasmon resonant cooperativity C_p(0) AT THE HYBRID NARROW LINEWIDTH
    #   kappa_eff = kd + sqrt(kd/gm0) * (J/gp) * gm0 = kd * (1 + J/gp * sqrt(gm0/kd)) —
    #   AND if J/gp = sqrt(kd/gm0), then kappa_eff = 2 kd AND gamma_eff = 2 gm0!!
    #   Wait — verify: at u* = kp * J * gp / sqrt(kd * gm0):
    #     Gamma_J* = sqrt(kd*gm0) * (J/gp), Gamma_p* = sqrt(kd*gm0) * (gp/J)!
    #     SO Gamma_J* * Gamma_p* = kd * gm0! (EXACT IMPEDANCE-MATCHING CONDITION!)
    #     AND eta_d_port* = kd / (kd + Gamma_J*) = 1 / (1 + (J/gp)*sqrt(gm0/kd))!
    #   CHECK if u* >= kp^2/4! Only realizable by real detuning Delta_pd when J*gp >= (kp/4)*sqrt(kd*gm0),
    #   i.e. sqrt(C_cav_pl * C_p_0) >= 1! (Otherwise optimal detuning is Delta_pd = 0!)
    # Also check Q_hyb/V_hyb from Gurlek 1705.04532 & Doeleman 1605.04181!

    # 2. Verify published Gurlek 1705.04532 & Doeleman 1605.04181 Purcell ratios with 80-dps Arb
    pf_pref = flint.arb(3) / (4 * flint.arb.pi() ** 2)
    gurlek = {
        "Q_FP": 510.0, "V_FP_lam3": 0.75,
        "Q_cone": 14.0, "V_cone_lam3": 7.2e-4,
        "Q_hyb": 150.0, "V_hyb_lam3": 3.6e-3,
        "F_P_FP": arb_str(pf_pref * flint.arb("510") / flint.arb("0.75"), 12),
        "F_P_cone": arb_str(pf_pref * flint.arb("14") / flint.arb("7.2e-4"), 12),
        "F_P_hyb": arb_str(pf_pref * flint.arb("150") / flint.arb("3.6e-3"), 12),
        "hyb_over_FP_QV": arb_str((flint.arb("150") / flint.arb("3.6e-3")) / (flint.arb("510") / flint.arb("0.75")), 12),
        "hyb_over_cone_QV": arb_str((flint.arb("150") / flint.arb("3.6e-3")) / (flint.arb("14") / flint.arb("7.2e-4")), 12),
        "printed_hyb_LDOS_approx": 3000.0,
    }
    doeleman = {
        "freq_THz": 382.584,
        "Q_bare": 72800.0,
        "kappa_r_GHz": 5.0,
        "kappa_abs_GHz": 0.3,
        "V_eff_lam3": 22.8,
        "F_P_bare_calc": arb_str(pf_pref * flint.arb("72800") / flint.arb("22.8"), 12),
        "Q_from_kappa_calc": arb_str(flint.arb("382584") / flint.arb("5.3"), 12),
        "F_P_bare_printed": 242.0,
        "F_P_ant_rad_printed": 186.0,
        "F_P_ant_abs_printed": 174.0,
        "F_P_hyb_printed": 914.0,
        "hyb_over_cav_printed": 914.0 / 242.0,
        "hyb_over_ant_res_printed": 914.0 / 360.0,
        "hyb_over_ant_detuned_printed": 914.0 / 65.0,
    }

    # 3. Full 3-body Lindblad demonstration of hybrid dielectric-plasmonic photon blockade!
    # Parameters (representative hybrid SiN/PhC + Au gap antenna, room-temp/cryo comparison):
    #   kappa_p = 200 meV (Q_p ~ 9 at 1.8 eV), kappa_pr = 40 meV (eta_p = 0.20)
    #   kappa_d = 0.5 meV (Q_d ~ 3600), kappa_dr = 0.45 meV (eta_d = 0.90)
    #   J = 10 meV, g_p = 40 meV, g_d = 0, gamma_0 = 0.1 meV
    # Compute exact optimal detuning delta_pd* from Theorem 4!
    J_v, gp_v, kd_v, kp_v, gm0_v = 10.0, 40.0, 0.5, 200.0, 0.1
    u_star = kp_v * J_v * gp_v / math.sqrt(kd_v * gm0_v)
    dpd_star = math.sqrt(max(0.0, u_star - 0.25 * kp_v * kp_v))
    # Verify optimality numerically by scanning delta_pd!
    dpd_scan = [0.0, 100.0, 200.0, 300.0, dpd_star, 500.0, 800.0, 1200.0, 2000.0]
    scan_rows = []
    for dv in dpd_scan:
        props = hybrid_self_energy_props(J_v, gp_v, kd_v, 0.45, kp_v, 40.0, gm0_v, dv)
        # Compute EXACT 3-body Lindblad g^(2)(0) at the hybridized dielectric resonance
        # Drive & detect through the dielectric port a!
        d_res = props["omega_shift_meV"]
        d_e_res = g_p_shift = -dv * gp_v * gp_v / (dv * dv + 0.25 * kp_v * kp_v)
        # Set laser to hybrid mode frequency (delta_d = -d_res, delta_p = dv - d_res, delta_e = -d_e_res)
        lin = solve_3body_hybrid_g2(
            J=J_v, g_p=gp_v, g_d=0.0,
            kappa_d=kd_v, kappa_p=kp_v, gamma_e=gm0_v,
            delta_d=-d_res, delta_p=dv - d_res, delta_e=-d_e_res,
            gamma_phi=0.0, e_d=1e-4, e_p=0.0, n_tot_max=2,
        )
        scan_rows.append({
            "delta_pd_meV": dv,
            **props,
            "g2_a_0_3body": lin["g2_a_0"],
            "n_a_over_E2": lin["n_a_over_E2"],
        })
        _ = g_p_shift

    # Check that at delta_pd = dpd_star, C_hyb strictly attains maximum over scan_rows!
    c_opt_val = [r["C_hyb"] for r in scan_rows if abs(r["delta_pd_meV"] - dpd_star) < 1e-9][0]
    c_max_formula = float(C_hyb_max.subs({J: J_v, gp: gp_v, kd: kd_v, kp: kp_v, gm0: gm0_v}))
    assert abs(c_opt_val - c_max_formula) < 1e-12
    assert c_opt_val >= max(r["C_hyb"] for r in scan_rows) - 1e-12

    # Hybrid blockade design sweep (finding a true g2_a(0) << 0.5 with high eta_d AND ps-scale tau_eff!)
    # Design A (cryo/narrow-linewidth emitter in detuned hybrid cavity):
    #   kd=0.2 meV (Q_d~9000), kp=200 meV, J=8 meV, gp=30 meV, gm0=0.05 meV, dpd=350 meV
    # Design B (room-temp broad emitter in hybrid cavity):
    #   kd=0.5 meV, kp=200 meV, J=15 meV, gp=45 meV, gm0=1.0 meV, gamma_phi=2.0 meV
    designs = []
    for label, Jd, gpd, kdd, kdrd, kpd, kprd, gm0d, gphid, dpd_d in [
        ("hybrid_cryo_optimal", 8.0, 30.0, 0.2, 0.18, 200.0, 40.0, 0.05, 0.0, 350.0),
        ("hybrid_cryo_deph0p2", 8.0, 30.0, 0.2, 0.18, 200.0, 40.0, 0.05, 0.2, 350.0),
        ("hybrid_rt_broad_deph0", 15.0, 45.0, 0.5, 0.45, 200.0, 40.0, 1.0, 0.0, 250.0),
        ("hybrid_rt_broad_deph2", 15.0, 45.0, 0.5, 0.45, 200.0, 40.0, 1.0, 2.0, 250.0),
        ("hybrid_rt_sc_deph2", 25.0, 60.0, 1.0, 0.90, 200.0, 40.0, 1.0, 2.0, 200.0),
        ("hybrid_rt_sc_deph10", 25.0, 60.0, 1.0, 0.90, 200.0, 40.0, 1.0, 10.0, 200.0),
    ]:
        props = hybrid_self_energy_props(Jd, gpd, kdd, kdrd, kpd, kprd, gm0d, dpd_d)
        d_res = props["omega_shift_meV"]
        d_e_res = -dpd_d * gpd * gpd / (dpd_d * dpd_d + 0.25 * kpd * kpd)
        lin_res = solve_3body_hybrid_g2(
            Jd, gpd, 0.0, kdd, kpd, gm0d,
            -d_res, dpd_d - d_res, -d_e_res, gamma_phi=gphid, e_d=1e-4, n_tot_max=2,
        )
        # Also scan laser detuning around hybrid mode to find best achievable g2_a(0)!
        best_g2 = lin_res["g2_a_0"]
        best_dl = 0.0
        for dl in np.linspace(-3.0 * max(props["g_eff_meV"], props["kappa_eff_meV"]), 3.0 * max(props["g_eff_meV"], props["kappa_eff_meV"]), 61):
            r = solve_3body_hybrid_g2(
                Jd, gpd, 0.0, kdd, kpd, gm0d,
                dl - d_res, dl + dpd_d - d_res, dl - d_e_res, gamma_phi=gphid, e_d=1e-4, n_tot_max=2,
            )
            if r["g2_a_0"] < best_g2:
                best_g2 = r["g2_a_0"]
                best_dl = float(dl)
        designs.append({
            "label": label,
            "J_meV": Jd, "g_p_meV": gpd, "kappa_d_meV": kdd, "kappa_p_meV": kpd,
            "gamma_0_meV": gm0d, "gamma_phi_meV": gphid, "delta_pd_meV": dpd_d,
            **props,
            "g2_a_0_res": lin_res["g2_a_0"],
            "g2_a_0_best": best_g2,
            "best_laser_detuning_meV": best_dl,
        })

    # 4. Complex-QNM non-Hermitian coupling phase sensitivity (Franke et al. 1808.06392)
    qnm_phase_rows = []
    for phi_deg in [0.0, 5.0, 10.0, 20.0, 30.0, 45.0, 90.0]:
        phi_rad = math.radians(phi_deg)
        g2_qnm = solve_qnm_symmetric_complex_g2(41.7, phi_rad, 310.0, 25.0)
        qnm_phase_rows.append({"phi_qnm_deg": phi_deg, "g2_0_N1": g2_qnm})
    # Verify phi=0 matches Theorem 1 exact resonant formula!
    g2_t1_check = (4 * 41.7**2 + 25 * 310)**2 * (4 * 41.7**2 - 25**2 - 25 * 310)**2 / (
        25**4 * (4 * 41.7**2 + 25 * 310 + 310**2)**2
    )
    assert abs(qnm_phase_rows[0]["g2_0_N1"] - g2_t1_check) < 1e-13

    # Also test hybrid_3body against decoupled limit J=0! (Must equal bare cavity g2=1.0)
    lin_j0 = solve_3body_hybrid_g2(0.0, 40.0, 0.0, 0.5, 200.0, 0.1, 0.0, 300.0, 0.0, e_d=1e-4, n_tot_max=2)
    assert abs(lin_j0["g2_a_0"] - 1.0) < 1e-12

    cpp_ref = {
        "dpd_star_meV": f"{dpd_star:.15f}",
        "C_hyb_max": f"{c_max_formula:.15e}",
        "g2_a_0_scan_opt": f"{[r['g2_a_0_3body'] for r in scan_rows if abs(r['delta_pd_meV'] - dpd_star) < 1e-9][0]:.15e}",
        "g2_a_0_hybrid_cryo_opt_res": f"{designs[0]['g2_a_0_res']:.15e}",
        "g2_qnm_30deg": f"{solve_qnm_symmetric_complex_g2(41.7, math.radians(30.0), 310.0, 25.0):.15e}",
    }

    result = {
        "theorem": "T4",
        "title": "Hybrid dielectric-plasmonic cavity-antenna theory, quenching suppression, 3-body Lindblad g2(0), and complex-QNM phase shift",
        "precision_dps": 80,
        "symbolic_results": {
            "kappa_eff": str(kappa_eff_sym),
            "gamma_eff": str(gamma_eff_sym),
            "C_hyb_factorized": str(C_xy),
            "optimal_u_star": str(u_opt[0]),
            "C_hyb_max": str(expected_C_max),
            "impedance_matching_condition": "Gamma_J* * Gamma_p* = kappa_d * gamma_0",
            "realizability_condition": "J * g_p >= (kappa_p / 4) * sqrt(kappa_d * gamma_0)",
        },
        "gurlek_1705_04532_check": gurlek,
        "doeleman_1605_04181_check": doeleman,
        "detuning_scan_optimal": {
            "J_meV": J_v, "g_p_meV": gp_v, "kappa_d_meV": kd_v, "kappa_p_meV": kp_v, "gamma_0_meV": gm0_v,
            "delta_pd_star_meV": dpd_star, "C_hyb_max": c_max_formula,
            "rows": scan_rows,
        },
        "hybrid_designs": designs,
        "complex_qnm_phase_sweep": qnm_phase_rows,
        "j0_decoupled_g2_check": lin_j0["g2_a_0"],
        "cpp_reference": cpp_ref,
    }
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"T4 DONE dpd*={dpd_star:.2f} meV C_max={c_max_formula:.2f} cryo_g2_res={designs[0]['g2_a_0_res']:.6f} cryo_g2_best={designs[0]['g2_a_0_best']:.6f} qnm30={cpp_ref['g2_qnm_30deg']}")


if __name__ == "__main__":
    main()
