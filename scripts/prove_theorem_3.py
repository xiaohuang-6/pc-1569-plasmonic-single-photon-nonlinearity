#!/usr/bin/env python3
"""Theorem 3: Single-photon transmission switching, exact single-emitter Lindblad
master-equation saturation (with bad-cavity analytical solution), Ohmic-loss ceiling,
single-photon conditional phase-shift no-go, and clearly labeled mean-field (N >> 1)
Maxwell-Bloch comparison.

Important correction (Revision 1): Maxwell-Bloch factorization (<b sigma_z> = <b><sigma_z>)
does NOT hold for a single emitter (N = 1). Consequently, Bonifacio-Lugiato absorptive
optical bistability (C_eff > 8), the half-saturation flux (C_eff + 2)^2 / (16 C_eff eta_r),
and the C_eff = 2 optimum belong strictly to the mean-field N >> 1 limit. For a single
emitter, the full linear Jaynes-Cummings Lindblad master equation has a unique monotonic
steady state, and in the exact bad-cavity limit the half-saturation flux is
(1 + C_0)(1 + C_eff) / (4 C_eff eta_r) (two-sided), uniquely minimized at C_eff = 1
(when gamma_phi = 0, giving 1/eta_r — twice the mean-field floor).

Produces data/results_t3.json using SymPy 1.14.0 + python-flint 0.9.0 (80-dps Arb) +
SciPy 1.18.1 sparse exact Lindblad solver.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import flint
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import sympy as sp_sym

flint.ctx.dps = 80


def arb_str(x: flint.arb, digits: int = 24) -> str:
    return x.str(digits, radius=False)


def solve_mb_mean_field(
    g: float,
    kappa: float,
    kappa_r: float,
    gamma_e: float,
    gamma_phi: float,
    phi_in_over_gamma: float,
    two_sided: bool = True,
) -> dict[str, float]:
    """Mean-field (N >> 1, fixed C_eff) Maxwell-Bloch steady-state solution (Delta = 0).

    WARNING: Valid ONLY in the thermodynamic / mean-field N >> 1 limit where
    <b sigma_z> -> <b> <sigma_z>. Does NOT hold for a single emitter (N = 1).
    """
    eta_r = kappa_r / kappa
    gamma_perp = 0.5 * gamma_e + gamma_phi
    c_eff = 2.0 * g * g / (kappa * gamma_perp)
    k_in = 0.5 * kappa_r if two_sided else kappa_r
    phi_in = phi_in_over_gamma * gamma_e
    rhs = k_in * phi_in * (16.0 * g * g) / (kappa * kappa * gamma_e * gamma_perp)

    def lhs(s: float) -> float:
        return (1.0 + c_eff * s) ** 2 * (1.0 - s) / s

    lo, hi = 1e-15, 1.0
    if rhs == 0.0:
        s = 1.0
    else:
        for _ in range(120):
            mid = math.sqrt(lo * hi)
            if lhs(mid) > rhs:
                lo = mid
            else:
                hi = mid
        s = math.sqrt(lo * hi)
    if two_sided:
        amp = eta_r / (1.0 + c_eff * s)
        return {
            "s": s,
            "T": amp * amp,
            "C_eff": c_eff,
            "eta_r": eta_r,
            "n_b": (gamma_e * gamma_perp / (4.0 * g * g)) * (1.0 - s) / s,
        }
    r = 1.0 - 2.0 * eta_r / (1.0 + c_eff * s)
    return {
        "s": s,
        "R": r * r,
        "r": r,
        "C_eff": c_eff,
        "eta_r": eta_r,
        "n_b": (gamma_e * gamma_perp / (4.0 * g * g)) * (1.0 - s) / s,
    }


def solve_jc_me(
    g: float,
    kappa: float,
    kappa_r: float,
    gamma_e: float,
    gamma_phi: float,
    phi_in_over_gamma: float,
    two_sided: bool = True,
    n_max: int = 12,
) -> dict[str, float]:
    """Exact steady-state single-emitter Jaynes-Cummings Lindblad master equation (Delta = 0).

    H = -g (b^dag sigma_- + b sigma_+) + i sqrt(kappa_in Phi_in) (b^dag - b)
    c_ops = [sqrt(kappa) b, sqrt(gamma) sigma_-, sqrt(2 gamma_phi) sigma_+ sigma_-]
    (transverse decay rate gamma_perp = gamma/2 + gamma_phi).
    """
    if phi_in_over_gamma == 0.0:
        eta_r = kappa_r / kappa
        gperp = 0.5 * gamma_e + gamma_phi
        c_eff = 2.0 * g * g / (kappa * gperp)
        c0 = 4.0 * g * g / (kappa * gamma_e)
        t_coh = (eta_r / (1.0 + c_eff)) ** 2
        # Bad-cavity weak-drive incoherent term is exact only when kappa >> g,gamma;
        # use perturbative limit for exact T_tot at Phi_in -> 0 if needed.
        return {
            "s": 1.0,
            "n_e": 0.0,
            "n_b": 0.0,
            "T_tot": float("nan"),
            "T_coh": t_coh,
            "g2": float("nan"),
            "p_tail": 0.0,
            "tr_err": 0.0,
            "herm_err": 0.0,
            "lin_res": 0.0,
            "min_eig": 0.0,
            "n_max": n_max,
            "C_0": c0,
            "C_eff": c_eff,
        }

    k_in = 0.5 * kappa_r if two_sided else kappa_r
    k_out = 0.5 * kappa_r if two_sided else kappa_r
    phi_in = phi_in_over_gamma * gamma_e
    drive = math.sqrt(k_in * phi_in)

    nb = n_max + 1
    dim = 2 * nb  # |n, g> = n, |n, e> = nb + n

    b_fock = sp.diags(np.sqrt(np.arange(1, nb)), offsets=1, shape=(nb, nb), format="csc", dtype=complex)
    i_f = sp.eye(nb, format="csc", dtype=complex)
    i_q = sp.eye(2, format="csc", dtype=complex)
    sm_q = sp.csc_matrix(([1.0], ([0], [1])), shape=(2, 2), dtype=complex)

    b = sp.kron(i_q, b_fock, format="csc")
    bd = b.conj().T.tocsc()
    sm = sp.kron(sm_q, i_f, format="csc")
    sp_op = sm.conj().T.tocsc()
    n_b_op = bd @ b
    n_e_op = sp_op @ sm

    h_mat = -g * (bd @ sm + b @ sp_op) + 1j * drive * (bd - b)
    c_ops = [math.sqrt(kappa) * b, math.sqrt(gamma_e) * sm]
    if gamma_phi > 0.0:
        c_ops.append(math.sqrt(2.0 * gamma_phi) * n_e_op)

    i_d = sp.eye(dim, format="csc", dtype=complex)
    l_mat = -1j * (sp.kron(h_mat, i_d, format="csc") - sp.kron(i_d, h_mat.T, format="csc"))
    for c in c_ops:
        cdc = c.conj().T @ c
        l_mat = (
            l_mat
            + sp.kron(c, c.conj(), format="csc")
            - 0.5 * sp.kron(cdc, i_d, format="csc")
            - 0.5 * sp.kron(i_d, cdc.T, format="csc")
        )

    l_lil = l_mat.tolil()
    l_lil[0, :] = 0.0
    for i in range(dim):
        l_lil[0, i * dim + i] = 1.0
    l_csc = l_lil.tocsc()
    rhs = np.zeros(dim * dim, dtype=complex)
    rhs[0] = 1.0

    rho_vec = spla.spsolve(l_csc, rhs)
    lin_res = float(np.linalg.norm(l_csc @ rho_vec - rhs))
    rho = rho_vec.reshape((dim, dim))

    tr_err = float(abs(np.trace(rho) - 1.0))
    herm_err = float(np.max(np.abs(rho - rho.conj().T)))
    evals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    min_eig = float(np.min(evals))
    n_b = float(np.real(np.trace(n_b_op.toarray() @ rho)))
    n_e = float(np.real(np.trace(n_e_op.toarray() @ rho)))
    s = 1.0 - 2.0 * n_e
    b_avg = np.trace(b.toarray() @ rho)
    p_tail = float(np.real(rho[n_max, n_max] + rho[nb + n_max, nb + n_max]))
    t_tot = float(k_out * n_b / phi_in)
    t_coh = float(k_out * (abs(b_avg) ** 2) / phi_in)
    b2_op = (bd @ bd @ b @ b).toarray()
    n_b2 = float(np.real(np.trace(b2_op @ rho)))
    g2 = float(n_b2 / (n_b * n_b)) if n_b > 1e-18 else float("nan")
    return {
        "s": s,
        "n_e": n_e,
        "n_b": n_b,
        "T_tot": t_tot,
        "T_coh": t_coh,
        "g2": g2,
        "p_tail": p_tail,
        "tr_err": tr_err,
        "herm_err": herm_err,
        "lin_res": lin_res,
        "min_eig": min_eig,
        "n_max": n_max,
    }


def solve_jc_me_converged(
    g: float,
    kappa: float,
    kappa_r: float,
    gamma_e: float,
    gamma_phi: float,
    phi_in_over_gamma: float,
    two_sided: bool = True,
    n_start: int = 10,
    tail_tol: float = 1e-8,
    max_n: int = 34,
) -> dict[str, float]:
    """Increase Fock cutoff n_max until tail probability < tail_tol."""
    n_max = n_start
    while True:
        res = solve_jc_me(g, kappa, kappa_r, gamma_e, gamma_phi, phi_in_over_gamma, two_sided, n_max=n_max)
        assert res["tr_err"] < 1e-10, f"trace error {res['tr_err']}"
        assert res["herm_err"] < 1e-10, f"herm error {res['herm_err']}"
        assert res["lin_res"] < 1e-9, f"linear residual {res['lin_res']}"
        if res["p_tail"] < tail_tol or n_max >= max_n:
            assert res["p_tail"] < 1e-6, (
                f"Fock cutoff did not converge at g={g}, k={kappa}, phi/gm={phi_in_over_gamma}: "
                f"p_tail={res['p_tail']} at n_max={n_max}"
            )
            return res
        n_max = min(n_max + 6, max_n)


def find_me_half_sat_phi(
    g: float,
    kappa: float,
    kappa_r: float,
    gamma_e: float,
    gamma_phi: float,
    two_sided: bool = True,
    guess_start: float = 1.0,
) -> tuple[float, dict[str, float]]:
    """Find exact single-emitter half-saturation flux Phi_in / gamma where s_ME = 0.5.

    Steps gently upward from guess_start (by 1.4x) to avoid overshooting into huge
    empty-cavity photon numbers in high-cooperativity regimes.
    """
    lo = max(1e-4, 0.5 * guess_start)
    while solve_jc_me_converged(g, kappa, kappa_r, gamma_e, gamma_phi, lo, two_sided, n_start=12, tail_tol=1e-6)["s"] <= 0.5:
        lo *= 0.5
        assert lo > 1e-6, "Failed to find lower bracket for s_ME = 0.5"
    hi = max(guess_start, 1.3 * lo)
    while solve_jc_me_converged(g, kappa, kappa_r, gamma_e, gamma_phi, hi, two_sided, n_start=12, tail_tol=1e-6, max_n=40)["s"] > 0.5:
        lo = hi
        hi *= 1.4
        assert hi < 1e8, "Failed to bracket s_ME = 0.5"
    for _ in range(36):
        mid = math.sqrt(lo * hi)
        if solve_jc_me_converged(g, kappa, kappa_r, gamma_e, gamma_phi, mid, two_sided, n_start=12, tail_tol=1e-6, max_n=40)["s"] > 0.5:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1.0 + 1e-7:
            break
    phi_half = math.sqrt(lo * hi)
    res = solve_jc_me_converged(g, kappa, kappa_r, gamma_e, gamma_phi, phi_half, two_sided, n_start=14, tail_tol=1e-8, max_n=40)
    assert abs(res["s"] - 0.5) < 1e-5, f"Half-sat residual too large: s={res['s']}"
    return phi_half, res


def main() -> None:
    out_path = Path("data/results_t3.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    g, k, kr, gm, gp, d = sp_sym.symbols("g kappa kappa_r gamma gamma_phi Delta", positive=True)
    gp_sym = sp_sym.symbols("gamma_perp", positive=True)
    eta_r = sp_sym.symbols("eta_r", positive=True)
    c_eff = sp_sym.symbols("C_eff", positive=True)
    c_0 = sp_sym.symbols("C_0", positive=True)
    alpha = sp_sym.symbols("alpha", positive=True)
    s_sym = sp_sym.symbols("s", positive=True)

    # 1. Exact weak-probe two-sided coherent transmission and single-sided reflection
    #    (NO Maxwell-Bloch factorization required: exact linear response for N = 1!)
    denom_b = (k / 2 - sp_sym.I * d) + g**2 / (gp_sym - sp_sym.I * d)
    t_2s = sp_sym.simplify((kr / 2) / denom_b)
    r_1s = sp_sym.simplify(1 - kr / denom_b)

    t_res_0 = sp_sym.simplify(t_2s.subs({d: 0, kr: eta_r * k}).subs(g**2, c_eff * k * gp_sym / 2))
    t_res_sat = sp_sym.simplify(t_res_0.subs(c_eff, 0))
    assert sp_sym.simplify(t_res_0 - eta_r / (1 + c_eff)) == 0
    assert sp_sym.simplify(t_res_sat - eta_r) == 0
    dT = sp_sym.factor(t_res_sat**2 - t_res_0**2)
    rel_ext = sp_sym.factor(dT / t_res_sat**2)

    r_res_0 = sp_sym.simplify(r_1s.subs({d: 0, kr: eta_r * k}).subs(g**2, c_eff * k * gp_sym / 2))
    r_res_sat = sp_sym.simplify(r_res_0.subs(c_eff, 0))
    dR = sp_sym.factor(r_res_0**2 - r_res_sat**2)
    dR_crit = sp_sym.factor(dR.subs(eta_r, sp_sym.Rational(1, 2)))
    assert sp_sym.simplify(dR_crit - c_eff**2 / (1 + c_eff) ** 2) == 0

    # 2. Exact single-emitter BAD-CAVITY (kappa >> g, gamma, gamma_phi) adiabatic elimination
    #    No factorization needed! Uses exact single-qubit operator identities.
    #    S = Omega_eff^2 / (gamma_eff * gamma_perp_eff)
    #      = 4 * C_eff * eta_r * (Phi_in / gamma) / ((1 + C_0) * (1 + C_eff))   (two-sided)
    phi_bc_2s_over_gm = sp_sym.factor((1 + c_0) * (1 + c_eff) / (4 * c_eff * eta_r))
    phi_bc_1s_over_gm = sp_sym.factor(phi_bc_2s_over_gm / 2)
    phi_bc_2s_gen = phi_bc_2s_over_gm.subs(c_0, alpha * c_eff)
    c_opt_bc_gen = sp_sym.solve(sp_sym.factor(sp_sym.diff(phi_bc_2s_gen, c_eff)), c_eff)
    assert c_opt_bc_gen == [1 / sp_sym.sqrt(alpha)], f"Unexpected bad-cavity opt: {c_opt_bc_gen}"
    phi_bc_min_2s_gen = sp_sym.simplify(phi_bc_2s_gen.subs(c_eff, 1 / sp_sym.sqrt(alpha)))
    assert sp_sym.simplify(phi_bc_min_2s_gen - (1 + sp_sym.sqrt(alpha)) ** 2 / (4 * eta_r)) == 0
    assert sp_sym.simplify(phi_bc_min_2s_gen.subs(alpha, 1) - 1 / eta_r) == 0
    phi_bc_min_1s_gp0 = sp_sym.simplify((phi_bc_min_2s_gen / 2).subs(alpha, 1))
    assert sp_sym.simplify(phi_bc_min_1s_gp0 - 1 / (2 * eta_r)) == 0

    # Coherent vs incoherent bad-cavity transmission
    t_coh_bc = eta_r**2 * (1 - c_eff * s_sym / (1 + c_eff)) ** 2
    t_incoh_bc = eta_r**2 * (c_0 * c_eff * s_sym / ((1 + c_0) * (1 + c_eff)) - c_eff**2 * s_sym**2 / (1 + c_eff) ** 2)
    t_tot_bc = sp_sym.factor(t_coh_bc + t_incoh_bc)
    t_tot_bc_gp0 = sp_sym.factor(t_tot_bc.subs(c_0, c_eff))
    t_incoh_weak = sp_sym.factor(t_incoh_bc.subs(s_sym, 1))
    assert sp_sym.simplify(t_tot_bc_gp0 - eta_r**2 * (1 - c_eff * (c_eff + 2) * s_sym / (c_eff + 1) ** 2)) == 0
    assert sp_sym.simplify(t_incoh_weak.subs(c_0, c_eff)) == 0
    assert sp_sym.simplify(t_incoh_weak - c_eff * eta_r**2 * (c_0 - c_eff) / ((c_0 + 1) * (c_eff + 1) ** 2)) == 0

    # 3. Mean-field (N >> 1 ONLY!) Maxwell-Bloch comparison formulas
    phi_mf_2s_over_gm = sp_sym.factor(
        (k**2 / (eta_r * k / 2)) * (gm * gp_sym / (16 * (c_eff * k * gp_sym / 2))) * (1 + c_eff / 2) ** 2 / gm
    )
    phi_mf_1s_over_gm = sp_sym.factor(phi_mf_2s_over_gm / 2)
    c_opt_mf = sp_sym.solve(sp_sym.factor(sp_sym.diff(phi_mf_2s_over_gm, c_eff)), c_eff)
    assert c_opt_mf == [2]
    phi_mf_min_2s = sp_sym.simplify(phi_mf_2s_over_gm.subs(c_eff, 2))
    phi_mf_min_1s = sp_sym.simplify(phi_mf_1s_over_gm.subs(c_eff, 2))
    assert sp_sym.simplify(phi_mf_min_2s - 1 / (2 * eta_r)) == 0
    assert sp_sym.simplify(phi_mf_min_1s - 1 / (4 * eta_r)) == 0
    n_sat_mf = sp_sym.simplify(gm * gp_sym / (4 * g**2))

    # Exact bad-cavity s evaluated AT the mean-field half-saturation flux (gp = 0)
    s_bc_at_mf = sp_sym.simplify(1 / (1 + 4 * c_eff * eta_r * phi_mf_2s_over_gm / (1 + c_eff) ** 2))
    assert sp_sym.simplify(s_bc_at_mf - 4 * (c_eff + 1) ** 2 / (4 * (c_eff + 1) ** 2 + (c_eff + 2) ** 2)) == 0
    s_bc_at_mf_c2 = s_bc_at_mf.subs(c_eff, 2)
    assert s_bc_at_mf_c2 == sp_sym.Rational(9, 13)
    assert sp_sym.limit(s_bc_at_mf, c_eff, sp_sym.oo) == sp_sym.Rational(4, 5)

    # Mean-field Bonifacio-Lugiato bistability (valid strictly for N >> 1)
    s_b = sp_sym.symbols("s_b", positive=True)
    f_sat = (1 + c_eff * s_b) ** 2 * (1 - s_b) / s_b
    df_num = sp_sym.factor(sp_sym.fraction(sp_sym.together(sp_sym.diff(f_sat, s_b)))[0])
    assert sp_sym.simplify(df_num + (c_eff * s_b + 1) * (2 * c_eff * s_b**2 - c_eff * s_b + 1)) == 0
    assert df_num.subs({c_eff: 8, s_b: sp_sym.Rational(1, 4)}) == 0

    # 4. Single-photon conditional phase-shift no-go (exact linear-response / high-drive result)
    phase_nogo = {
        "eta_r_gt_0p5_resonant_pi_shift_iff": "C_eff > 2*eta_r - 1",
        "eta_r_le_0p5_resonant_shift_deg": 0.0,
    }

    def max_phase_shift_deg(gv: float, kv: float, krv: float, gmv: float, gpv: float) -> tuple[float, float]:
        gp_eff = 0.5 * gmv + gpv
        deltas = np.concatenate([
            np.linspace(-10.0 * kv, 10.0 * kv, 2001),
            np.linspace(-2.0 * gp_eff, 2.0 * gp_eff, 2001),
            np.linspace(-0.2 * gp_eff, 0.2 * gp_eff, 1001),
        ])
        best = 0.0
        best_d = 0.0
        for dv in deltas:
            db_g = (0.5 * kv - 1j * dv) + gv * gv / (gp_eff - 1j * dv)
            db_0 = (0.5 * kv - 1j * dv)
            rg = 1.0 - krv / db_g
            r0 = 1.0 - krv / db_0
            dphi_rad = abs(np.angle(rg / r0))
            if dphi_rad > best:
                best = float(dphi_rad)
                best_d = float(dv)
        return math.degrees(best), best_d

    # 5. Full Jaynes-Cummings ME verification of uniqueness/monotonicity where MF predicts bistability
    def run_me_bistab_sweep(name: str, gv: float, kv: float, krv: float, gmv: float, gpv: float, extra_phis: list[float]) -> dict:
        er = krv / kv
        gperp = 0.5 * gmv + gpv
        ce = 2.0 * gv * gv / (kv * gperp)
        assert ce > 8.0
        sp_p = (1.0 + math.sqrt(1.0 - 8.0 / ce)) / 4.0
        sp_m = (1.0 - math.sqrt(1.0 - 8.0 / ce)) / 4.0
        phi_lo = ((1.0 + ce * sp_m) ** 2 * (1.0 - sp_m) / sp_m) / (4.0 * er * ce)
        phi_hi = ((1.0 + ce * sp_p) ** 2 * (1.0 - sp_p) / sp_p) / (4.0 * er * ce)
        grid = sorted(set(
            [round(phi_lo + frac * (phi_hi - phi_lo), 6) for frac in [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]]
            + extra_phis
        ))
        sweep = []
        max_tail = 0.0
        max_tr = 0.0
        max_herm = 0.0
        max_res = 0.0
        for ph in grid:
            r = solve_jc_me_converged(gv, kv, krv, gmv, gpv, ph, two_sided=True, n_start=14, tail_tol=1e-8)
            max_tail = max(max_tail, r["p_tail"])
            max_tr = max(max_tr, r["tr_err"])
            max_herm = max(max_herm, r["herm_err"])
            max_res = max(max_res, r["lin_res"])
            sweep.append({
                "phi_in_over_gamma": ph,
                "in_mf_bistable_window": bool(phi_lo - 1e-6 <= ph <= phi_hi + 1e-6),
                "s_me": r["s"],
                "n_b_me": r["n_b"],
                "T_tot_me": r["T_tot"],
                "T_coh_me": r["T_coh"],
                "g2_me": r["g2"],
                "p_tail": r["p_tail"],
                "n_max": r["n_max"],
            })
        s_vals = [row["s_me"] for row in sweep]
        strictly_mono = all(s_vals[i] > s_vals[i + 1] for i in range(len(s_vals) - 1))
        assert strictly_mono, f"{name}: s_me not strictly decreasing!"
        win_rows = [row for row in sweep if row["in_mf_bistable_window"]]
        # Verify convergence by +4 Fock levels at midpoint of MF window
        mid_ph = 0.5 * (phi_lo + phi_hi)
        r_c1 = solve_jc_me_converged(gv, kv, krv, gmv, gpv, mid_ph, True, n_start=14, tail_tol=1e-8)
        r_c2 = solve_jc_me(gv, kv, krv, gmv, gpv, mid_ph, True, n_max=r_c1["n_max"] + 4)
        ds_conv = abs(r_c1["s"] - r_c2["s"])
        assert ds_conv < 1e-9
        return {
            "name": name,
            "C_eff": ce,
            "single_emitter_bistability": False,
            "mf_bistable_window_phi_2s_over_gamma": [phi_lo, phi_hi],
            "mf_turning_points_s": [sp_m, sp_p],
            "s_me_at_mf_window_lo": win_rows[0]["s_me"],
            "s_me_at_mf_window_hi": win_rows[-1]["s_me"],
            "strictly_monotonic_s": strictly_mono,
            "mid_window_cutoff_ds": ds_conv,
            "max_p_tail": max_tail,
            "max_tr_err": max_tr,
            "max_herm_err": max_herm,
            "max_lin_res": max_res,
            "sweep": sweep,
        }

    bistab_ref_deph02 = run_me_bistab_sweep(
        "hybrid_q3000_eta0p85_deph0p2", 2.0, 0.5, 0.425, 0.05, 0.2, [0.1, 0.5, 1.0, 3.0, 10.0, 20.0]
    )
    bistab_ref_hyb = run_me_bistab_sweep(
        "hybrid_q3000_eta0p85", 2.0, 0.5, 0.425, 0.05, 0.0, [0.5, 1.0, 60.0]
    )
    bistab_ref_phc = run_me_bistab_sweep(
        "dielectric_phc_eta0p95", 0.10, 0.066, 0.066 * 0.95, 0.005, 0.0, [0.5, 1.0, 12.0]
    )

    # 6. Bad-cavity single-emitter exact verification via full Lindblad ME
    bc_c2_k_sweep = []
    for kv, gmv in [(200.0, 2.0), (2000.0, 0.2), (20000.0, 0.02)]:
        gv = math.sqrt(kv * gmv / 2.0)  # C_eff = C_0 = 2.0 (gamma_phi = 0)
        er = 0.5
        phi_mb = 1.0 / (2.0 * er)  # = 1.0
        phi_bc = 9.0 / (8.0 * er)  # = 2.25
        r_mb = solve_jc_me_converged(gv, kv, kv * er, gmv, 0.0, phi_mb, True, n_start=6, tail_tol=1e-10)
        r_bc = solve_jc_me_converged(gv, kv, kv * er, gmv, 0.0, phi_bc, True, n_start=6, tail_tol=1e-10)
        bc_c2_k_sweep.append({
            "kappa_over_gamma": kv / gmv,
            "phi_mf_sat_2s_over_gamma": phi_mb,
            "s_me_at_mf_phi_sat": r_mb["s"],
            "err_vs_9_over_13": abs(r_mb["s"] - 9.0 / 13.0),
            "phi_bc_sat_2s_over_gamma": phi_bc,
            "s_me_at_bc_phi_sat": r_bc["s"],
            "err_vs_0p5": abs(r_bc["s"] - 0.5),
            "p_tail": max(r_mb["p_tail"], r_bc["p_tail"]),
        })

    bc_ceff_sweep = []
    for ce in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]:
        kv, gmv, er = 2000.0, 0.2, 0.5
        gv = math.sqrt(ce * kv * gmv / 4.0)
        phi_mb = (ce + 2.0) ** 2 / (16.0 * ce * er)
        phi_bc = (1.0 + ce) ** 2 / (4.0 * ce * er)
        r_mb = solve_jc_me_converged(gv, kv, kv * er, gmv, 0.0, phi_mb, True, n_start=6, tail_tol=1e-10)
        r_bc = solve_jc_me_converged(gv, kv, kv * er, gmv, 0.0, phi_bc, True, n_start=6, tail_tol=1e-10)
        s_anal = 4.0 * (1.0 + ce) ** 2 / (4.0 * (1.0 + ce) ** 2 + (ce + 2.0) ** 2)
        bc_ceff_sweep.append({
            "C_eff": ce,
            "phi_mf_sat_2s_over_gamma": phi_mb,
            "s_bc_analytic_at_mf_phi_sat": s_anal,
            "s_me_at_mf_phi_sat": r_mb["s"],
            "phi_bc_sat_2s_over_gamma": phi_bc,
            "s_me_at_bc_phi_sat": r_bc["s"],
        })
    # Verify unique minimum of bad-cavity half-saturation flux occurs at C_eff = 1.0
    min_bc_row = min(bc_ceff_sweep, key=lambda r: r["phi_bc_sat_2s_over_gamma"])
    assert min_bc_row["C_eff"] == 1.0

    # 7. Evaluate across all 11 benchmark architectures with exact full-ME saturation
    configs = [
        ("npos_3nm_rousseaux18", 45.0, 200.0, 200.0 * 0.0015, 25.0, 0.0),
        ("dimer_3nm_rousseaux18", 45.0, 200.0, 200.0 * 0.0026, 25.0, 0.0),
        ("au_bowtie_3nm_rousseaux18", 45.0, 200.0, 200.0 * 0.2796, 25.0, 0.0),
        ("ag_bowtie_3nm_rousseaux18", 45.0, 200.0, 200.0 * 0.4513, 25.0, 0.0),
        ("ag_bowtie_3nm_deph10", 45.0, 200.0, 200.0 * 0.4513, 25.0, 10.0),
        ("npcom_2511_jagg_eta0p2", 41.7, 310.0, 310.0 * 0.20, 25.0, 0.0),
        ("npcom_2511_jagg_deph10", 41.7, 310.0, 310.0 * 0.20, 25.0, 10.0),
        ("npcom_2511_jagg_eta0p6", 41.7, 310.0, 310.0 * 0.60, 25.0, 0.0),
        ("hybrid_q3000_eta0p85", 2.0, 0.5, 0.5 * 0.85, 0.05, 0.0),
        ("hybrid_q3000_eta0p85_deph0p2", 2.0, 0.5, 0.5 * 0.85, 0.05, 0.2),
        ("dielectric_phc_eta0p95", 0.10, 0.066, 0.066 * 0.95, 0.005, 0.0),
    ]
    rows = []
    for name, gv, kv, krv, gmv, gpv in configs:
        er = krv / kv
        gp_eff = 0.5 * gmv + gpv
        ce = 2.0 * gv * gv / (kv * gp_eff)
        c0 = 4.0 * gv * gv / (kv * gmv)
        t0_coh = (er / (1.0 + ce)) ** 2
        ts = er * er
        dt_coh = ts - t0_coh
        rext = 1.0 - 1.0 / (1.0 + ce) ** 2
        r0_coh = (1.0 - 2.0 * er / (1.0 + ce)) ** 2
        rs = (1.0 - 2.0 * er) ** 2
        dr_coh = r0_coh - rs
        ps2_mf = (1.0 + 0.5 * ce) ** 2 / (4.0 * er * ce)
        ps1_mf = 0.5 * ps2_mf
        ps2_bc = (1.0 + c0) * (1.0 + ce) / (4.0 * er * ce)
        ps1_bc = 0.5 * ps2_bc
        nsat_mf = gmv * gp_eff / (4.0 * gv * gv)
        ph_deg, ph_d = max_phase_shift_deg(gv, kv, krv, gmv, gpv)

        # Verify mean-field solver equation residual
        mb_mid = solve_mb_mean_field(gv, kv, krv, gmv, gpv, ps2_mf, two_sided=True)
        sm = mb_mid["s"]
        lhs_m = (1.0 + ce * sm) ** 2 * (1.0 - sm) / sm
        rhs_m = (1.0 + 0.5 * ce) ** 2
        assert abs(lhs_m - rhs_m) / rhs_m < 1e-10
        if ce <= 8.0:
            assert abs(sm - 0.5) < 1e-10

        # Exact single-emitter full Lindblad ME at mean-field phi_sat and exact ME s = 0.5
        me_at_mf = solve_jc_me_converged(gv, kv, krv, gmv, gpv, ps2_mf, two_sided=True, n_start=12, tail_tol=1e-8)
        phi_me_2s, me_at_half = find_me_half_sat_phi(
            gv, kv, krv, gmv, gpv, two_sided=True, guess_start=max(ps2_mf, 1.0)
        )
        rows.append({
            "name": name,
            "g_meV": gv,
            "kappa_meV": kv,
            "eta_r": er,
            "gamma_meV": gmv,
            "gamma_phi_meV": gpv,
            "C_0": c0,
            "C_eff": ce,
            "single_emitter_bistability": False,
            "mf_N_gg_1_bistability_C_gt_8": bool(ce > 8.0),
            "T_0_coh": t0_coh,
            "T_sat": ts,
            "delta_T": dt_coh,
            "rel_extinction": rext,
            "R_0_coh": r0_coh,
            "R_sat": rs,
            "delta_R": dr_coh,
            "n_sat_mf": nsat_mf,
            "mf_phi_sat_2s_over_gamma": ps2_mf,
            "mf_phi_sat_1s_over_gamma": ps1_mf,
            "bad_cavity_phi_sat_2s_over_gamma": ps2_bc,
            "bad_cavity_phi_sat_1s_over_gamma": ps1_bc,
            "me_s_at_mf_phi_sat_2s": me_at_mf["s"],
            "me_T_tot_at_mf_phi_sat_2s": me_at_mf["T_tot"],
            "me_T_coh_at_mf_phi_sat_2s": me_at_mf["T_coh"],
            "me_phi_sat_2s_over_gamma": phi_me_2s,
            "me_phi_sat_1s_over_gamma": 0.5 * phi_me_2s,
            "me_n_b_at_half_sat": me_at_half["n_b"],
            "me_T_tot_at_half_sat": me_at_half["T_tot"],
            "me_T_coh_at_half_sat": me_at_half["T_coh"],
            "me_half_sat_p_tail": me_at_half["p_tail"],
            "max_single_photon_phase_deg": ph_deg,
            "phase_opt_delta_meV": ph_d,
        })

    # Exact 80-dps Arb values for Rousseaux 2018 Ag bowtie
    g_a, k_a, eta_a, gm_a = flint.arb("45"), flint.arb("200"), flint.arb("0.4513"), flint.arb("25")
    ce_ag = 4 * g_a * g_a / (k_a * gm_a)
    dT_ag = eta_a * eta_a * (1 - 1 / ((1 + ce_ag) * (1 + ce_ag)))
    ps1_ag_mf = (1 + ce_ag / 2) ** 2 / (8 * eta_a * ce_ag)
    ps1_ag_bc = (1 + ce_ag) ** 2 / (8 * eta_a * ce_ag)

    # Exact single-emitter ME checks matching C++17 dense LUSolver
    ag_row = [r for r in rows if r["name"] == "ag_bowtie_3nm_rousseaux18"][0]
    hyb_d_row = [r for r in rows if r["name"] == "hybrid_q3000_eta0p85_deph0p2"][0]
    hyb_row = [r for r in rows if r["name"] == "hybrid_q3000_eta0p85"][0]
    me_hyb_d_phi3 = solve_jc_me_converged(2.0, 0.5, 0.425, 0.05, 0.2, 3.0, True, n_start=12, tail_tol=1e-10)
    me_bc_c2 = bc_c2_k_sweep[1]  # kappa/gamma = 1e4

    cpp_ref = {
        "ag_bowtie_delta_T": arb_str(dT_ag),
        "ag_bowtie_bc_phi_sat_1s_over_gamma": arb_str(ps1_ag_bc),
        "ag_bowtie_max_phase_deg": f"{ag_row['max_single_photon_phase_deg']:.15f}",
        "ag_bowtie_me_s_at_mf_phi_sat": f"{ag_row['me_s_at_mf_phi_sat_2s']:.17e}",
        "bad_cavity_C2_me_s_at_mf_phi_sat": f"{me_bc_c2['s_me_at_mf_phi_sat']:.17e}",
        "hyb_deph0p2_me_s_at_phi3": f"{me_hyb_d_phi3['s']:.17e}",
        "hyb_deph0p2_me_T_tot_at_phi3": f"{me_hyb_d_phi3['T_tot']:.17e}",
        "hyb_deph0p2_me_T_coh_at_phi3": f"{me_hyb_d_phi3['T_coh']:.17e}",
        "hybrid_q3000_max_phase_deg": f"{hyb_row['max_single_photon_phase_deg']:.15f}",
    }

    result = {
        "theorem": "T3",
        "title": "Single-photon transmission switching, exact single-emitter master-equation saturation (with N>>1 mean-field Maxwell-Bloch comparison), Ohmic-loss ceiling, and phase-shift no-go",
        "precision_dps": 80,
        "symbolic_results": {
            "t_two_sided": str(t_2s),
            "r_single_sided": str(r_1s),
            "delta_T_resonance": str(dT),
            "rel_extinction_resonance": str(rel_ext),
            "delta_R_critical_coupling": str(dR_crit),
            "phase_shift_no_go": phase_nogo,
            "single_emitter_bad_cavity": {
                "validity": "Exact for single emitter (N = 1) in bad-cavity limit kappa >> g, gamma, gamma_phi; no factorization assumed.",
                "s_formula": "1/(1 + 4*C_eff*eta_r*(Phi_in/gamma)/((C_0 + 1)*(C_eff + 1)))",
                "s_at_mf_phi_sat_gp0": str(s_bc_at_mf),
                "s_at_mf_phi_sat_C2_gp0_exact": "9/13",
                "s_at_mf_phi_sat_C2_gp0_float": float(s_bc_at_mf_c2),
                "s_at_mf_phi_sat_Cinf_limit": "4/5",
                "phi_sat_2s_over_gamma": str(phi_bc_2s_over_gm),
                "phi_sat_1s_over_gamma": str(phi_bc_1s_over_gm),
                "phi_sat_min_C_eff_gp0": 1,
                "phi_sat_2s_min_gp0": "1/eta_r",
                "phi_sat_1s_min_gp0": "1/(2*eta_r)",
                "phi_sat_min_C_eff_general": str(c_opt_bc_gen[0]),
                "phi_sat_2s_min_general": str(phi_bc_min_2s_gen),
                "T_coh_bad_cavity": str(sp_sym.factor(t_coh_bc / eta_r**2)) + "*eta_r**2",
                "T_incoh_weak_drive": str(t_incoh_weak),
                "T_tot_bad_cavity": str(t_tot_bc),
                "T_tot_bad_cavity_gp0": str(t_tot_bc_gp0),
            },
            "mean_field_N_gg_1_comparison": {
                "validity": "Mean-field thermodynamic limit (N >> 1, fixed C_eff = 2 N g^2 / (kappa gamma_perp)) ONLY. Does NOT hold for a single emitter (N = 1).",
                "phi_sat_2s_over_gamma": str(phi_mf_2s_over_gm),
                "phi_sat_1s_over_gamma": str(phi_mf_1s_over_gm),
                "phi_sat_min_C_eff": 2,
                "phi_sat_2s_min": str(phi_mf_min_2s),
                "phi_sat_1s_min": str(phi_mf_min_1s),
                "n_sat_mf": str(n_sat_mf),
                "bistability_df_ds_numerator": str(df_num),
                "bistability_threshold_C_eff": 8,
                "bistability_inflection_s": "1/4",
            },
        },
        "ag_bowtie_arb": {
            "C_eff": arb_str(ce_ag),
            "delta_T": arb_str(dT_ag),
            "bad_cavity_phi_sat_1s_over_gamma": arb_str(ps1_ag_bc),
            "mf_phi_sat_1s_over_gamma": arb_str(ps1_ag_mf),
        },
        "full_me_bistability_refutation": {
            "hybrid_q3000_eta0p85_deph0p2": bistab_ref_deph02,
            "hybrid_q3000_eta0p85": bistab_ref_hyb,
            "dielectric_phc_eta0p95": bistab_ref_phc,
        },
        "bad_cavity_verification": {
            "C_eff_2_kappa_sweep": bc_c2_k_sweep,
            "C_eff_sweep_k_over_gm_1e4": bc_ceff_sweep,
        },
        "benchmarks": rows,
        "cpp_reference": cpp_ref,
    }
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"T3 DONE ag_dT={float(dT_ag):.6f} ag_bc_ps1={float(ps1_ag_bc):.6f} "
        f"ag_me_ps1={0.5 * ag_row['me_phi_sat_2s_over_gamma']:.6f} "
        f"hyb_deph02_s_win=[{bistab_ref_deph02['s_me_at_mf_window_lo']:.6f},{bistab_ref_deph02['s_me_at_mf_window_hi']:.6f}] "
        f"hyb_deph02_me_ps2={hyb_d_row['me_phi_sat_2s_over_gamma']:.6f} "
        f"bc_C2_s={me_bc_c2['s_me_at_mf_phi_sat']:.8f}"
    )


if __name__ == "__main__":
    main()
