#!/usr/bin/env python3
"""Theorem 3: Single-photon transmission switching, Dipole-Induced Transparency (DIT),
exact Maxwell-Bloch saturation photon flux, Ohmic-loss ceiling, and single-photon
cross-phase shift.

Produces data/results_t3.json using SymPy 1.14.0 + python-flint 0.9.0 (80-dps Arb).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import flint
import numpy as np
import sympy as sp

flint.ctx.dps = 80


def arb_str(x: flint.arb, digits: int = 24) -> str:
    return x.str(digits, radius=False)


def solve_mb_saturation(
    g: float,
    kappa: float,
    kappa_r: float,
    gamma_e: float,
    gamma_phi: float,
    phi_in_over_gamma: float,
    two_sided: bool = True,
) -> dict[str, float]:
    """Exact steady-state resonant Maxwell-Bloch solution (delta_c = delta_e = 0).

    Equation for inversion w = <sigma_z> in [-1, 0]:
      -gamma (w + 1) - 4 g^2 (-w) |b|^2 / gamma_perp = 0?
      Let's solve directly from:
        d/dt <b> = -(k/2) b + i g sigma_- - sqrt(k_in) a_in = 0
        d/dt <sigma_-> = -gamma_perp sigma_- - i g b w = 0
        d/dt w = -gamma (w + 1) + 2 i g (b^* sigma_- - b sigma_-^*) = 0
      With gamma_perp = gamma/2 + gamma_phi, k_in = k_r/2 (two-sided) or k_r (single-sided).
      Then sigma_- = -i g b w / gamma_perp.
      Substitute into b eq: -(k/2) (1 - C_eff w) b = sqrt(k_in) a_in, where C_eff = 2 g^2 / (k gamma_perp).
      Substitute into w eq: -gamma (w + 1) - (4 g^2 / gamma_perp) |b|^2 w = 0.
      Let s = -w in (0, 1] (ground-state fraction deficit: s = 1 unsaturated, s -> 0 saturated).
      Then |b|^2 = (gamma gamma_perp / (4 g^2)) * (1 - s) / s.
      And (k^2 / 4) (1 + C_eff s)^2 |b|^2 = k_in Phi_in!
      Monotonic cubic in s in (0, 1] — solve uniquely by bisection!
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
        # Output t = sqrt(k_out) b / a_in = -(k_r/2) / ((k/2)(1 + C_eff s)) = -eta_r / (1 + C_eff s)
        amp = eta_r / (1.0 + c_eff * s)
        T = amp * amp
        return {"s": s, "T": T, "C_eff": c_eff, "eta_r": eta_r, "n_b": (gamma_e * gamma_perp / (4.0 * g * g)) * (1.0 - s) / s}
    else:
        # Single-sided reflection r = 1 + sqrt(k_r) b / a_in = 1 - 2 eta_r / (1 + C_eff s)
        r = 1.0 - 2.0 * eta_r / (1.0 + c_eff * s)
        return {"s": s, "R": r * r, "r": r, "C_eff": c_eff, "eta_r": eta_r, "n_b": (gamma_e * gamma_perp / (4.0 * g * g)) * (1.0 - s) / s}


def main() -> None:
    out_path = Path("data/results_t3.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    g, k, kr, gm, gp, d, w = sp.symbols("g kappa kappa_r gamma gamma_phi Delta w", positive=True)
    gp_sym = sp.symbols("gamma_perp", positive=True)
    eta_r = sp.symbols("eta_r", positive=True)
    C_eff = sp.symbols("C_eff", positive=True)

    # 1. Exact weak-probe two-sided transmission and single-sided reflection (with Ohmic loss & dephasing!)
    # Input-output:
    #   (i d - k/2) b + i g sm - sqrt(k_in) a_in = 0
    #   (i d - gp_sym) sm + i g b = 0  => sm = i g b / (gp_sym - i d)
    sm_expr = sp.I * g / (gp_sym - sp.I * d)
    denom_b = (k / 2 - sp.I * d) + g**2 / (gp_sym - sp.I * d)
    t_2s = sp.simplify((kr / 2) / denom_b)
    r_1s = sp.simplify(1 - kr / denom_b)

    # At resonance Delta = 0, with C_eff = 2 g^2 / (k gp_sym) = 4 g^2 / (k (gm + 2 gp))
    t_res_0 = sp.simplify(t_2s.subs({d: 0, kr: eta_r * k}).subs(g**2, C_eff * k * gp_sym / 2))
    t_res_sat = sp.simplify(t_res_0.subs(C_eff, 0))
    assert sp.simplify(t_res_0 - eta_r / (1 + C_eff)) == 0
    assert sp.simplify(t_res_sat - eta_r) == 0
    T_0 = t_res_0**2
    T_sat = t_res_sat**2
    dT = sp.factor(T_sat - T_0)
    rel_ext = sp.factor(dT / T_sat)

    # Single-sided reflection contrast at resonance
    r_res_0 = sp.simplify(r_1s.subs({d: 0, kr: eta_r * k}).subs(g**2, C_eff * k * gp_sym / 2))
    r_res_sat = sp.simplify(r_res_0.subs(C_eff, 0))
    dR = sp.factor(r_res_0**2 - r_res_sat**2)
    # Note: for critical coupling (eta_r = 1/2), r_sat = 0 and r_0 = C_eff/(1+C_eff) -> 1!
    dR_crit = sp.factor(dR.subs(eta_r, sp.Rational(1, 2)))
    assert sp.simplify(dR_crit - C_eff**2 / (1 + C_eff)**2) == 0

    # 2. Exact Maxwell-Bloch saturation photon flux (half-saturation s = 1/2 => inversion w = -1/2)
    # Phi_sat = (k^2 / k_in) * (gamma gamma_perp / (16 g^2)) * (1 + C_eff / 2)^2
    # Express in terms of eta_r = kr/k and C_eff = 2 g^2 / (k gp_sym):
    # Note g^2 / gp_sym = C_eff * k / 2, so 16 g^2 / gp_sym = 8 C_eff k!
    # Therefore (two-sided k_in = kr/2 = eta_r k / 2):
    phi_sat_2s_over_gm = sp.factor(
        (k**2 / (eta_r * k / 2)) * (gm * gp_sym / (16 * (C_eff * k * gp_sym / 2))) * (1 + C_eff / 2)**2 / gm
    )
    # Also exact flux to reach T_mid = (T_0 + T_sat)/2 (midpoint of switching contrast!)
    # Check unique minimum of phi_sat_2s_over_gm wrt C_eff!
    dphi = sp.factor(sp.diff(phi_sat_2s_over_gm, C_eff))
    c_opt_sol = sp.solve(dphi, C_eff)
    assert c_opt_sol == [2], f"Expected C_eff* = 2 for s=1/2, got {c_opt_sol}"
    phi_min_2s = sp.simplify(phi_sat_2s_over_gm.subs(C_eff, 2))
    # Also check intracavity saturation photon number n_sat (at s = 1/2):
    n_sat_expr = sp.simplify(gm * gp_sym / (4 * g**2))
    # Verify exact single-photon-per-emitter-lifetime bound at s=1/2:
    # Phi_sat / gamma = (1 + C_eff/2)^2 / (4 eta_r C_eff) >= 1 / (2 eta_r) at C_eff = 2!
    assert sp.simplify(phi_min_2s - 1 / (2 * eta_r)) == 0
    # Single-sided k_in = kr = eta_r k: exactly half the flux!
    phi_sat_1s_over_gm = sp.factor(phi_sat_2s_over_gm / 2)
    phi_min_1s = sp.simplify(phi_sat_1s_over_gm.subs(C_eff, 2))
    assert sp.simplify(phi_min_1s - 1 / (4 * eta_r)) == 0

    # 2b. Exact Bonifacio-Lugiato absorptive optical bistability threshold (df/ds = 0)
    s_b = sp.symbols("s_b", positive=True)
    f_sat = (1 + C_eff * s_b) ** 2 * (1 - s_b) / s_b
    df_num = sp.factor(sp.fraction(sp.together(sp.diff(f_sat, s_b)))[0])
    # Quadratic factor 2*C_eff*s_b^2 - C_eff*s_b + 1 has discriminant C_eff*(C_eff - 8)
    assert sp.simplify(df_num + (C_eff * s_b + 1) * (2 * C_eff * s_b**2 - C_eff * s_b + 1)) == 0
    assert df_num.subs({C_eff: 8, s_b: sp.Rational(1, 4)}) == 0

    # 3. Single-photon conditional phase shift in single-sided cavity:
    # When emitter is in |g> vs |e> (or saturated / decoupled):
    # Delta_phi(Delta) = arg(r_1s(Delta; g)) - arg(r_1s(Delta; g=0))
    # For ideal overcoupled single-sided cavity (eta_r = 1) at Delta = 0 and C_eff > 1:
    # r_0 = 1 - 2/(1 + C_eff) = (C_eff - 1)/(C_eff + 1) > 0 (phase 0)
    # r_sat = 1 - 2 = -1 (phase pi)! EXACT pi phase shift!
    # Check what happens when eta_r < 1/2 (lossy plasmonic cavity!):
    # At resonance: r_sat = 1 - 2 eta_r > 0 AND r_0 = 1 - 2 eta_r/(1 + C_eff) > 0 => Delta_phi(0) = 0!!
    # EXACT TOPOLOGICAL NO-GO: if eta_r <= 1/2 (under-coupled / Ohmic-dominated), the resonant
    # single-photon phase shift collapses discontinuously from pi to 0!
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

    # 4. Evaluate across realistic architectures (with Rousseaux 2018 Table I eta_r values!)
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
        t0 = (er / (1.0 + ce)) ** 2
        ts = er * er
        dt = ts - t0
        rext = 1.0 - 1.0 / (1.0 + ce) ** 2
        r0 = (1.0 - 2.0 * er / (1.0 + ce)) ** 2
        rs = (1.0 - 2.0 * er) ** 2
        dr = r0 - rs
        ps2 = (1.0 + 0.5 * ce) ** 2 / (4.0 * er * ce)
        ps1 = 0.5 * ps2
        nsat = gmv * gp_eff / (4.0 * gv * gv)
        ph_deg, ph_d = max_phase_shift_deg(gv, kv, krv, gmv, gpv)
        # Verify MB solver satisfies exact steady-state equation at s=1/2 (and uniquely equals 0.5 below bistability C_eff <= 8!)
        mb_0 = solve_mb_saturation(gv, kv, krv, gmv, gpv, 0.0, two_sided=True)
        mb_mid = solve_mb_saturation(gv, kv, krv, gmv, gpv, ps2, two_sided=True)
        assert abs(mb_0["T"] - t0) < 1e-12
        sm = mb_mid["s"]
        lhs_m = (1.0 + ce * sm) ** 2 * (1.0 - sm) / sm
        rhs_m = (1.0 + 0.5 * ce) ** 2
        assert abs(lhs_m - rhs_m) / rhs_m < 1e-10
        if ce <= 8.0:
            assert abs(sm - 0.5) < 1e-10
        rows.append({
            "name": name,
            "g_meV": gv, "kappa_meV": kv, "eta_r": er, "gamma_meV": gmv, "gamma_phi_meV": gpv,
            "C_eff": ce, "optical_bistability_C_gt_8": bool(ce > 8.0),
            "T_0": t0, "T_sat": ts, "delta_T": dt, "rel_extinction": rext,
            "R_0": r0, "R_sat": rs, "delta_R": dr,
            "n_sat": nsat, "phi_sat_2s_over_gamma": ps2, "phi_sat_1s_over_gamma": ps1,
            "max_single_photon_phase_deg": ph_deg, "phase_opt_delta_meV": ph_d,
        })

    # Verify exact 80-dps Arb values for Rousseaux 2018 Ag bowtie & hybrid Q=3000
    g_a, k_a, eta_a, gm_a = flint.arb("45"), flint.arb("200"), flint.arb("0.4513"), flint.arb("25")
    ce_ag = 4 * g_a * g_a / (k_a * gm_a)
    dT_ag = eta_a * eta_a * (1 - 1 / ((1 + ce_ag) * (1 + ce_ag)))
    ps1_ag = (1 + ce_ag / 2) ** 2 / (8 * eta_a * ce_ag)

    # Check saturation curve for hybrid_q3000_eta0p85
    sat_curve = []
    for ph in [0.0, 0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0]:
        mb = solve_mb_saturation(2.0, 0.5, 0.425, 0.05, 0.0, ph, two_sided=True)
        sat_curve.append({"phi_in_over_gamma": ph, "T": mb["T"], "s": mb["s"], "n_b": mb["n_b"]})

    cpp_ref = {
        "ag_bowtie_delta_T": arb_str(dT_ag),
        "ag_bowtie_phi_sat_1s_over_gamma": arb_str(ps1_ag),
        "ag_bowtie_max_phase_deg": f"{rows[3]['max_single_photon_phase_deg']:.15f}",
        "hybrid_q3000_T_at_phi1": f"{solve_mb_saturation(2.0, 0.5, 0.425, 0.05, 0.0, 1.0, True)['T']:.18e}",
        "hybrid_q3000_s_at_phi1": f"{solve_mb_saturation(2.0, 0.5, 0.425, 0.05, 0.0, 1.0, True)['s']:.18e}",
        "hybrid_q3000_max_phase_deg": f"{rows[8]['max_single_photon_phase_deg']:.15f}",
    }

    result = {
        "theorem": "T3",
        "title": "Single-photon transmission switching, DIT, Maxwell-Bloch saturation flux, Ohmic-loss ceiling, and phase-shift no-go",
        "precision_dps": 80,
        "symbolic_results": {
            "t_two_sided": str(t_2s),
            "r_single_sided": str(r_1s),
            "delta_T_resonance": str(dT),
            "rel_extinction_resonance": str(rel_ext),
            "delta_R_critical_coupling": str(dR_crit),
            "phi_sat_2s_over_gamma": str(phi_sat_2s_over_gm),
            "phi_sat_1s_over_gamma": str(phi_sat_1s_over_gm),
            "phi_sat_min_C_eff": 2,
            "phi_sat_2s_min": str(phi_min_2s),
            "phi_sat_1s_min": str(phi_min_1s),
            "n_sat": str(n_sat_expr),
            "bistability_df_ds_numerator": str(df_num),
            "bistability_threshold_C_eff": 8,
            "bistability_inflection_s": "1/4",
            "phase_shift_no_go": phase_nogo,
        },
        "ag_bowtie_arb": {
            "C_eff": arb_str(ce_ag),
            "delta_T": arb_str(dT_ag),
            "phi_sat_1s_over_gamma": arb_str(ps1_ag),
        },
        "benchmarks": rows,
        "hybrid_q3000_sat_curve": sat_curve,
        "cpp_reference": cpp_ref,
    }
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"T3 DONE ag_bowtie_dT={float(dT_ag):.6f} ag_phase={rows[3]['max_single_photon_phase_deg']:.2f} deg hyb_phase={rows[8]['max_single_photon_phase_deg']:.2f} deg")


if __name__ == "__main__":
    main()
