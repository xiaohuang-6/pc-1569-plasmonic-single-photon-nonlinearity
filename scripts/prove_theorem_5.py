#!/usr/bin/env python3
"""Theorem 5: Certified 80-dps python-flint Arb feasibility atlas across 8 published
cavity-QED architectures and exact Poisson HBT integration-time bound T_{5sigma}
to reject g^(2)(0) >= 0.5 (single-photon source) and g^(2)(0) >= 1 (nonclassicality).

Produces data/results_t5.json using SymPy 1.14.0 + python-flint 0.9.0 (80-dps Arb).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import flint
import numpy as np

flint.ctx.dps = 80
HBAR_MEV_PS = flint.arb("0.6582119569509066")
DEBYE_C_M = flint.arb("3.3356409519815204e-30")
E_CHG = flint.arb("1.602176634e-19")
EPS0 = flint.arb("8.8541878128e-12")
C_LIGHT = flint.arb("299792458")
HBAR_SI = flint.arb("1.054571817e-34")


def arb_str(x: flint.arb, digits: int = 24) -> str:
    return x.str(digits, radius=False)


def poisson_llr_z_score(mu_0: flint.arb, mu_s: flint.arb, r_null: flint.arb) -> flint.arb:
    """Exact profile-likelihood-ratio Z-score for testing H0: mu_0 / mu_s >= r_null
    given observed/Asimov counts (mu_0, mu_s) from two independent Poisson bins!

    Under H0: mu_0 = r * mu_s (equal exposure ratio r = r_null), MLE of mu_s is
      mu_s_hat = (mu_0 + mu_s) / (1 + r).
    Deviance:
      q = 2 * [ mu_0 * ln(mu_0 / (r * mu_s_hat)) + mu_s * ln(mu_s / mu_s_hat) ]
    For mu_0 / mu_s < r, Z = sqrt(q).
    Note: for Asimov data mu_0 = g2 * mu_s, q scales strictly LINEARLY with mu_s!
    So q = mu_s * q_unit(g2, r), and mu_s^{5sigma} = 25 / q_unit(g2, r)!
    """
    g2 = mu_0 / mu_s
    if float(g2) >= float(r_null):
        return flint.arb(0)
    mu_s_hat = (1 + g2) / (1 + r_null)
    term1 = g2 * (g2 / (r_null * mu_s_hat)).log() if float(g2) > 0 else flint.arb(0)
    term2 = (1 / mu_s_hat).log()
    q_unit = 2 * (term1 + term2)
    return (mu_s * q_unit).sqrt()


def required_side_counts_arb(g2_true: float, r_null: float, z_target: float = 5.0) -> flint.arb:
    g2 = flint.arb(f"{g2_true:.15g}")
    rn = flint.arb(f"{r_null:.15g}")
    if float(g2) >= float(rn):
        return flint.arb("inf")
    mu_s_hat = (1 + g2) / (1 + rn)
    term1 = g2 * (g2 / (rn * mu_s_hat)).log() if float(g2) > 0 else flint.arb(0)
    term2 = (1 / mu_s_hat).log()
    q_unit = 2 * (term1 + term2)
    return flint.arb(f"{z_target:.15g}") ** 2 / q_unit


def exact_g2_n1_res(g_a: flint.arb, k_a: flint.arb, gm_a: flint.arb) -> flint.arb:
    num = (4 * g_a * g_a + gm_a * k_a) ** 2 * (4 * g_a * g_a - gm_a * gm_a - gm_a * k_a) ** 2
    den = (gm_a ** 4) * (4 * g_a * g_a + gm_a * k_a + k_a * k_a) ** 2
    return num / den


def main() -> None:
    out_path = Path("data/results_t5.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Exact 80-dps Arb physical checks for arXiv:2511.13236v1 (Hu et al., Adv. Sci. 2026)
    g_mos2_calc = flint.arb("7.36") * DEBYE_C_M * flint.arb("19e6") / E_CHG * 1000
    g_jagg_calc = flint.arb("33.6") * DEBYE_C_M * flint.arb("60e6") / E_CHG * 1000
    lam_690 = flint.arb("690e-9")
    omega_690 = 2 * flint.arb.pi() * C_LIGHT / lam_690
    E_vac_from_55nm3_vac = (HBAR_SI * omega_690 / (2 * EPS0 * flint.arb("55e-27"))).sqrt() / 1e6  # MV/m
    E_vac_from_55nm3_n1p5 = E_vac_from_55nm3_vac / flint.arb("1.5")
    V_eff_from_60MVm_vac = HBAR_SI * omega_690 / (2 * EPS0 * flint.arb("60e6") ** 2) * 1e27  # nm^3
    V_eff_from_60MVm_n1p5 = V_eff_from_60MVm_vac / flint.arb("2.25")
    N_eff_mos2_208 = (flint.arb("104") / flint.arb("2.9")) ** 2
    ratio_55_to_700 = flint.arb("55") / (flint.arb("700") ** 3)
    area_norm_2511 = (flint.arb("1000") / flint.arb("20")) ** 2
    npcom_2511_checks = {
        "g0_mos2_calc_meV": arb_str(g_mos2_calc, 14),
        "g0_mos2_printed_meV": 2.9,
        "g0_jagg_calc_meV": arb_str(g_jagg_calc, 14),
        "g0_jagg_printed_meV": 41.7,
        "E_vac_55nm3_n1_MVm": arb_str(E_vac_from_55nm3_vac, 14),
        "E_vac_55nm3_n1p5_MVm": arb_str(E_vac_from_55nm3_n1p5, 14),
        "V_eff_60MVm_n1_nm3": arb_str(V_eff_from_60MVm_vac, 14),
        "V_eff_60MVm_n1p5_nm3": arb_str(V_eff_from_60MVm_n1p5, 14),
        "V_eff_ratio_to_55nm3_n1": arb_str(V_eff_from_60MVm_vac / flint.arb("55"), 14),
        "V_eff_ratio_to_55nm3_n1p5": arb_str(V_eff_from_60MVm_n1p5 / flint.arb("55"), 14),
        "N_eff_mos2_Omega208": arb_str(N_eff_mos2_208, 14),
        "V_m_over_lambda0_cubed_700nm": arb_str(ratio_55_to_700, 14),
        "area_norm_factor_1um_20nm": arb_str(area_norm_2511, 14),
        "Omega1_over_Gamma_sum_204": arb_str(flint.arb("208") / flint.arb("204"), 14),
        "Omega1_over_2x_Gamma_sum_408": arb_str(flint.arb("208") / flint.arb("408"), 14),
        "Omega1_over_310_fig4": arb_str(flint.arb("208") / flint.arb("310"), 14),
    }

    # 2. Certified 8-platform feasibility atlas (strictly tagging measured vs simulated vs theoretical!)
    platforms = [
        {
            "id": "P1_NPoM_MB_2016",
            "name": "NPoM single methylene blue (Chikkaraddy et al., Nature 2016)",
            "provenance": "literature_DOI_10.1038/nature17974_representative",
            "arch": "pure_plasmonic",
            "temperature_K": 300,
            "g_meV": 45.0, "kappa_meV": 200.0, "gamma_meV": 30.0, "eta_r": 0.0015,
            "gamma_phi_typical_meV": 20.0, "single_emitter_qNLO_demonstrated": False,
        },
        {
            "id": "P2_Bowtie_QD_2016",
            "name": "Ag bowtie single QD (Santhosh et al., Nat. Commun. 2016 / Rousseaux 2018)",
            "provenance": "literature_DOI_10.1038/ncomms11823_and_1803.04941_TableI",
            "arch": "pure_plasmonic",
            "temperature_K": 300,
            "g_meV": 60.0, "kappa_meV": 200.0, "gamma_meV": 25.0, "eta_r": 0.4513,
            "gamma_phi_typical_meV": 15.0, "single_emitter_qNLO_demonstrated": False,
        },
        {
            "id": "P3_TEPL_QD_2019",
            "name": "Tip-enhanced gap single QD (Park et al., Sci. Adv. 2019; 2411.06630 Fig. 4e)",
            "provenance": "2411.06630_p25_g70_to_163meV_DOI_10.1126/sciadv.aav5931",
            "arch": "pure_plasmonic",
            "temperature_K": 300,
            "g_meV": 100.0, "kappa_meV": 200.0, "gamma_meV": 25.0, "eta_r": 0.15,
            "gamma_phi_typical_meV": 15.0, "single_emitter_qNLO_demonstrated": False,
        },
        {
            "id": "P4_NPcoM_MoS2_2025",
            "name": "NPcoM monolayer MoS2 (Hu et al., arXiv:2511.13236v1, measured collective)",
            "provenance": "measured_2511.13236_p11_and_QNM_p15",
            "arch": "pure_plasmonic_collective",
            "temperature_K": 300,
            "g_meV": 2.9, "kappa_meV": 179.0, "gamma_meV": 25.0, "eta_r": 0.20,
            "gamma_phi_typical_meV": 15.0, "N_eff_collective": 1286,
            "single_emitter_qNLO_demonstrated": False,
        },
        {
            "id": "P5_NPcoM_Jagg_2025",
            "name": "NPcoM 2-exciton J-agg design (Hu et al., arXiv:2511.13236v1 Fig. 4d)",
            "provenance": "theoretical_model_2511.13236_p15_18",
            "arch": "pure_plasmonic_design",
            "temperature_K": 300,
            "g_meV": 41.7, "kappa_meV": 310.0, "gamma_meV": 25.0, "eta_r": 0.20,
            "gamma_phi_typical_meV": 10.0, "single_emitter_qNLO_demonstrated": False,
        },
        {
            "id": "P6_Hybrid_FP_Cone_2018",
            "name": "Hybrid FP-nanocone (Gurlek et al., arXiv:1705.04532v2, Q~150)",
            "provenance": "theoretical_QNM_1705.04532_p4",
            "arch": "hybrid_dielectric_plasmonic",
            "temperature_K": 4,
            "g_meV": 10.0, "kappa_meV": 10.0, "gamma_meV": 0.5, "eta_r": 0.65,
            "gamma_phi_typical_meV": 0.05, "single_emitter_qNLO_demonstrated": False,
        },
        {
            "id": "P7_Hybrid_WGM_Ant_2016",
            "name": "Hybrid SiN WGM + Au antenna (Doeleman et al., arXiv:1605.04181v1, model)",
            "provenance": "theoretical_FEM_1605.04181_p7_Q72800_and_design_hybrid",
            "arch": "hybrid_dielectric_plasmonic",
            "temperature_K": 4,
            "g_meV": 2.0, "kappa_meV": 0.5, "gamma_meV": 0.05, "eta_r": 0.85,
            "gamma_phi_typical_meV": 0.01, "single_emitter_qNLO_demonstrated": False,
        },
        {
            "id": "P8_Dielectric_PhC_QD_Ref",
            "name": "Dielectric PhC + single InAs QD benchmark (1802.08607 / 2411.06630)",
            "provenance": "reference_dielectric_1802.08607_kappa66ueV_2411.06630_g2_0p09",
            "arch": "pure_dielectric_reference",
            "temperature_K": 4,
            "g_meV": 0.10, "kappa_meV": 0.066, "gamma_meV": 0.005, "eta_r": 0.95,
            "gamma_phi_typical_meV": 0.001, "single_emitter_qNLO_demonstrated": True,
        },
    ]

    atlas = []
    for p in platforms:
        ga = flint.arb(f"{p['g_meV']:.15g}")
        ka = flint.arb(f"{p['kappa_meV']:.15g}")
        gma = flint.arb(f"{p['gamma_meV']:.15g}")
        gpha = flint.arb(f"{p['gamma_phi_typical_meV']:.15g}")
        eta = flint.arb(f"{p['eta_r']:.15g}")
        c0 = 4 * ga * ga / (ka * gma)
        c_eff = 4 * ga * ga / (ka * (gma + 2 * gpha))
        tau_c_ps = HBAR_MEV_PS / ka
        g2_ideal = exact_g2_n1_res(ga, ka, gma)
        delta_T = eta * eta * (1 - 1 / ((1 + c_eff) * (1 + c_eff)))
        above_sc = bool(float(ga) > float((ka + gma) / 4))
        atlas.append({
            **p,
            "C_0": arb_str(c0, 12),
            "C_eff_typical": arb_str(c_eff, 12),
            "tau_c_ps": arb_str(tau_c_ps, 12),
            "g2_0_ideal_res": arb_str(g2_ideal, 12),
            "delta_T_typical": arb_str(delta_T, 12),
            "above_strong_coupling": above_sc,
            "cw_hbt_3ps_feasible": bool(float(tau_c_ps) >= 0.3),
        })

    # 3. Exact Poisson HBT integration-time & statistical-significance table!
    # Suppose total single-photon detection count rate per channel is R_det (counts/s)
    # and HBT bin width is Delta_tau (s). Then accidental side-bin coincidence rate is:
    #   R_side = R_det^2 * Delta_tau  (with 50:50 splitter already folded into R_det)
    # Total side counts in integration time T: mu_s = R_side * T
    # Required side counts for 5-sigma rejection of H0: g2 >= 0.5 or H0: g2 >= 1.0:
    sig_table = []
    for g2_obs in [0.05, 0.16, 0.30, 0.45, 0.60, 0.85, 0.99]:
        mu_0p5 = required_side_counts_arb(g2_obs, 0.5, 5.0)
        mu_1p0 = required_side_counts_arb(g2_obs, 1.0, 5.0)
        # Example CW rates:
        #   Low plasmonic (eta_r=0.0015 -> R_det=1e3 cps, dt=10 ps -> R_side=1e-5 s^-1)
        #   Moderate hybrid (R_det=1e5 cps, dt=10 ps -> R_side=1e-1 s^-1)
        #   Bright dielectric (R_det=1e6 cps, dt=50 ps -> R_side=50 s^-1)
        sig_table.append({
            "g2_meas": g2_obs,
            "mu_side_5sigma_vs_0p5": arb_str(mu_0p5, 14) if g2_obs < 0.5 else None,
            "mu_side_5sigma_vs_1p0": arb_str(mu_1p0, 14) if g2_obs < 1.0 else None,
            "T_5sigma_vs_1p0_low_plasmonic_s": arb_str(mu_1p0 / flint.arb("1e-5"), 12) if g2_obs < 1.0 else None,
            "T_5sigma_vs_1p0_hybrid_s": arb_str(mu_1p0 / flint.arb("0.1"), 12) if g2_obs < 1.0 else None,
            "T_5sigma_vs_1p0_bright_s": arb_str(mu_1p0 / flint.arb("50"), 12) if g2_obs < 1.0 else None,
        })

    # Verify exact Poisson LLR Z-score at mu_s = mu_1p0 equals 5.000000000000!
    mu_check_016 = required_side_counts_arb(0.16, 1.0, 5.0)
    z_check = poisson_llr_z_score(flint.arb("0.16") * mu_check_016, mu_check_016, flint.arb("1.0"))
    assert abs(float(z_check - 5)) < 1e-70

    # Also check exact smear-induced integration-time penalty for NPcoM at 3 ps (g2_meas ~ 0.992!)
    # Compare mu_side needed for g2=0.16 vs smeared g2=0.992!
    mu_016 = required_side_counts_arb(0.16, 1.0, 5.0)
    mu_0992 = required_side_counts_arb(0.992, 1.0, 5.0)
    smear_time_penalty = mu_0992 / mu_016

    cpp_ref = {
        "mu_side_5sigma_g016_vs_050": arb_str(required_side_counts_arb(0.16, 0.5, 5.0)),
        "mu_side_5sigma_g016_vs_100": arb_str(mu_016),
        "mu_side_5sigma_g0992_vs_100": arb_str(mu_0992),
        "smear_penalty_ratio": arb_str(smear_time_penalty),
        "g0_jagg_calc_meV": arb_str(g_jagg_calc),
        "V_eff_ratio_n1": arb_str(V_eff_from_60MVm_vac / flint.arb("55")),
    }

    result = {
        "theorem": "T5",
        "title": "Certified 80-dps feasibility atlas across 8 real platforms and exact Poisson HBT 5-sigma integration-time bound",
        "precision_dps": 80,
        "npcom_2511_13236_arb_checks": npcom_2511_checks,
        "platform_atlas": atlas,
        "poisson_hbt_5sigma_table": sig_table,
        "smear_penalty_016_to_0992": arb_str(smear_time_penalty, 14),
        "z_check_residual": arb_str(abs(z_check - 5), 12),
        "cpp_reference": cpp_ref,
    }
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"T5 DONE mu_016_vs_1={float(mu_016):.4f} mu_0992_vs_1={float(mu_0992):.1f} penalty={float(smear_time_penalty):.1f}x")


if __name__ == "__main__":
    main()
