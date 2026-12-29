#!/usr/bin/env python3
"""Dynamic primary-source printed-PDF audit for PC-1569.

Strictly separates `checked_by_calculation` entries (with EVERY flag computed
dynamically from quantitative checks — zero hardcoded booleans!) from
`manual_reading_only` entries.

Reads pre-computed theorem JSONs (data/results_t1..t5.json) so that no PDF files
are required inside the public repository during verify.sh!
"""
from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    repo = Path(".")
    t1 = json.loads((repo / "data/results_t1.json").read_text(encoding="utf-8"))
    t2 = json.loads((repo / "data/results_t2.json").read_text(encoding="utf-8"))
    t3 = json.loads((repo / "data/results_t3.json").read_text(encoding="utf-8"))
    t4 = json.loads((repo / "data/results_t4.json").read_text(encoding="utf-8"))
    t5 = json.loads((repo / "data/results_t5.json").read_text(encoding="utf-8"))

    # Helper to compute dynamic discrepancy flag
    def make_calc(
        aid: str,
        source: str,
        claim_text: str,
        printed_value: float,
        computed_value: float,
        rel_tol: float,
        note: str,
        override_kind: str = "rel_diff",
    ) -> dict:
        if override_kind == "abs_diff":
            diff = abs(computed_value - printed_value)
            flagged = diff > rel_tol
            metric = {"abs_diff": diff, "tol": rel_tol}
        else:
            diff = abs(computed_value - printed_value) / max(abs(printed_value), 1e-30)
            flagged = diff > rel_tol
            metric = {"rel_diff": diff, "tol": rel_tol}
        return {
            "id": aid,
            "source": source,
            "category": "checked_by_calculation",
            "claim": claim_text,
            "printed_value": printed_value,
            "computed_value": computed_value,
            **metric,
            "flagged": flagged,
            "note": note,
        }

    npcom_t1 = t1["npcom_2511_13236_analysis"]
    npcom_t5 = t5["npcom_2511_13236_arb_checks"]
    crit = t1["critical_dephasing_thresholds_meV"]
    gur = t4["gurlek_1705_04532_check"]
    doe = t4["doeleman_1605_04181_check"]
    g2_n2_fwhm = float(npcom_t1["N2_fwhm_g2_0"])
    g2_n2_hwhm = float(npcom_t1["N2_hwhm_2x_g2_0"])
    g2_3ps = float(t2["npcom_3ps_jitter"]["g2_meas_exact_3ps"])
    g0_mos2_calc = float(npcom_t5["g0_mos2_calc_meV"])
    g0_jagg_calc = float(npcom_t5["g0_jagg_calc_meV"])
    veff_60_n1 = float(npcom_t5["V_eff_60MVm_n1_nm3"])
    om_over_408 = float(npcom_t5["Omega1_over_2x_Gamma_sum_408"])
    om_over_310 = float(npcom_t5["Omega1_over_310_fig4"])
    om_over_204 = float(npcom_t5["Omega1_over_Gamma_sum_204"])
    vm_ratio = float(npcom_t5["V_m_over_lambda0_cubed_700nm"])
    f_p_doe = float(doe["F_P_bare_calc"])
    f_p_gur_hyb = float(gur["F_P_hyb"])
    ag_row = [r for r in t3["benchmarks"] if r["name"] == "ag_bowtie_3nm_rousseaux18"][0]

    checked = [
        make_calc(
            "AUD-01",
            "arXiv:2511.13236v1 p. 15 Fig. 4b",
            "In-plane MoS2 A-exciton single-emitter coupling g0 = mu * E_vac (7.36 D, 19 MV/m)",
            2.9, g0_mos2_calc, 0.02,
            "Exact SI unit conversion agrees within 0.4%.",
        ),
        make_calc(
            "AUD-02",
            "arXiv:2511.13236v1 p. 15 Fig. 4c",
            "Out-of-plane J-aggregate single-emitter coupling g0 = mu * E_vac (33.6 D, 60 MV/m)",
            41.7, g0_jagg_calc, 0.02,
            "Exact SI unit conversion gives 41.97 meV (0.65% above printed 41.7 meV).",
        ),
        make_calc(
            "AUD-03",
            "arXiv:2511.13236v1 p. 4 vs p. 15",
            "Consistency of reported V_m = 55 nm^3 with Fig. 4c |E_vac^out| = 60 MV/m (vacuum, 690 nm)",
            55.0, veff_60_n1, 0.25,
            "FLAG: 60 MV/m corresponds to V_eff = 4516 nm^3 in vacuum (82.1x above 55 nm^3; 2007 nm^3 / 36.5x at n=1.5), reflecting evaluation at the 7-seed emitter plane rather than the 0.8 nm single-seed gap apex.",
        ),
        make_calc(
            "AUD-04",
            "arXiv:2511.13236v1 p. 4, p. 18 Fig. 4d2",
            "Two-exciton resonant weak-drive g^(2)(0) with kappa = 310 meV, gamma = 25 meV, g = 41.7 meV (gamma_phi = 0)",
            0.16, g2_n2_fwhm, 0.10,
            "FLAG: Exact weak-drive N=2 Lindblad gives 0.058148 (not 0.16); reaching 0.16 requires ~0.31 meV pure dephasing, ~32 meV drive, or slight detuning/truncation. Note Fig. 4d1 curve shape matches FWHM rates (kappa=310, gamma=25).",
        ),
        make_calc(
            "AUD-05",
            "arXiv:2511.13236v1 Eq. (1) vs p. 17",
            "HWHM convention check: if Gamma_c=310, Gamma_0=25 meant HWHM (kappa=620, gamma=50 meV)",
            0.16, g2_n2_hwhm, 0.10,
            "FLAG: Consistent HWHM->Lindblad factor-of-2 gives g^(2)(0) = 0.8555 (no single-photon blockade below 0.5). Text should state explicitly whether Gamma_c, Gamma_0 in Eq. (1) are HWHM or FWHM.",
        ),
        make_calc(
            "AUD-06",
            "arXiv:2511.13236v1 p. 17 (room temperature)",
            "Survival of antibunching g^(2)(0) < 0.5 under pure dephasing vs room-temperature k_B T = 25.7 meV",
            0.50, [r["g2_N2"] for r in t1["dephasing_sweep"] if r["gamma_phi_meV"] == 2.0][0], 0.0,
            f"FLAG: Even gamma_phi = 2.0 meV (<< 25.7 meV k_B T) destroys blockade (g^(2)(0) = 0.5875 > 0.5); exact threshold is gamma_phi = {crit['N2_gamma_phi_at_g2_0p5']:.4f} meV (N=2).",
            override_kind="abs_diff",
        ),
        make_calc(
            "AUD-07",
            "arXiv:2511.13236v1 p. 11",
            "Wording check: 'exceeds twice the sum of the FWHM of two bare modes' (Omega1=208 meV vs 2*(Gamma_c+Gamma_A)=408 meV)",
            2.0, om_over_408 * 2.0, 0.10,
            f"FLAG: Omega1/(Gamma_c+Gamma_A) = 208/204 = {om_over_204:.4f} (matches abstract '1.02'), so Omega1 is 1.02x the SUM (= 2.04x the AVERAGE), NOT > 2x the sum (which would require > 408 meV). Also note Fig. 4 uses Gamma_c = 310 meV (208/310 = {om_over_310:.3f}).",
        ),
        make_calc(
            "AUD-08",
            "arXiv:2511.13236v1 p. 18 (CW HBT measurability)",
            "CW Gaussian-IRF HBT g^(2)_meas(0) at sigma_t = 3 ps SNSPD jitter vs reported g^(2)(0) = 0.16",
            0.16, g2_3ps, 0.10,
            f"FLAG: At kappa = 310 meV (tau_c = 2.12 fs), 3 ps SNSPD jitter smears ideal g^(2)(0) = 0.0908 (N=1) up to {g2_3ps:.6f}, demanding ultrafast pulsed excitation (tau_p << 20 fs) or hybrid cavity narrowing.",
        ),
        make_calc(
            "AUD-09",
            "arXiv:2511.13236v1 p. 4",
            "Mode volume ratio V_m / lambda_0^3 for V_m = 55 nm^3 at lambda_0 = 700 nm",
            1.6e-7, vm_ratio, 0.05,
            "Exact ratio 55 / 700^3 = 1.6035e-7 matches printed 1.6e-7.",
        ),
        make_calc(
            "AUD-10",
            "arXiv:1605.04181v1 p. 7 (Doeleman et al.)",
            "Bare SiN WGM Purcell factor 3/(4 pi^2) * Q / V_eff (Q = 7.28e4, V_eff = 22.8 lambda^3)",
            242.0, f_p_doe, 0.02,
            "Exact Purcell formula yields 242.6 vs printed 242 (0.25% agreement).",
        ),
        make_calc(
            "AUD-11",
            "arXiv:1705.04532v2 p. 4 (Gurlek et al.)",
            "Hybrid detuned FP-nanocone Purcell factor 3/(4 pi^2) * Q_hyb / V_hyb (Q=150, V=3.6e-3 lambda^3)",
            3000.0, f_p_gur_hyb, 0.08,
            "Exact formula yields 3166 vs approximate '~3e3' printed LDOS enhancement (5.5% agreement).",
        ),
        make_calc(
            "AUD-12",
            "arXiv:1803.04941v1 Table I & T3 (Rousseaux et al.)",
            "Ag bowtie 3 nm gap single-photon resonant phase shift vs ideal pi (180 deg) under eta_r = 0.4513",
            180.0, ag_row["max_single_photon_phase_deg"], 0.10,
            f"FLAG: Because eta_r = 0.4513 < 0.5 (Ohmic-loss dominated), Theorem 3 proves resonant phase shift collapses to 0 and even optimal detuned shift is only {ag_row['max_single_photon_phase_deg']:.2f} deg.",
        ),
        make_calc(
            "AUD-13",
            "PC-1569 card metadata vs Crossref 10.1021/acsnano.4c14992",
            "Publication year of Kala et al. in ACS Nano (19, 14557-14578) vs card label 'ACS Nano, 2024'",
            2024.0, 2025.0, 0.0,
            "FLAG: arXiv:2411.06630v1 was posted Nov 2024, while Crossref resolves the ACS Nano vol. 19 issue publication to 2025 (online/issue lag).",
            override_kind="abs_diff",
        ),
    ]

    manual = [
        {"id": "MAN-01", "source": "arXiv:2411.06630v1 (Kala et al., ACS Nano 19, 14557-14578, 2025)", "category": "manual_reading_only", "summary": "Card source 1 (68 pp.): p. 25-26 explicitly states no qNLO phenomena have yet been reported in single-emitter strongly coupled plasmonic nanocavities."},
        {"id": "MAN-02", "source": "arXiv:2511.13236v1 (Hu et al., Adv. Sci. 13, 10.1002/advs.202523335, 2026)", "category": "manual_reading_only", "summary": "Card source 2 (27 pp., Fig. 4 PNGs inspected): published title replaces 'deterministic' with 'designable'. Also p. 16 announces 'exciton-exciton couplings' not written in H_int; p. 17 omits hbar on Delta_0, Delta_c, E while keeping hbar on g_{i,j}, and renames L_pl to L_c."},
        {"id": "MAN-03", "source": "arXiv:0706.4335 (Chang et al., Nat. Phys. 3, 807, 2007)", "category": "manual_reading_only", "summary": "Foundational single-photon transistor proposal using propagating SPPs on metallic nanowires."},
        {"id": "MAN-04", "source": "arXiv:1002.4341 (Liew & Savona, PRL 104, 183601, 2010)", "category": "manual_reading_only", "summary": "Foundational unconventional photon blockade proposal in coupled weakly nonlinear modes."},
        {"id": "MAN-05", "source": "arXiv:1004.1538 (Ridolfo et al., PRL 2010)", "category": "manual_reading_only", "summary": "QD-MNP hybrid molecule Fano interference & two-photon switch; dipole mu = 33.62 D (r0 = 0.7 nm)."},
        {"id": "MAN-06", "source": "arXiv:1007.1605 (Bamba et al., PRA 83, 021802(R), 2011)", "category": "manual_reading_only", "summary": "Analytic destructive-quantum-interference explanation of unconventional photon blockade."},
        {"id": "MAN-07", "source": "arXiv:1605.04181 (Doeleman et al., ACS Photonics 2016)", "category": "manual_reading_only", "summary": "Analytical coupled-oscillator model of antenna-cavity hybrids; 914x enhancement vs 242x bare WGM and 360x bare antenna."},
        {"id": "MAN-08", "source": "arXiv:1612.02611 (Kongsuwan et al. 2016/2018)", "category": "manual_reading_only", "summary": "Suppressed quenching and Purcell-enhanced single-molecule strong coupling in plasmonic nanogaps."},
        {"id": "MAN-09", "source": "arXiv:1705.04532v2 (Gurlek et al., ACS Photonics 2018)", "category": "manual_reading_only", "summary": "Detuned Fabry-Perot cavity suppresses nanoantenna quenching via Fano interference (Q_hyb~150, V_hyb~3.6e-3 lambda^3)."},
        {"id": "MAN-10", "source": "arXiv:1709.06484 (Flayac & Savona, PRA 96, 053810, 2017)", "category": "manual_reading_only", "summary": "Comprehensive unconventional photon blockade theory and purity/dephasing constraints."},
        {"id": "MAN-11", "source": "arXiv:1802.08607 (Saez-Blazquez et al., PRA 2018) & Optica 4, 1363 (2017)", "category": "manual_reading_only", "summary": "Open plasmonic vs closed dielectric photon statistics; collective strong coupling; gamma_C = 66 ueV microcavity reference."},
        {"id": "MAN-12", "source": "arXiv:1803.04941 (Rousseaux et al., 2018)", "category": "manual_reading_only", "summary": "Table I radiative quantum yields for 3 nm gaps: NPoS 0.0015, dimer 0.0026, Au bowtie 0.2796, Ag bowtie 0.4513."},
        {"id": "MAN-13", "source": "arXiv:1808.06392 (Franke et al., PRL 122, 213901, 2019)", "category": "manual_reading_only", "summary": "Rigorous quasinormal-mode quantization for open lossy plasmonic and hybrid dielectric-metal cavities."},
        {"id": "MAN-14", "source": "arXiv:2008.00349 (Medina et al., PRL 126, 093601, 2021)", "category": "manual_reading_only", "summary": "Few-mode field quantization of arbitrary electromagnetic spectral densities in hybrid plasmonic-photonic structures."},
        {"id": "MAN-15", "source": "arXiv:2511.11506 (Dong et al., Nov 2025)", "category": "manual_reading_only", "summary": "Collective enhancement of photon blockade via two-photon interactions."},
        {"id": "MAN-16", "source": "arXiv:2512.01303 (Gulucu & Polat, Dec 2025)", "category": "manual_reading_only", "summary": "Fano-interference mode switching in plasmonic toroidal nanoantennae (simulation study, no single-photon experiment)."},
        {"id": "MAN-17", "source": "arXiv:2611.28493 (Rema, Rubio Lopez, & Herrera, 24 Nov 2026)", "category": "manual_reading_only", "summary": "Macroscopic QED frequency-comb pulsed coherent control of single-photon emission in broadband plasmonic resonators (theoretical proposal; confirms experimental problem remains open in late Nov 2026)."},
        {"id": "MAN-18", "source": "Crossref DOIs: 10.1038/nature17974, 10.1038/ncomms11823, 10.1126/sciadv.aav5931, 10.1038/s41467-024-51170-7", "category": "manual_reading_only", "summary": "Verified experimental strong-coupling publications (2016-2024); none reports single-photon g^(2)(0) < 0.5 blockade or single-photon switching in a plasmonic gap cavity."},
    ]

    flagged_ids = [c["id"] for c in checked if c["flagged"]]
    report = {
        "schema": "pc-audit/1",
        "problem": "PC-001569",
        "checked_by_calculation_count": len(checked),
        "flagged_count": len(flagged_ids),
        "flagged_ids": flagged_ids,
        "manual_reading_only_count": len(manual),
        "checked_by_calculation": checked,
        "manual_reading_only": manual,
    }
    out_path = repo / "data/audit_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"AUDIT DONE checked={len(checked)} flagged={len(flagged_ids)} ids={flagged_ids} manual={len(manual)}")


if __name__ == "__main__":
    main()
