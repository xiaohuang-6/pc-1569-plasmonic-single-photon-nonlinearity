#!/usr/bin/env python3
"""34 adversarial math/code, manifest SHA-256, and optimization-flag tamper tests for PC-1569."""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify as V


def load_all(repo: Path):
    return (
        json.loads((repo / "data/results_t1.json").read_text(encoding="utf-8")),
        json.loads((repo / "data/results_t2.json").read_text(encoding="utf-8")),
        json.loads((repo / "data/results_t3.json").read_text(encoding="utf-8")),
        json.loads((repo / "data/results_t4.json").read_text(encoding="utf-8")),
        json.loads((repo / "data/results_t5.json").read_text(encoding="utf-8")),
        json.loads((repo / "data/audit_report.json").read_text(encoding="utf-8")),
        json.loads((repo / "data/cpp_results.json").read_text(encoding="utf-8")),
    )


def main() -> None:
    repo = Path(__file__).resolve().parent
    base = load_all(repo)

    # Sanity: clean baseline passes (without re-compiling C++ 28 times)
    V.verify_bundle(*base, check_manifest_flag=True, run_cpp_live=False, repo=repo)

    tests = []

    def add_mut(name: str, fn):
        tests.append((name, "bundle", fn))

    def add_proc(name: str, fn):
        tests.append((name, "proc", fn))

    # T1 tampers (6)
    add_mut("t1_wrong_precision", lambda b: b[0].update(precision_dps=53))
    add_mut("t1_n1_g2_perturbed", lambda b: b[0]["npcom_2511_13236_analysis"].update(N1_fwhm_g2_0="0.16"))
    add_mut("t1_n2_g2_perturbed", lambda b: b[0]["npcom_2511_13236_analysis"].update(N2_fwhm_g2_0="0.16"))
    add_mut("t1_hwhm_corrupted", lambda b: b[0]["npcom_2511_13236_analysis"].update(N2_hwhm_2x_g2_0="0.058"))
    add_mut("t1_universal_zero_broken", lambda b: b[0]["npcom_2511_13236_analysis"].update(N2_at_g_star_g2_0="1e-6"))
    add_mut("t1_collective_limit_broken", lambda b: b[0]["collective_mos2_scaling"].update(N1286_exact_g2_0="0.5"))

    # T2 tampers (4)
    add_mut("t2_qrt_err_inflated", lambda b: b[1].update(qrt_vs_analytic_max_err=1e-2))
    add_mut("t2_jitter_err_inflated", lambda b: b[1].update(jitter_integral_num_vs_arb_err_ps=1e-4))
    add_mut("t2_npcom_3ps_unphysical", lambda b: b[1]["npcom_3ps_jitter"].update(g2_meas_exact_3ps=0.16))
    add_mut("t2_missing_benchmark", lambda b: b[1]["benchmarks"].pop())

    # T3 tampers (8 — includes full-ME monotonicity and bad-cavity C_eff=1 / s=9/13 regressions)
    add_mut("t3_wrong_bad_cav_opt_ceff", lambda b: b[2]["symbolic_results"]["single_emitter_bad_cavity"].update(phi_sat_min_C_eff_gp0=2))
    add_mut("t3_wrong_bad_cav_s_c2", lambda b: b[2]["symbolic_results"]["single_emitter_bad_cavity"].update(s_at_mf_phi_sat_C2_gp0_float=0.5))
    add_mut("t3_ag_deltaT_perturbed", lambda b: b[2]["ag_bowtie_arb"].update(delta_T="0.99"))
    add_mut("t3_ag_bc_phisat_perturbed", lambda b: b[2]["ag_bowtie_arb"].update(bad_cavity_phi_sat_1s_over_gamma="0.1"))
    add_mut("t3_ag_phase_violates_nogo", lambda b: [r.update(max_single_photon_phase_deg=180.0) for r in b[2]["benchmarks"] if r["name"] == "ag_bowtie_3nm_rousseaux18"])
    add_mut("t3_single_emitter_bistab_true", lambda b: b[2]["benchmarks"][9].update(single_emitter_bistability=True))
    add_mut("t3_hyb_deph02_nonmonotonic", lambda b: b[2]["full_me_bistability_refutation"]["hybrid_q3000_eta0p85_deph0p2"]["sweep"][5].update(s_me=0.999))
    add_mut("t3_bad_cav_sweep_min_wrong", lambda b: b[2]["bad_cavity_verification"]["C_eff_sweep_k_over_gm_1e4"][3].update(phi_bc_sat_2s_over_gamma=0.1))

    # T4 tampers (4)
    add_mut("t4_j0_limit_broken", lambda b: b[3].update(j0_decoupled_g2_check=0.5))
    add_mut("t4_cmax_perturbed", lambda b: b[3]["detuning_scan_optimal"].update(C_hyb_max=999.0))
    add_mut("t4_dpd_star_perturbed", lambda b: b[3]["detuning_scan_optimal"].update(delta_pd_star_meV=100.0))
    add_mut("t4_cryo_g2_broken", lambda b: [d.update(g2_a_0_res=0.8) for d in b[3]["hybrid_designs"] if d["label"] == "hybrid_cryo_optimal"])

    # T5 tampers (5 — includes exact 0.991058 vs stale 0.992 regressions)
    add_mut("t5_atlas_truncated", lambda b: b[4]["platform_atlas"].pop())
    add_mut("t5_z_residual_inflated", lambda b: b[4].update(z_check_residual="1e-5"))
    add_mut("t5_stale_0992_g2_used", lambda b: b[4].update(g2_meas_exact_3ps_used="0.992"))
    add_mut("t5_stale_mu_778123", lambda b: b[4].update(mu_side_5sigma_g3ps_vs_1p0="778122.90829199"))
    add_mut("t5_stale_penalty_21082", lambda b: b[4].update(smear_penalty_016_to_3ps="21082.181287728"))

    # Audit tampers (3)
    add_mut("audit_hardcoded_unflag", lambda b: b[5]["checked_by_calculation"][3].update(flagged=False))
    add_mut("audit_diff_tampered", lambda b: b[5]["checked_by_calculation"][0].update(rel_diff=0.99))
    add_mut("audit_count_mismatch", lambda b: b[5].update(flagged_count=0))

    # C++ cross-check tamper (1)
    add_mut("cpp_t1_drift", lambda b: b[6]["T1"].update(N2_g41p7_k310_gm25_gp0=0.06))

    # Manifest SHA-256 tamper (1)
    def tamper_manifest_sha():
        with tempfile.TemporaryDirectory(prefix="pc1569_mt_") as td:
            dst = Path(td) / "repo"
            shutil.copytree(repo, dst, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"))
            p = dst / "README.md"
            p.write_text(p.read_text(encoding="utf-8") + "\nTAMPER\n", encoding="utf-8")
            V._check_manifest(dst)

    add_proc("manifest_sha256_tamper", tamper_manifest_sha)

    # Python optimization flag refusals (2)
    def tamper_py_opt_flag():
        r = subprocess.run([sys.executable, "-B", "-O", str(repo / "verify.py")], capture_output=True, text=True)
        if r.returncode == 0:
            return  # failed to reject!
        raise ValueError("refused -O as expected")

    def tamper_py_opt_env():
        env = dict(os.environ, PYTHONOPTIMIZE="1")
        r = subprocess.run([sys.executable, "-B", str(repo / "verify.py")], capture_output=True, text=True, env=env)
        if r.returncode == 0:
            return
        raise ValueError("refused PYTHONOPTIMIZE=1 as expected")

    add_proc("python_dash_O_refused", tamper_py_opt_flag)
    add_proc("pythonoptimize_1_refused", tamper_py_opt_env)

    rejected = 0
    for name, kind, fn in tests:
        try:
            if kind == "bundle":
                mut = copy.deepcopy(base)
                fn(mut)
                V.verify_bundle(*mut, check_manifest_flag=False, run_cpp_live=False, repo=repo)
            else:
                fn()
        except Exception:
            rejected += 1
        else:
            raise AssertionError(f"TAMPER TEST NOT REJECTED: {name}")

    print(f"TAMPER_TESTS_REJECTED={rejected}/{len(tests)}")
    if rejected != len(tests):
        sys.exit(1)


if __name__ == "__main__":
    main()
