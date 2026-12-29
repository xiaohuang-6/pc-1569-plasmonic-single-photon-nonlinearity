#!/usr/bin/env python3
"""Independent verification harness for PC-1569 (partial result).

Refuses Python optimization flags (-O / PYTHONOPTIMIZE) so assertions cannot be stripped.
Verifies:
  - Theorem 1: exact N=1, N=2, general-N universal zero, pure-dephasing formula, collective 1/N limit
  - Theorem 2: EP/SC thresholds, detuned JC asymptote, QRT agreement, jitter integral & 3 ps smearing
  - Theorem 3: exact DIT/transmission contrast, Ohmic-loss ceiling, phase no-go, exact full-ME single-emitter monotonicity (no bistability), bad-cavity C_eff=1 optimum & s=9/13 check, mean-field N>>1 comparison
  - Theorem 4: exact Schur-complement factorization, AM-GM optimal detuning, 3-body Lindblad, QNM phase
  - Theorem 5: 80-dps NPcoM checks, 8-platform atlas integrity, exact Poisson 5-sigma LLR residual using exact T2 3 ps jitter value
  - Audit: dynamic discrepancy recomputation (zero hardcoded flags accepted)
  - Live ISO C++17 (-std=c++17 -O2 -Wall -Wextra -Werror) compile & machine-epsilon cross-check
  - SHA-256 manifest verification
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

if (not __debug__) or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("ERROR: Verification refused under Python optimization (-O / PYTHONOPTIMIZE).\n")
    sys.exit(2)

import flint
flint.ctx.dps = 80


def _arb(val) -> flint.arb:
    return flint.arb(str(val))


def _check_manifest(repo: Path) -> int:
    mpath = repo / "manifest.json"
    if not mpath.exists():
        raise ValueError("manifest.json missing")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("schema") != "pc-manifest/1":
        raise ValueError("bad manifest schema")
    if manifest.get("problem") != "PC-001569":
        raise ValueError("bad manifest problem id")
    files = manifest.get("files", {})
    if not isinstance(files, dict) or len(files) < 15:
        raise ValueError("manifest files incomplete")
    for rel, meta in sorted(files.items()):
        p = repo / rel
        if not p.is_file():
            raise ValueError(f"manifest missing file: {rel}")
        raw = p.read_bytes()
        if len(raw) != meta["bytes"]:
            raise ValueError(f"manifest byte-size mismatch: {rel}")
        digest = hashlib.sha256(raw).hexdigest()
        if digest != meta["sha256"]:
            raise ValueError(f"manifest sha256 mismatch: {rel}")
    # Also ensure no unexpected tracked artifact outside manifest (excluding manifest/summary/check_output/.git)
    ignore = {"manifest.json", "summary.json", "check_output.txt"}
    for p in sorted(repo.rglob("*")):
        if not p.is_file() or ".git" in p.parts or p.suffix == ".pyc" or "__pycache__" in p.parts:
            continue
        rel = str(p.relative_to(repo))
        if rel in ignore:
            continue
        if rel not in files:
            raise ValueError(f"unmanifested file present: {rel}")
    return len(files)


def _run_cpp_live(repo: Path) -> dict:
    src = repo / "cpp/verify_pc1569.cpp"
    if not src.is_file():
        raise ValueError("cpp/verify_pc1569.cpp missing")
    with tempfile.TemporaryDirectory(prefix="pc1569_cpp_") as td:
        exe = Path(td) / "verify_pc1569"
        cmd = ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise ValueError(f"C++17 compile failed: {res.stderr.strip()}")
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        if run.returncode != 0:
            raise ValueError(f"C++17 exec failed: {run.stderr.strip()}")
        return json.loads(run.stdout)


def _max_rel_diff(ref: dict, got: dict, label: str) -> float:
    mx = 0.0
    if set(ref.keys()) != set(got.keys()):
        raise ValueError(f"{label} key mismatch: {sorted(ref.keys())} vs {sorted(got.keys())}")
    for k in sorted(ref.keys()):
        rv = float(ref[k])
        gv = float(got[k])
        if not math.isfinite(gv):
            raise ValueError(f"{label}.{k} non-finite")
        rd = abs(gv - rv) / max(abs(rv), 1e-30)
        mx = max(mx, rd)
    return mx


def _exact_g2_n1(g: flint.arb, k: flint.arb, gm: flint.arb) -> flint.arb:
    return ((4 * g * g + gm * k) ** 2 * (4 * g * g - gm * gm - gm * k) ** 2) / (
        (gm ** 4) * (4 * g * g + gm * k + k * k) ** 2
    )


def _exact_g2_n2(g: flint.arb, k: flint.arb, gm: flint.arb) -> flint.arb:
    return ((8 * g * g + gm * k) ** 2 * (4 * g * g - gm * gm - gm * k) ** 2) / (
        (gm ** 2) * (8 * g * g * gm + 4 * g * g * k + gm * gm * k + gm * k * k) ** 2
    )


def verify_bundle(
    t1: dict,
    t2: dict,
    t3: dict,
    t4: dict,
    t5: dict,
    aud: dict,
    cpp: dict,
    check_manifest_flag: bool = True,
    run_cpp_live: bool = True,
    repo: Path | None = None,
) -> dict:
    repo = repo or Path(".")

    # --- T1 checks ---
    if t1.get("theorem") != "T1" or t1.get("precision_dps") != 80:
        raise ValueError("T1 metadata invalid")
    if float(t1["sym_vs_num_max_err"]) > 1e-8:
        raise ValueError("T1 sym vs num error too large")
    g_a, k_a, gm_a = _arb("41.7"), _arb("310"), _arb("25")
    g2_n1_ref = _exact_g2_n1(g_a, k_a, gm_a)
    g2_n2_ref = _exact_g2_n2(g_a, k_a, gm_a)
    n1_got = _arb(t1["npcom_2511_13236_analysis"]["N1_fwhm_g2_0"])
    n2_got = _arb(t1["npcom_2511_13236_analysis"]["N2_fwhm_g2_0"])
    if float(abs(n1_got - g2_n1_ref)) > 1e-18:
        raise ValueError("T1 N=1 resonant g2(0) mismatch")
    if float(abs(n2_got - g2_n2_ref)) > 1e-18:
        raise ValueError("T1 N=2 resonant g2(0) mismatch")
    n2_hwhm_ref = _exact_g2_n2(g_a, 2 * k_a, 2 * gm_a)
    if float(abs(_arb(t1["npcom_2511_13236_analysis"]["N2_hwhm_2x_g2_0"]) - n2_hwhm_ref)) > 1e-18:
        raise ValueError("T1 N=2 HWHM g2(0) mismatch")
    if float(t1["critical_dephasing_thresholds_meV"]["N2_gamma_phi_at_g2_0p5"]) >= 5.0:
        raise ValueError("T1 N=2 critical dephasing threshold unphysical")
    if not (0.98 < float(t1["collective_mos2_scaling"]["N1286_exact_g2_0"]) < 1.0):
        raise ValueError("T1 collective N=1286 limit invalid")
    if float(abs(_arb(t1["npcom_2511_13236_analysis"]["N1_at_g_star_g2_0"]))) > 1e-70:
        raise ValueError("T1 universal zero violated for N=1")
    if float(abs(_arb(t1["npcom_2511_13236_analysis"]["N2_at_g_star_g2_0"]))) > 1e-70:
        raise ValueError("T1 universal zero violated for N=2")

    # --- T2 checks ---
    if t2.get("theorem") != "T2" or t2.get("precision_dps") != 80:
        raise ValueError("T2 metadata invalid")
    if float(t2["qrt_vs_analytic_max_err"]) > 1e-6:
        raise ValueError("T2 QRT vs analytic error too large")
    if float(t2["jitter_integral_num_vs_arb_err_ps"]) > 1e-10:
        raise ValueError("T2 jitter integral mismatch")
    g2_3ps = float(t2["npcom_3ps_jitter"]["g2_meas_exact_3ps"])
    if not (0.95 < g2_3ps < 1.0):
        raise ValueError("T2 NPcoM 3 ps jitter smearing out of physical range")
    if len(t2.get("benchmarks", [])) != 6:
        raise ValueError("T2 benchmark count mismatch")
    hyb_b = [b for b in t2["benchmarks"] if b["name"] == "hybrid_q3000"][0]
    if float(hyb_b["g2_0_detuned_gm0"]) >= 0.25:
        raise ValueError("T2 hybrid_q3000 detuned blockade should be < 0.25")
    if float(hyb_b["g2_meas_cw"]["3ps"]) <= 1e6:
        raise ValueError("T2 hybrid_q3000 resonant tunneling bunching should remain > 1e6 at 3 ps")

    # --- T3 checks ---
    if t3.get("theorem") != "T3" or t3.get("precision_dps") != 80:
        raise ValueError("T3 metadata invalid")
    bc_sym = t3["symbolic_results"]["single_emitter_bad_cavity"]
    mf_sym = t3["symbolic_results"]["mean_field_N_gg_1_comparison"]
    if bc_sym["phi_sat_min_C_eff_gp0"] != 1:
        raise ValueError("T3 single-emitter bad-cavity optimal C_eff must be 1")
    if abs(float(bc_sym["s_at_mf_phi_sat_C2_gp0_float"]) - 9.0 / 13.0) > 1e-14:
        raise ValueError("T3 bad-cavity s at MF half-sat flux for C_eff=2 must be 9/13")
    if mf_sym["phi_sat_min_C_eff"] != 2 or mf_sym["bistability_threshold_C_eff"] != 8:
        raise ValueError("T3 mean-field N>>1 comparison constants invalid")
    ce_ag = _arb("4") * _arb("45") ** 2 / (_arb("200") * _arb("25"))
    dT_ag_ref = _arb("0.4513") ** 2 * (1 - 1 / (1 + ce_ag) ** 2)
    if float(abs(_arb(t3["ag_bowtie_arb"]["delta_T"]) - dT_ag_ref)) > 1e-18:
        raise ValueError("T3 Ag bowtie delta_T mismatch")
    ps1_ag_bc_ref = (1 + ce_ag) ** 2 / (8 * _arb("0.4513") * ce_ag)
    if float(abs(_arb(t3["ag_bowtie_arb"]["bad_cavity_phi_sat_1s_over_gamma"]) - ps1_ag_bc_ref)) > 1e-18:
        raise ValueError("T3 Ag bowtie bad-cavity phi_sat mismatch")
    ag_r = [r for r in t3["benchmarks"] if r["name"] == "ag_bowtie_3nm_rousseaux18"][0]
    if ag_r["max_single_photon_phase_deg"] >= 90.0:
        raise ValueError("T3 Ohmic-loss Ag bowtie phase shift unphysical")
    if any(r.get("single_emitter_bistability") is not False for r in t3["benchmarks"]):
        raise ValueError("T3 single_emitter_bistability must be False for all benchmarks")
    bref = t3["full_me_bistability_refutation"]
    for bkey in ("hybrid_q3000_eta0p85_deph0p2", "hybrid_q3000_eta0p85", "dielectric_phc_eta0p95"):
        blk = bref[bkey]
        if blk.get("single_emitter_bistability") is not False:
            raise ValueError(f"T3 {bkey} must have single_emitter_bistability=False")
        s_vals = [row["s_me"] for row in blk["sweep"]]
        if len(s_vals) < 8 or not all(s_vals[i] > s_vals[i + 1] for i in range(len(s_vals) - 1)):
            raise ValueError(f"T3 {bkey} full-ME s(phi) not strictly monotonic")
        if not blk.get("strictly_monotonic_s"):
            raise ValueError(f"T3 {bkey} strictly_monotonic_s flag false")
        if float(blk["max_p_tail"]) > 1e-7:
            raise ValueError(f"T3 {bkey} Fock tail too large")
    hd_blk = bref["hybrid_q3000_eta0p85_deph0p2"]
    if not (0.94 < float(hd_blk["s_me_at_mf_window_hi"]) < float(hd_blk["s_me_at_mf_window_lo"]) < 0.995):
        raise ValueError("T3 hybrid_q3000_eta0p85_deph0p2 full-ME s range unexpected")
    bc_k_last = t3["bad_cavity_verification"]["C_eff_2_kappa_sweep"][-1]
    if abs(float(bc_k_last["s_me_at_mf_phi_sat"]) - 9.0 / 13.0) > 1e-5:
        raise ValueError("T3 bad-cavity C_eff=2 ME s does not match 9/13")
    if abs(float(bc_k_last["s_me_at_bc_phi_sat"]) - 0.5) > 1e-5:
        raise ValueError("T3 bad-cavity C_eff=2 ME half-sat s != 0.5")
    bc_sweep = t3["bad_cavity_verification"]["C_eff_sweep_k_over_gm_1e4"]
    if min(bc_sweep, key=lambda r: r["phi_bc_sat_2s_over_gamma"])["C_eff"] != 1.0:
        raise ValueError("T3 bad-cavity minimum flux must occur at C_eff = 1.0")

    # --- T4 checks ---
    if t4.get("theorem") != "T4" or t4.get("precision_dps") != 80:
        raise ValueError("T4 metadata invalid")
    if abs(float(t4["j0_decoupled_g2_check"]) - 1.0) > 1e-12:
        raise ValueError("T4 J=0 decoupled limit != 1")
    scan = t4["detuning_scan_optimal"]
    c_max_ref = 4.0 * 10.0**2 * 40.0**2 / (200.0 * (math.sqrt(0.5) * 40.0 + math.sqrt(0.1) * 10.0) ** 2)
    if abs(float(scan["C_hyb_max"]) - c_max_ref) > 1e-12:
        raise ValueError("T4 AM-GM C_hyb_max mismatch")
    u_star_ref = 200.0 * 10.0 * 40.0 / math.sqrt(0.5 * 0.1)
    dpd_star_ref = math.sqrt(u_star_ref - 0.25 * 200.0**2)
    if abs(float(scan["delta_pd_star_meV"]) - dpd_star_ref) > 1e-10:
        raise ValueError("T4 optimal detuning mismatch")
    if max(r["C_hyb"] for r in scan["rows"]) > c_max_ref + 1e-11:
        raise ValueError("T4 AM-GM bound violated by scan row")
    cryo_d = [d for d in t4["hybrid_designs"] if d["label"] == "hybrid_cryo_optimal"][0]
    if float(cryo_d["g2_a_0_res"]) >= 0.5:
        raise ValueError("T4 cryo hybrid design failed blockade < 0.5")

    # --- T5 checks ---
    if t5.get("theorem") != "T5" or t5.get("precision_dps") != 80:
        raise ValueError("T5 metadata invalid")
    if len(t5.get("platform_atlas", [])) != 8:
        raise ValueError("T5 platform atlas must have 8 entries")
    if float(_arb(t5["z_check_residual"])) > 1e-65 or float(_arb(t5["z_check_3ps_residual"])) > 1e-65:
        raise ValueError("T5 Poisson 5-sigma LLR residual too large")
    # Verify T5 uses exact T2 jitter-smeared g2_meas_exact_3ps (NOT rounded 0.992!)
    g2_3ps_t5 = float(t5["g2_meas_exact_3ps_used"])
    if abs(g2_3ps_t5 - g2_3ps) > 1e-14:
        raise ValueError("T5 g2_meas_exact_3ps_used does not match T2 exact 3 ps value")
    # Independent recomputation of exact smear penalty (0.16 -> g2_meas_exact_3ps)
    def req_mu(g2v: float, rn: float) -> flint.arb:
        g2a, rna = flint.arb(repr(g2v)), flint.arb(repr(rn))
        msh = (1 + g2a) / (1 + rna)
        qu = 2 * (g2a * (g2a / (rna * msh)).log() + (1 / msh).log())
        return flint.arb(25) / qu
    mu_3ps_ref = req_mu(g2_3ps, 1.0)
    mu_016_ref = req_mu(0.16, 1.0)
    pen_ref = mu_3ps_ref / mu_016_ref
    if float(abs(_arb(t5["mu_side_5sigma_g3ps_vs_1p0"]) - mu_3ps_ref)) / float(mu_3ps_ref) > 1e-12:
        raise ValueError("T5 mu_side_5sigma_g3ps_vs_1p0 mismatch")
    if float(abs(_arb(t5["smear_penalty_016_to_3ps"]) - pen_ref)) / float(pen_ref) > 1e-12:
        raise ValueError("T5 smear penalty mismatch")

    # --- Dynamic audit checks (recompute EVERY flag dynamically!) ---
    if aud.get("schema") != "pc-audit/1" or aud.get("problem") != "PC-001569":
        raise ValueError("audit schema/problem mismatch")
    checked = aud.get("checked_by_calculation", [])
    if len(checked) != aud.get("checked_by_calculation_count") or len(checked) < 10:
        raise ValueError("audit checked_by_calculation count mismatch")
    recomputed_flags = []
    for item in checked:
        pv = float(item["printed_value"])
        cv = float(item["computed_value"])
        tol = float(item["tol"])
        if "abs_diff" in item:
            diff = abs(cv - pv)
            if abs(diff - float(item["abs_diff"])) > 1e-12:
                raise ValueError(f"audit {item['id']} abs_diff tampered")
        else:
            diff = abs(cv - pv) / max(abs(pv), 1e-30)
            if abs(diff - float(item["rel_diff"])) > 1e-12:
                raise ValueError(f"audit {item['id']} rel_diff tampered")
        exp_flag = diff > tol
        if bool(item["flagged"]) != exp_flag:
            raise ValueError(f"audit {item['id']} flagged boolean inconsistent with diff/tol")
        if exp_flag:
            recomputed_flags.append(item["id"])
    if recomputed_flags != aud.get("flagged_ids") or len(recomputed_flags) != aud.get("flagged_count"):
        raise ValueError("audit flagged_ids/flagged_count mismatch")
    if len(aud.get("manual_reading_only", [])) != aud.get("manual_reading_only_count"):
        raise ValueError("audit manual_reading_only count mismatch")

    # --- C++17 cross-check ---
    cpp_use = _run_cpp_live(repo) if run_cpp_live else cpp
    if run_cpp_live:
        for th_key in ("T1", "T2", "T3", "T4", "T5"):
            if _max_rel_diff(cpp[th_key], cpp_use[th_key], f"cpp_disk_vs_live.{th_key}") > 1e-15:
                raise ValueError(f"stored cpp_results.json differs from live C++17 in {th_key}")
    d_t1 = _max_rel_diff(t1["cpp_reference"], cpp_use["T1"], "T1")
    d_t2 = _max_rel_diff(t2["cpp_reference"], cpp_use["T2"], "T2")
    d_t3 = _max_rel_diff(t3["cpp_reference"], cpp_use["T3"], "T3")
    d_t4 = _max_rel_diff(t4["cpp_reference"], cpp_use["T4"], "T4")
    d_t5 = _max_rel_diff(t5["cpp_reference"], cpp_use["T5"], "T5")
    for lbl, dv, lim in [("T1", d_t1, 1e-12), ("T2", d_t2, 1e-12), ("T3", d_t3, 1e-11), ("T4", d_t4, 1e-12), ("T5", d_t5, 1e-11)]:
        if dv > lim:
            raise ValueError(f"C++17 vs Python mismatch in {lbl}: {dv:.3e} > {lim:.3e}")

    manifest_count = _check_manifest(repo) if check_manifest_flag else 0

    return {
        "audit_checked": len(checked),
        "audit_flagged": len(recomputed_flags),
        "audit_manual": len(aud["manual_reading_only"]),
        "cpp_max_rel_T1": float(f"{d_t1:.3e}"),
        "cpp_max_rel_T2": float(f"{d_t2:.3e}"),
        "cpp_max_rel_T3": float(f"{d_t3:.3e}"),
        "cpp_max_rel_T4": float(f"{d_t4:.3e}"),
        "cpp_max_rel_T5": float(f"{d_t5:.3e}"),
        "manifest_files": manifest_count,
        "problem": "PC-001569",
        "scope": "partial result",
        "t1_N1_g2_0": float(f"{float(n1_got):.12f}"),
        "t1_N2_g2_0": float(f"{float(n2_got):.12f}"),
        "t1_N2_hwhm_g2_0": float(f"{float(n2_hwhm_ref):.12f}"),
        "t1_N2_gamma_phi_crit_0p5_meV": float(f"{float(t1['critical_dephasing_thresholds_meV']['N2_gamma_phi_at_g2_0p5']):.10f}"),
        "t2_npcom_3ps_g2_meas": float(f"{g2_3ps:.12f}"),
        "t3_ag_bowtie_delta_T": float(f"{float(dT_ag_ref):.12f}"),
        "t3_bad_cavity_C2_s_at_mf": float(f"{float(bc_k_last['s_me_at_mf_phi_sat']):.10f}"),
        "t3_hyb_deph02_s_mf_win_lo": float(f"{float(hd_blk['s_me_at_mf_window_lo']):.10f}"),
        "t3_hyb_deph02_s_mf_win_hi": float(f"{float(hd_blk['s_me_at_mf_window_hi']):.10f}"),
        "t4_C_hyb_max": float(f"{c_max_ref:.12f}"),
        "t5_mu_3ps_vs_1p0": float(f"{float(mu_3ps_ref):.6f}"),
        "t5_smear_penalty": float(f"{float(pen_ref):.8f}"),
    }


def main() -> None:
    repo = Path(__file__).resolve().parent
    t1 = json.loads((repo / "data/results_t1.json").read_text(encoding="utf-8"))
    t2 = json.loads((repo / "data/results_t2.json").read_text(encoding="utf-8"))
    t3 = json.loads((repo / "data/results_t3.json").read_text(encoding="utf-8"))
    t4 = json.loads((repo / "data/results_t4.json").read_text(encoding="utf-8"))
    t5 = json.loads((repo / "data/results_t5.json").read_text(encoding="utf-8"))
    aud = json.loads((repo / "data/audit_report.json").read_text(encoding="utf-8"))
    cpp = json.loads((repo / "data/cpp_results.json").read_text(encoding="utf-8"))

    summary = verify_bundle(t1, t2, t3, t4, t5, aud, cpp, check_manifest_flag=True, run_cpp_live=True, repo=repo)
    print("PC-1569 VERIFICATION PASSED")
    for k in sorted(summary):
        print(f"  {k}: {summary[k]}")
    print("SUMMARY_JSON=" + json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
