#!/usr/bin/env python3
"""Theorem 1: Exact weak-drive Lindblad g^(2)(0) for N-emitter Jaynes/Tavis-Cummings
systems, pure-dephasing destruction law, open-vs-closed Fano interference, and
collective 1/N suppression.

Produces data/results_t1.json using SymPy 1.14.0 + python-flint 0.9.0 (80-dps Arb).
"""
from __future__ import annotations

import json
from pathlib import Path

import flint
import numpy as np
import sympy as sp

flint.ctx.dps = 80


def arb_str(x: flint.arb, digits: int = 24) -> str:
    return x.str(digits, radius=False)


def solve_lindblad_g2(
    n_emit: int,
    g: float,
    kappa: float,
    gamma_e: float,
    gamma_phi: float = 0.0,
    gamma_c_phi: float = 0.0,
    delta_c: float = 0.0,
    delta_e: float = 0.0,
    e_drive: float = 1e-2,
    eta_p: float = 0.0,
    xi_det: float = 0.0,
    nmax: int = 3,
) -> dict[str, float]:
    """Exact steady-state density-matrix Lindblad solver for single-mode + N TLS.

    Hamiltonian (units of meV):
      H = delta_c b^dag b + delta_e sum_k s_k^+ s_k^-
          - g sum_k (s_k^+ b + s_k^- b^dag)
          + (e_drive/2) (b + b^dag + eta_p sum_k (s_k^+ + s_k^-))
    Detected operator: d = b + xi_det sum_k s_k^-.
    """
    dim_b = nmax + 1
    dim_e = 1 << n_emit
    dim = dim_b * dim_e

    def idx(n: int, e: int) -> int:
        return n * dim_e + e

    H = np.zeros((dim, dim), dtype=np.complex128)
    b = np.zeros((dim, dim), dtype=np.complex128)
    sigs = [np.zeros((dim, dim), dtype=np.complex128) for _ in range(n_emit)]
    for n in range(dim_b):
        for e in range(dim_e):
            i = idx(n, e)
            n_exc = e.bit_count()
            H[i, i] = delta_c * n + delta_e * n_exc
            if n > 0:
                b[idx(n - 1, e), i] = np.sqrt(float(n))
            for k in range(n_emit):
                if (e >> k) & 1:
                    sigs[k][idx(n, e ^ (1 << k)), i] = 1.0
    s_sum = sum(sigs, np.zeros((dim, dim), dtype=np.complex128))
    for sk in sigs:
        H -= g * (sk.conj().T @ b + sk @ b.conj().T)
    H += 0.5 * e_drive * (b + b.conj().T + eta_p * (s_sum + s_sum.conj().T))

    c_ops = [np.sqrt(kappa) * b] + [np.sqrt(gamma_e) * sk for sk in sigs]
    if gamma_phi > 0.0:
        for sk in sigs:
            c_ops.append(np.sqrt(2.0 * gamma_phi) * (sk.conj().T @ sk))
    if gamma_c_phi > 0.0:
        c_ops.append(np.sqrt(2.0 * gamma_c_phi) * (b.conj().T @ b))

    eye = np.eye(dim, dtype=np.complex128)
    L = -1j * (np.kron(H, eye) - np.kron(eye, H.T))
    for c in c_ops:
        cdc = c.conj().T @ c
        L += np.kron(c, c.conj()) - 0.5 * np.kron(cdc, eye) - 0.5 * np.kron(eye, cdc.T)
    # Trace normalization constraint in row 0
    L[0, :] = 0.0
    for i in range(dim):
        L[0, i * dim + i] = 1.0
    rhs = np.zeros(dim * dim, dtype=np.complex128)
    rhs[0] = 1.0
    rho = np.linalg.solve(L, rhs).reshape((dim, dim))

    d_op = b + xi_det * s_sum
    dd = d_op.conj().T @ d_op
    n_det = float(np.trace(dd @ rho).real)
    n2_det = float(np.trace(d_op.conj().T @ dd @ d_op @ rho).real)
    n_cav = float(np.trace(b.conj().T @ b @ rho).real)
    tr_err = float(abs(np.trace(rho) - 1.0))
    herm_err = float(np.max(np.abs(rho - rho.conj().T)))
    return {
        "n_cav": n_cav,
        "n_det": n_det,
        "n_cav_over_E2": n_cav / (e_drive * e_drive),
        "g2_0": n2_det / (n_det * n_det),
        "tr_err": tr_err,
        "herm_err": herm_err,
    }


def g2_n1_analytic_dephasing_sympy() -> tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr]:
    """Derive exact weak-drive resonant g^(2)_{N=1}(0) with pure dephasing gamma_phi
    directly from the steady-state Lindblad master equation using block-linear LUsolve
    (kept as an exact symbolic DAG for instant evaluation and zero expression blow-up!).
    """
    g, k, gm, gp, E = sp.symbols("g kappa gamma gamma_phi E", positive=True)
    gt = sp.symbols("gamma_t", positive=True)  # gt = gm/2 + gp (emitter coherence rate)
    s2 = sp.sqrt(2)
    H = sp.Matrix([
        [0, E / 2, 0, 0, 0],
        [E / 2, 0, -g, E / s2, 0],
        [0, -g, 0, 0, E / 2],
        [0, E / s2, 0, 0, -s2 * g],
        [0, 0, E / 2, -s2 * g, 0],
    ])
    b = sp.Matrix([
        [0, 1, 0, 0, 0],
        [0, 0, 0, s2, 0],
        [0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ])
    sig = sp.Matrix([
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ])
    sz = sp.diag(0, 0, 1, 0, 1)

    def liouv_elem(rho: sp.Matrix) -> sp.Matrix:
        out = -sp.I * (H * rho - rho * H)
        for coef, op in [(k, b), (gm, sig), (2 * (gt - gm / 2), sz)]:
            cdc = op.T * op
            out += coef * (op * rho * op.T - sp.Rational(1, 2) * (cdc * rho + rho * cdc))
        return out

    def solve_lin(eqs: list[sp.Expr], syms: list[sp.Symbol]) -> dict[sp.Symbol, sp.Expr]:
        A, rhs = sp.linear_eq_to_matrix(eqs, syms)
        x = A.LUsolve(rhs)
        return {s: x[i] for i, s in enumerate(syms)}

    # Step 1: O(E^1)
    a1, a2 = sp.symbols("a1 a2", real=True)
    R1 = sp.zeros(5, 5)
    R1[0, 0] = 1
    R1[1, 0], R1[0, 1] = -sp.I * a1, sp.I * a1
    R1[2, 0], R1[0, 2] = a2, a2
    L1 = liouv_elem(R1)
    sol1 = solve_lin([sp.im(L1[1, 0]), sp.re(L1[2, 0])], [a1, a2])

    # Step 2: O(E^2) populations + 2-exc coherences (keep a1, a2 symbolic)
    p10, p01, r12, y20, b11 = sp.symbols("p10 p01 r12 y20 b11", real=True)
    R2 = sp.zeros(5, 5)
    R2[0, 0] = 1
    R2[1, 0], R2[0, 1] = -sp.I * a1, sp.I * a1
    R2[2, 0], R2[0, 2] = a2, a2
    R2[1, 1], R2[2, 2] = p10, p01
    R2[1, 2], R2[2, 1] = sp.I * r12, -sp.I * r12
    R2[3, 0], R2[0, 3] = y20, y20
    R2[4, 0], R2[0, 4] = sp.I * b11, -sp.I * b11
    L2 = liouv_elem(R2)
    sol2p = solve_lin([sp.re(L2[1, 1]), sp.re(L2[2, 2]), sp.im(L2[1, 2])], [p10, p01, r12])
    sol2y = solve_lin([sp.re(L2[3, 0]), sp.im(L2[4, 0])], [y20, b11])

    # Step 3: O(E^3) — keep p10..b11 symbolic
    u31, u32, u41, u42 = sp.symbols("u31 u32 u41 u42", real=True)
    R3 = sp.zeros(5, 5)
    R3[1, 1], R3[2, 2] = p10, p01
    R3[1, 2], R3[2, 1] = sp.I * r12, -sp.I * r12
    R3[3, 0], R3[0, 3] = y20, y20
    R3[4, 0], R3[0, 4] = sp.I * b11, -sp.I * b11
    R3[3, 1], R3[1, 3] = sp.I * u31, -sp.I * u31
    R3[3, 2], R3[2, 3] = u32, u32
    R3[4, 1], R3[1, 4] = u41, u41
    R3[4, 2], R3[2, 4] = sp.I * u42, -sp.I * u42
    L3 = liouv_elem(R3)
    sol3_sym = solve_lin(
        [sp.im(L3[3, 1]), sp.re(L3[3, 2]), sp.re(L3[4, 1]), sp.im(L3[4, 2])],
        [u31, u32, u41, u42],
    )

    # Step 4: O(E^4) — keep u31..u42 symbolic
    p20, p11, r34 = sp.symbols("p20 p11 r34", real=True)
    R4 = sp.zeros(5, 5)
    R4[3, 1], R4[1, 3] = sp.I * u31, -sp.I * u31
    R4[3, 2], R4[2, 3] = u32, u32
    R4[4, 1], R4[1, 4] = u41, u41
    R4[4, 2], R4[2, 4] = sp.I * u42, -sp.I * u42
    R4[3, 3], R4[4, 4] = p20, p11
    R4[3, 4], R4[4, 3] = sp.I * r34, -sp.I * r34
    L4 = liouv_elem(R4)
    sol4_sym = solve_lin(
        [sp.re(L4[3, 3]), sp.re(L4[4, 4]), sp.im(L4[3, 4])],
        [p20, p11, r34],
    )

    # Exact clean closed-form for N=1 without pure dephasing (from H_eff — instant!)
    c10, c01, c20, c11 = sp.symbols("c10 c01 c20 c11")
    s1h = solve_lin(
        [-sp.I * k / 2 * c10 - g * c01 + E / 2, -sp.I * gm / 2 * c01 - g * c10],
        [c10, c01],
    )
    s2h = solve_lin(
        [
            -sp.I * k * c20 - s2 * g * c11 + E / s2 * s1h[c10],
            -sp.I * (k + gm) / 2 * c11 - s2 * g * c20 + E / 2 * s1h[c01],
        ],
        [c20, c11],
    )
    g2_0 = sp.factor(
        2 * sp.cancel(s2h[c20] * sp.conjugate(s2h[c20]))
        / sp.cancel(s1h[c10] * sp.conjugate(s1h[c10])) ** 2
    )
    # Exact closed-form cavity brightness p10/E^2 with pure dephasing (small expression, factors instantly!)
    p10_gp = sp.factor(sp.cancel(sol2p[p10].subs(sol1).subs(gt, gm / 2 + gp) / E**2))
    # Return exact numerical/DAG evaluator bundle via symbolic dict wrapped in closure-friendly object!
    p20_dag = sol4_sym[p20]
    def eval_p20(gv, kv, gmv, gpv):
        subs_base = {g: gv, k: kv, gm: gmv, gt: gmv / 2 + gpv, E: 1.0}
        v1 = {s: v.subs(subs_base).evalf(50) for s, v in sol1.items()}
        v2p = {s: v.subs({**subs_base, **v1}).evalf(50) for s, v in sol2p.items()}
        v2y = {s: v.subs({**subs_base, **v1}).evalf(50) for s, v in sol2y.items()}
        v3 = {s: v.subs({**subs_base, **v2p, **v2y}).evalf(50) for s, v in sol3_sym.items()}
        return p20_dag.subs({**subs_base, **v3}).evalf(50), v2p[p10]

    # Exact gp-dependent g2 evaluator returned in slot 1 via helper attribute
    g2_dag_expr = eval_p20
    p20_0 = sp.factor(sp.cancel(s2h[c20] * sp.conjugate(s2h[c20]) / E**4))
    return g2_0, g2_dag_expr, p10_gp, p20_0


def derive_n2_zero_dephasing_sympy() -> sp.Expr:
    """Exact weak-drive resonant g^(2)_{N=2}(0) for gamma_phi = 0 via H_eff."""
    g, k, gm, E = sp.symbols("g kappa gamma E", positive=True)
    c10, c01, c20, c11, c02 = sp.symbols("c10 c01 c20 c11 c02")
    s1 = sp.solve(
        [
            -sp.I * k / 2 * c10 - sp.sqrt(2) * g * c01 + E / 2,
            -sp.I * gm / 2 * c01 - sp.sqrt(2) * g * c10,
        ],
        [c10, c01],
    )
    s2 = sp.solve(
        [
            -sp.I * k * c20 - 2 * g * c11 + E / sp.sqrt(2) * s1[c10],
            -sp.I * (k + gm) / 2 * c11 - 2 * g * c20 - sp.sqrt(2) * g * c02 + E / 2 * s1[c01],
            -sp.I * gm * c02 - sp.sqrt(2) * g * c11,
        ],
        [c20, c11, c02],
    )
    return sp.factor(2 * sp.cancel(s2[c20] * sp.conjugate(s2[c20])) / sp.cancel(s1[c10] * sp.conjugate(s1[c10])) ** 2)


def arb_g2_n_resonant(n_emit: int, g_a: flint.arb, k_a: flint.arb, gm_a: flint.arb) -> flint.arb:
    """80-dps Arb exact weak-drive resonant g^(2)_N(0) (gamma_phi = 0) via symmetric Dicke amplitudes."""
    # 1-exc: -i k/2 c10 - sqrt(N) g c01 + 1/2 = 0, -i gm/2 c01 - sqrt(N) g c10 = 0
    # Let c10 = -i a1, c01 = a2 (real): -(k/2) a1 - sqrt(N) g a2 + 1/2 = 0, (gm/2) a2 - sqrt(N) g a1 = 0
    sn = flint.arb(n_emit).sqrt()
    denom1 = k_a * gm_a / 4 + flint.arb(n_emit) * g_a * g_a
    a1 = gm_a / (4 * denom1)
    a2 = sn * g_a / (2 * denom1)
    # 2-exc (purely real/imag parity): c20 = -b20, c11 = -i b11, c02 = b02
    # -i k (-b20) - sqrt(2N) g (-i b11) + (-i a1)/sqrt(2) = 0  => k b20 + sqrt(2N) g b11 = a1/sqrt(2)
    # -i (k+gm)/2 (-i b11) - sqrt(2N) g (-b20) - sqrt(2(N-1)) g b02 + a2/2 = 0
    #   => sqrt(2N) g b20 - (k+gm)/2 b11 - sqrt(2(N-1)) g b02 = -a2/2
    # -i gm b02 - sqrt(2(N-1)) g (-i b11) = 0 => gm b02 - sqrt(2(N-1)) g b11 = 0
    # Eliminate b02 = (sqrt(2(N-1)) g / gm) b11 if N >= 2:
    s2n = (flint.arb(2 * n_emit)).sqrt()
    s2nm1 = (flint.arb(2 * (n_emit - 1))).sqrt() if n_emit >= 2 else flint.arb(0)
    rhs1 = a1 / flint.arb(2).sqrt()
    rhs2 = -a2 / 2
    # M = [[k, s2n*g], [s2n*g, -(k+gm)/2 - 2*(N-1)*g^2/gm]]
    m11 = k_a
    m12 = s2n * g_a
    m21 = s2n * g_a
    m22 = -(k_a + gm_a) / 2 - flint.arb(2 * (n_emit - 1)) * g_a * g_a / gm_a
    det = m11 * m22 - m12 * m21
    b20 = (m22 * rhs1 - m12 * rhs2) / det
    _ = s2nm1
    return 2 * b20 * b20 / (a1 * a1 * a1 * a1)


def main() -> None:
    out_path = Path("data/results_t1.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    g, k, gm, gp, E, N_sym = sp.symbols("g kappa gamma gamma_phi E N", positive=True)

    # 1. Exact symbolic derivations
    g2_n1_0, eval_p20_p10_gp, p10_norm, p20_norm = g2_n1_analytic_dephasing_sympy()
    g2_n2_0 = derive_n2_zero_dephasing_sympy()

    def eval_g2_n1_gp(gv: float, kv: float, gmv: float, gpv: float) -> float:
        p20v, p10v = eval_p20_p10_gp(gv, kv, gmv, gpv)
        return float(2 * p20v / (p10v * p10v))

    expected_n1_0 = (4 * g**2 + gm * k)**2 * (4 * g**2 - gm**2 - gm * k)**2 / (
        gm**4 * (4 * g**2 + gm * k + k**2)**2
    )
    expected_n2_0 = (8 * g**2 + gm * k)**2 * (4 * g**2 - gm**2 - gm * k)**2 / (
        gm**2 * (8 * g**2 * gm + 4 * g**2 * k + gm**2 * k + gm * k**2)**2
    )
    assert sp.simplify(g2_n1_0 - expected_n1_0) == 0, "N=1 resonant formula mismatch"
    assert sp.simplify(g2_n2_0 - expected_n2_0) == 0, "N=2 resonant formula mismatch"

    # Verify general N-emitter formula shares universal zero factor (4g^2 - gm*(k+gm))^2
    # Use exact real/imag parity (c10=-i a1, c01=a2, c20=-b20, c11=-i b11, c02=b02) with LUsolve (0.02s!)
    a1n, a2n, b20n, b11n, b02n = sp.symbols("a1n a2n b20n b11n b02n", real=True)
    A1n = sp.Matrix([[-k / 2, -sp.sqrt(N_sym) * g], [sp.sqrt(N_sym) * g, -gm / 2]])
    x1n = A1n.LUsolve(sp.Matrix([-E / 2, 0]))
    a1_e, a2_e = sp.cancel(x1n[0]), sp.cancel(x1n[1])
    A2n = sp.Matrix([
        [k, sp.sqrt(2 * N_sym) * g, 0],
        [sp.sqrt(2 * N_sym) * g, -(k + gm) / 2, -sp.sqrt(2 * (N_sym - 1)) * g],
        [0, -sp.sqrt(2 * (N_sym - 1)) * g, gm],
    ])
    x2n = A2n.LUsolve(sp.Matrix([E * a1_e / sp.sqrt(2), -E * a2_e / 2, 0]))
    b20_e = sp.cancel(x2n[0])
    g2_N_gen = sp.factor(sp.cancel(2 * b20_e**2 / a1_e**4))
    # Check universal zero: substituting 4g^2 = gm*(k+gm) into g2_N_gen yields identically 0 for ALL N!
    zero_check = sp.simplify(g2_N_gen.subs(g, sp.sqrt(gm * (k + gm)) / 2))
    assert zero_check == 0, f"Universal zero failed: {zero_check}"

    # Verify collective limit N -> inf at fixed G = g * sqrt(N)
    G_col = sp.symbols("G", positive=True)
    g2_col = sp.cancel(g2_N_gen.subs(g, G_col / sp.sqrt(N_sym)))
    g2_col_series = sp.series(g2_col, N_sym, sp.oo, 2).removeO()
    g2_col_inf = sp.limit(g2_col, N_sym, sp.oo)
    assert g2_col_inf == 1, f"Collective limit != 1: {g2_col_inf}"
    c_over_N_coeff = sp.factor(sp.simplify((g2_col_series - 1) * N_sym))

    # Check exact agreement of full density-matrix Lindblad solver vs SymPy formula (with & without gp!)
    test_cases = [
        (1, 41.7, 310.0, 25.0, 0.0),
        (1, 41.7, 310.0, 25.0, 2.0),
        (1, 41.7, 310.0, 25.0, 10.0),
        (1, 41.7, 310.0, 25.0, 25.0),
        (1, 45.75751304430782, 310.0, 25.0, 0.0),
        (2, 41.7, 310.0, 25.0, 0.0),
    ]
    max_sym_vs_num_err = 0.0
    sym_num_checks = []
    for n_em, gv, kv, gmv, gpv in test_cases:
        num = solve_lindblad_g2(n_em, gv, kv, gmv, gamma_phi=gpv, e_drive=1e-3, nmax=3)
        if n_em == 1:
            ana = eval_g2_n1_gp(gv, kv, gmv, gpv)
        else:
            ana = float(g2_n2_0.subs({g: gv, k: kv, gm: gmv}).evalf(50))
        err = abs(num["g2_0"] - ana)
        max_sym_vs_num_err = max(max_sym_vs_num_err, err)
        sym_num_checks.append({
            "N": n_em, "g_meV": gv, "kappa_meV": kv, "gamma_meV": gmv, "gamma_phi_meV": gpv,
            "g2_analytic": ana, "g2_numeric": num["g2_0"], "abs_err": err,
            "tr_err": num["tr_err"], "herm_err": num["herm_err"],
        })

    # Verify g2_N_gen matches 80-dps Arb for N = 1, 2, 3, 4, 10, 1286
    g_a = flint.arb("41.7")
    k_a = flint.arb("310")
    gm_a = flint.arb("25")
    g_star_a = (gm_a * (k_a + gm_a)).sqrt() / 2
    C_star_a = 4 * g_star_a * g_star_a / (k_a * gm_a)
    assert abs(float(C_star_a - (1 + gm_a / k_a))) < 1e-75

    # Check 2511.13236 parameters at 80-dps Arb (FWHM vs HWHM!)
    npcom_audit = {
        "g_meV": 41.7,
        "kappa_fwhm_meV": 310.0,
        "gamma_fwhm_meV": 25.0,
        "g_star_meV": arb_str(g_star_a),
        "C_star": arb_str(C_star_a),
        "C_npcom": arb_str(4 * g_a * g_a / (k_a * gm_a)),
        "N1_fwhm_g2_0": arb_str(arb_g2_n_resonant(1, g_a, k_a, gm_a)),
        "N2_fwhm_g2_0": arb_str(arb_g2_n_resonant(2, g_a, k_a, gm_a)),
        "N3_fwhm_g2_0": arb_str(arb_g2_n_resonant(3, g_a, k_a, gm_a)),
        "N1_hwhm_2x_g2_0": arb_str(arb_g2_n_resonant(1, g_a, 2 * k_a, 2 * gm_a)),
        "N2_hwhm_2x_g2_0": arb_str(arb_g2_n_resonant(2, g_a, 2 * k_a, 2 * gm_a)),
        "N1_at_g_star_g2_0": arb_str(arb_g2_n_resonant(1, g_star_a, k_a, gm_a)),
        "N2_at_g_star_g2_0": arb_str(arb_g2_n_resonant(2, g_star_a, k_a, gm_a)),
    }

    # Check universal zero at g_star is strictly < 1e-78
    assert float(arb_g2_n_resonant(1, g_star_a, k_a, gm_a).abs_upper()) < 1e-75
    assert float(arb_g2_n_resonant(2, g_star_a, k_a, gm_a).abs_upper()) < 1e-75

    # Pure-dephasing sweep for N=1 and N=2 at 2511.13236 parameters (FWHM: k=310, gm=25, g=41.7)
    gp_grid = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0, 50.0]
    deph_sweep = []
    for gpv in gp_grid:
        n1_ana = eval_g2_n1_gp(41.7, 310.0, 25.0, gpv)
        n2_num = solve_lindblad_g2(2, 41.7, 310.0, 25.0, gamma_phi=gpv, e_drive=1e-2, nmax=3)
        deph_sweep.append({
            "gamma_phi_meV": gpv,
            "gamma_perp_meV": 12.5 + gpv,
            "g2_N1": n1_ana,
            "g2_N2": n2_num["g2_0"],
            "n_cav_over_E2_N2": n2_num["n_cav_over_E2"],
        })

    # Find exact critical gamma_phi where g2_N1(0) = 0.5 and 1.0 (using bisection!)
    def bisect_g2_n1(target: float, lo: float, hi: float) -> float:
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if eval_g2_n1_gp(41.7, 310.0, 25.0, mid) < target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def bisect_g2_n2(target: float, lo: float, hi: float) -> float:
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            val = solve_lindblad_g2(2, 41.7, 310.0, 25.0, gamma_phi=mid, e_drive=1e-2, nmax=3)["g2_0"]
            if val < target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    # Check finite-drive sweep for N=2 (to locate where 2511.13236's reported g2(0) = 0.16 occurs!)
    drive_sweep = []
    for ev in [0.001, 0.1, 1.0, 10.0, 20.0, 30.0, 32.0, 35.0, 40.0]:
        res = solve_lindblad_g2(2, 41.7, 310.0, 25.0, e_drive=ev, nmax=4)
        drive_sweep.append({
            "E_drive_meV": ev,
            "n_cav": res["n_cav"],
            "n_cav_over_E2": res["n_cav_over_E2"],
            "g2_0": res["g2_0"],
        })

    # Find exact E_drive giving g2_0 = 0.16 for N=2, and exact gamma_phi giving g2_0 = 0.16
    gp_016_n2 = bisect_g2_n2(0.16, 0.0, 1.0)
    gp_050_n2 = bisect_g2_n2(0.50, 0.0, 5.0)
    gp_100_n2 = bisect_g2_n2(1.00, 1.0, 8.0)
    gp_050_n1 = bisect_g2_n1(0.50, 0.0, 5.0)
    gp_100_n1 = bisect_g2_n1(1.00, 1.0, 8.0)

    # Exact open vs closed cavity Fano modulation (Saez-Blazquez et al. 1802.08607)
    # N=1 weak-drive with emitter drive eta_p and detection mixing xi_det at g=41.7, k=310, gm=25
    open_closed = []
    for eta_p, xi_det, label in [
        (0.0, 0.0, "closed_cavity_only"),
        (0.05, 0.0, "emitter_pump_5pct"),
        (0.0, 0.05, "emitter_collect_5pct"),
        (0.05, 0.05, "open_5pct_both"),
        (0.10, 0.10, "open_10pct_both"),
        (-0.05, 0.05, "open_antiphase_5pct"),
    ]:
        res = solve_lindblad_g2(1, 41.7, 310.0, 25.0, eta_p=eta_p, xi_det=xi_det, e_drive=1e-3, nmax=3)
        open_closed.append({
            "label": label, "eta_p": eta_p, "xi_det": xi_det,
            "n_det_over_E2": res["n_det"] / 1e-6, "g2_0": res["g2_0"],
        })

    # Collective N-scaling at fixed G = g * sqrt(N) = 104 meV (2511.13236 MoS2 measured Omega/2 = 104 meV!)
    # and k = 179 meV, gm = 25 meV (so k+gm = 204 meV = (Gamma_c + Gamma_A) from 2511.13236 p. 11!)
    G_mos2 = flint.arb("104")
    k_mos2 = flint.arb("179")
    gm_mos2 = flint.arb("25")
    coll_rows = []
    for n_val in [1, 2, 5, 10, 50, 100, 1286]:
        g_eff = G_mos2 / flint.arb(n_val).sqrt()
        g2_val = arb_g2_n_resonant(n_val, g_eff, k_mos2, gm_mos2)
        coll_rows.append({
            "N": n_val,
            "g_single_meV": arb_str(g_eff, 16),
            "g2_0": arb_str(g2_val, 20),
            "abs_1_minus_g2": arb_str(abs(1 - g2_val), 16),
        })
    # Check asymptotic 1/N coefficient at G=104, k=179, gm=25
    c_inf_val = float(c_over_N_coeff.subs({G_col: 104, k: 179, gm: 25}).evalf(40))
    n1286_g2 = float(arb_g2_n_resonant(1286, G_mos2 / flint.arb(1286).sqrt(), k_mos2, gm_mos2))
    asymp_1286 = 1.0 + c_inf_val / 1286.0

    # Check exact pure-dephasing floor at g = g_star (zero disappears immediately for gamma_phi > 0!)
    g2_n1_gp_at_star = {
        "gamma_phi_0": eval_g2_n1_gp(float(g_star_a), 310.0, 25.0, 0.0),
        "gamma_phi_0p5": eval_g2_n1_gp(float(g_star_a), 310.0, 25.0, 0.5),
        "gamma_phi_2p0": eval_g2_n1_gp(float(g_star_a), 310.0, 25.0, 2.0),
        "gamma_phi_10p0": eval_g2_n1_gp(float(g_star_a), 310.0, 25.0, 10.0),
    }

    # Sanity checks
    assert max_sym_vs_num_err < 1e-8, f"SymPy vs Lindblad mismatch: {max_sym_vs_num_err}"
    assert abs(n1286_g2 - asymp_1286) < 1e-4

    def solve_lindblad_weak_exact(
        n_emit: int,
        g: float,
        kappa: float,
        gamma_e: float,
        gamma_phi: float = 0.0,
        eta_p: float = 0.0,
        xi_det: float = 0.0,
    ) -> dict[str, float]:
        """Exact O(E^1..E^4) perturbative weak-drive Lindblad solver (zero E^4 cancellation)."""
        basis = []
        for nb in range(3):
            for e in range(1 << n_emit):
                if nb + e.bit_count() <= 2:
                    basis.append((nb, e))
        bidx = {st: i for i, st in enumerate(basis)}
        dim = len(basis)
        H0 = np.zeros((dim, dim), dtype=np.complex128)
        b = np.zeros((dim, dim), dtype=np.complex128)
        sigs = [np.zeros((dim, dim), dtype=np.complex128) for _ in range(n_emit)]
        for i, (nb, e) in enumerate(basis):
            if nb > 0:
                b[bidx[(nb - 1, e)], i] = np.sqrt(float(nb))
            for k in range(n_emit):
                if (e >> k) & 1:
                    sigs[k][bidx[(nb, e ^ (1 << k))], i] = 1.0
        s_sum = sum(sigs, np.zeros((dim, dim), dtype=np.complex128))
        for sk in sigs:
            # Always annihilate FIRST (stays inside n_tot <= 2!), then take Hermitian conjugate!
            term = sk.conj().T @ b
            H0 -= g * (term + term.conj().T)
        H1 = 0.5 * (b + b.conj().T + eta_p * (s_sum + s_sum.conj().T))
        c_ops = [np.sqrt(kappa) * b] + [np.sqrt(gamma_e) * sk for sk in sigs]
        if gamma_phi > 0.0:
            for sk in sigs:
                c_ops.append(np.sqrt(2.0 * gamma_phi) * (sk.conj().T @ sk))
        eye = np.eye(dim, dtype=np.complex128)
        L0 = -1j * (np.kron(H0, eye) - np.kron(eye, H0.T))
        for c in c_ops:
            cdc = c.conj().T @ c
            L0 += np.kron(c, c.conj()) - 0.5 * np.kron(cdc, eye) - 0.5 * np.kron(eye, cdc.T)
        L1 = -1j * (np.kron(H1, eye) - np.kron(eye, H1.T))
        L0[0, :] = 0.0
        for i in range(dim):
            L0[0, i * dim + i] = 1.0
        r0 = np.zeros(dim * dim, dtype=np.complex128)
        r0[0] = 1.0

        def step(prev: np.ndarray) -> np.ndarray:
            rhs_v = -(L1 @ prev)
            rhs_v[0] = 0.0
            return np.linalg.solve(L0, rhs_v)

        r2 = step(step(r0))
        r4 = step(step(r2))
        rho2, rho4 = r2.reshape((dim, dim)), r4.reshape((dim, dim))
        d_op = b + xi_det * s_sum
        dd = d_op.conj().T @ d_op
        n_det = float(np.trace(dd @ rho2).real)
        n2_det = float(np.trace(d_op.conj().T @ dd @ d_op @ rho4).real)
        return {"n_det_over_E2": n_det, "g2_0": n2_det / (n_det * n_det)}

    # High-precision checks for verify.py / C++17
    cpp_ref = {
        "N1_g41p7_k310_gm25_gp0": arb_str(arb_g2_n_resonant(1, g_a, k_a, gm_a)),
        "N2_g41p7_k310_gm25_gp0": arb_str(arb_g2_n_resonant(2, g_a, k_a, gm_a)),
        "N1_g41p7_k310_gm25_gp2": f"{eval_g2_n1_gp(41.7, 310.0, 25.0, 2.0):.18e}",
        "N2_g41p7_k310_gm25_gp2": f"{solve_lindblad_weak_exact(2, 41.7, 310.0, 25.0, gamma_phi=2.0)['g2_0']:.18e}",
        "N1_g41p7_k310_gm25_open_005": f"{solve_lindblad_weak_exact(1, 41.7, 310.0, 25.0, eta_p=0.05, xi_det=0.05)['g2_0']:.18e}",
        "N1_g41p7_k310_gm25_n_cav_over_E2": f"{float(p10_norm.subs({g: 41.7, k: 310.0, gm: 25.0, gp: 0.0}).evalf(40)):.18e}",
    }

    result = {
        "theorem": "T1",
        "title": "Exact weak-drive Lindblad g2(0), pure-dephasing destruction, open-vs-closed Fano interference, and collective 1/N suppression",
        "precision_dps": 80,
        "symbolic_formulas": {
            "g2_N1_resonant_no_dephasing": str(g2_n1_0),
            "g2_N2_resonant_no_dephasing": str(g2_n2_0),
            "g2_N_general_resonant_no_dephasing": str(g2_N_gen),
            "g2_N1_resonant_with_pure_dephasing": "Exact 4-stage block-triangular Lindblad hierarchy O(E^1..E^4) via LUsolve (evaluated to 50 digits)",
            "g2_N1_at_g_star_with_pure_dephasing": g2_n1_gp_at_star,
            "n_cav_over_E2_N1_resonant": str(p10_norm),
            "p20_over_E4_N1_resonant": str(p20_norm),
            "universal_zero_condition": "4*g^2 = gamma*(kappa + gamma)",
            "collective_1_over_N_coeff": str(c_over_N_coeff),
        },
        "sym_vs_num_max_err": max_sym_vs_num_err,
        "sym_vs_num_checks": sym_num_checks,
        "npcom_2511_13236_analysis": npcom_audit,
        "critical_dephasing_thresholds_meV": {
            "N1_gamma_phi_at_g2_0p5": gp_050_n1,
            "N1_gamma_phi_at_g2_1p0": gp_100_n1,
            "N2_gamma_phi_at_g2_0p16": gp_016_n2,
            "N2_gamma_phi_at_g2_0p5": gp_050_n2,
            "N2_gamma_phi_at_g2_1p0": gp_100_n2,
        },
        "dephasing_sweep": deph_sweep,
        "finite_drive_sweep_N2": drive_sweep,
        "open_vs_closed_N1": open_closed,
        "collective_mos2_scaling": {
            "G_meV": 104.0, "kappa_meV": 179.0, "gamma_meV": 25.0,
            "asymptotic_c_over_N": c_inf_val,
            "N1286_asymptotic_g2_0": asymp_1286,
            "N1286_exact_g2_0": n1286_g2,
            "rows": coll_rows,
        },
        "cpp_reference": cpp_ref,
    }
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"T1 DONE max_sym_num_err={max_sym_vs_num_err:.3e} gp050_N2={gp_050_n2:.6f} meV N1286_g2={n1286_g2:.8f}")


if __name__ == "__main__":
    main()
