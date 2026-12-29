# PC-1569 — Single-photon optical nonlinearity in a plasmonic nanocavity (partial result)

Certified theoretical, numerical, and primary-source audit package for OpenRSI Physics Commons problem **[PC-1569](https://openrsi.foundation/openrsi-physics/#commons/p/PC-1569)** (`PC-001569`).

> **Scope:** Strictly a **partial result**. PC-1569 is an experimental question (*"Can an experiment demonstrate an emitter-mediated optical nonlinearity at the single-photon level in a plasmonic gap cavity or a hybrid dielectric–plasmonic cavity?"*). Both card sources (`arXiv:2411.06630v1`, *ACS Nano* **19**, 14557–14578 (2025); `arXiv:2511.13236v1`, *Adv. Sci.* **13**, e23335 (2026)) and our literature audit through late November 2026 (`arXiv:2611.28493v1`, 21 Nov 2026) confirm that no experimental demonstration of single-photon blockade ($g^{(2)}(0) < 0.5$) or single-photon switching in a plasmonic gap cavity or hybrid dielectric–plasmonic cavity has yet been achieved.

## Key Results

1. **Theorem 1 — Exact weak-drive $N$-emitter Lindblad $g^{(2)}(0)$, pure-dephasing destruction, open/closed interference, and $1/N$ collective limit** (`scripts/prove_theorem_1.py`, `data/results_t1.json`):
   - Exact closed-form resonant $g^{(2)}_N(0)$ with universal destructive-interference zero at $4g^2 = \gamma(\kappa+\gamma)$ ($C_* = 1 + \gamma/\kappa$), exact block-linear 4-stage Lindblad hierarchy for pure dephasing $\gamma_\phi$, open-vs-closed Fano modulation, and exact collective limit $1 - \frac{32 G^4}{\gamma(4G^2+\gamma\kappa)(\gamma+\kappa)}\frac{1}{N} + \mathcal{O}(N^{-2})$.
   - For `arXiv:2511.13236v1` ($g=41.7\,\mathrm{meV}, \kappa=310\,\mathrm{meV}, \gamma=25\,\mathrm{meV}$): exact weak-drive $g^{(2)}_{N=1}(0) = 0.090848$ and $g^{(2)}_{N=2}(0) = 0.058148$ (not `0.16`, which occurs at $\gamma_\phi = 0.305\,\mathrm{meV}$ or drive $\mathcal{E} \approx 32\,\mathrm{meV}$); HWHM convention ($\kappa=620, \gamma=50\,\mathrm{meV}$) yields $0.855493$. Pure dephasing destroys blockade ($g^{(2)}(0) \ge 0.5$) at $\gamma_\phi = 1.0879\,\mathrm{meV}$ ($N=1$) and $1.5785\,\mathrm{meV}$ ($N=2$). For the measured collective $\mathrm{MoS}_2$ mode ($G = 104\,\mathrm{meV}, N_{\mathrm{eff}} \approx 1286$), $g^{(2)}(0) = 0.988072$.
2. **Theorem 2 — EP/SC thresholds, detuned blockade asymptote, QRT $g^{(2)}(\tau)$, and CW timing-jitter smearing** (`scripts/prove_theorem_2.py`, `data/results_t2.json`):
   - Exact detuned JC blockade at $\Delta=g, \gamma=0$: $g^{(2)}(0) = \frac{\kappa^2(36g^2+\kappa^2)}{16g^4+28g^2\kappa^2+\kappa^4} \sim \frac{9\kappa^2}{4g^2}$ (not $\frac{\kappa^2}{4g^2}$), with $\langle n_c\rangle/\mathcal{E}^2 = \kappa^{-2}$.
   - Exact Lyapunov jitter integral $J = 0.06724638\,\mathrm{ps}$ (`num` vs `Arb` err $3.05\times 10^{-16}\,\mathrm{ps}$); at $\sigma_t = 3\,\mathrm{ps}$ SNSPD jitter, NPcoM smears from $0.0908$ to **`0.991058`** (max jitter for $g^{(2)}_{\mathrm{meas}}<0.5$ is **`40.2 fs`**). Deep strong coupling exhibits giant resonant tunneling bunching ($3.96\times 10^7$ for `hybrid_q3000`) while detuned $\Delta=g$ reaches $0.1270$.
3. **Theorem 3 — Single-photon transmission switching, exact single-emitter master-equation saturation (with $N\gg 1$ mean-field comparison), Ohmic-loss ceiling, and phase-shift no-go** (`scripts/prove_theorem_3.py`, `data/results_t3.json`):
   - Exact weak-probe/high-drive coherent contrast $\Delta T_{\mathrm{coh}} = \eta_r^2 \frac{C_{\mathrm{eff}}(C_{\mathrm{eff}}+2)}{(C_{\mathrm{eff}}+1)^2}$. **Revision 1 fix:** Maxwell–Bloch factorization fails for $N=1$; single-emitter bistability, $(C_{\mathrm{eff}}+2)^2/(16 C_{\mathrm{eff}}\eta_r)$, and $C_{\mathrm{eff}}=2$ optimum claims are **withdrawn** as single-emitter results (retained strictly as an $N\gg 1$ mean-field comparison). Exact single-emitter bad-cavity elimination gives $\Phi_{\mathrm{sat,bc}}^{2\mathrm{s}}/\gamma = \frac{(C_0+1)(C_{\mathrm{eff}}+1)}{4 C_{\mathrm{eff}}\eta_r} \ge \frac{1}{\eta_r}$ minimized at **$C_{\mathrm{eff}}=1$** ($\gamma_\phi=0$), and $s_{\mathrm{bc}}(\Phi_{\mathrm{MF,sat}}) = 9/13 \approx 0.692308$ (not `0.5`) at $C_{\mathrm{eff}}=2$. Full sparse Jaynes–Cummings Lindblad ME confirms a unique monotonic steady state with zero bistability: for `hybrid_q3000_eta0p85_deph0p2` ($C_{\mathrm{eff}}=71.11$), $s$ decreases smoothly from `0.989436` to `0.947786` across the mean-field bistable window `[1.1597, 5.5314]`.
   - **Phase-shift no-go (exact linear-response / high-drive):** for $\eta_r \le 0.5$ (Ohmic-loss dominated), resonant single-photon phase shift collapses discontinuously from $\pi$ to $0^\circ$; even optimal detuning yields at most $0.077^\circ$ (NPoS), $0.134^\circ$ (dimer), $27.04^\circ$ (Au bowtie), and $82.28^\circ$ (Ag bowtie, $\Delta T_{\mathrm{coh}} = 0.174001$, exact single-emitter $\Phi_{\mathrm{ME,sat}}^{1\mathrm{s}}/\gamma = 0.997948$, bad-cavity `1.173633`).
4. **Theorem 4 — Hybrid dielectric–plasmonic cavity–antenna theory & 3-body Lindblad $g^{(2)}(0)$** (`scripts/prove_theorem_4.py`, `data/results_t4.json`):
   - Exact Schur-complement cooperativity factorization and AM–GM optimum $u^* = J g_p \kappa_p / \sqrt{\gamma_0 \kappa_d}$ giving $C_{\mathrm{hyb}}^{\max} = \frac{4 J^2 g_p^2}{\kappa_p (J\sqrt{\gamma_0} + g_p\sqrt{\kappa_d})^2}$ and impedance matching $\Gamma_J^* \Gamma_p^* = \kappa_d \gamma_0$.
   - Full 3-body `(dielectric, plasmon, emitter)` perturbative Lindblad achieves $g^{(2)}_a(0) = 0.297195$ ($\eta_d = 0.8095$, $359.8\times$ narrowing, $\tau_{\mathrm{eff}}=1.184\,\mathrm{ps}$) at $\Delta_{pd}^* = 589.72\,\mathrm{meV}$, and $0.146475$ detuned ($0.400294$ resonant, $674.3\times$ narrowing, $\tau_{\mathrm{eff}}=2.219\,\mathrm{ps}$) in `hybrid_cryo_optimal`. Symmetric complex-QNM phase $\phi_{\mathrm{QNM}}=30^\circ$ shifts $g^{(2)}(0)$ from $0.0908$ to $2.1676$.
5. **Theorem 5 — Certified 80-dps 8-platform atlas & exact Poisson HBT $5\sigma$ integration-time bound** (`scripts/prove_theorem_5.py`, `data/results_t5.json`):
   - At $g^{(2)}=0.16$, rejecting $H_0: g^{(2)}\ge 1$ at $5\sigma$ needs $\mu_{\mathrm{side}} = 36.91$ counts (vs $107.89$ for $H_0: g^{(2)}\ge 0.5$, and $28.19$ at weak-drive $0.090848$); at the exact Theorem 2 jitter-smeared value **`0.991058303184`** (loaded from `data/results_t2.json`, replacing rounded `0.992`), it demands **`622,562.05`** counts (**`16,867.47×`** penalty vs `0.16`, **`22,081.46×`** vs `0.090848`).
6. **Dynamic primary-source audit** (`scripts/audit_literature.py`, `data/audit_report.json`): `13` `checked_by_calculation` entries (**`8` dynamically flagged**, zero hardcoded booleans) and `18` `manual_reading_only` entries across 17 opened arXiv PDFs + Crossref DOIs.

## Verification

Run `./verify.sh` (single-threaded, `PYTHONDONTWRITEBYTECODE=1`, refuses `-O`/`PYTHONOPTIMIZE=1`) and `python3 -B tamper_test.py`:
- Independent zero-dependency ISO C++17 (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`) cross-check across all 5 theorems (including dense full Jaynes–Cummings Lindblad ME checks in T3 and live `gaussian_conv_g2` fed into Poisson LLR in T5).
- `34/34` adversarial math/code, full-ME monotonicity, bad-cavity, stale-`0.992`, manifest SHA-256, and optimization-flag tamper tests rejected.

## Repository Contents

- `scripts/prove_theorem_{1..5}.py`, `scripts/audit_literature.py`
- `cpp/verify_pc1569.cpp`
- `data/results_t{1..5}.json`, `data/audit_report.json`, `data/cpp_results.json`
- `verify.py`, `verify.sh`, `tamper_test.py`, `manifest.json`, `summary.json`, `check_output.txt`
- `proof.md`, `sources.md`, `log.md`, `trace/events.jsonl` (redacted `pc-trace/1`)

Zero PDFs, zero `.tex` files, and zero private paths or credentials are stored in this repository.
