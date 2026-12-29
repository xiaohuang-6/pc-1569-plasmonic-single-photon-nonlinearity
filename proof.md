# Proofs and Derivations — PC-1569

This document records the exact symbolic derivations (`SymPy 1.14.0`), arbitrary-precision numerical bounds (`python-flint 0.9.0`, 80-dps Arb), independent ISO C++17 cross-checks (`cpp/verify_pc1569.cpp`), and primary-source audit findings for **PC-1569** (*partial result*).

## Theorem 1 — Exact Weak-Drive $N$-Emitter $g^{(2)}(0)$, Pure Dephasing, Open/Closed Interference, and Collective $1/N$ Limit

Consider a single bosonic cavity mode $b$ (decay rate $\kappa$) coupled equally with strength $g$ to $N$ identical two-level emitters $\sigma_k$ (radiative/population decay $\gamma$, pure dephasing $\gamma_\phi$, coherence rate $\gamma_\perp = \gamma/2 + \gamma_\phi$) under weak resonant coherent drive $H_{\mathrm{drive}} = \frac{\mathcal{E}}{2}(b + b^\dagger + \eta_p \sum_k (\sigma_k + \sigma_k^\dagger))$ and detected operator $d = b + \xi \sum_k \sigma_k$.

**1.1 Universal zero for $\gamma_\phi = 0, \eta_p = \xi = 0$.** Using the exact real/imaginary parity ansatz $c_{10} = -i a_1$, $c_{01_S} = a_2$, $c_{20} = -b_{20}$, $c_{11_S} = -i b_{11}$, $c_{02_S} = b_{02}$ in the symmetric Dicke basis, `LUsolve` solves the $2\times 2$ and $3\times 3$ non-Hermitian effective-Hamiltonian equations in closed form:

$$g^{(2)}_N(0)\big|_{\Delta=0} = \frac{(4Ng^2 + \gamma\kappa)^2\,(4g^2 - \gamma^2 - \gamma\kappa)^2}{\gamma^2\,\big(4Ng^2(\gamma+\kappa) - 4g^2\kappa + \gamma\kappa(\gamma+\kappa)\big)^2}.$$

In particular, for $N=1$ and $N=2$:

$$g^{(2)}_{N=1}(0) = \frac{(4g^2 + \gamma\kappa)^2\,(4g^2 - \gamma^2 - \gamma\kappa)^2}{\gamma^4\,(4g^2 + \gamma\kappa + \kappa^2)^2}, \qquad g^{(2)}_{N=2}(0) = \frac{(8g^2 + \gamma\kappa)^2\,(4g^2 - \gamma^2 - \gamma\kappa)^2}{\gamma^2\,(8g^2\gamma + 4g^2\kappa + \gamma^2\kappa + \gamma\kappa^2)^2}.$$

Every $N \ge 1$ shares the **universal zero factor** $(4g^2 - \gamma^2 - \gamma\kappa)^2$, vanishing strictly at $C_* = \frac{4g_*^2}{\kappa\gamma} = 1 + \frac{\gamma}{\kappa}$ (even deep in the weak-coupling regime $g_* \ll \kappa/4$). At 80-dps Arb precision, evaluating at $g_* = 45.757513044307817\,\mathrm{meV}$ ($\kappa=310\,\mathrm{meV}, \gamma=25\,\mathrm{meV}$) yields $|g^{(2)}(0)| < 10^{-158}$ for both $N=1$ and $N=2$.

**1.2 Pure-dephasing destruction and `arXiv:2511.13236v1` audit.** Solving the 4-stage $\mathcal{O}(\mathcal{E}^1\text{–}\mathcal{E}^4)$ Lindblad steady-state density-matrix hierarchy via exact block-linear `LUsolve` yields the closed-form brightness

$$\frac{\langle b^\dagger b\rangle}{\mathcal{E}^2}\bigg|_{N=1} = \frac{8g^2\gamma_\phi + \gamma^3 + 4\gamma^2\gamma_\phi + \gamma^2\kappa + 4\gamma\gamma_\phi^2 + 2\gamma\gamma_\phi\kappa}{(4g^2 + \gamma\kappa + 2\gamma_\phi\kappa)(4g^2\gamma + 4g^2\kappa + \gamma^2\kappa + 2\gamma\gamma_\phi\kappa + \gamma\kappa^2)},$$

and an exact 50-digit DAG evaluator for $g^{(2)}_{N=1}(0;\gamma_\phi)$ (matching full density-matrix Lindblad to $\le 1.094\times 10^{-9}$ at $\mathcal{E}=10^{-3}\,\mathrm{meV}$ and C++17 perturbative Lindblad to $8.783\times 10^{-14}$). For `arXiv:2511.13236v1` ($g=41.7, \kappa=310, \gamma=25\,\mathrm{meV}$):

- FWHM rates ($\gamma_\phi=0$): $g^{(2)}_{N=1}(0) = 0.090847728589$, $g^{(2)}_{N=2}(0) = 0.058147718167$, $g^{(2)}_{N=3}(0) = 0.047815902080$. Reaching printed `0.16` ($N=2$) requires $\gamma_\phi = 0.305267\,\mathrm{meV}$ or finite drive $\mathcal{E} \approx 32.0\,\mathrm{meV}$ ($g^{(2)} = 0.159860$).
- HWHM convention ($\kappa=620, \gamma=50\,\mathrm{meV}$): $g^{(2)}_{N=1}(0) = 0.910461$, $g^{(2)}_{N=2}(0) = 0.855493$.
- Critical pure dephasing thresholds: $g^{(2)}(0) = 0.5$ at $\gamma_\phi = 1.087857\,\mathrm{meV}$ ($N=1$) and $1.578509\,\mathrm{meV}$ ($N=2$); $g^{(2)}(0) = 1.0$ at $4.276006\,\mathrm{meV}$ ($N=1$) and $5.212126\,\mathrm{meV}$ ($N=2$). At $\gamma_\phi = 2\,\mathrm{meV} \ll k_B T = 25.7\,\mathrm{meV}$, $g^{(2)}_{N=2}(0) = 0.587539 > 0.5$.
- At $g = g_*$, pure dephasing immediately destroys the zero: $g^{(2)}_{N=1}(0) = 0.288953$ ($\gamma_\phi=0.5$), $0.812477$ ($2.0$), $1.328785$ ($10.0\,\mathrm{meV}$).

**1.3 Open vs. closed interference and collective $1/N$ limit.** Following Sáez-Blázquez et al. (`arXiv:1802.08607`), adding $5\%$ emitter driving and collection ($\eta_p = \xi = +0.05$) shifts $N=1$ $g^{(2)}(0)$ from $0.090848$ to $1.139780$ (anti-phase $\eta_p = -0.05, \xi = +0.05$ suppresses it to $0.043062$). Holding $G = g\sqrt{N}$ fixed as $N\to\infty$:

$$g^{(2)}_N(0) = 1 - \frac{32 G^4}{\gamma(4G^2 + \gamma\kappa)(\gamma + \kappa)}\,\frac{1}{N} + \mathcal{O}(N^{-2}).$$

For `arXiv:2511.13236v1`'s measured monolayer $\mathrm{MoS}_2$ collective coupling ($G = 104\,\mathrm{meV}, \kappa = 179\,\mathrm{meV}, \gamma = 25\,\mathrm{meV}$, $N_{\mathrm{eff}} = (104/2.9)^2 = 1286.09$), the exact prefactor is $-15.375875$, giving $g^{(2)}_{1286}(0) = 0.98807203$ (asymptotic $0.98804364$).

## Theorem 2 — Exceptional Point, Detuned Blockade Asymptote, QRT $g^{(2)}(\tau)$, and Timing-Jitter Smearing

**2.1 Thresholds and detuned blockade.** From $H_{\mathrm{eff}} = \begin{pmatrix}-i\kappa/2 & -g \\ -g & -i\gamma/2\end{pmatrix}$, the discriminant yields the exceptional point $g_{\mathrm{EP}} = |\kappa-\gamma|/4$ ($71.25\,\mathrm{meV}$ for $\kappa=310, \gamma=25\,\mathrm{meV}$) and strong-coupling threshold $g_{\mathrm{SC}} = (\kappa+\gamma)/4$ ($83.75\,\mathrm{meV}$). Setting $\Delta_c = \Delta_e = g$ and $\gamma \to 0$ gives the exact weak-drive detuned Jaynes–Cummings blockade:

$$g^{(2)}(0)\big|_{\Delta=g,\,\gamma=0} = \frac{\kappa^2(36g^2 + \kappa^2)}{16g^4 + 28g^2\kappa^2 + \kappa^4} = \frac{9\kappa^2}{4g^2} + \mathcal{O}\!\left(\frac{\kappa^4}{g^4}\right), \qquad \frac{\langle b^\dagger b\rangle}{\mathcal{E}^2}\bigg|_{\Delta=g,\,\gamma=0} = \frac{1}{\kappa^2}.$$

(Note the exact factor $9/4$, verified directly against the full density-matrix Lindblad solver.)

**2.2 Exact QRT and Gaussian-IRF jitter smearing.** In the real rotated basis $u = (i c_{10}, c_{01})^\top$, $\dot{u} = A u + (\frac{1}{2}, 0)^\top$ with $A = \begin{pmatrix}-\kappa/2 & -g \\ g & -\gamma/2\end{pmatrix}/\hbar$, so $g^{(2)}(\tau) = (1 + r_1(\tau))^2$ with $r(\tau) = e^{A\tau} r(0)$. The two-sided jitter integral $J = \int_{-\infty}^\infty [1 - g^{(2)}(\tau)]\,d\tau = 2\int_0^\infty (-2r_1 - r_1^2)\,d\tau$ is computed analytically in 80-dps Arb via $A^{-1}$ and the $3\times 3$ Lyapunov equation $AP + PA^\top = -r(0)r(0)^\top$.

- For `npcom_2511_jagg` ($\tau_c = 2.12\,\mathrm{fs}$), exact QRT matches analytic $g^{(2)}(\tau)$ to $7.355\times 10^{-12}$, and $J = 0.067246380789\,\mathrm{ps}$ agrees with composite 64-point Gauss–Legendre integration to $3.053\times 10^{-16}\,\mathrm{ps}$.
- Convolving with a Gaussian IRF of width $\sigma_t = 3\,\mathrm{ps}$ smears $g^{(2)}(0)=0.090848$ to $0.991058303184$ (small-$J$ asymptote $1 - J/(\sqrt{2\pi}\sigma_t) = 0.991057525166$; smearing gap $+0.900211$). Keeping $g^{(2)}_{\mathrm{meas}}(0) < 0.5$ requires $\sigma_t < 0.04018\,\mathrm{ps}$ ($40.2\,\mathrm{fs}$), or $51.7\,\mathrm{fs}$ at exact zero $g_*$.
- Deep strong coupling displays giant resonant photon-induced tunneling bunching ($1.273\times 10^4$ plasmonic SC, $2.238\times 10^6$ `hybrid_q300`, $3.957\times 10^7$ `hybrid_q3000`, $2.048\times 10^6$ PhC reference), whereas detuned $\Delta=g$ yields $g^{(2)}(0) = 0.9437, 0.3930, 0.1270, 0.5591$, respectively.

## Theorem 3 — Single-Photon Transmission Switching, Optical Bistability, and Phase-Shift No-Go

Let $\kappa = \kappa_r + \kappa_{\mathrm{nr}}$, radiative yield $\eta_r = \kappa_r/\kappa$, coherence rate $\gamma_\perp = \gamma/2 + \gamma_\phi$, and effective cooperativity $C_{\mathrm{eff}} = \frac{2g^2}{\kappa\gamma_\perp} = \frac{4g^2}{\kappa(\gamma+2\gamma_\phi)}$.

**3.1 Transmission/reflection contrast & saturation flux.** On resonance, weak-probe two-sided amplitude transmission is $t_0 = \frac{\eta_r}{1+C_{\mathrm{eff}}}$ vs $t_{\mathrm{sat}} = \eta_r$, giving

$$\Delta T = \eta_r^2\,\frac{C_{\mathrm{eff}}(C_{\mathrm{eff}}+2)}{(C_{\mathrm{eff}}+1)^2}, \qquad \frac{\Delta T}{T_{\mathrm{sat}}} = \frac{C_{\mathrm{eff}}(C_{\mathrm{eff}}+2)}{(C_{\mathrm{eff}}+1)^2}, \qquad \Delta R\big|_{\eta_r=1/2} = \frac{C_{\mathrm{eff}}^2}{(C_{\mathrm{eff}}+1)^2}.$$

From the exact steady-state Maxwell–Bloch equation with deficit $s = -\langle\sigma_z\rangle \in (0,1]$, $f(s) = (1+C_{\mathrm{eff}}s)^2(1-s)/s = \frac{16\kappa_{\mathrm{in}}\Phi_{\mathrm{in}} g^2}{\kappa^2\gamma\gamma_\perp}$ and $n_{\mathrm{sat}} = \frac{\gamma\gamma_\perp}{4g^2}$ at $s=1/2$, the half-saturation input flux obeys

$$\frac{\Phi_{\mathrm{sat}}^{2\mathrm{s}}}{\gamma} = \frac{(C_{\mathrm{eff}}+2)^2}{16 C_{\mathrm{eff}} \eta_r} \ge \frac{1}{2\eta_r}, \qquad \frac{\Phi_{\mathrm{sat}}^{1\mathrm{s}}}{\gamma} = \frac{(C_{\mathrm{eff}}+2)^2}{32 C_{\mathrm{eff}} \eta_r} \ge \frac{1}{4\eta_r},$$

uniquely minimized at $C_{\mathrm{eff}} = 2$.

**3.2 Exact Bonifacio–Lugiato optical bistability threshold.** Differentiating $f(s)$ yields $f'(s) = -\frac{(C_{\mathrm{eff}}s+1)(2C_{\mathrm{eff}}s^2 - C_{\mathrm{eff}}s + 1)}{s^2}$, whose quadratic factor has discriminant $C_{\mathrm{eff}}(C_{\mathrm{eff}}-8)$. Thus $f(s)$ becomes non-monotonic (absorptive optical bistability) if and only if $C_{\mathrm{eff}} > 8$, with critical inflection $(C_{\mathrm{eff}}, s) = (8, 1/4)$.

**3.3 Single-photon phase-shift no-go.** For a single-sided cavity, $r_0 = 1 - \frac{2\eta_r}{1+C_{\mathrm{eff}}}$ and $r_{\mathrm{sat}} = 1 - 2\eta_r$. Whenever $\eta_r \le 1/2$, both $r_0 > 0$ and $r_{\mathrm{sat}} \ge 0$, so the resonant conditional phase shift collapses discontinuously from $\pi$ to $0^\circ$. A resonant $\pi$-shift occurs if and only if $\eta_r > 1/2$ and $C_{\mathrm{eff}} > 2\eta_r - 1$. Using Rousseaux et al. (`arXiv:1803.04941`) Table I yields, optimal detuned shifts are $0.077^\circ$ (NPoS, $\eta_r=0.0015$), $0.134^\circ$ (dimer, $0.0026$), $27.04^\circ$ (Au bowtie, $0.2796$), and $82.28^\circ$ (Ag bowtie, $0.4513$, $\Delta T = 0.174001$, $\Phi_{\mathrm{sat}}^{1\mathrm{s}}/\gamma = 0.560127$), vs $180.00^\circ$ for `npcom_eta0p6`, `hybrid_q3000`, and `dielectric_phc_eta0p95`.

## Theorem 4 — Hybrid Dielectric–Plasmonic Cavity–Antenna Theory and 3-Body Lindblad Blockade

**4.1 Exact Schur-complement elimination and AM–GM optimum.** Eliminating a broadband plasmon mode $b$ (detuning $\Delta_{pd} = \omega_p - \omega_d$, decay $\kappa_p$, couplings $J$ to dielectric mode $a$ and $g_p$ to emitter $\sigma$) gives $u = \Delta_{pd}^2 + \kappa_p^2/4$, $\Gamma_J = J^2\kappa_p/u$, $\Gamma_p = g_p^2\kappa_p/u$, $\kappa_{\mathrm{eff}} = \kappa_d + \Gamma_J$, $\gamma_{\mathrm{eff}} = \gamma_0 + \Gamma_p$, and

$$C_{\mathrm{hyb}} = \left(1 + \frac{4\Delta_{pd}^2}{\kappa_p^2}\right)\frac{\Gamma_J}{\kappa_d + \Gamma_J}\,\frac{\Gamma_p}{\gamma_0 + \Gamma_p} = \frac{4 J^2 g_p^2 u}{(\kappa_d u + \kappa_p J^2)(\gamma_0 u + \kappa_p g_p^2)}.$$

By AM–GM, $C_{\mathrm{hyb}}$ is uniquely maximized at $u^* = \frac{J g_p \kappa_p}{\sqrt{\gamma_0\kappa_d}}$ (realizable by real $\Delta_{pd}$ iff $J g_p \ge \frac{\kappa_p}{4}\sqrt{\kappa_d\gamma_0}$), yielding

$$C_{\mathrm{hyb}}^{\max} = \frac{4 J^2 g_p^2}{\kappa_p\big(J\sqrt{\gamma_0} + g_p\sqrt{\kappa_d}\big)^2}, \qquad \Gamma_J^*\Gamma_p^* = \kappa_d\gamma_0.$$

**4.2 Full 3-body perturbative Lindblad results.** For $J=10, g_p=40, \kappa_d=0.5, \kappa_p=200, \gamma_0=0.1\,\mathrm{meV}$: $\Delta_{pd}^* = 589.721\,\mathrm{meV}$, $C_{\mathrm{hyb}}^{\max} = 3.235966$, $\kappa_{\mathrm{eff}} = 0.5559\,\mathrm{meV}$ ($359.8\times$ narrowing, $\tau_{\mathrm{eff}} = 1.184\,\mathrm{ps}$), $\eta_d = 0.8095$ ($\eta_{\mathrm{tot}} = 0.8296$ vs bare plasmon $0.20$), and exact 3-body $g^{(2)}_a(0) = 0.297195$. For `hybrid_cryo_optimal` ($J=8, g_p=30, \kappa_d=0.2, \kappa_p=200, \gamma_0=0.05, \Delta_{pd}=350\,\mathrm{meV}$): $\kappa_{\mathrm{eff}} = 0.2966\,\mathrm{meV}$ ($674.3\times$ narrowing, $\tau_{\mathrm{eff}} = 2.219\,\mathrm{ps}$), $\eta_d = 0.6069$ ($\eta_{\mathrm{tot}} = 0.6720$), $g^{(2)}_a(0) = 0.400294$ (resonant) and $0.146475$ (optimal laser detuning $+0.1319\,\mathrm{meV}$). Adding $0.2\,\mathrm{meV}$ pure dephasing raises $g^{(2)}_a(0)$ to $1.463$ ($0.975$ best).

**4.3 Complex-QNM non-Hermitian phase sensitivity.** With symmetric complex-QNM coupling $\tilde{g} = |g|e^{i\phi_{\mathrm{QNM}}}$ (`arXiv:1808.06392`) at $|g|=41.7, \kappa=310, \gamma=25\,\mathrm{meV}$, $g^{(2)}_{N=1}(0)$ varies from $0.090848$ ($0^\circ$) to $0.169667$ ($5^\circ$), $0.398226$ ($10^\circ$), $1.198931$ ($20^\circ$), $2.167607$ ($30^\circ$), $3.037212$ ($45^\circ$), and $0.040446$ ($90^\circ$).

## Theorem 5 — 80-dps Feasibility Atlas and Exact Poisson HBT $5\sigma$ Bound

For two independent Poisson coincidence bins $(\mu_0 = g^{(2)}\mu_s, \mu_s)$, the profile-likelihood-ratio deviance testing $H_0: \mu_0/\mu_s \ge r$ scales strictly linearly with $\mu_s$: $q = 2\mu_s\big[g^{(2)}\ln\frac{g^{(2)}}{r\hat{\mu}} + \ln\frac{1}{\hat{\mu}}\big]$ with $\hat{\mu} = \frac{1+g^{(2)}}{1+r}$. At $Z = 5$:

- $g^{(2)} = 0.16$: $\mu_s = 107.886$ (vs $0.5$) and $36.909$ (vs $1.0$); residual $|Z-5| = 0\times 10^{-78}$.
- Jitter-smeared $g^{(2)} = 0.992$: $\mu_s = 778{,}122.9$ (vs $1.0$), a **`21,082.2×`** integration-time penalty!
- At low plasmonic coincidence rate $R_{\mathrm{side}} = 10^{-5}\,\mathrm{s}^{-1}$, $g^{(2)}=0.16$ takes $3.69\times 10^6\,\mathrm{s}$ ($\sim 43$ days), vs $369\,\mathrm{s}$ for hybrid ($0.1\,\mathrm{s}^{-1}$) and $0.738\,\mathrm{s}$ for bright dielectric ($50\,\mathrm{s}^{-1}$).

## Primary-Source Audit Summary

`scripts/audit_literature.py` emits `13` dynamically evaluated `checked_by_calculation` entries (**`8` flagged**, zero hardcoded booleans) and `18` `manual_reading_only` entries:
- Flagged: `AUD-03` ($V_m = 55\,\mathrm{nm}^3$ vs $60\,\mathrm{MV/m} \Rightarrow V_{\mathrm{eff}} = 4516\,\mathrm{nm}^3$, $82.1\times$ vac / $36.5\times$ $n=1.5$), `AUD-04` ($N=2$ weak-drive `0.0581` vs printed `0.16`), `AUD-05` (HWHM convention `0.8555`), `AUD-06` ($\gamma_\phi = 2\,\mathrm{meV} \Rightarrow 0.5875 > 0.5$), `AUD-07` ($\Omega_1/(\Gamma_c+\Gamma_A) = 1.02$ vs wording *"twice the sum"*), `AUD-08` (`3 ps` jitter smears to `0.991058`), `AUD-12` (Ag bowtie `82.28°` vs ideal `180°`), `AUD-13` (Kala et al. *ACS Nano* vol. 19 issue year `2025` vs card label `2024`).
- Unflagged matches: `AUD-01` (`2.9114` vs `2.9 meV`), `AUD-02` (`41.9720` vs `41.7 meV`), `AUD-09` (`1.6035e-7` vs `1.6e-7`), `AUD-10` (Doeleman `242.6` vs `242`), `AUD-11` (Gurlek `3166.3` vs `~3e3`).
