// Zero-dependency ISO C++17 independent cross-check for PC-1569.
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/verify_pc1569.cpp -o verify_pc1569
// Implements:
//   T1: Exact O(E^1..E^4) perturbative Lindblad superoperator solver (no truncation drift, no E^4 cancellation)
//   T2: Exact QRT g^(2)(tau), Lyapunov jitter integral J, and 64-pt composite Gauss-Legendre IRF convolution
//   T3: Exact single-emitter Jaynes-Cummings Lindblad master equation, bad-cavity check, Ohmic-loss ceiling, and phase shift
//   T4: Exact 3-body (dielectric, plasmon, emitter) perturbative Lindblad g^(2)(0) + complex-QNM phase check
//   T5: Exact Poisson profile-likelihood-ratio 5-sigma side-count solver using live T2 g2_meas_3ps & SI checks

#include <algorithm>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using cd = std::complex<double>;
using Mat = std::vector<cd>;

constexpr double PI = 3.1415926535897932384626433832795;
constexpr double HBAR_MEV_PS = 0.6582119569509066;
constexpr double DEBYE_C_M = 3.3356409519815204e-30;
constexpr double E_CHG = 1.602176634e-19;
constexpr double EPS0 = 8.8541878128e-12;
constexpr double C_LIGHT = 299792458.0;
constexpr double HBAR_SI = 1.054571817e-34;

static inline cd mat_get(const Mat& A, int n, int r, int c) { return A[r * n + c]; }
static inline void mat_add(Mat& A, int n, int r, int c, cd v) { A[r * n + c] += v; }

static Mat mat_mul(const Mat& A, const Mat& B, int n) {
    Mat C(n * n, cd(0.0, 0.0));
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            cd aik = A[i * n + k];
            if (aik == cd(0.0, 0.0)) continue;
            for (int j = 0; j < n; ++j) {
                C[i * n + j] += aik * B[k * n + j];
            }
        }
    }
    return C;
}

static Mat mat_dag(const Mat& A, int n) {
    Mat D(n * n, cd(0.0, 0.0));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            D[j * n + i] = std::conj(A[i * n + j]);
    return D;
}

static std::vector<cd> mat_vec(const Mat& A, const std::vector<cd>& v, int n) {
    std::vector<cd> y(n, cd(0.0, 0.0));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            y[i] += A[i * n + j] * v[j];
    return y;
}

// LU factorization with partial pivoting (in-place on copy) for repeated RHS solves!
struct LUSolver {
    int n;
    Mat lu;
    std::vector<int> piv;

    LUSolver(int n_, const Mat& A) : n(n_), lu(A), piv(n_) {
        for (int i = 0; i < n; ++i) piv[i] = i;
        for (int k = 0; k < n; ++k) {
            int p = k;
            double best = std::abs(lu[k * n + k]);
            for (int i = k + 1; i < n; ++i) {
                double val = std::abs(lu[i * n + k]);
                if (val > best) { best = val; p = i; }
            }
            if (best < 1e-18) throw std::runtime_error("Singular matrix in LU");
            if (p != k) {
                std::swap(piv[p], piv[k]);
                for (int j = 0; j < n; ++j) std::swap(lu[p * n + j], lu[k * n + j]);
            }
            cd diag = lu[k * n + k];
            for (int i = k + 1; i < n; ++i) {
                cd f = lu[i * n + k] / diag;
                lu[i * n + k] = f;
                for (int j = k + 1; j < n; ++j) lu[i * n + j] -= f * lu[k * n + j];
            }
        }
    }

    std::vector<cd> solve(const std::vector<cd>& b) const {
        std::vector<cd> x(n);
        for (int i = 0; i < n; ++i) x[i] = b[piv[i]];
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < i; ++j) x[i] -= lu[i * n + j] * x[j];
        for (int i = n - 1; i >= 0; --i) {
            cd s = x[i];
            for (int j = i + 1; j < n; ++j) s -= lu[i * n + j] * x[j];
            x[i] = s / lu[i * n + i];
        }
        return x;
    }
};

static Mat build_superop(int dim, const Mat& H, const std::vector<Mat>& c_ops) {
    int N = dim * dim;
    Mat L(N * N, cd(0.0, 0.0));
    // -i (H rho - rho H) in row-major vec: -i (H \otimes I - I \otimes H^T)
    cd minus_i(0.0, -1.0);
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j) {
            int row = i * dim + j;
            for (int k = 0; k < dim; ++k) {
                L[row * N + (k * dim + j)] += minus_i * H[i * dim + k];
                L[row * N + (i * dim + k)] -= minus_i * H[k * dim + j];
            }
        }
    }
    for (const auto& c : c_ops) {
        Mat cdag = mat_dag(c, dim);
        Mat cdc = mat_mul(cdag, c, dim);
        for (int i = 0; i < dim; ++i) {
            for (int j = 0; j < dim; ++j) {
                int row = i * dim + j;
                for (int k = 0; k < dim; ++k) {
                    L[row * N + (k * dim + j)] -= 0.5 * cdc[i * dim + k];
                    L[row * N + (i * dim + k)] -= 0.5 * cdc[k * dim + j];
                }
                for (int a = 0; a < dim; ++a) {
                    cd cia = c[i * dim + a];
                    if (cia == cd(0.0, 0.0)) continue;
                    for (int b = 0; b < dim; ++b) {
                        cd cjb = std::conj(c[j * dim + b]);
                        if (cjb == cd(0.0, 0.0)) continue;
                        L[row * N + (a * dim + b)] += cia * cjb;
                    }
                }
            }
        }
    }
    return L;
}

static cd trace_mul(const Mat& A, const Mat& B, int dim) {
    cd s(0.0, 0.0);
    for (int i = 0; i < dim; ++i)
        for (int j = 0; j < dim; ++j)
            s += A[i * dim + j] * B[j * dim + i];
    return s;
}

// Exact perturbative O(E^1..E^4) weak-drive Lindblad solver!
static std::pair<double, double> solve_perturbative_g2(
    int dim, const Mat& H0, const Mat& H1, const std::vector<Mat>& c_ops, const Mat& d_op
) {
    int N = dim * dim;
    Mat L0 = build_superop(dim, H0, c_ops);
    Mat L1 = build_superop(dim, H1, {});
    // Replace row 0 with Tr(rho) condition (Tr(rho^(0)) = 1, Tr(rho^(k)) = 0 for k >= 1)
    for (int j = 0; j < N; ++j) L0[j] = cd(0.0, 0.0);
    for (int i = 0; i < dim; ++i) L0[i * dim + i] = cd(1.0, 0.0);
    LUSolver lu(N, L0);

    std::vector<cd> r0(N, cd(0.0, 0.0));
    r0[0] = cd(1.0, 0.0);  // |0><0|

    auto step = [&](const std::vector<cd>& prev) {
        std::vector<cd> rhs = mat_vec(L1, prev, N);
        for (auto& x : rhs) x = -x;
        rhs[0] = cd(0.0, 0.0);
        return lu.solve(rhs);
    };

    auto r1 = step(r0);
    auto r2 = step(r1);
    auto r3 = step(r2);
    auto r4 = step(r3);

    Mat ddag = mat_dag(d_op, dim);
    Mat dd = mat_mul(ddag, d_op, dim);
    Mat d2 = mat_mul(ddag, mat_mul(dd, d_op, dim), dim);

    double n1 = trace_mul(dd, r2, dim).real();
    double n2 = trace_mul(d2, r4, dim).real();
    return {n1, n2 / (n1 * n1)};
}

static std::pair<double, double> solve_tc_weak(
    int n_emit, double g, double kappa, double gamma_e, double gamma_phi,
    double eta_p = 0.0, double xi_det = 0.0
) {
    // Excitation-truncated basis n_b + n_e <= 2 (exact to O(E^4)!)
    std::vector<std::pair<int, int>> basis;
    int max_e = 1 << n_emit;
    std::map<std::pair<int, int>, int> bidx;
    for (int nb = 0; nb <= 2; ++nb) {
        for (int e = 0; e < max_e; ++e) {
            int ne = __builtin_popcount(static_cast<unsigned>(e));
            if (nb + ne <= 2) {
                bidx[{nb, e}] = static_cast<int>(basis.size());
                basis.push_back({nb, e});
            }
        }
    }
    int dim = static_cast<int>(basis.size());
    Mat H0(dim * dim, 0.0), H1(dim * dim, 0.0), b(dim * dim, 0.0);
    std::vector<Mat> sigs(n_emit, Mat(dim * dim, 0.0));
    Mat ssum(dim * dim, 0.0);
    for (int i = 0; i < dim; ++i) {
        auto [nb, e] = basis[i];
        if (nb > 0) b[bidx[{nb - 1, e}] * dim + i] = std::sqrt(static_cast<double>(nb));
        for (int k = 0; k < n_emit; ++k) {
            if ((e >> k) & 1) {
                int j = bidx[{nb, e ^ (1 << k)}];
                sigs[k][j * dim + i] = 1.0;
                ssum[j * dim + i] += 1.0;
            }
        }
    }
    for (int k = 0; k < n_emit; ++k) {
        // Annihilate FIRST so truncated n_tot <= 2 subspace stays exact & Hermitian!
        Mat t1 = mat_mul(mat_dag(sigs[k], dim), b, dim);
        Mat t2 = mat_dag(t1, dim);
        for (int i = 0; i < dim * dim; ++i) H0[i] -= g * (t1[i] + t2[i]);
    }
    Mat bd = mat_dag(b, dim);
    Mat ssd = mat_dag(ssum, dim);
    for (int i = 0; i < dim * dim; ++i) H1[i] = 0.5 * (b[i] + bd[i] + eta_p * (ssum[i] + ssd[i]));

    std::vector<Mat> c_ops;
    Mat cb = b; for (auto& x : cb) x *= std::sqrt(kappa);
    c_ops.push_back(cb);
    for (int k = 0; k < n_emit; ++k) {
        Mat cs = sigs[k]; for (auto& x : cs) x *= std::sqrt(gamma_e);
        c_ops.push_back(cs);
        if (gamma_phi > 0.0) {
            Mat sz = mat_mul(mat_dag(sigs[k], dim), sigs[k], dim);
            for (auto& x : sz) x *= std::sqrt(2.0 * gamma_phi);
            c_ops.push_back(sz);
        }
    }
    Mat dop = b;
    for (int i = 0; i < dim * dim; ++i) dop[i] += xi_det * ssum[i];
    return solve_perturbative_g2(dim, H0, H1, c_ops, dop);
}

static std::pair<double, double> solve_3body_hybrid_weak(
    double J, double g_p, double g_d, double kappa_d, double kappa_p, double gamma_e,
    double dd, double dp, double de, double gamma_phi
) {
    std::vector<std::tuple<int, int, int>> basis;
    std::map<std::tuple<int, int, int>, int> bidx;
    for (int na = 0; na <= 2; ++na)
        for (int nb = 0; nb <= 2 - na; ++nb)
            for (int ne = 0; ne <= 1; ++ne)
                if (na + nb + ne <= 2) {
                    bidx[{na, nb, ne}] = static_cast<int>(basis.size());
                    basis.push_back({na, nb, ne});
                }
    int dim = static_cast<int>(basis.size());
    Mat H0(dim * dim, 0.0), H1(dim * dim, 0.0);
    Mat a(dim * dim, 0.0), b(dim * dim, 0.0), s(dim * dim, 0.0);
    for (int i = 0; i < dim; ++i) {
        auto [na, nb, ne] = basis[i];
        H0[i * dim + i] = dd * na + dp * nb + de * ne;
        if (na > 0) a[bidx[{na - 1, nb, ne}] * dim + i] = std::sqrt(static_cast<double>(na));
        if (nb > 0) b[bidx[{na, nb - 1, ne}] * dim + i] = std::sqrt(static_cast<double>(nb));
        if (ne == 1) s[bidx[{na, nb, 0}] * dim + i] = 1.0;
    }
    Mat ad = mat_dag(a, dim);
    // Annihilate FIRST so truncated n_tot <= 2 subspace stays exact & Hermitian!
    Mat ab = mat_mul(ad, b, dim), ba = mat_dag(ab, dim);
    Mat as_ = mat_mul(ad, s, dim), sa_ = mat_dag(as_, dim);
    Mat bs_ = mat_mul(mat_dag(b, dim), s, dim), sb_ = mat_dag(bs_, dim);
    for (int i = 0; i < dim * dim; ++i) {
        H0[i] += J * (ab[i] + ba[i]) + g_d * (as_[i] + sa_[i]) + g_p * (bs_[i] + sb_[i]);
        H1[i] = 0.5 * (a[i] + ad[i]);
    }
    std::vector<Mat> c_ops;
    Mat ca = a; for (auto& x : ca) x *= std::sqrt(kappa_d); c_ops.push_back(ca);
    Mat cb = b; for (auto& x : cb) x *= std::sqrt(kappa_p); c_ops.push_back(cb);
    Mat cs = s; for (auto& x : cs) x *= std::sqrt(gamma_e); c_ops.push_back(cs);
    if (gamma_phi > 0.0) {
        Mat sz = mat_mul(mat_dag(s, dim), s, dim);
        for (auto& x : sz) x *= std::sqrt(2.0 * gamma_phi);
        c_ops.push_back(sz);
    }
    return solve_perturbative_g2(dim, H0, H1, c_ops, a);
}

// Exact 2x2 real matrix exponential for resonant weak-drive g2(tau)
static double analytic_g2_tau_n1(double g, double kappa, double gamma_e, double tau_ps) {
    // Real matrix A = [[-k/2, -g], [g, -gm/2]]
    double det = 0.25 * kappa * gamma_e + g * g;
    double u1 = (0.25 * gamma_e) / det;
    double u2 = (0.5 * g) / det;
    double s2 = std::sqrt(2.0);
    double m11 = kappa, m12 = s2 * g, m21 = s2 * g, m22 = -0.5 * (kappa + gamma_e);
    double det2 = m11 * m22 - m12 * m21;
    double rhs1 = u1 / s2, rhs2 = -0.5 * u2;
    double w20 = (m22 * rhs1 - m12 * rhs2) / det2;
    double w11 = (-m21 * rhs1 + m11 * rhs2) / det2;
    double r1 = s2 * w20 / (u1 * u1) - 1.0;
    double r2 = w11 / (u1 * u1) - u2 / u1;

    // Exact exp(A * t / hbar) via mean + traceless decomposition!
    double t = tau_ps / HBAR_MEV_PS;
    double mu = -0.25 * (kappa + gamma_e);
    double d = -0.25 * (kappa - gamma_e);
    double disc = d * d - g * g;
    double e_mu = std::exp(mu * t);
    double e00, e01;
    if (disc > 1e-30) {
        double w = std::sqrt(disc);
        // Use strictly decaying exponentials (mu+w < 0, mu-w < 0) to prevent cosh/exp overflow!
        double e1 = std::exp((mu + w) * t);
        double e2 = std::exp((mu - w) * t);
        e00 = 0.5 * (e1 + e2) + 0.5 * d * (e1 - e2) / w;
        e01 = -0.5 * g * (e1 - e2) / w;
    } else if (disc < -1e-30) {
        double w = std::sqrt(-disc);
        double cs = std::cos(w * t), sn = std::sin(w * t) / w;
        e00 = e_mu * (cs + d * sn);
        e01 = e_mu * (-g * sn);
    } else {
        e00 = e_mu * (1.0 + d * t);
        e01 = e_mu * (-g * t);
    }
    double r1_t = e00 * r1 + e01 * r2;
    return (1.0 + r1_t) * (1.0 + r1_t);
}

// Compute 64-point Gauss-Legendre nodes & weights on [-1, 1] by Newton's method
static void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
    x.resize(n); w.resize(n);
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(PI * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 50; ++it) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2; p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            double dz = p1 / pp;
            z -= dz;
            if (std::abs(dz) < 1e-16) break;
        }
        x[i] = -z; x[n - 1 - i] = z;
        w[i] = w[n - 1 - i] = 2.0 / ((1.0 - z * z) * pp * pp);
    }
}

static double gaussian_conv_g2(double g, double kappa, double gamma_e, double sigma_ps) {
    std::vector<double> nodes, weights;
    gauss_legendre(48, nodes, weights);
    double tau_min = HBAR_MEV_PS / std::max({kappa, gamma_e, g});
    double tau_max = 10.0 * sigma_ps;
    std::vector<double> pts = {0.0};
    for (double cur = 0.05 * tau_min; cur < tau_max; cur *= 2.0) pts.push_back(cur);
    pts.push_back(tau_max);
    double norm = std::sqrt(2.0 / PI) / sigma_ps;
    double acc = 0.0;
    for (size_t s = 0; s + 1 < pts.size(); ++s) {
        double mid = 0.5 * (pts[s] + pts[s + 1]);
        double half = 0.5 * (pts[s + 1] - pts[s]);
        for (int k = 0; k < 48; ++k) {
            double t = mid + half * nodes[k];
            double kern = norm * std::exp(-0.5 * (t / sigma_ps) * (t / sigma_ps));
            acc += half * weights[k] * kern * analytic_g2_tau_n1(g, kappa, gamma_e, t);
        }
    }
    return acc;
}

static double jitter_integral_J(double g, double kappa, double gamma_e) {
    double det = 0.25 * kappa * gamma_e + g * g;
    double u1 = (0.25 * gamma_e) / det;
    double u2 = (0.5 * g) / det;
    double s2 = std::sqrt(2.0);
    double m11 = kappa, m12 = s2 * g, m21 = s2 * g, m22 = -0.5 * (kappa + gamma_e);
    double det2 = m11 * m22 - m12 * m21;
    double w20 = (m22 * (u1 / s2) - m12 * (-0.5 * u2)) / det2;
    double w11 = (-m21 * (u1 / s2) + m11 * (-0.5 * u2)) / det2;
    double r1 = s2 * w20 / (u1 * u1) - 1.0;
    double r2 = w11 / (u1 * u1) - u2 / u1;
    double int_r1 = -HBAR_MEV_PS * ((-0.5 * gamma_e * r1 + g * r2) / det);
    // 3x3 Lyapunov solve
    Mat L = {
        -kappa, -2.0 * g, 0.0,
        g, -0.5 * (kappa + gamma_e), -g,
        0.0, 2.0 * g, -gamma_e
    };
    std::vector<cd> rhs = {-r1 * r1, -r1 * r2, -r2 * r2};
    LUSolver lu(3, L);
    auto p = lu.solve(rhs);
    double int_r1_sq = HBAR_MEV_PS * p[0].real();
    return 2.0 * (-2.0 * int_r1 - int_r1_sq);
}

struct JCMeResult {
    double s;
    double n_b;
    double T_tot;
    double T_coh;
    double p_tail;
};

static JCMeResult solve_jc_me_cpp(
    double g, double kappa, double kr, double gamma_e, double gamma_phi,
    double phi_over_gm, bool two_sided, int n_max
) {
    double k_in = two_sided ? 0.5 * kr : kr;
    double k_out = two_sided ? 0.5 * kr : kr;
    double phi_in = phi_over_gm * gamma_e;
    double drive = std::sqrt(k_in * phi_in);
    int nb = n_max + 1;
    int dim = 2 * nb;  // |n, g> = n, |n, e> = nb + n

    Mat H(dim * dim, cd(0.0, 0.0));
    Mat b(dim * dim, cd(0.0, 0.0));
    Mat sm(dim * dim, cd(0.0, 0.0));
    for (int n = 0; n < nb; ++n) {
        if (n > 0) {
            double sq = std::sqrt(static_cast<double>(n));
            b[(n - 1) * dim + n] = sq;
            b[(nb + n - 1) * dim + (nb + n)] = sq;
        }
        sm[n * dim + (nb + n)] = 1.0;
    }
    Mat bd = mat_dag(b, dim);
    Mat sp = mat_dag(sm, dim);
    Mat bd_sm = mat_mul(bd, sm, dim);
    Mat b_sp = mat_mul(b, sp, dim);
    Mat ne_op = mat_mul(sp, sm, dim);
    for (int i = 0; i < dim * dim; ++i) {
        H[i] = -g * (bd_sm[i] + b_sp[i]) + cd(0.0, drive) * (bd[i] - b[i]);
    }
    std::vector<Mat> c_ops;
    Mat cb = b; for (auto& x : cb) x *= std::sqrt(kappa); c_ops.push_back(cb);
    Mat cs = sm; for (auto& x : cs) x *= std::sqrt(gamma_e); c_ops.push_back(cs);
    if (gamma_phi > 0.0) {
        Mat cp = ne_op; for (auto& x : cp) x *= std::sqrt(2.0 * gamma_phi);
        c_ops.push_back(cp);
    }
    int N = dim * dim;
    Mat L = build_superop(dim, H, c_ops);
    for (int j = 0; j < N; ++j) L[j] = cd(0.0, 0.0);
    for (int i = 0; i < dim; ++i) L[i * dim + i] = cd(1.0, 0.0);
    std::vector<cd> rhs(N, cd(0.0, 0.0));
    rhs[0] = cd(1.0, 0.0);
    auto rho = LUSolver(N, L).solve(rhs);

    double n_b = 0.0, n_e = 0.0;
    cd b_avg(0.0, 0.0);
    for (int n = 0; n < nb; ++n) {
        n_b += static_cast<double>(n) * (rho[n * dim + n].real() + rho[(nb + n) * dim + (nb + n)].real());
        n_e += rho[(nb + n) * dim + (nb + n)].real();
        if (n > 0) {
            double sq = std::sqrt(static_cast<double>(n));
            b_avg += sq * (rho[n * dim + (n - 1)] + rho[(nb + n) * dim + (nb + n - 1)]);
        }
    }
    double p_tail = rho[n_max * dim + n_max].real() + rho[(nb + n_max) * dim + (nb + n_max)].real();
    if (p_tail > 1e-7) throw std::runtime_error("C++17 JC ME Fock tail unconverged");
    return {1.0 - 2.0 * n_e, n_b, k_out * n_b / phi_in, k_out * std::norm(b_avg) / phi_in, p_tail};
}

static double max_phase_deg(double g, double kappa, double kr, double gamma_e, double gphi) {
    double gp = 0.5 * gamma_e + gphi;
    double best = 0.0;
    auto sweep = [&](double a, double b, int n) {
        for (int i = 0; i <= n; ++i) {
            double dv = a + (b - a) * (static_cast<double>(i) / n);
            cd dbg = cd(0.5 * kappa, -dv) + (g * g) / cd(gp, -dv);
            cd db0 = cd(0.5 * kappa, -dv);
            cd rg = 1.0 - kr / dbg;
            cd r0 = 1.0 - kr / db0;
            double ang = std::abs(std::arg(rg / r0));
            if (ang > best) best = ang;
        }
    };
    sweep(-10.0 * kappa, 10.0 * kappa, 2000);
    sweep(-2.0 * gp, 2.0 * gp, 2000);
    sweep(-0.2 * gp, 0.2 * gp, 1000);
    return best * 180.0 / PI;
}

static double qnm_complex_g2(double g_abs, double phi_rad, double kappa, double gamma_e) {
    cd gt = std::polar(g_abs, phi_rad);
    Mat M1 = {cd(0.0, -0.5 * kappa), gt, gt, cd(0.0, -0.5 * gamma_e)};
    auto c1 = LUSolver(2, M1).solve({-0.5, 0.0});
    double s2 = std::sqrt(2.0);
    Mat M2 = {cd(0.0, -kappa), s2 * gt, s2 * gt, cd(0.0, -0.5 * (kappa + gamma_e))};
    auto c2 = LUSolver(2, M2).solve({-c1[0] / s2, -0.5 * c1[1]});
    return 2.0 * std::norm(c2[0]) / (std::norm(c1[0]) * std::norm(c1[0]));
}

static double req_side_counts(double g2, double r_null, double z) {
    double msh = (1.0 + g2) / (1.0 + r_null);
    double t1 = (g2 > 0.0) ? g2 * std::log(g2 / (r_null * msh)) : 0.0;
    double t2 = std::log(1.0 / msh);
    return (z * z) / (2.0 * (t1 + t2));
}

int main() {
    auto [n1_cav, t1_n1_gp0] = solve_tc_weak(1, 41.7, 310.0, 25.0, 0.0);
    auto t1_n2_gp0 = solve_tc_weak(2, 41.7, 310.0, 25.0, 0.0).second;
    auto t1_n1_gp2 = solve_tc_weak(1, 41.7, 310.0, 25.0, 2.0).second;
    auto t1_n2_gp2 = solve_tc_weak(2, 41.7, 310.0, 25.0, 2.0).second;
    auto t1_n1_open = solve_tc_weak(1, 41.7, 310.0, 25.0, 0.0, 0.05, 0.05).second;

    double t2_tau_005 = analytic_g2_tau_n1(41.7, 310.0, 25.0, 0.005);
    double t2_tau_020 = analytic_g2_tau_n1(41.7, 310.0, 25.0, 0.020);
    double t2_tau_050 = analytic_g2_tau_n1(41.7, 310.0, 25.0, 0.050);
    double t2_J = jitter_integral_J(41.7, 310.0, 25.0);
    double t2_npcom_3ps = gaussian_conv_g2(41.7, 310.0, 25.0, 3.0);
    double t2_hyb_3ps = gaussian_conv_g2(2.0, 0.5, 0.05, 3.0);
    // Exact detuned Delta=g, gm=0 formula: k^2(4g^2+k^2) / (4g^2(g^2+k^2))? Verify via 2x2 solve!
    cd M1d[4] = {cd(160.0, -100.0), -160.0, -160.0, cd(160.0, 0.0)};
    Mat M1dm(M1d, M1d + 4);
    auto c1d = LUSolver(2, M1dm).solve({-0.5, 0.0});
    double s2 = std::sqrt(2.0);
    Mat M2dm = {cd(320.0, -200.0), -160.0 * s2, -160.0 * s2, cd(320.0, -100.0)};
    auto c2d = LUSolver(2, M2dm).solve({-c1d[0] / s2, -0.5 * c1d[1]});
    double t2_det_sc = 2.0 * std::norm(c2d[0]) / (std::norm(c1d[0]) * std::norm(c1d[0]));

    double ce_ag = 4.0 * 45.0 * 45.0 / (200.0 * 25.0);
    double t3_ag_dT = 0.4513 * 0.4513 * (1.0 - 1.0 / ((1.0 + ce_ag) * (1.0 + ce_ag)));
    double t3_ag_bc_ps1 = (1.0 + ce_ag) * (1.0 + ce_ag) / (8.0 * 0.4513 * ce_ag);
    double t3_ag_mf_ps2 = (1.0 + 0.5 * ce_ag) * (1.0 + 0.5 * ce_ag) / (4.0 * 0.4513 * ce_ag);
    double t3_ag_ph = max_phase_deg(45.0, 200.0, 200.0 * 0.4513, 25.0, 0.0);
    auto t3_ag_me = solve_jc_me_cpp(45.0, 200.0, 200.0 * 0.4513, 25.0, 0.0, t3_ag_mf_ps2, true, 9);
    double g_bc_c2 = std::sqrt(2000.0 * 0.2 / 2.0);
    auto t3_bc_c2_me = solve_jc_me_cpp(g_bc_c2, 2000.0, 1000.0, 0.2, 0.0, 1.0, true, 5);
    auto t3_hyb_d_me = solve_jc_me_cpp(2.0, 0.5, 0.425, 0.05, 0.2, 3.0, true, 11);
    double t3_hyb_ph = max_phase_deg(2.0, 0.5, 0.425, 0.05, 0.0);

    double J_v = 10.0, gp_v = 40.0, kd_v = 0.5, kp_v = 200.0, gm0_v = 0.1;
    double u_star = kp_v * J_v * gp_v / std::sqrt(kd_v * gm0_v);
    double t4_dpd_star = std::sqrt(u_star - 0.25 * kp_v * kp_v);
    double t4_C_max = 4.0 * J_v * J_v * gp_v * gp_v / (kp_v * std::pow(std::sqrt(kd_v) * gp_v + std::sqrt(gm0_v) * J_v, 2));
    double d_res_o = -t4_dpd_star * J_v * J_v / (t4_dpd_star * t4_dpd_star + 0.25 * kp_v * kp_v);
    double d_e_o = -t4_dpd_star * gp_v * gp_v / (t4_dpd_star * t4_dpd_star + 0.25 * kp_v * kp_v);
    double t4_g2_opt = solve_3body_hybrid_weak(J_v, gp_v, 0.0, kd_v, kp_v, gm0_v, -d_res_o, t4_dpd_star - d_res_o, -d_e_o, 0.0).second;

    double dpd_c = 350.0, J_c = 8.0, gp_c = 30.0, kp_c = 200.0;
    double d_res_c = -dpd_c * J_c * J_c / (dpd_c * dpd_c + 0.25 * kp_c * kp_c);
    double d_e_c = -dpd_c * gp_c * gp_c / (dpd_c * dpd_c + 0.25 * kp_c * kp_c);
    double t4_g2_cryo = solve_3body_hybrid_weak(J_c, gp_c, 0.0, 0.2, kp_c, 0.05, -d_res_c, dpd_c - d_res_c, -d_e_c, 0.0).second;
    double t4_qnm_30 = qnm_complex_g2(41.7, 30.0 * PI / 180.0, 310.0, 25.0);

    double t5_mu_016_050 = req_side_counts(0.16, 0.50, 5.0);
    double t5_mu_016_100 = req_side_counts(0.16, 1.00, 5.0);
    double t5_mu_3ps_100 = req_side_counts(t2_npcom_3ps, 1.00, 5.0);
    double t5_penalty = t5_mu_3ps_100 / t5_mu_016_100;
    double t5_g0_jagg = 33.6 * DEBYE_C_M * 60e6 / E_CHG * 1000.0;
    double omega_690 = 2.0 * PI * C_LIGHT / 690e-9;
    double t5_veff_ratio = (HBAR_SI * omega_690 / (2.0 * EPS0 * 60e6 * 60e6) * 1e27) / 55.0;

    std::cout << std::setprecision(17);
    std::cout << "{\n";
    std::cout << "  \"T1\": {\n";
    std::cout << "    \"N1_g41p7_k310_gm25_gp0\": " << t1_n1_gp0 << ",\n";
    std::cout << "    \"N2_g41p7_k310_gm25_gp0\": " << t1_n2_gp0 << ",\n";
    std::cout << "    \"N1_g41p7_k310_gm25_gp2\": " << t1_n1_gp2 << ",\n";
    std::cout << "    \"N2_g41p7_k310_gm25_gp2\": " << t1_n2_gp2 << ",\n";
    std::cout << "    \"N1_g41p7_k310_gm25_open_005\": " << t1_n1_open << ",\n";
    std::cout << "    \"N1_g41p7_k310_gm25_n_cav_over_E2\": " << n1_cav << "\n";
    std::cout << "  },\n";
    std::cout << "  \"T2\": {\n";
    std::cout << "    \"g2_tau_0p005ps\": " << t2_tau_005 << ",\n";
    std::cout << "    \"g2_tau_0p020ps\": " << t2_tau_020 << ",\n";
    std::cout << "    \"g2_tau_0p050ps\": " << t2_tau_050 << ",\n";
    std::cout << "    \"J_ps_npcom\": " << t2_J << ",\n";
    std::cout << "    \"g2_meas_npcom_3ps\": " << t2_npcom_3ps << ",\n";
    std::cout << "    \"g2_meas_hybrid_q3000_3ps\": " << t2_hyb_3ps << ",\n";
    std::cout << "    \"g2_detuned_gm0_sc_rep\": " << t2_det_sc << "\n";
    std::cout << "  },\n";
    std::cout << "  \"T3\": {\n";
    std::cout << "    \"ag_bowtie_delta_T\": " << t3_ag_dT << ",\n";
    std::cout << "    \"ag_bowtie_bc_phi_sat_1s_over_gamma\": " << t3_ag_bc_ps1 << ",\n";
    std::cout << "    \"ag_bowtie_max_phase_deg\": " << t3_ag_ph << ",\n";
    std::cout << "    \"ag_bowtie_me_s_at_mf_phi_sat\": " << t3_ag_me.s << ",\n";
    std::cout << "    \"bad_cavity_C2_me_s_at_mf_phi_sat\": " << t3_bc_c2_me.s << ",\n";
    std::cout << "    \"hyb_deph0p2_me_s_at_phi3\": " << t3_hyb_d_me.s << ",\n";
    std::cout << "    \"hyb_deph0p2_me_T_tot_at_phi3\": " << t3_hyb_d_me.T_tot << ",\n";
    std::cout << "    \"hyb_deph0p2_me_T_coh_at_phi3\": " << t3_hyb_d_me.T_coh << ",\n";
    std::cout << "    \"hybrid_q3000_max_phase_deg\": " << t3_hyb_ph << "\n";
    std::cout << "  },\n";
    std::cout << "  \"T4\": {\n";
    std::cout << "    \"dpd_star_meV\": " << t4_dpd_star << ",\n";
    std::cout << "    \"C_hyb_max\": " << t4_C_max << ",\n";
    std::cout << "    \"g2_a_0_scan_opt\": " << t4_g2_opt << ",\n";
    std::cout << "    \"g2_a_0_hybrid_cryo_opt_res\": " << t4_g2_cryo << ",\n";
    std::cout << "    \"g2_qnm_30deg\": " << t4_qnm_30 << "\n";
    std::cout << "  },\n";
    std::cout << "  \"T5\": {\n";
    std::cout << "    \"mu_side_5sigma_g016_vs_050\": " << t5_mu_016_050 << ",\n";
    std::cout << "    \"mu_side_5sigma_g016_vs_100\": " << t5_mu_016_100 << ",\n";
    std::cout << "    \"mu_side_5sigma_g3ps_vs_100\": " << t5_mu_3ps_100 << ",\n";
    std::cout << "    \"smear_penalty_ratio\": " << t5_penalty << ",\n";
    std::cout << "    \"g0_jagg_calc_meV\": " << t5_g0_jagg << ",\n";
    std::cout << "    \"V_eff_ratio_n1\": " << t5_veff_ratio << "\n";
    std::cout << "  }\n";
    std::cout << "}\n";
    return 0;
}
