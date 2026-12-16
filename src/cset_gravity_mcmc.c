#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

/*
 * FRONTIER #2 — STEPS 2 & 3: TRUE BACKGROUND-FREE NON-PERTURBATIVE CAUSAL-SET QUANTUM GRAVITY MCMC
 * (Surya 2012 CQG 29, 132001 / Glaser-O'Connor-Surya 2018 — ZERO Background Metric, ZERO Coordinates!)
 *
 * Configuration space: All 2D causal orders Omega_2D(N) of N = 36 discrete spacetime events,
 * represented as a permutation pi of {0..N-1} where causal order is:
 *     i < j   IFF   i < j  AND  pi[i] < pi[j]
 * This space contains smooth 1+1D manifold-like causal sets (R ~ 0.50, d_MM ~ 2.00),
 * 1D singular chains (R = 1.00, d_MM = 1.00), non-manifold antichains (R = 0.00, d_MM -> inf),
 * and crystalline/layered non-manifold posets.
 *
 * Purely Combinatorial Sorkin-Smeared 2D Benincasa-Dowker Action (ZERO coordinates!):
 *   S_BD(C; eps) = 2*eps * [ N - 2*eps * sum_{n=0}^{N-2} f_2(n, eps) * N_n(C) ]
 * where N_n(C) is the total number of causal intervals I(i, j) containing EXACTLY n elements, and:
 *   f_2(n, eps) = (1 - eps)^n - 2*eps*n*(1 - eps)^(n-1) + 0.5*eps^2*n*(n-1)*(1 - eps)^(n-2)
 *   (At eps = 1: reduces exactly to S_BD = 2*(N - 2*N_0 + 4*N_1 - 2*N_2)!)
 *
 * PART 1 (Background-Free Surya Quantum Gravity Phase Transition):
 *   Run Metropolis-Hastings MCMC with Boltzmann weight exp(-beta * S_BD(C; eps)) across beta = 0..4.0!
 *   Measure:
 *     - Ordering fraction R = 2*N_rel / (N*(N-1))
 *     - Emergent Myrheim-Meyer spacetime dimension d_MM (exact Gamma inversion of R(d)!)
 *     - Mean action S_BD / N and heat capacity C_V = beta^2 * Var(S_BD) / N
 *   Watch the pure Benincasa-Dowker action drive a sharp non-perturbative phase transition!
 *
 * PART 2 (Non-Perturbative Back-Reaction of a Localized Heavy Matter Core in Background-Free MCMC):
 *   Couple a heavy localized matter stress-energy term (driving a core subset of K = 10 events to
 *   collapse into a high-density singular timelike chain: E_core = -mu_core * N_rel_core) directly
 *   into the background-free causal-set path integral:
 *     S_tot = beta * S_BD(C) + E_core(C)
 *   Compare:
 *     (A) Pure matter collapse WITHOUT Benincasa-Dowker gravity (beta = 0.0):
 *         Watch the core collapse all the way to a singular 1D chain (R_core -> 1.00, d_MM -> 1.00)!
 *     (B) Full non-perturbative Benincasa-Dowker gravity turned ON (beta > 0):
 *         Does the discrete Benincasa-Dowker action dynamically push back against singular collapse
 *         and regulate the core's emergent dimension / curvature?!
 */

static uint64_t rng_s[4];
static inline uint64_t rotl(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t next_u64(void) {
    const uint64_t res = rotl(rng_s[1] * 5, 7) * 9;
    const uint64_t t = rng_s[1] << 17;
    rng_s[2] ^= rng_s[0]; rng_s[3] ^= rng_s[1]; rng_s[1] ^= rng_s[2]; rng_s[0] ^= rng_s[3];
    rng_s[2] ^= t; rng_s[3] = rotl(rng_s[3], 45);
    return res;
}
static inline double rand_u(void) { return ((next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
static void seed_rng(uint64_t seed) {
    for (int i = 0; i < 4; i++) {
        seed += 0x9e3779b97f4a7c15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        rng_s[i] = z ^ (z >> 31);
    }
}

/* Exact Myrheim-Meyer dimension d from ordering fraction R = Gamma(d+1)*Gamma(d/2)/(2*Gamma(3d/2)) via bisection */
static double myrheim_meyer_dim(double R) {
    if (R >= 0.999) return 1.0;
    if (R <= 0.005) return 9.99;
    double lo = 1.0, hi = 12.0;
    for (int it = 0; it < 50; it++) {
        double mid = 0.5 * (lo + hi);
        double rm = exp(lgamma(mid + 1.0) + lgamma(0.5 * mid) - log(2.0) - lgamma(1.5 * mid));
        if (rm > R) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}

#define N_EV 36
static double g_f2[N_EV];

static void init_f2(double eps) {
    double q = 1.0 - eps;
    for (int n = 0; n < N_EV; n++) {
        double t0 = pow(q, n);
        double t1 = (n >= 1) ? -2.0 * eps * n * pow(q, n - 1) : 0.0;
        double t2 = (n >= 2) ? +0.5 * eps * eps * n * (n - 1) * pow(q, n - 2) : 0.0;
        g_f2[n] = t0 + t1 + t2;
    }
}

/* Fast O(N^2) exact evaluator of S_BD(pi; eps), total relations N_rel, links N_0, and core relations N_rel_core
   (for central core elements i in [core_lo, core_hi))! */
static double eval_cset(const int *pi, double eps, int core_lo, int core_hi,
                        int *n_rel_out, int *n_links_out, int *n_core_rel_out) {
    int n_rel = 0, n_links = 0, n_core_rel = 0;
    double acc = 0.0;
    for (int i = 0; i < N_EV; i++) {
        int vi = pi[i];
        int i_in_core = (i >= core_lo && i < core_hi);
        for (int j = i + 1; j < N_EV; j++) {
            int vj = pi[j];
            if (vj > vi) {
                n_rel++;
                if (i_in_core && j < core_hi) n_core_rel++;
                /* Count k in (i, j) with vi < pi[k] < vj */
                int n_in = 0;
                for (int k = i + 1; k < j; k++) {
                    if (pi[k] > vi && pi[k] < vj) n_in++;
                }
                if (n_in == 0) n_links++;
                acc += g_f2[n_in];
            }
        }
    }
    *n_rel_out = n_rel;
    *n_links_out = n_links;
    *n_core_rel_out = n_core_rel;
    return 2.0 * eps * ((double)N_EV - 2.0 * eps * acc);
}

static void run_mcmc_point(double beta, double eps, double mu_core, int n_therm, int n_meas, int stride,
                           double *R_m, double *d_m, double *S_m, double *Cv_m,
                           double *R_core_m, double *d_core_m, double *acc_rate) {
    int pi[N_EV];
    for (int i = 0; i < N_EV; i++) pi[i] = i;
    /* Start from random 2D manifold-like permutation */
    for (int i = N_EV - 1; i > 0; i--) {
        int j = (int)(rand_u() * (i + 1));
        int tmp = pi[i]; pi[i] = pi[j]; pi[j] = tmp;
    }

    int core_lo = 13, core_hi = 23; /* 10 core events in the middle */
    int n_rel, n_links, n_core;
    double S_bd = eval_cset(pi, eps, core_lo, core_hi, &n_rel, &n_links, &n_core);
    double E_tot = beta * S_bd - mu_core * (double)n_core;

    long long accepted = 0, proposed = 0;
    double sum_R = 0, sum_S = 0, sum_S2 = 0, sum_Rc = 0;
    int n_samples = 0;

    int total_steps = n_therm + n_meas * stride;
    for (int step = 0; step < total_steps; step++) {
        int a = (int)(rand_u() * N_EV);
        int b = (int)(rand_u() * (N_EV - 1));
        if (b >= a) b++;
        int tmp = pi[a]; pi[a] = pi[b]; pi[b] = tmp;

        int nr2, nl2, nc2;
        double S2 = eval_cset(pi, eps, core_lo, core_hi, &nr2, &nl2, &nc2);
        double E2 = beta * S2 - mu_core * (double)nc2;
        double dE = E2 - E_tot;
        proposed++;
        if (dE <= 0.0 || rand_u() < exp(-dE)) {
            S_bd = S2; E_tot = E2; n_rel = nr2; n_links = nl2; n_core = nc2;
            accepted++;
        } else {
            tmp = pi[a]; pi[a] = pi[b]; pi[b] = tmp;
        }

        if (step >= n_therm && ((step - n_therm) % stride == 0)) {
            double R = 2.0 * n_rel / (double)(N_EV * (N_EV - 1));
            double Rc = 2.0 * n_core / (double)((core_hi - core_lo) * (core_hi - core_lo - 1));
            sum_R  += R;
            sum_Rc += Rc;
            sum_S  += S_bd;
            sum_S2 += S_bd * S_bd;
            n_samples++;
        }
    }

    *R_m = sum_R / n_samples;
    *d_m = myrheim_meyer_dim(*R_m);
    *R_core_m = sum_Rc / n_samples;
    *d_core_m = myrheim_meyer_dim(*R_core_m);
    *S_m = (sum_S / n_samples) / N_EV;
    double varS = fmax(0.0, (sum_S2 / n_samples) - pow(sum_S / n_samples, 2.0));
    *Cv_m = (beta * beta * varS) / N_EV;
    *acc_rate = (double)accepted / proposed;
}

int main(void) {
    seed_rng(20261216ULL);
    const double eps = 0.25; /* Classic Surya smeared 2D BD action (suppresses UV noise while keeping phase transition!) */
    init_f2(eps);

    printf("=====================================================================================================\n");
    printf("FRONTIER #2B: BACKGROUND-FREE NON-PERTURBATIVE CAUSAL-SET QUANTUM GRAVITY MCMC (N = %d, eps = %.2f)\n",
           N_EV, eps);
    printf("ZERO background metric, ZERO coordinates! Pure path integral Z = sum_{C in Omega_2D} exp(-beta S_BD)\n");
    printf("=====================================================================================================\n\n");

    printf("PART 1: SURYA NON-PERTURBATIVE QUANTUM GRAVITY PHASE TRANSITION (mu_core = 0)\n");
    printf("  beta  | Order Frac R | Emergent d_MM | Action <S_BD>/N | Heat Cap C_V | Accept | Phase\n");
    printf("  ------+--------------+---------------+-----------------+--------------+--------+-------------------\n");
    double betas[9] = {0.0, 0.25, 0.50, 0.80, 1.10, 1.40, 1.80, 2.40, 3.20};
    for (int i = 0; i < 9; i++) {
        double Rm, dm, Sm, Cvm, Rcm, dcm, acc;
        run_mcmc_point(betas[i], eps, 0.0, 40000, 3000, 20, &Rm, &dm, &Sm, &Cvm, &Rcm, &dcm, &acc);
        const char *phase = (Rm < 0.56) ? "Manifold-like (2D!)" : (Rm < 0.78 ? "TRANSITION ZONE" : "Crystalline/Chain");
        printf("  %5.2f |    %6.4f    |     %5.3f     |     %+7.3f     |    %6.3f    |  %4.1f%% | %s\n",
               betas[i], Rm, dm, Sm, Cvm, 100.0 * acc, phase);
    }

    printf("\n=====================================================================================================\n");
    printf("PART 2: NON-PERTURBATIVE GRAVITATIONAL BACK-REACTION ON A COLLAPSING HEAVY CORE (K = 10 core events)\n");
    printf("Core matter term E_core = -mu_core * N_rel_core pulls core toward a singular 1D chain (R_core -> 1.0)\n");
    printf("Compare: Gravity OFF (beta = 0.0) vs Benincasa-Dowker Quantum Gravity ON (beta = 0.80, 1.50)\n");
    printf("=====================================================================================================\n\n");
    printf("  mu_core | [Gravity OFF: R_core, d_core] | [BD QG beta=0.8: R_core, d_core] | [BD QG beta=1.5: R_core, d_core]\n");
    printf("  --------+-------------------------------+----------------------------------+---------------------------------\n");
    double mus[5] = {0.0, 0.15, 0.30, 0.60, 1.00};
    for (int i = 0; i < 5; i++) {
        double r0, d0, s0, c0, rc0, dc0, a0;
        double r1, d1, s1, c1, rc1, dc1, a1;
        double r2, d2, s2, c2, rc2, dc2, a2;
        run_mcmc_point(0.00, eps, mus[i], 30000, 2000, 15, &r0, &d0, &s0, &c0, &rc0, &dc0, &a0);
        run_mcmc_point(0.80, eps, mus[i], 30000, 2000, 15, &r1, &d1, &s1, &c1, &rc1, &dc1, &a1);
        run_mcmc_point(1.50, eps, mus[i], 30000, 2000, 15, &r2, &d2, &s2, &c2, &rc2, &dc2, &a2);
        printf("   %5.2f  |    R=%5.3f  (d_MM = %5.3f)   |     R=%5.3f  (d_MM = %5.3f)      |     R=%5.3f  (d_MM = %5.3f)\n",
               mus[i], rc0, dc0, rc1, dc1, rc2, dc2);
    }
    return 0;
}
