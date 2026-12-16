/*
 * everpresent_lambda_v3.c
 *
 * Properly Friedmann-normalized (3 H^2 = rho_m + rho_r + Lambda, H_0 = 1)
 * 50,000-universe head-to-head test of FIVE causal-set dark-energy models
 * against the exact Planck CMB + BBN + Today + DESI DR2 gauntlet!
 *
 * Models tested (all starting with ZERO bare cosmological constant):
 *   A. Baseline Sorkin Model 1 (white noise in V, constant alpha)
 *   B. Conformal-Trace / Matter-Activated (T^mu_mu = rho_m -> Var ~ f_m^2 dV)
 *   C. Zwane-Afshordi-Sorkin Model 2 (correlated OU in ln V, tau_c = 4.0)
 *   D1. Structure-Coupled BD (white noise in V weighted by g_struct = sigma^2/(1+sigma^2))
 *   D2. Smooth Structure-Coupled BD (correlated OU in ln V weighted by g_struct)
 *
 * Also prints the exact falsifiable redshift profile <Omega_L(z)> at
 * z = 0, 0.5, 1.0, 2.0, 5.0, 1100 vs LambdaCDM!
 *
 * Compile: clang -O3 -lm everpresent_lambda_v3.c -o everpresent_lambda_v3
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static uint64_t s_rng[4] = {
    0x123456789abcdef0ULL, 0xfedcba9876543210ULL,
    0x0f1e2d3c4b5a6978ULL, 0x8796a5b4c3d2e1f0ULL
};
static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t xrand(void) {
    uint64_t r = rotl64(s_rng[1] * 5, 7) * 9;
    uint64_t t = s_rng[1] << 17;
    s_rng[2] ^= s_rng[0]; s_rng[3] ^= s_rng[1];
    s_rng[1] ^= s_rng[2]; s_rng[0] ^= s_rng[3];
    s_rng[2] ^= t; s_rng[3] = rotl64(s_rng[3], 45);
    return r;
}
static inline double urand(void) { return (xrand() >> 11) * (1.0 / 9007199254740992.0); }
static inline double grand(void) {
    double u1 = urand(); if (u1 < 1e-15) u1 = 1e-15;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * urand());
}

/* Friedmann units: 3 H^2 = rho_m + rho_r + Lam, with H_0 = 1 -> 3 H_0^2 = 3.0!
 * So rho_m0 = 3 * OM0, rho_r0 = 3 * OR0, and Omega_L = Lam / (3 H^2).
 * In these exact Sorkin units (G = 1/8pi), Lam = alpha * S / V gives:
 *   sigma(Omega_L) = alpha / (3 * sqrt(V H^4))
 *   Matter era:    V H^4 = 16*pi/1485 = 0.03385 -> sigma = 1.812 * alpha
 *   Radiation era: V H^4 = pi/210     = 0.01496 -> sigma = 2.725 * alpha (1.50x bigger!) */
static const double OM0 = 0.315;
static const double OR0 = 9.26e-5; /* z_eq = 3400 */

static inline double sigma_growth(double a) {
    double a_eq = OR0 / OM0;
    double d_lin = (a + 0.667 * a_eq) / (1.0 + 0.667 * a_eq);
    return 0.811 * d_lin;
}

typedef struct {
    int n_univ, n_survive, n_pass_cmb, n_pass_today, n_pass_joint, n_pass_desi;
    double mean_omL_cmb, mean_omL0, mean_w0, mean_wa;
    double prof_z05, prof_z10, prof_z20, prof_z50;
} SimStats;

static SimStats run_model(int model_id, double alpha, int n_univ, int n_steps) {
    SimStats st = {0};
    st.n_univ = n_univ;

    const double lna_min = -14.0, lna_max = 0.0;
    const double dlna = (lna_max - lna_min) / n_steps;

    int idx_bbn = (int)round((-13.815 - lna_min) / dlna);
    int idx_cmb = (int)round((-7.004 - lna_min) / dlna);
    int idx_z50 = (int)round((-1.7918 - lna_min) / dlna); /* z = 5.0 */
    int idx_z20 = (int)round((-1.0986 - lna_min) / dlna); /* z = 2.0 */
    int idx_z10 = (int)round((-0.6931 - lna_min) / dlna); /* z = 1.0 */
    int idx_z05 = (int)round((-0.4055 - lna_min) / dlna); /* z = 0.5 */
    int idx_z02 = (int)round((-0.1823 - lna_min) / dlna); /* z = 0.2 */

    double sum_cmb = 0, sum_om0 = 0, sum_w0 = 0, sum_wa = 0;
    double s_z05 = 0, s_z10 = 0, s_z20 = 0, s_z50 = 0;
    int cnt_joint = 0, cnt_w = 0;

    const double rho_m0 = 3.0 * OM0;
    const double rho_r0 = 3.0 * OR0;

    for (int u = 0; u < n_univ; u++) {
        double a0 = exp(lna_min);
        /* H = sqrt(OR0)/a^2, eta = a/sqrt(OR0) */
        double sOR = sqrt(OR0);
        double eta = a0 / sOR;
        double c4 = OR0 * OR0;
        double M0 = c4 * pow(eta, 5) / 5.0;
        double M1 = c4 * pow(eta, 6) / 6.0;
        double M2 = c4 * pow(eta, 7) / 7.0;
        double M3 = c4 * pow(eta, 8) / 8.0;
        double V = (4.0 * M_PI / 3.0) * (eta*eta*eta*M0 - 3.0*eta*eta*M1 + 3.0*eta*M2 - M3);

        double S_acc = 0.0;
        double xi_ou = grand();
        double Lam = 0.0;

        int alive = 1;
        double omL_bbn = 0, omL_cmb = 0, omL_z50 = 0, omL_z20 = 0, omL_z10 = 0, omL_z05 = 0;
        double Lam_z05 = 0, Lam_z02 = 0, a_z05 = 0, a_z02 = 0;

        for (int step = 0; step < n_steps; step++) {
            double lna = lna_min + step * dlna;
            double a = exp(lna);
            double rho_m = rho_m0 / (a*a*a);
            double rho_r = rho_r0 / (a*a*a*a);
            double H2 = (rho_m + rho_r + Lam) / 3.0;
            if (H2 <= 0.0 || !isfinite(H2)) { alive = 0; break; }
            double H = sqrt(H2);
            double omL = Lam / (3.0 * H2);

            if (step == idx_bbn) omL_bbn = omL;
            if (step == idx_cmb) omL_cmb = omL;
            if (step == idx_z50) omL_z50 = omL;
            if (step == idx_z20) omL_z20 = omL;
            if (step == idx_z10) omL_z10 = omL;
            if (step == idx_z05) { omL_z05 = omL; Lam_z05 = Lam; a_z05 = a; }
            if (step == idx_z02) { Lam_z02 = Lam; a_z02 = a; }

            double d_eta1 = 1.0 / (a * H);
            double a_mid = exp(lna + 0.5 * dlna);
            double eta_mid = eta + 0.5 * dlna * d_eta1;
            double H2_mid = (rho_m0/(a_mid*a_mid*a_mid) + rho_r0/(a_mid*a_mid*a_mid*a_mid) + Lam) / 3.0;
            if (H2_mid <= 0.0) { alive = 0; break; }
            double H_mid = sqrt(H2_mid);
            double d_eta2 = 1.0 / (a_mid * H_mid);
            double a4_2 = a_mid*a_mid*a_mid*a_mid;

            eta += dlna * d_eta2;
            M0  += dlna * a4_2 * d_eta2;
            M1  += dlna * a4_2 * eta_mid * d_eta2;
            M2  += dlna * a4_2 * eta_mid*eta_mid * d_eta2;
            M3  += dlna * a4_2 * eta_mid*eta_mid*eta_mid * d_eta2;

            double V_new = (4.0 * M_PI / 3.0) *
                (eta*eta*eta*M0 - 3.0*eta*eta*M1 + 3.0*eta*M2 - M3);
            double dV = V_new - V;
            if (dV <= 0.0 || !isfinite(V_new)) { alive = 0; break; }

            double g_noise = grand();
            if (model_id == 0) {
                /* A: Baseline Sorkin Model 1 */
                S_acc += sqrt(dV) * g_noise;
                Lam = alpha * S_acc / V_new;
            } else if (model_id == 1) {
                /* B: Conformal-trace matter-activated */
                double fm = rho_m / (rho_m + rho_r);
                S_acc += fm * sqrt(dV) * g_noise;
                Lam = alpha * S_acc / V_new;
            } else if (model_id == 2) {
                /* C: Zwane-Afshordi-Sorkin Model 2 (OU in ln V, tau_c = 4.0) */
                double dlnV = log(V_new / V);
                double decay = exp(-dlnV / 4.0);
                xi_ou = decay * xi_ou + sqrt(1.0 - decay*decay) * g_noise;
                Lam = alpha * xi_ou / sqrt(V_new);
            } else if (model_id == 3) {
                /* D1: Structure-Coupled BD (white noise in V * g_struct) */
                double sig = sigma_growth(a_mid);
                double g_str = (sig * sig) / (1.0 + sig * sig);
                S_acc += g_str * sqrt(dV) * g_noise;
                Lam = alpha * S_acc / V_new;
            } else if (model_id == 4) {
                /* D2: Smooth Structure-Coupled BD (correlated OU in ln V * g_struct) */
                double dlnV = log(V_new / V);
                double decay = exp(-dlnV / 6.0);
                xi_ou = decay * xi_ou + sqrt(1.0 - decay*decay) * g_noise;
                double sig = sigma_growth(a_mid);
                double g_str = (sig * sig) / (1.0 + sig * sig);
                Lam = alpha * g_str * xi_ou / sqrt(V_new);
            }
            V = V_new;
        }

        if (!alive) continue;
        double H2_0 = (rho_m0 + rho_r0 + Lam) / 3.0;
        if (H2_0 <= 0.0 || !isfinite(H2_0)) continue;
        double omL0 = Lam / (3.0 * H2_0);

        st.n_survive++;
        int ok_bbn = (fabs(omL_bbn) < 0.05);
        int ok_cmb = (fabs(omL_cmb) < 0.02);
        int ok_tod = (omL0 >= 0.64 && omL0 <= 0.72);
        if (ok_cmb) st.n_pass_cmb++;
        if (ok_tod) st.n_pass_today++;

        if (ok_bbn && ok_cmb && ok_tod) {
            st.n_pass_joint++;
            cnt_joint++;
            sum_cmb += fabs(omL_cmb);
            sum_om0 += omL0;
            s_z05 += omL_z05; s_z10 += omL_z10; s_z20 += omL_z20; s_z50 += omL_z50;

            if (Lam > 0.0 && Lam_z02 > 0.0 && Lam_z05 > 0.0) {
                double w_low  = -1.0 - (1.0/3.0) * log(Lam / Lam_z02) / log(1.0 / a_z02);
                double w_high = -1.0 - (1.0/3.0) * log(Lam_z02 / Lam_z05) / log(a_z02 / a_z05);
                double a_low = 0.5 * (1.0 + a_z02);
                double a_high = 0.5 * (a_z02 + a_z05);
                double wa = (w_high - w_low) / ((1.0 - a_high) - (1.0 - a_low));
                double w0 = w_low - wa * (1.0 - a_low);
                sum_w0 += w0; sum_wa += wa; cnt_w++;
                if (w0 >= -0.95 && w0 <= -0.50 && wa < 0.0) st.n_pass_desi++;
            }
        }
    }

    if (cnt_joint > 0) {
        st.mean_omL_cmb = sum_cmb / cnt_joint;
        st.mean_omL0    = sum_om0 / cnt_joint;
        st.prof_z05 = s_z05 / cnt_joint;
        st.prof_z10 = s_z10 / cnt_joint;
        st.prof_z20 = s_z20 / cnt_joint;
        st.prof_z50 = s_z50 / cnt_joint;
    }
    if (cnt_w > 0) {
        st.mean_w0 = sum_w0 / cnt_w;
        st.mean_wa = sum_wa / cnt_w;
    }
    return st;
}

int main(void) {
    printf("===================================================================================\n");
    printf("  EVERPRESENT LAMBDA v3: EXACT FRIEDMANN NORMALIZATION (3 H^2 = rho_m + rho_r + L)\n");
    printf("  50,000 Universes / Model | Gauntlet: BBN<0.05 & CMB<0.02 & Om_L0 in [0.64, 0.72]\n");
    printf("===================================================================================\n\n");

    const int N_UNIV = 50000, N_STEPS = 280;
    const char *names[5] = {
        "Model A : Baseline Sorkin Model 1 (white noise in V)",
        "Model B : Conformal-Trace Matter-Activated (Var ~ f_m^2 dV)",
        "Model C : Zwane-Afshordi-Sorkin Model 2 (correlated OU in ln V)",
        "Model D1: Structure-Coupled BD (white noise * g_struct)",
        "Model D2: Smooth Structure-Coupled BD (OU in ln V * g_struct)"
    };
    double alphas[5][4] = {
        {0.12, 0.20, 0.30, 0.45},
        {0.12, 0.20, 0.30, 0.45},
        {0.12, 0.20, 0.30, 0.45},
        {1.00, 1.80, 2.80, 4.00},
        {0.60, 1.00, 1.50, 2.20}
    };

    SimStats bestD1 = {0}, bestD2 = {0};
    for (int m = 0; m < 5; m++) {
        printf(">>> %s\n", names[m]);
        printf("  alpha | Survive | Pass CMB | Pass Today | JOINT PASS | DESI Quad | <|OmL_CMB|> | <w0>  | <wa>\n");
        printf("  ------+---------+----------+------------+------------+-----------+-------------+-------+------\n");
        for (int j = 0; j < 4; j++) {
            SimStats s = run_model(m, alphas[m][j], N_UNIV, N_STEPS);
            printf("  %5.2f | %6.1f%% |  %6.2f%% |   %6.2f%%  |  %7.3f%%  |  %6.3f%%  |  %.2e   | %+5.2f | %+5.2f\n",
                   alphas[m][j],
                   100.0*s.n_survive/s.n_univ, 100.0*s.n_pass_cmb/s.n_univ,
                   100.0*s.n_pass_today/s.n_univ, 100.0*s.n_pass_joint/s.n_univ,
                   100.0*s.n_pass_desi/s.n_univ, s.mean_omL_cmb, s.mean_w0, s.mean_wa);
            if (m == 3 && j == 1) bestD1 = s;
            if (m == 4 && j == 2) bestD2 = s;
        }
        printf("\n");
    }

    printf("[Falsifiable Redshift Profile <Omega_L(z)> vs Standard LambdaCDM (Om0=0.315, OmL0=0.685)]:\n");
    printf("  Redshift z |  LambdaCDM  | Model D1 (alpha=1.80) | Model D2 (alpha=1.50)\n");
    printf("  -----------+-------------+-----------------------+----------------------\n");
    double zs[5] = {0.0, 0.5, 1.0, 2.0, 5.0};
    double d1p[5] = {bestD1.mean_omL0, bestD1.prof_z05, bestD1.prof_z10, bestD1.prof_z20, bestD1.prof_z50};
    double d2p[5] = {bestD2.mean_omL0, bestD2.prof_z05, bestD2.prof_z10, bestD2.prof_z20, bestD2.prof_z50};
    for (int i = 0; i < 5; i++) {
        double a = 1.0 / (1.0 + zs[i]);
        double lcdm = 0.685 / (0.685 + OM0/(a*a*a) + OR0/(a*a*a*a));
        printf("    z = %3.1f  |    %6.4f   |        %6.4f         |        %6.4f\n",
               zs[i], lcdm, d1p[i], d2p[i]);
    }
    printf("    z =1100  |    0.0000   |       %.2e        |       %.2e\n\n",
           bestD1.mean_omL_cmb, bestD2.mean_omL_cmb);

    /* Step-size convergence check on Model D2 (N_steps = 280 vs 560) */
    printf("[Convergence Check] Model D2 at alpha = 1.50 (N_steps = 280 vs 560, 20k universes):\n");
    SimStats c1 = run_model(4, 1.50, 20000, 280);
    SimStats c2 = run_model(4, 1.50, 20000, 560);
    printf("  N=280: Joint = %.3f%%, DESI = %.3f%%, <|OmL_CMB|> = %.2e, <w0> = %+.2f, <wa> = %+.2f\n",
           100.0*c1.n_pass_joint/c1.n_univ, 100.0*c1.n_pass_desi/c1.n_univ, c1.mean_omL_cmb, c1.mean_w0, c1.mean_wa);
    printf("  N=560: Joint = %.3f%%, DESI = %.3f%%, <|OmL_CMB|> = %.2e, <w0> = %+.2f, <wa> = %+.2f\n",
           100.0*c2.n_pass_joint/c2.n_univ, 100.0*c2.n_pass_desi/c2.n_univ, c2.mean_omL_cmb, c2.mean_w0, c2.mean_wa);

    return 0;
}
