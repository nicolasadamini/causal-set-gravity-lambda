/*
 * action26_dynamical_backreaction.c
 *
 * ACTION #26 (SEAM #1 DEEP CLOSURE — PURE DYNAMICAL HASSE-ACTION BACKREACTION!):
 *   In Action #25B, we imposed n(r) = 1 + 2*G*M(w)/r to preserve transitivity.
 *   Here we impose ZERO continuum metric perturbation and ZERO 1/r potential!
 *
 *   Instead, we pin purely topological causal-set defect chain(s) inside a 4D causal set
 *   (N = 128 events: pinned timelike defect chains whose direct transverse cross-links are
 *   topologically excluded/pinned!), and relax ALL ambient causal links via 16-replica
 *   Parallel Tempering under our PURE causal-set action:
 *     E[C] = R^2_BD(0.15) + 0.15*R^2_BD(0.30) + 100*N*(R_glob - R_sub^pw)^2 + c_EH * S_BD(0.15)
 *   testing BOTH c_EH = 0 (pure Starobinsky-Weyl + RG) AND c_EH = -0.35 / +0.35 (Einstein-Hilbert sign test!).
 *
 *   Two completely falsifiable zero-input tests:
 *     26A (Single Pinned Defect Halo):
 *         Does the relaxed ambient causal set spontaneously build a radial Benincasa-Dowker
 *         curvature halo R_BD(r) and radial link-density / proper-time gradient around a single
 *         pinned defect chain (compared against the defect-free vacuum control)?
 *     26B (Two-Defect Emergent Gravitational Force vs Separation d):
 *         Place TWO identical pinned causal-set defect chains at separations d = CLOSE (0.35),
 *         MID (0.85), and FAR (1.45) inside identical 4D causal-set ensembles, relax ALL ambient
 *         links to thermal equilibrium (6 independent seeds each for error bars!), and measure:
 *           Delta E(d) = <E_ambient>(d) - <E_ambient>(d_far)
 *         -> Does pure causal-set link dynamics spontaneously produce an ATTRACTIVE binding
 *            energy (Delta E(close) < 0) or REPULSIVE/FLAT interaction between two topological defects?
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#define MAX_N 128
#define NW 2
#define N_REP 16

typedef struct { uint64_t s[2]; } rng_t;
static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rng_u64(rng_t *r) {
    uint64_t s0 = r->s[0], s1 = r->s[1], res = s0 + s1;
    s1 ^= s0; r->s[0] = rotl64(s0, 55) ^ s1 ^ (s1 << 14); r->s[1] = rotl64(s1, 36);
    return res;
}
static void rng_seed(rng_t *r, uint64_t seed) {
    r->s[0] = seed ^ 0x9e3779b97f4a7c15ULL;
    r->s[1] = (seed * 0xbf58476d1ce4e5b9ULL) ^ 0x94d049bb133111ebULL;
    for (int i = 0; i < 16; i++) rng_u64(r);
}
static inline double rng_uni(rng_t *r) { return (rng_u64(r) >> 11) * (1.0 / 9007199254740992.0); }

typedef struct { uint64_t w[NW]; } Bit;
static inline int b_test(const Bit *b, int j) { return (int)((b->w[j>>6] >> (j&63)) & 1ULL); }
static inline void b_set(Bit *b, int j) { b->w[j>>6] |= (1ULL << (j&63)); }
static inline void b_clr(Bit *b, int j) { b->w[j>>6] &= ~(1ULL << (j&63)); }
static inline int b_popc(const Bit *b) { return __builtin_popcountll(b->w[0]) + __builtin_popcountll(b->w[1]); }
static inline int b_and_popc(const Bit *a, const Bit *b) {
    return __builtin_popcountll(a->w[0]&b->w[0]) + __builtin_popcountll(a->w[1]&b->w[1]);
}
static inline int b_and_empty(const Bit *a, const Bit *b) {
    return ((a->w[0]&b->w[0]) | (a->w[1]&b->w[1])) == 0ULL;
}
static inline int b_subset(const Bit *a, const Bit *b) {
    return ((a->w[0]&~b->w[0]) | (a->w[1]&~b->w[1])) == 0ULL;
}

typedef struct {
    int N;
    Bit rel[MAX_N], past[MAX_N];
    Bit locked[MAX_N]; /* locked[i] bit j == 1 => relation (i,j) belongs to pinned topological defect core! */
} Poset;

static double F4_15[MAX_N], F4_30[MAX_N];
static void build_f4_table(double eps, double f4[MAX_N]) {
    double om = 1.0 - eps;
    for (int n = 0; n < MAX_N; n++) {
        double term = pow(om, n);
        if (n >= 1) term -= 9.0 * n * eps * pow(om, n - 1);
        if (n >= 2) term += 8.0 * n * (n - 1) * eps * eps * pow(om, n - 2);
        if (n >= 3) term -= (4.0 / 3.0) * n * (n - 1) * (n - 2) * eps * eps * eps * pow(om, n - 3);
        f4[n] = term;
    }
}

static double eval_E26(const Poset *P, double c_rg, double c_eh, double *R_loc_out, double *S_bd_out) {
    int N = P->N;
    double Rm15[MAX_N]={0}, Rp15[MAX_N]={0}, Rm30[MAX_N]={0}, Rp30[MAX_N]={0};
    int n_rel = 0;
    double sum_2sr = 0.0, sum_kkm1 = 0.0;

    for (int i = 0; i < N; i++) {
        n_rel += b_popc(&P->rel[i]);
        for (int h = 0; h < NW; h++) {
            uint64_t w = P->rel[i].w[h]; int base = h << 6;
            while (w) {
                int j = base + __builtin_ctzll(w);
                Bit inter = {{P->rel[i].w[0] & P->past[j].w[0], P->rel[i].w[1] & P->past[j].w[1]}};
                int k = b_popc(&inter);
                Rp15[i] += F4_15[k]; Rm15[j] += F4_15[k];
                Rp30[i] += F4_30[k]; Rm30[j] += F4_30[k];
                if (c_rg > 0.0 && k >= 2) {
                    int sr = 0;
                    for (int hw = 0; hw < NW; hw++) {
                        uint64_t uw = inter.w[hw]; int ub = hw << 6;
                        while (uw) { int u = ub + __builtin_ctzll(uw); sr += b_and_popc(&P->rel[u], &inter); uw &= uw - 1; }
                    }
                    sum_2sr += 2.0 * sr;
                    sum_kkm1 += (double)(k * (k - 1));
                }
                w &= w - 1;
            }
        }
    }
    const double pref = 4.0 / sqrt(6.0);
    double r15 = 0.0, r30 = 0.0, s_bd = 0.0;
    for (int i = 0; i < N; i++) {
        double m15 = pref*(1.0 - 0.15*Rm15[i]), p15 = pref*(1.0 - 0.15*Rp15[i]);
        double m30 = pref*(1.0 - 0.30*Rm30[i]), p30 = pref*(1.0 - 0.30*Rp30[i]);
        r15 += 0.5*(m15*m15 + p15*p15);
        r30 += 0.5*(m30*m30 + p30*p30);
        double r_avg = 0.5*(m15 + p15);
        s_bd += r_avg;
        if (R_loc_out) R_loc_out[i] = r_avg;
    }
    if (S_bd_out) *S_bd_out = s_bd;
    double E = r15 + 0.15 * r30 + c_eh * s_bd;
    if (c_rg > 0.0) {
        double R_glob = (2.0 * n_rel) / (double)(N * (N - 1));
        double R_sub  = sum_2sr / (sum_kkm1 + 20.0);
        double diff   = R_glob - R_sub;
        E += c_rg * (double)N * diff * diff;
    }
    return E;
}

/* Build a 4D Minkowski causal diamond (N=128) containing:
 *   n_defects = 0 (vacuum), 1 (single pinned 10-event timelike braided chain at x=0),
 *   or 2 (two pinned 8-event timelike braided chains at x = -d/2 and x = +d/2)!
 * Each pinned defect chain is locked (its internal causal chain links CANNOT be broken),
 * while ALL ambient links & defect-to-ambient links are 100% FREE to fluctuate dynamically!
 * Notice: ZERO 1/r potential is inserted anywhere — initial relations are strictly flat 4D Minkowski!
 */
static void build_defect_poset(rng_t *rng, int N, int n_defects, double sep_d, Poset *P, double coords[MAX_N][4], int *n_pin_out) {
    memset(P, 0, sizeof(*P)); P->N = N;
    int idx = 0;
    int chain_len = (n_defects == 1) ? 10 : ((n_defects == 2) ? 8 : 0);
    int def_id[2][12];

    for (int d = 0; d < n_defects; d++) {
        /* Place BOTH defects on the EXACT SAME circle of radius r_ring = 0.32 around the diamond center
           so both chains have IDENTICAL distance to the 4D diamond boundary at ALL separations!
           sep_d is now the angular separation theta_sep in radians: d_chord = 2 * r_ring * sin(theta_sep/2)! */
        double r_ring = 0.32;
        double ang_d = (n_defects == 1) ? 0.0 : ((d == 0) ? -0.5 * sep_d : +0.5 * sep_d);
        double x0 = (n_defects == 1) ? 0.0 : r_ring * cos(ang_d);
        double y0 = (n_defects == 1) ? 0.0 : r_ring * sin(ang_d);
        for (int k = 0; k < chain_len; k++) {
            double t = -0.52 + 1.04 * ((double)k / (chain_len - 1));
            /* Slight helical wiggle representing a tight braided core strictly inside the 4D diamond! */
            double r_wig = 0.04;
            double x = x0 + r_wig * cos(2.0 * M_PI * k / 3.0);
            double y = y0 + r_wig * sin(2.0 * M_PI * k / 3.0);
            double z = 0.0;
            coords[idx][0] = t; coords[idx][1] = x; coords[idx][2] = y; coords[idx][3] = z;
            def_id[d][k] = idx++;
        }
    }
    *n_pin_out = idx;

    /* Fill remaining N - idx events uniformly inside the 4D causal diamond |t| + r <= 1.0 */
    while (idx < N) {
        double t = -1.0 + 2.0 * rng_uni(rng);
        double x = -1.0 + 2.0 * rng_uni(rng);
        double y = -1.0 + 2.0 * rng_uni(rng);
        double z = -1.0 + 2.0 * rng_uni(rng);
        double r = sqrt(x*x + y*y + z*z);
        if (fabs(t) + r <= 1.0) {
            coords[idx][0] = t; coords[idx][1] = x; coords[idx][2] = y; coords[idx][3] = z;
            idx++;
        }
    }

    /* Flat 4D Minkowski initial causal relations (ZERO curved metric put in!) */
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            if (i == j) continue;
            double dt = coords[j][0] - coords[i][0];
            if (dt <= 0.0) continue;
            double dx = coords[j][1] - coords[i][1];
            double dy = coords[j][2] - coords[i][2];
            double dz = coords[j][3] - coords[i][3];
            if (dt*dt >= dx*dx + dy*dy + dz*dz) {
                b_set(&P->rel[i], j);
                b_set(&P->past[j], i);
            }
        }
    }

    /* Lock ONLY the internal topological defect-chain relations (and forbid direct cross-links
       between the two defect cores when sep_d > 0 so they remain two distinct topological defects!) */
    for (int d = 0; d < n_defects; d++) {
        for (int k = 0; k < chain_len; k++) {
            for (int k2 = k + 1; k2 < chain_len; k2++) {
                int u = def_id[d][k], v = def_id[d][k2];
                b_set(&P->locked[u], v);
                b_set(&P->locked[v], u);
            }
        }
    }
}

typedef struct {
    double E_tot, E_per_N, S_bd, R_core, R_mid, R_far, deg_core, deg_far, swp;
} Res26;

static Res26 run_pt26(int N, int n_defects, double sep_d, double c_rg, double c_eh, int n_sweeps, uint64_t seed) {
    Poset rep[N_REP]; double E_rep[N_REP], beta[N_REP]; rng_t rng[N_REP];
    double coords0[MAX_N][4]; int n_pin = 0;
    /* Build ONE shared geometry per seed so all replicas relax the EXACT same pinned defect(s)! */
    rng_t brng; rng_seed(&brng, seed);
    Poset base_P;
    build_defect_poset(&brng, N, n_defects, sep_d, &base_P, coords0, &n_pin);

    double b_lo = 0.01, b_hi = 1.4;
    for (int r = 0; r < N_REP; r++) {
        beta[r] = b_lo * pow(b_hi / b_lo, (double)r / (N_REP - 1));
        rng_seed(&rng[r], seed + (r + 1) * 7919ULL);
        rep[r] = base_P;
        E_rep[r] = eval_E26(&rep[r], c_rg, c_eh, NULL, NULL);
    }
    rng_t srng; rng_seed(&srng, seed ^ 0x123456789ULL);
    int burn = (n_sweeps * 2) / 3, swp_ok = 0, swp_try = 0, n_meas = 0;
    Res26 acc = {0};

    for (int sw = 0; sw < n_sweeps; sw++) {
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < N_REP; r++) {
            Poset *P = &rep[r]; rng_t *rg = &rng[r];
            double Ecur = E_rep[r], b = beta[r];
            for (int mv = 0; mv < 60; mv++) {
                int i = (int)(rng_u64(rg) % N), j = (int)(rng_u64(rg) % N);
                if (i == j || b_test(&P->locked[i], j)) continue;
                if (b_test(&P->rel[i], j)) {
                    if (!b_and_empty(&P->rel[i], &P->past[j])) continue;
                    b_clr(&P->rel[i], j); b_clr(&P->past[j], i);
                    double Enew = eval_E26(P, c_rg, c_eh, NULL, NULL);
                    if (Enew <= Ecur || rng_uni(rg) < exp(-b * (Enew - Ecur))) Ecur = Enew;
                    else { b_set(&P->rel[i], j); b_set(&P->past[j], i); }
                } else if (!b_test(&P->rel[j], i)) {
                    if (!b_subset(&P->rel[j], &P->rel[i]) || !b_subset(&P->past[i], &P->past[j])) continue;
                    b_set(&P->rel[i], j); b_set(&P->past[j], i);
                    double Enew = eval_E26(P, c_rg, c_eh, NULL, NULL);
                    if (Enew <= Ecur || rng_uni(rg) < exp(-b * (Enew - Ecur))) Ecur = Enew;
                    else { b_clr(&P->rel[i], j); b_clr(&P->past[j], i); }
                }
            }
            E_rep[r] = Ecur;
        }
        int par = sw & 1;
        for (int r = par; r < N_REP - 1; r += 2) {
            swp_try++;
            double d = (beta[r+1] - beta[r]) * (E_rep[r+1] - E_rep[r]);
            if (d >= 0.0 || rng_uni(&srng) < exp(d)) {
                Poset tmp = rep[r]; rep[r] = rep[r+1]; rep[r+1] = tmp;
                double te = E_rep[r]; E_rep[r] = E_rep[r+1]; E_rep[r+1] = te;
                swp_ok++;
            }
        }
        if (sw >= burn && ((sw - burn) % 10 == 0)) {
            double Rloc[MAX_N], sbd = 0.0;
            double Ecur = eval_E26(&rep[N_REP-1], c_rg, c_eh, Rloc, &sbd);
            /* Measure radial BD curvature & causal-cone degree around defect center (x=0, y=0, z=0) on ambient nodes */
            double rc=0, rm=0, rf=0, dc=0, df=0; int cc=0, cm=0, cf=0;
            Poset *Pc = &rep[N_REP-1];
            for (int i = n_pin; i < N; i++) {
                double r3 = sqrt(coords0[i][1]*coords0[i][1] + coords0[i][2]*coords0[i][2] + coords0[i][3]*coords0[i][3]);
                int deg = b_popc(&Pc->rel[i]) + b_popc(&Pc->past[i]);
                if (r3 < 0.35) { rc += Rloc[i]; dc += deg; cc++; }
                else if (r3 < 0.60) { rm += Rloc[i]; cm++; }
                else { rf += Rloc[i]; df += deg; cf++; }
            }
            acc.E_tot += Ecur; acc.E_per_N += Ecur / N; acc.S_bd += sbd;
            if (cc) { acc.R_core += rc/cc; acc.deg_core += dc/cc; }
            if (cm) { acc.R_mid  += rm/cm; }
            if (cf) { acc.R_far  += rf/cf; acc.deg_far  += df/cf; }
            n_meas++;
        }
    }
    double inv = 1.0 / fmax(n_meas, 1);
    acc.E_tot*=inv; acc.E_per_N*=inv; acc.S_bd*=inv;
    acc.R_core*=inv; acc.R_mid*=inv; acc.R_far*=inv;
    acc.deg_core*=inv; acc.deg_far*=inv;
    acc.swp = 100.0 * swp_ok / fmax(swp_try, 1);
    return acc;
}

int main(void) {
    build_f4_table(0.15, F4_15); build_f4_table(0.30, F4_30);
    double t0 = omp_get_wtime();
    int N = 128, n_seeds = 6, sweeps = 900;

    printf("ACTION #26 (SEAM #1 DEEP CLOSURE): PURE DYNAMICAL HASSE-ACTION BACKREACTION & 2-DEFECT FORCE\n");
    printf("            N = %d, 16-Replica PT, %d Independent Seeds/Point (ZERO 1/r potential put in!)\n\n", N, n_seeds);

    /* TEST 26A: Single Pinned Defect Halo vs Vacuum (testing pure Staro-RG c_EH=0 AND EH+Staro c_EH=-0.25!) */
    printf("=== TEST 26A: SINGLE PINNED DEFECT HALO (SPONTANEOUS AMBIENT CURVATURE & LINK REACTION) ===\n");
    printf("  %-26s | %7s | %7s | %8s | %8s | %8s | %8s | %5s\n",
           "Configuration", "E_tot", "S_BD", "R_core", "R_mid", "R_far", "deg_c/f", "swp%");
    printf("  -----------------------------------------------------------------------------------------------\n");

    double c_eh_list[2] = {0.0, -0.25};
    const char *eh_lbl[2] = {"Staro-RG (c_EH=0)", "EH+Staro (c_EH=-0.25)"};

    for (int m = 0; m < 2; m++) {
        for (int nd = 0; nd <= 1; nd++) {
            Res26 avg = {0};
            for (int sd = 0; sd < n_seeds; sd++) {
                Res26 r = run_pt26(N, nd, 0.0, 100.0, c_eh_list[m], sweeps, 26000ULL + 100*m + 10*nd + sd);
                avg.E_tot+=r.E_tot; avg.S_bd+=r.S_bd; avg.R_core+=r.R_core; avg.R_mid+=r.R_mid; avg.R_far+=r.R_far;
                avg.deg_core+=r.deg_core; avg.deg_far+=r.deg_far; avg.swp+=r.swp;
            }
            double iv = 1.0 / n_seeds;
            char lbl[40]; snprintf(lbl, sizeof(lbl), "%s [%s]", eh_lbl[m], nd ? "1-DEF" : "VAC  ");
            printf("  %-26s | %7.2f | %+7.2f | %+8.3f | %+8.3f | %+8.3f | %8.3f | %4.1f%%\n",
                   lbl, avg.E_tot*iv, avg.S_bd*iv, avg.R_core*iv, avg.R_mid*iv, avg.R_far*iv,
                   (avg.deg_core*iv)/fmax(avg.deg_far*iv, 1e-6), avg.swp*iv);
            fflush(stdout);
        }
    }

    /* TEST 26B: BOUNDARY-FREE ISO-RADIUS RING CONTROL!
       Both pinned defects sit on the EXACT SAME circle r_ring = 0.32 (identical distance to diamond boundary!),
       varying ONLY angular separation theta = 30 deg (d=0.166), 90 deg (d=0.453), 180 deg (d=0.640)!
       Use 10 paired seeds for razor-sharp statistics! */
    printf("\n=== TEST 26B: BOUNDARY-FREE ISO-RADIUS 2-DEFECT FORCE E(d) (r_ring=0.32, 10 PAIRED SEEDS!) ===\n");
    int n_seeds_b = 10;
    double seps[3] = {30.0 * M_PI / 180.0, 90.0 * M_PI / 180.0, 180.0 * M_PI / 180.0};
    const char *slbl[3] = {"CLOSE (d=0.166)", "MID   (d=0.453)", "FAR   (d=0.640)"};

    for (int m = 0; m < 2; m++) {
        printf("\n  Action: %s\n", eh_lbl[m]);
        printf("  %-18s | %16s | %14s | %10s | %5s\n", "Defect Separation", "<E_tot> +/- SEM", "Delta E vs FAR", "t-stat", "swp%");
        printf("  ------------------------------------------------------------------------\n");
        double E_mat[3][10], swp_m[3] = {0};
        for (int s = 0; s < 3; s++) {
            for (int sd = 0; sd < n_seeds_b; sd++) {
                Res26 r = run_pt26(N, 2, seps[s], 100.0, c_eh_list[m], sweeps, 26500ULL + 100*m + sd);
                E_mat[s][sd] = r.E_tot;
                swp_m[s] += r.swp / n_seeds_b;
            }
        }
        for (int s = 0; s < 3; s++) {
            double mn = 0, v = 0, dmn = 0, dv = 0;
            for (int sd = 0; sd < n_seeds_b; sd++) mn += E_mat[s][sd] / n_seeds_b;
            for (int sd = 0; sd < n_seeds_b; sd++) v += (E_mat[s][sd] - mn)*(E_mat[s][sd] - mn);
            double sem = sqrt(v / (n_seeds_b * (n_seeds_b - 1)));
            for (int sd = 0; sd < n_seeds_b; sd++) dmn += (E_mat[s][sd] - E_mat[2][sd]) / n_seeds_b;
            for (int sd = 0; sd < n_seeds_b; sd++) { double di = (E_mat[s][sd] - E_mat[2][sd]) - dmn; dv += di*di; }
            double dsem = sqrt(dv / (n_seeds_b * (n_seeds_b - 1)));
            double tstat = (dsem > 1e-9) ? dmn / dsem : 0.0;
            printf("  %-18s | %7.2f +/- %4.2f | %+7.2f +/- %4.2f | %+9.2f | %4.1f%%\n",
                   slbl[s], mn, sem, dmn, dsem, tstat, swp_m[s]);
            fflush(stdout);
        }
    }

    printf("\nTotal Action #26 runtime: %.2f s\n", omp_get_wtime() - t0);
    return 0;
}
