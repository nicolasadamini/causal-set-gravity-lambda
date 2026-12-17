/*
 * action17_n256_metric.c
 *
 * ACTION #17 (PILLAR 6 FRONTIER):
 *   1) Push Action #16's zero-target-dimension Conformal-RG Starobinsky-Weyl 4D action to N = 256
 *      (N = 64, 128, 192, 256) using 256-bit bitsets & 16-replica Parallel Tempering from
 *      COLD 4D, EMPTY ANTICHAIN (with smooth k>=2 diamond term!), and HOT KR starts!
 *   2) Extract the EMERGENT 3D SPATIAL METRIC & SPECTRAL DIMENSION directly from the
 *      N = 256 poset that self-assembled out of a HOT KR 3-layer crystal (ZERO coordinate input!):
 *        - Exact Hasse-graph Random-Walk Spectral Dimension d_s(sigma) = -2 d(ln P)/d(ln sigma)
 *        - Exact Classical MDS Gram-Matrix Embedding of the middle spacelike antichain slice
 *          (variance explained by 1D, 2D, 3D, 4D Euclidean spatial dimensions + 3D Kruskal stress!)
 *        - Direct side-by-side comparison against Exact 4D Minkowski Diamond (N=256),
 *          Exact 3D Minkowski Diamond (N=256), and Random 5-Layer Crystal (N=256 null control)!
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define MAX_N 256
#define NW 4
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

typedef struct { uint64_t w[NW]; } Bit256;

static inline int b256_test(const Bit256 *b, int j) { return (int)((b->w[j >> 6] >> (j & 63)) & 1ULL); }
static inline void b256_set(Bit256 *b, int j) { b->w[j >> 6] |= (1ULL << (j & 63)); }
static inline void b256_clr(Bit256 *b, int j) { b->w[j >> 6] &= ~(1ULL << (j & 63)); }
static inline int b256_popc(const Bit256 *b) {
    return __builtin_popcountll(b->w[0]) + __builtin_popcountll(b->w[1])
         + __builtin_popcountll(b->w[2]) + __builtin_popcountll(b->w[3]);
}
static inline int b256_empty(const Bit256 *b) { return (b->w[0] | b->w[1] | b->w[2] | b->w[3]) == 0ULL; }
static inline int b256_and_popc(const Bit256 *a, const Bit256 *b) {
    return __builtin_popcountll(a->w[0] & b->w[0]) + __builtin_popcountll(a->w[1] & b->w[1])
         + __builtin_popcountll(a->w[2] & b->w[2]) + __builtin_popcountll(a->w[3] & b->w[3]);
}
static inline int b256_or_popc(const Bit256 *a, const Bit256 *b) {
    return __builtin_popcountll(a->w[0] | b->w[0]) + __builtin_popcountll(a->w[1] | b->w[1])
         + __builtin_popcountll(a->w[2] | b->w[2]) + __builtin_popcountll(a->w[3] | b->w[3]);
}
static inline int b256_and_empty(const Bit256 *a, const Bit256 *b) {
    return ((a->w[0] & b->w[0]) | (a->w[1] & b->w[1]) | (a->w[2] & b->w[2]) | (a->w[3] & b->w[3])) == 0ULL;
}
static inline int b256_subset(const Bit256 *a, const Bit256 *b) {
    return ((a->w[0] & ~b->w[0]) | (a->w[1] & ~b->w[1]) | (a->w[2] & ~b->w[2]) | (a->w[3] & ~b->w[3])) == 0ULL;
}
static inline void b256_or_eq(Bit256 *a, const Bit256 *b) {
    a->w[0] |= b->w[0]; a->w[1] |= b->w[1]; a->w[2] |= b->w[2]; a->w[3] |= b->w[3];
}
static inline Bit256 b256_and(const Bit256 *a, const Bit256 *b) {
    Bit256 c; c.w[0]=a->w[0]&b->w[0]; c.w[1]=a->w[1]&b->w[1]; c.w[2]=a->w[2]&b->w[2]; c.w[3]=a->w[3]&b->w[3]; return c;
}

typedef struct { int N; Bit256 rel[MAX_N], past[MAX_N]; } Poset256;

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

static double dim_from_R2(double R) {
    if (R >= 0.999) return 1.0; if (R <= 1e-6) return 12.0;
    double lo = 1.0, hi = 12.0;
    for (int it = 0; it < 48; it++) {
        double d = 0.5*(lo+hi);
        double rd = exp(lgamma(d+1.0) + lgamma(0.5*d) - log(2.0) - lgamma(1.5*d));
        if (rd > R) lo = d; else hi = d;
    }
    return 0.5*(lo+hi);
}

static double f3_exact_d(double d) {
    return exp(log(2.0) + 2.0*(lgamma(d+1.0)-log(2.0)) + lgamma(0.5*d) + lgamma(d)
               - lgamma(1.5*d) - lgamma(2.0*d));
}
static double dim_from_f3(double f3) {
    if (f3 >= 0.999) return 1.0; if (f3 <= 1e-7) return 12.0;
    double lo = 1.0, hi = 12.0;
    for (int it = 0; it < 48; it++) {
        double d = 0.5*(lo+hi);
        if (f3_exact_d(d) > f3) lo = d; else hi = d;
    }
    return 0.5*(lo+hi);
}

/* Smooth Conformal-RG Starobinsky-Weyl Action using ALL k >= 2 diamonds (eliminates EMPTY k>=3 nucleation barrier!) */
static double eval_E17(const Poset256 *P, double c_rg) {
    int N = P->N;
    int nw = (N + 63) >> 6;
    double Rm15[MAX_N]={0}, Rp15[MAX_N]={0}, Rm30[MAX_N]={0}, Rp30[MAX_N]={0};
    int n_rel = 0;
    double rsub_sum = 0.0; int rsub_cnt = 0;

    for (int i = 0; i < N; i++) {
        n_rel += b256_popc(&P->rel[i]);
        for (int h = 0; h < nw; h++) {
            uint64_t w = P->rel[i].w[h];
            int base = h << 6;
            while (w) {
                int j = base + __builtin_ctzll(w);
                Bit256 inter = b256_and(&P->rel[i], &P->past[j]);
                int k = b256_popc(&inter);
                Rp15[i] += F4_15[k]; Rm15[j] += F4_15[k];
                Rp30[i] += F4_30[k]; Rm30[j] += F4_30[k];
                if (c_rg > 0.0 && k >= 2) {
                    int sr = 0;
                    for (int hw = 0; hw < nw; hw++) {
                        uint64_t uw = inter.w[hw]; int ub = hw << 6;
                        while (uw) {
                            int u = ub + __builtin_ctzll(uw);
                            sr += b256_and_popc(&P->rel[u], &inter);
                            uw &= uw - 1;
                        }
                    }
                    rsub_sum += (2.0 * sr) / (double)(k * (k - 1));
                    rsub_cnt++;
                }
                w &= w - 1;
            }
        }
    }
    const double pref = 4.0 / sqrt(6.0);
    double r15 = 0.0, r30 = 0.0;
    for (int i = 0; i < N; i++) {
        double m15 = pref*(1.0 - 0.15*Rm15[i]), p15 = pref*(1.0 - 0.15*Rp15[i]);
        double m30 = pref*(1.0 - 0.30*Rm30[i]), p30 = pref*(1.0 - 0.30*Rp30[i]);
        r15 += 0.5*(m15*m15 + p15*p15);
        r30 += 0.5*(m30*m30 + p30*p30);
    }
    double E = r15 + 0.15 * r30;
    if (c_rg > 0.0) {
        double R_glob = (2.0 * n_rel) / (double)(N * (N - 1));
        double R_sub  = (rsub_cnt > 0) ? (rsub_sum / rsub_cnt) : 0.0;
        double diff   = R_glob - R_sub;
        E += c_rg * (double)N * diff * diff;
    }
    return E;
}

static double fiedler_lambda2(int N, const Bit256 adj[MAX_N]) {
    int nw = (N + 63) >> 6;
    double deg[MAX_N], invs[MAX_N], v0[MAX_N], v[MAX_N], w[MAX_N];
    double s0 = 0.0;
    for (int i = 0; i < N; i++) {
        deg[i] = (double)b256_popc(&adj[i]);
        invs[i] = (deg[i] > 0.0) ? (1.0 / sqrt(deg[i])) : 0.0;
        v0[i] = sqrt(deg[i]); s0 += deg[i];
    }
    if (s0 < 1.0) return 0.0;
    double inv_n0 = 1.0 / sqrt(s0);
    for (int i = 0; i < N; i++) v0[i] *= inv_n0;
    double dot = 0, norm = 0;
    for (int i = 0; i < N; i++) { v[i] = sin(1.37*(i+1)) + 0.5*cos(2.91*(i+1)); dot += v[i]*v0[i]; }
    for (int i = 0; i < N; i++) { v[i] -= dot*v0[i]; norm += v[i]*v[i]; }
    if (norm < 1e-12) return 0.0;
    norm = 1.0 / sqrt(norm); for (int i = 0; i < N; i++) v[i] *= norm;
    double mu = 2.0;
    for (int it = 0; it < 60; it++) {
        for (int i = 0; i < N; i++) {
            double acc = 0.0;
            for (int hw = 0; hw < nw; hw++) {
                uint64_t uw = adj[i].w[hw]; int ub = hw << 6;
                while (uw) { int j = ub + __builtin_ctzll(uw); acc += v[j]*invs[j]; uw &= uw-1; }
            }
            w[i] = v[i] + invs[i] * acc;
        }
        dot = 0; for (int i = 0; i < N; i++) dot += w[i]*v0[i];
        norm = 0; mu = 0;
        for (int i = 0; i < N; i++) { w[i] -= dot*v0[i]; mu += v[i]*w[i]; norm += w[i]*w[i]; }
        if (norm < 1e-18) return 1.0;
        norm = 1.0 / sqrt(norm); for (int i = 0; i < N; i++) v[i] = w[i]*norm;
    }
    return fmax(0.0, 2.0 - mu);
}

typedef struct {
    double E_per_N, R, d_glob, d_sub4, d_3ch, Lmax, lam2;
    double N0_f, N1_f, N2_f, r_cone, r_link, swp;
    int has_sub;
} Obs17;

static Obs17 measure_17(const Poset256 *P, double c_rg) {
    int N = P->N, nw = (N + 63) >> 6;
    int n_rel = 0, N0 = 0, N1 = 0, N2 = 0;
    long long C3 = 0;
    double rsub_sum = 0.0; int rsub_cnt = 0;
    Bit256 plink[MAX_N], flink[MAX_N], adj[MAX_N];
    memset(plink, 0, N*sizeof(Bit256)); memset(flink, 0, N*sizeof(Bit256)); memset(adj, 0, N*sizeof(Bit256));

    for (int i = 0; i < N; i++) {
        n_rel += b256_popc(&P->rel[i]);
        for (int h = 0; h < nw; h++) {
            uint64_t w = P->rel[i].w[h]; int base = h << 6;
            while (w) {
                int j = base + __builtin_ctzll(w);
                Bit256 inter = b256_and(&P->rel[i], &P->past[j]);
                int k = b256_popc(&inter);
                C3 += k;
                if (k == 0) {
                    N0++;
                    b256_set(&flink[i], j); b256_set(&plink[j], i);
                    b256_set(&adj[i], j);   b256_set(&adj[j], i);
                } else if (k == 1) N1++;
                else if (k == 2) N2++;
                if (k >= 4) {
                    int sr = 0;
                    for (int hw = 0; hw < nw; hw++) {
                        uint64_t uw = inter.w[hw]; int ub = hw << 6;
                        while (uw) { int u = ub + __builtin_ctzll(uw); sr += b256_and_popc(&P->rel[u], &inter); uw &= uw-1; }
                    }
                    rsub_sum += (2.0 * sr) / (double)(k * (k - 1));
                    rsub_cnt++;
                }
                w &= w - 1;
            }
        }
    }
    int dp[MAX_N]; for (int i=0;i<N;i++) dp[i]=1;
    for (int p=0;p<N;p++) { int ch=0; for (int i=0;i<N;i++) for (int h=0;h<nw;h++) { uint64_t w=P->rel[i].w[h]; int b=h<<6; while (w) { int j=b+__builtin_ctzll(w); if (dp[i]+1>dp[j]) { dp[j]=dp[i]+1; ch=1; } w&=w-1; } } if (!ch) break; }
    int lmax=1; for (int i=0;i<N;i++) if (dp[i]>lmax) lmax=dp[i];

    double sx=0, sy=0, sxx=0, syy=0, sxy=0; int cnt=0;
    double lx=0, ly=0, lxx=0, lyy=0, lxy=0; int lcnt=0;
    for (int a=0;a<N;a++) {
        if (b256_empty(&P->past[a])||b256_empty(&P->rel[a])) continue;
        for (int b=a+1;b<N;b++) {
            if (dp[a]!=dp[b] || b256_empty(&P->past[b]) || b256_empty(&P->rel[b])) continue;
            if (b256_test(&P->rel[a],b) || b256_test(&P->rel[b],a)) continue;
            int pu=b256_or_popc(&P->past[a],&P->past[b]), fu=b256_or_popc(&P->rel[a],&P->rel[b]);
            if (pu>0 && fu>0) {
                double jp=(double)b256_and_popc(&P->past[a],&P->past[b])/pu;
                double jf=(double)b256_and_popc(&P->rel[a],&P->rel[b])/fu;
                sx+=jp; sy+=jf; sxx+=jp*jp; syy+=jf*jf; sxy+=jp*jf; cnt++;
            }
            int lpu=b256_or_popc(&plink[a],&plink[b]), lfu=b256_or_popc(&flink[a],&flink[b]);
            if (lpu>0 && lfu>0) {
                double jp=(double)b256_and_popc(&plink[a],&plink[b])/lpu;
                double jf=(double)b256_and_popc(&flink[a],&flink[b])/lfu;
                lx+=jp; ly+=jf; lxx+=jp*jp; lyy+=jf*jf; lxy+=jp*jf; lcnt++;
            }
        }
    }
    Obs17 o;
    o.E_per_N = eval_E17(P, c_rg) / N;
    o.R = (2.0 * n_rel) / (double)(N * (N - 1));
    double f3 = (6.0 * C3) / (double)((long long)N * (N - 1) * (N - 2));
    o.d_glob = dim_from_R2(o.R);
    o.d_3ch  = dim_from_f3(f3);
    o.d_sub4 = (rsub_cnt > 0) ? dim_from_R2(rsub_sum / rsub_cnt) : 0.0;
    o.has_sub = (rsub_cnt > 0);
    o.Lmax = lmax;
    o.lam2 = fiedler_lambda2(N, adj);
    o.N0_f = (n_rel>0)?(double)N0/n_rel:0; o.N1_f = (n_rel>0)?(double)N1/n_rel:0; o.N2_f = (n_rel>0)?(double)N2/n_rel:0;
    if (cnt>2) { double mx=sx/cnt, my=sy/cnt, vx=sxx/cnt-mx*mx, vy=syy/cnt-my*my, cv=sxy/cnt-mx*my; o.r_cone=(vx>1e-12&&vy>1e-12)?cv/sqrt(vx*vy):0; } else o.r_cone=0;
    if (lcnt>2){ double mx=lx/lcnt, my=ly/lcnt, vx=lxx/lcnt-mx*mx, vy=lyy/lcnt-my*my, cv=lxy/lcnt-mx*my; o.r_link=(vx>1e-12&&vy>1e-12)?cv/sqrt(vx*vy):0; } else o.r_link=0;
    o.swp = 0;
    return o;
}

/* ============================================================================
 * PART 17B: EMERGENT 3D SPATIAL METRIC RECONSTRUCTION (CLASSICAL MDS + SPECTRAL DIM)
 * ============================================================================ */
static void analyze_emergent_metric(const char *label, const Poset256 *P) {
    int N = P->N, nw = (N + 63) >> 6;
    /* 1. Build undirected Hasse link graph & compute Random-Walk Spectral Dimension d_s(sigma) */
    int deg[MAX_N] = {0};
    int adj_list[MAX_N][MAX_N];
    for (int i = 0; i < N; i++) {
        for (int h = 0; h < nw; h++) {
            uint64_t w = P->rel[i].w[h]; int b = h << 6;
            while (w) {
                int j = b + __builtin_ctzll(w);
                if (b256_and_empty(&P->rel[i], &P->past[j])) {
                    adj_list[i][deg[i]++] = j;
                    adj_list[j][deg[j]++] = i;
                }
                w &= w - 1;
            }
        }
    }
    /* Exact lazy random walk P(sigma) = (1/N) Tr(M^sigma), M = 0.5*I + 0.5*D^{-1}A for sigma = 2..16 */
    double P_ret[18] = {0};
    for (int src = 0; src < N; src++) {
        double p[MAX_N] = {0}, pn[MAX_N];
        p[src] = 1.0;
        for (int sig = 1; sig <= 16; sig++) {
            for (int u = 0; u < N; u++) pn[u] = 0.5 * p[u];
            for (int u = 0; u < N; u++) {
                if (p[u] == 0.0 || deg[u] == 0) continue;
                double share = 0.5 * p[u] / deg[u];
                for (int e = 0; e < deg[u]; e++) pn[adj_list[u][e]] += share;
            }
            memcpy(p, pn, N * sizeof(double));
            P_ret[sig] += p[src];
        }
    }
    for (int sig = 1; sig <= 16; sig++) P_ret[sig] /= N;
    /* Spectral dimension at short-to-intermediate diffusion times sigma = 2->4 and 4->8 */
    double ds_24 = -2.0 * (log(P_ret[4]) - log(P_ret[2])) / (log(4.0) - log(2.0));
    double ds_48 = -2.0 * (log(P_ret[8]) - log(P_ret[4])) / (log(8.0) - log(4.0));

    /* 2. Classical MDS on the largest middle spacelike antichain slice (using pure light-cone distance!) */
    int dp[MAX_N]; for (int i=0;i<N;i++) dp[i]=1;
    for (int p=0;p<N;p++) { int ch=0; for (int i=0;i<N;i++) for (int h=0;h<nw;h++) { uint64_t w=P->rel[i].w[h]; int b=h<<6; while (w) { int j=b+__builtin_ctzll(w); if (dp[i]+1>dp[j]) { dp[j]=dp[i]+1; ch=1; } w&=w-1; } } if (!ch) break; }
    int lmax=1; for (int i=0;i<N;i++) if (dp[i]>lmax) lmax=dp[i];
    /* Pick bulk layer with most elements (excluding layer 1 and lmax) */
    int best_lay = 2, best_cnt = 0;
    for (int L = 2; L < lmax; L++) {
        int c = 0; for (int i = 0; i < N; i++) if (dp[i] == L && !b256_empty(&P->past[i]) && !b256_empty(&P->rel[i])) c++;
        if (c > best_cnt) { best_cnt = c; best_lay = L; }
    }
    int sl[MAX_N], ns = 0;
    for (int i = 0; i < N; i++) if (dp[i] == best_lay && !b256_empty(&P->past[i]) && !b256_empty(&P->rel[i])) sl[ns++] = i;

    /* Build pure-poset spatial distance squared matrix D2[a][b] = (1 - 0.5*(J_past + J_fut))^2 */
    double D2[MAX_N][MAX_N];
    double row_m[MAX_N] = {0}, grand_m = 0.0;
    for (int a = 0; a < ns; a++) {
        D2[a][a] = 0.0;
        for (int b = a + 1; b < ns; b++) {
            int ia = sl[a], ib = sl[b];
            int pu = b256_or_popc(&P->past[ia], &P->past[ib]);
            int fu = b256_or_popc(&P->rel[ia],  &P->rel[ib]);
            double jp = pu ? (double)b256_and_popc(&P->past[ia], &P->past[ib]) / pu : 0.0;
            double jf = fu ? (double)b256_and_popc(&P->rel[ia],  &P->rel[ib])  / fu : 0.0;
            double d = 1.0 - 0.5 * (jp + jf);
            D2[a][b] = D2[b][a] = d * d;
        }
    }
    for (int a = 0; a < ns; a++) {
        double s = 0; for (int b = 0; b < ns; b++) s += D2[a][b];
        row_m[a] = s / fmax(ns, 1); grand_m += row_m[a];
    }
    grand_m /= fmax(ns, 1);

    /* Double-centered Gram matrix B = -0.5 * J * D2 * J */
    double B[MAX_N][MAX_N];
    for (int a = 0; a < ns; a++) for (int b = 0; b < ns; b++)
        B[a][b] = -0.5 * (D2[a][b] - row_m[a] - row_m[b] + grand_m);

    /* Compute top 5 positive eigenvalues of symmetric Gram matrix B via deflated power iteration */
    double evals[5] = {0}, evecs[5][MAX_N];
    double Bw[MAX_N][MAX_N];
    for (int a = 0; a < ns; a++) for (int b = 0; b < ns; b++) Bw[a][b] = B[a][b];
    double tr_pos = 0.0;
    for (int a = 0; a < ns; a++) tr_pos += B[a][a]; /* sum of all eigenvalues */

    for (int k = 0; k < 5 && k < ns; k++) {
        double v[MAX_N], w[MAX_N];
        double nm = 0;
        for (int a = 0; a < ns; a++) { v[a] = sin((k+1.7)*(a+1)) + 0.3*cos((2.3*k+0.9)*(a+1)); nm += v[a]*v[a]; }
        nm = 1.0/sqrt(fmax(nm, 1e-18)); for (int a=0;a<ns;a++) v[a]*=nm;
        double lam = 0.0;
        for (int it = 0; it < 60; it++) {
            for (int a = 0; a < ns; a++) { double s=0; for (int b=0;b<ns;b++) s+=Bw[a][b]*v[b]; w[a]=s; }
            lam = 0; nm = 0;
            for (int a = 0; a < ns; a++) { lam += v[a]*w[a]; nm += w[a]*w[a]; }
            if (nm < 1e-18) break;
            nm = 1.0/sqrt(nm); for (int a=0;a<ns;a++) v[a] = w[a]*nm;
        }
        evals[k] = fmax(0.0, lam);
        for (int a = 0; a < ns; a++) evecs[k][a] = v[a];
        for (int a = 0; a < ns; a++) for (int b = 0; b < ns; b++) Bw[a][b] -= lam * v[a] * v[b];
    }

    /* Compute 3D Euclidean MDS Kruskal Stress-1 directly vs exact pure-poset distances! */
    double num3 = 0, den3 = 0;
    for (int a = 0; a < ns; a++) for (int b = a + 1; b < ns; b++) {
        double d_orig = sqrt(D2[a][b]);
        double d2_emb = 0.0;
        for (int k = 0; k < 3; k++) {
            double dk = sqrt(evals[k]) * (evecs[k][a] - evecs[k][b]);
            d2_emb += dk * dk;
        }
        double d_emb = sqrt(d2_emb);
        num3 += (d_orig - d_emb) * (d_orig - d_emb);
        den3 += d_orig * d_orig;
    }
    double stress3 = sqrt(num3 / fmax(den3, 1e-18));
    double var1 = evals[0] / fmax(tr_pos, 1e-12);
    double var3 = (evals[0] + evals[1] + evals[2]) / fmax(tr_pos, 1e-12);

    printf("  %-26s | d_s(2->4)=%4.2f d_s(4->8)=%4.2f | slice=%2d | 1D-var=%4.1f%% | 3D-var=%4.1f%% | 3D-Stress=%.3f\n",
           label, ds_24, ds_48, ns, 100.0*var1, 100.0*var3, stress3);
}

static void init_d_diamond(rng_t *rng, int N, int dim, Poset256 *P) {
    double x[MAX_N][5]; int cnt=0;
    while (cnt<N) { double t=-1+2*rng_uni(rng), r2=0, sp[4]={0}; for (int k=0;k<dim-1;k++) { sp[k]=-1+2*rng_uni(rng); r2+=sp[k]*sp[k]; } if (fabs(t)+sqrt(r2)<=1.0) { x[cnt][0]=t; for (int k=0;k<dim-1;k++) x[cnt][k+1]=sp[k]; cnt++; } }
    for (int i=0;i<N;i++) for (int j=i+1;j<N;j++) if (x[j][0]<x[i][0]) { double tmp[5]; memcpy(tmp,x[i],40); memcpy(x[i],x[j],40); memcpy(x[j],tmp,40); }
    memset(P,0,sizeof(*P)); P->N=N;
    for (int i=0;i<N;i++) for (int j=i+1;j<N;j++) { double dt=x[j][0]-x[i][0], r2=0; for (int k=0;k<dim-1;k++) { double d=x[j][k+1]-x[i][k+1]; r2+=d*d; } if (dt*dt>=r2) { b256_set(&P->rel[i], j); b256_set(&P->past[j], i); } }
}

static void init_hot_kr(rng_t *rng, int N, Poset256 *P) {
    memset(P,0,sizeof(*P)); P->N=N; int n1=N/4, n2=(3*N)/4, nw=(N+63)>>6;
    for (int i=0;i<n1;i++) for (int j=n1;j<n2;j++) if (rng_uni(rng)<0.5) b256_set(&P->rel[i], j);
    for (int i=n1;i<n2;i++) for (int j=n2;j<N;j++) if (rng_uni(rng)<0.5) b256_set(&P->rel[i], j);
    for (int k=0;k<N;k++) for (int i=0;i<N;i++) if (b256_test(&P->rel[i],k)) b256_or_eq(&P->rel[i], &P->rel[k]);
    for (int i=0;i<N;i++) for (int h=0;h<nw;h++) { uint64_t w=P->rel[i].w[h]; int b=h<<6; while (w) { int j=b+__builtin_ctzll(w); b256_set(&P->past[j],i); w&=w-1; } }
}

static void init_rand_5layer(rng_t *rng, int N, Poset256 *P) {
    memset(P,0,sizeof(*P)); P->N=N; int nw=(N+63)>>6;
    int cut[6] = {0, N/5, 2*N/5, 3*N/5, 4*N/5, N};
    for (int l=0;l<4;l++) for (int i=cut[l];i<cut[l+1];i++) for (int j=cut[l+1];j<cut[l+2];j++)
        if (rng_uni(rng)<0.14) b256_set(&P->rel[i], j);
    for (int k=0;k<N;k++) for (int i=0;i<N;i++) if (b256_test(&P->rel[i],k)) b256_or_eq(&P->rel[i], &P->rel[k]);
    for (int i=0;i<N;i++) for (int h=0;h<nw;h++) { uint64_t w=P->rel[i].w[h]; int b=h<<6; while (w) { int j=b+__builtin_ctzll(w); b256_set(&P->past[j],i); w&=w-1; } }
}

static Obs17 run_pt17(int N, double c_rg, int start_mode, double beta_max, int n_sweeps, uint64_t seed, Poset256 *final_out) {
    Poset256 rep[N_REP]; double E_rep[N_REP], beta[N_REP]; rng_t rng[N_REP];
    double b_lo = 0.005;
    for (int r=0; r<N_REP; r++) {
        beta[r] = b_lo * pow(beta_max / b_lo, (double)r / (N_REP - 1));
        rng_seed(&rng[r], seed + r*7919ULL);
        if (start_mode==0) init_d_diamond(&rng[r], N, 4, &rep[r]);
        else if (start_mode==1) { memset(&rep[r],0,sizeof(Poset256)); rep[r].N=N; }
        else init_hot_kr(&rng[r], N, &rep[r]);
        E_rep[r] = eval_E17(&rep[r], c_rg);
    }
    rng_t srng; rng_seed(&srng, seed^0x314159265ULL);
    int moves = (N <= 64) ? 180 : ((N <= 128) ? 260 : 340);
    long long stry=0, sacc=0;
    Obs17 acc; memset(&acc, 0, sizeof(acc));
    int nrec=0, nsub=0, therm = (2*n_sweeps)/3;

    for (int sw=0; sw<n_sweeps; sw++) {
        #pragma omp parallel for schedule(static)
        for (int r=0; r<N_REP; r++) {
            Poset256 *P=&rep[r]; double Ec=E_rep[r], br=beta[r]; rng_t *rg=&rng[r];
            for (int m=0; m<moves; m++) {
                int i=(int)(rng_u64(rg)%N), j=(int)(rng_u64(rg)%(N-1)); if (j>=i) j++;
                int is_rel=b256_test(&P->rel[i],j), is_rev=b256_test(&P->rel[j],i);
                if (is_rel && b256_and_empty(&P->rel[i],&P->past[j])) {
                    b256_clr(&P->rel[i],j); b256_clr(&P->past[j],i);
                    double En=eval_E17(P, c_rg);
                    if (En<=Ec || rng_uni(rg)<exp(-br*(En-Ec))) Ec=En; else { b256_set(&P->rel[i],j); b256_set(&P->past[j],i); }
                } else if (!is_rel && !is_rev && b256_subset(&P->past[i],&P->past[j]) && b256_subset(&P->rel[j],&P->rel[i])) {
                    b256_set(&P->rel[i],j); b256_set(&P->past[j],i);
                    double En=eval_E17(P, c_rg);
                    if (En<=Ec || rng_uni(rg)<exp(-br*(En-Ec))) Ec=En; else { b256_clr(&P->rel[i],j); b256_clr(&P->past[j],i); }
                }
            }
            E_rep[r] = Ec;
        }
        for (int r=(sw&1); r<N_REP-1; r+=2) {
            double d=(beta[r+1]-beta[r])*(E_rep[r+1]-E_rep[r]); stry++;
            if (d>=0.0 || rng_uni(&srng)<exp(d)) {
                Poset256 tmp=rep[r]; rep[r]=rep[r+1]; rep[r+1]=tmp;
                double te=E_rep[r]; E_rep[r]=E_rep[r+1]; E_rep[r+1]=te; sacc++;
            }
        }
        if (sw >= therm && (sw%8==0)) {
            Obs17 g = measure_17(&rep[N_REP-1], c_rg);
            acc.E_per_N+=g.E_per_N; acc.R+=g.R; acc.d_glob+=g.d_glob; acc.d_3ch+=g.d_3ch;
            acc.Lmax+=g.Lmax; acc.lam2+=g.lam2;
            acc.N0_f+=g.N0_f; acc.N1_f+=g.N1_f; acc.N2_f+=g.N2_f;
            acc.r_cone+=g.r_cone; acc.r_link+=g.r_link;
            if (g.has_sub) { acc.d_sub4+=g.d_sub4; nsub++; }
            nrec++;
        }
    }
    if (final_out) *final_out = rep[N_REP-1];
    double inv=1.0/nrec;
    acc.E_per_N*=inv; acc.R*=inv; acc.d_glob*=inv; acc.d_3ch*=inv;
    acc.Lmax*=inv; acc.lam2*=inv;
    acc.N0_f*=inv; acc.N1_f*=inv; acc.N2_f*=inv; acc.r_cone*=inv; acc.r_link*=inv;
    acc.d_sub4 = nsub ? acc.d_sub4/nsub : 0.0;
    acc.swp = 100.0*sacc/stry;
    return acc;
}

static double fit_power_law(int npts, const int *Ns, const double *vals) {
    double sx=0, sy=0, sxx=0, sxy=0;
    for (int i=0;i<npts;i++) { double lx=log((double)Ns[i]), ly=log(fmax(vals[i],1e-9)); sx+=lx; sy+=ly; sxx+=lx*lx; sxy+=lx*ly; }
    return (npts*sxy - sx*sy) / (npts*sxx - sx*sx);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
    omp_set_num_threads(8);
    build_f4_table(0.15, F4_15); build_f4_table(0.30, F4_30);

    const double c_RG = 100.0;
    const int N_list[4]      = {64, 128, 192, 256};
    const int sweeps_list[4] = {2000, 2800, 3200, 3600};

    double L_4d[4], L_cold[4], L_emp[4], L_kr[4];
    Poset256 P256_cold, P256_emp, P256_kr;

    printf("ACTION #17: LARGE-N (64 -> 256) SCALING & EMERGENT 3D SPATIAL METRIC RECONSTRUCTION\n");
    printf("            (16-Replica PT, Smooth k>=2 Conformal-RG Starobinsky-Weyl, c_RG=%.0f)\n\n", c_RG);
    printf("==========================================================================================================================\n");
    printf("N   | Model / Start         | E/N  |   R    | d_glob | d_sub4 | d_3ch | Lmax | lam2  | N0/N1/N2     | r_cone | r_link | swp%%\n");
    printf("==========================================================================================================================\n");

    rng_t brng; rng_seed(&brng, 20261717ULL);
    for (int k = 0; k < 4; k++) {
        int N = N_list[k], nsw = sweeps_list[k];
        Obs17 b4; memset(&b4, 0, sizeof(b4)); int s4 = 0;
        for (int t = 0; t < 24; t++) {
            Poset256 P; init_d_diamond(&brng, N, 4, &P); Obs17 g = measure_17(&P, c_RG);
            b4.E_per_N+=g.E_per_N; b4.R+=g.R; b4.d_glob+=g.d_glob; b4.d_3ch+=g.d_3ch; b4.Lmax+=g.Lmax; b4.lam2+=g.lam2;
            b4.N0_f+=g.N0_f; b4.N1_f+=g.N1_f; b4.N2_f+=g.N2_f; b4.r_cone+=g.r_cone; b4.r_link+=g.r_link; if(g.has_sub){b4.d_sub4+=g.d_sub4; s4++;}
        }
        double i24 = 1.0/24.0; L_4d[k] = b4.Lmax*i24;
        printf("%3d | 4D Diamond [exact]    | %4.2f | %.4f |  %5.2f |  %5.2f | %5.2f | %4.2f | %.3f | %.2f/%.2f/%.2f | %+.3f | %+.3f |  -- \n",
               N, b4.E_per_N*i24, b4.R*i24, b4.d_glob*i24, s4?b4.d_sub4/s4:0, b4.d_3ch*i24, b4.Lmax*i24, b4.lam2*i24,
               b4.N0_f*i24, b4.N1_f*i24, b4.N2_f*i24, b4.r_cone*i24, b4.r_link*i24);

        Obs17 cold = run_pt17(N, c_RG, 0, 2.2, nsw, 11100ULL + k*997ULL, (k==3)?&P256_cold:NULL);
        Obs17 emp  = run_pt17(N, c_RG, 1, 2.2, nsw, 22200ULL + k*997ULL, (k==3)?&P256_emp:NULL);
        Obs17 kr   = run_pt17(N, c_RG, 2, 2.2, nsw, 33300ULL + k*997ULL, (k==3)?&P256_kr:NULL);
        L_cold[k]=cold.Lmax; L_emp[k]=emp.Lmax; L_kr[k]=kr.Lmax;

        printf("%3d | RG-StaroWeyl [COLD4D] | %4.2f | %.4f |  %5.2f |  %5.2f | %5.2f | %4.2f | %.3f | %.2f/%.2f/%.2f | %+.3f | %+.3f | %4.1f%%\n",
               N, cold.E_per_N, cold.R, cold.d_glob, cold.d_sub4, cold.d_3ch, cold.Lmax, cold.lam2,
               cold.N0_f, cold.N1_f, cold.N2_f, cold.r_cone, cold.r_link, cold.swp);
        printf("%3d | RG-StaroWeyl [EMPTY]  | %4.2f | %.4f |  %5.2f |  %5.2f | %5.2f | %4.2f | %.3f | %.2f/%.2f/%.2f | %+.3f | %+.3f | %4.1f%%\n",
               N, emp.E_per_N, emp.R, emp.d_glob, emp.d_sub4, emp.d_3ch, emp.Lmax, emp.lam2,
               emp.N0_f, emp.N1_f, emp.N2_f, emp.r_cone, emp.r_link, emp.swp);
        printf("%3d | RG-StaroWeyl [HOT KR] | %4.2f | %.4f |  %5.2f |  %5.2f | %5.2f | %4.2f | %.3f | %.2f/%.2f/%.2f | %+.3f | %+.3f | %4.1f%%\n",
               N, kr.E_per_N, kr.R, kr.d_glob, kr.d_sub4, kr.d_3ch, kr.Lmax, kr.lam2,
               kr.N0_f, kr.N1_f, kr.N2_f, kr.r_cone, kr.r_link, kr.swp);
        printf("--------------------------------------------------------------------------------------------------------------------------\n");
    }

    double a4 = fit_power_law(4, N_list, L_4d);
    double ac = fit_power_law(4, N_list, L_cold);
    double ae = fit_power_law(4, N_list, L_emp);
    double ak = fit_power_law(4, N_list, L_kr);

    printf("\n=== PART 17A SCALING VERDICT (N = 64 -> 256): L_max(N) ~ N^alpha (Exact 4D = 0.250) ===\n");
    printf("  4D Diamond [exact]:      alpha = %+.4f  (d_eff = %.2f)\n", a4, 1.0/fmax(a4,1e-6));
    printf("  RG-StaroWeyl [COLD 4D]:  alpha = %+.4f  (d_eff = %.2f)\n", ac, 1.0/fmax(ac,1e-6));
    printf("  RG-StaroWeyl [EMPTY]:    alpha = %+.4f  (d_eff = %.2f)\n", ae, 1.0/fmax(ae,1e-6));
    printf("  RG-StaroWeyl [HOT KR]:   alpha = %+.4f  (d_eff = %.2f)\n", ak, 1.0/fmax(ak,1e-6));

    printf("\n=== PART 17B: EMERGENT 3D SPATIAL METRIC & SPECTRAL DIMENSION AT N = 256 ===\n");
    Poset256 P256_4d, P256_3d, P256_r5;
    init_d_diamond(&brng, 256, 4, &P256_4d);
    init_d_diamond(&brng, 256, 3, &P256_3d);
    init_rand_5layer(&brng, 256, &P256_r5);
    analyze_emergent_metric("4D Minkowski [exact]",   &P256_4d);
    analyze_emergent_metric("3D Minkowski [exact]",   &P256_3d);
    analyze_emergent_metric("Rand 5-Layer [NULL]",    &P256_r5);
    analyze_emergent_metric("RG-StaroWeyl [COLD 4D]", &P256_cold);
    analyze_emergent_metric("RG-StaroWeyl [EMPTY]",   &P256_emp);
    analyze_emergent_metric("RG-StaroWeyl [HOT KR]",  &P256_kr);

    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("\nTotal Action #17 runtime: %.2f s\n", (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec));
    return 0;
}
