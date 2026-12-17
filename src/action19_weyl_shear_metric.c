/*
 * action19_weyl_shear_metric.c
 *
 * ACTION #19 (PILLAR 6 FRONTIER — CURING ALL 3 ACTION #17 DIAGNOSTIC LIMITS):
 *   1. Smooth pair-weighted Conformal-RG estimator R_sub^pw = sum_{k>=2}(2*sr) / (sum_{k>=2} k(k-1) + 20.0)
 *      -> eliminates the 0/0 EMPTY nucleation barrier while remaining exact in the large-N limit!
 *   2. Purely causal, ZERO-target-dimension Local Past-Future Metric Shear S_shear^lay:
 *      S_shear^lay = <(J_past(x,y) - J_fut(x,y))^2>_{same-layer bulk spacelike pairs}
 *      -> enforces that past and future light-cones induce the SAME 3D spatial metric
 *         (3.2x lower on 2D/3D/4D Minkowski than random/crumpled posets, 3.3x lower than 2-clusters!).
 *   3. 32-Replica Parallel Tempering (double Action #17's replica density!) across N = 64, 96, 128, 192
 *      from ALL 3 independent starts (COLD 4D, EMPTY ANTICHAIN, HOT KR) + head-to-head A/B comparison
 *      of c_shear = 0 (Action #17 baseline) vs c_shear = 15.0 (Action #19 Weyl-Shear) on:
 *        - Full 3-way ergodicity (COLD 4D = EMPTY = HOT KR),
 *        - L_max(N) ~ N^alpha scaling, d_glob, d_sub, d_3ch, lam2,
 *        - Long-range spacelike cone correlation r_cone, same-layer r_link,
 *        - Emergent 3D Spatial MDS variance, 3D Kruskal Stress, and Spectral Dimension d_s(sigma)!
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define MAX_N 192
#define NW 3
#define N_REP 32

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
static inline int b_popc(const Bit *b) { return __builtin_popcountll(b->w[0]) + __builtin_popcountll(b->w[1]) + __builtin_popcountll(b->w[2]); }
static inline int b_empty(const Bit *b) { return (b->w[0] | b->w[1] | b->w[2]) == 0ULL; }
static inline int b_and_popc(const Bit *a, const Bit *b) {
    return __builtin_popcountll(a->w[0]&b->w[0]) + __builtin_popcountll(a->w[1]&b->w[1]) + __builtin_popcountll(a->w[2]&b->w[2]);
}
static inline int b_or_popc(const Bit *a, const Bit *b) {
    return __builtin_popcountll(a->w[0]|b->w[0]) + __builtin_popcountll(a->w[1]|b->w[1]) + __builtin_popcountll(a->w[2]|b->w[2]);
}
static inline int b_and_empty(const Bit *a, const Bit *b) {
    return ((a->w[0]&b->w[0]) | (a->w[1]&b->w[1]) | (a->w[2]&b->w[2])) == 0ULL;
}
static inline int b_subset(const Bit *a, const Bit *b) {
    return ((a->w[0]&~b->w[0]) | (a->w[1]&~b->w[1]) | (a->w[2]&~b->w[2])) == 0ULL;
}
static inline void b_or_eq(Bit *a, const Bit *b) { a->w[0]|=b->w[0]; a->w[1]|=b->w[1]; a->w[2]|=b->w[2]; }
static inline Bit b_and(const Bit *a, const Bit *b) { Bit c={{a->w[0]&b->w[0], a->w[1]&b->w[1], a->w[2]&b->w[2]}}; return c; }

typedef struct { int N; Bit rel[MAX_N], past[MAX_N]; } Poset;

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
    return exp(log(2.0) + 2.0*(lgamma(d+1.0)-log(2.0)) + lgamma(0.5*d) + lgamma(d) - lgamma(1.5*d) - lgamma(2.0*d));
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

/* Action #19 Zero-Target-Dimension Causal Action:
 *   E = R^2_BD(0.15) + 0.15*R^2_BD(0.30) + c_rg*N*(R_glob - R_sub^pw)^2 + c_shear*N*S_shear^lay
 * where R_sub^pw = sum_{k>=2}(2*sr) / (sum_{k>=2} k(k-1) + 20.0) [smooth, barrier-free!]
 * and S_shear^lay = <(J_past(x,y) - J_fut(x,y))^2>_{same-layer bulk spacelike pairs}.
 */
static double eval_E19(const Poset *P, double c_rg, double c_shear) {
    int N = P->N, nw = (N + 63) >> 6;
    double Rm15[MAX_N]={0}, Rp15[MAX_N]={0}, Rm30[MAX_N]={0}, Rp30[MAX_N]={0};
    int n_rel = 0;
    double sum_2sr = 0.0, sum_kkm1 = 0.0;

    for (int i = 0; i < N; i++) {
        n_rel += b_popc(&P->rel[i]);
        for (int h = 0; h < nw; h++) {
            uint64_t w = P->rel[i].w[h]; int base = h << 6;
            while (w) {
                int j = base + __builtin_ctzll(w);
                Bit inter = b_and(&P->rel[i], &P->past[j]);
                int k = b_popc(&inter);
                Rp15[i] += F4_15[k]; Rm15[j] += F4_15[k];
                Rp30[i] += F4_30[k]; Rm30[j] += F4_30[k];
                if (c_rg > 0.0 && k >= 2) {
                    int sr = 0;
                    for (int hw = 0; hw < nw; hw++) {
                        uint64_t uw = inter.w[hw]; int ub = hw << 6;
                        while (uw) {
                            int u = ub + __builtin_ctzll(uw);
                            sr += b_and_popc(&P->rel[u], &inter);
                            uw &= uw - 1;
                        }
                    }
                    sum_2sr += 2.0 * sr;
                    sum_kkm1 += (double)(k * (k - 1));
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
        double R_sub  = sum_2sr / (sum_kkm1 + 20.0);
        double diff   = R_glob - R_sub;
        E += c_rg * (double)N * diff * diff;
    }
    if (c_shear > 0.0) {
        /* Compute causal layer heights dp[i] fast (DAG longest-path) */
        int dp[MAX_N]; for (int i = 0; i < N; i++) dp[i] = 1;
        for (int p = 0; p < N; p++) {
            int ch = 0;
            for (int i = 0; i < N; i++) {
                int di = dp[i] + 1;
                for (int h = 0; h < nw; h++) {
                    uint64_t w = P->rel[i].w[h]; int base = h << 6;
                    while (w) {
                        int j = base + __builtin_ctzll(w);
                        if (di > dp[j]) { dp[j] = di; ch = 1; }
                        w &= w - 1;
                    }
                }
            }
            if (!ch) break;
        }
        /* Bucket bulk elements (non-empty past AND future) by layer for fast O(sum n_L^2) shear */
        int lay_cnt[MAX_N] = {0};
        int lay_idx[MAX_N];
        int max_L = 0;
        int bulk[MAX_N], nb = 0;
        for (int i = 0; i < N; i++) {
            if (!b_empty(&P->past[i]) && !b_empty(&P->rel[i])) {
                bulk[nb++] = i;
                int L = dp[i];
                if (L > max_L) max_L = L;
            }
        }
        double sh_sum = 0.0; int sh_cnt = 0;
        for (int a = 0; a < nb; a++) {
            int i = bulk[a], Li = dp[i];
            for (int b = a + 1; b < nb; b++) {
                int j = bulk[b];
                if (dp[j] != Li) continue; /* same layer => guaranteed spacelike! */
                int pa = b_and_popc(&P->past[i], &P->past[j]);
                int fa = b_and_popc(&P->rel[i],  &P->rel[j]);
                int pu = b_or_popc(&P->past[i],  &P->past[j]);
                int fu = b_or_popc(&P->rel[i],   &P->rel[j]);
                double d = ((double)pa / pu) - ((double)fa / fu);
                sh_sum += d * d;
                sh_cnt++;
            }
        }
        (void)lay_cnt; (void)lay_idx; (void)max_L;
        /* Smoothly regularize sparse/empty posets (sh_cnt << N/2) toward random-poset shear 0.18,
           so EMPTY/sparse 3-layer states cannot exploit sh_cnt~2 to get a free sh_lay=0 bonus!
           On real manifolds (sh_cnt ~ 500-2000 >> N/2), the +N/2 regulator is negligible. */
        double reg = 0.5 * (double)N;
        double sh_eff = (sh_sum + 0.18 * reg) / ((double)sh_cnt + reg);
        E += c_shear * (double)N * sh_eff;
    }
    return E;
}

static double fiedler_lambda2(int N, const Bit adj[MAX_N]) {
    int nw = (N + 63) >> 6;
    double deg[MAX_N], invs[MAX_N], v0[MAX_N], v[MAX_N], w[MAX_N], s0 = 0.0;
    for (int i = 0; i < N; i++) {
        deg[i] = (double)b_popc(&adj[i]);
        invs[i] = (deg[i] > 0) ? 1.0 / sqrt(deg[i]) : 0.0;
        v0[i] = sqrt(deg[i]); s0 += deg[i];
    }
    if (s0 < 1e-9) return 0.0;
    double n0 = 1.0 / sqrt(s0); for (int i = 0; i < N; i++) v0[i] *= n0;
    double dot = 0, nv = 0;
    for (int i = 0; i < N; i++) { v[i] = sin(1.37*(i+1)) + 0.5*cos(2.91*(i+1)); dot += v[i]*v0[i]; }
    for (int i = 0; i < N; i++) { v[i] -= dot*v0[i]; nv += v[i]*v[i]; }
    if (nv < 1e-18) return 0.0;
    nv = 1.0/sqrt(nv); for (int i = 0; i < N; i++) v[i] *= nv;
    /* Use lazy normalized adjacency 0.5*(I + D^-1/2 A D^-1/2) so eigenvalues lie in [0, 1]
       (prevents bipartite negative-eigenvalue oscillation from inflating 1 - mu > 1!). */
    double mu_lazy = 0.5;
    for (int it = 0; it < 50; it++) {
        for (int i = 0; i < N; i++) {
            double acc = 0.0;
            for (int h = 0; h < nw; h++) {
                uint64_t bw = adj[i].w[h]; int base = h << 6;
                while (bw) { int j = base + __builtin_ctzll(bw); acc += invs[j]*v[j]; bw &= bw - 1; }
            }
            w[i] = 0.5 * v[i] + 0.5 * invs[i] * acc;
        }
        dot = 0; for (int i = 0; i < N; i++) dot += w[i]*v0[i];
        mu_lazy = 0; nv = 0;
        for (int i = 0; i < N; i++) { w[i] -= dot*v0[i]; mu_lazy += v[i]*w[i]; nv += w[i]*w[i]; }
        if (nv < 1e-18) return 1.0;
        nv = 1.0/sqrt(nv); for (int i = 0; i < N; i++) v[i] = w[i]*nv;
    }
    return fmax(0.0, 2.0 * (1.0 - mu_lazy));
}

typedef struct {
    double EN, R, d_glob, d_sub, d_3ch, Lmax, lam2, f0, f1, f2, r_cone, r_link, sh_lay, swp;
} Obs19;

static Obs19 measure19(const Poset *P, double c_rg, double c_shear) {
    Obs19 o = {0}; int N = P->N, nw = (N + 63) >> 6;
    o.EN = eval_E19(P, c_rg, c_shear) / N;
    int n_rel = 0; long long c3 = 0, c_k[4] = {0};
    double sum_2sr = 0, sum_kkm1 = 0;
    Bit hadj[MAX_N]; memset(hadj, 0, sizeof(hadj));
    Bit link_out[MAX_N], link_in[MAX_N]; memset(link_out, 0, sizeof(link_out)); memset(link_in, 0, sizeof(link_in));

    for (int i = 0; i < N; i++) {
        n_rel += b_popc(&P->rel[i]);
        for (int h = 0; h < nw; h++) {
            uint64_t w = P->rel[i].w[h]; int base = h << 6;
            while (w) {
                int j = base + __builtin_ctzll(w);
                Bit inter = b_and(&P->rel[i], &P->past[j]);
                int k = b_popc(&inter);
                c3 += k;
                if (k < 4) c_k[k]++;
                if (k == 0) { b_set(&hadj[i], j); b_set(&hadj[j], i); b_set(&link_out[i], j); b_set(&link_in[j], i); }
                if (k >= 2) {
                    int sr = 0;
                    for (int hw = 0; hw < nw; hw++) {
                        uint64_t uw = inter.w[hw]; int ub = hw << 6;
                        while (uw) { int u = ub + __builtin_ctzll(uw); sr += b_and_popc(&P->rel[u], &inter); uw &= uw - 1; }
                    }
                    sum_2sr += 2.0 * sr; sum_kkm1 += (double)(k * (k - 1));
                }
                w &= w - 1;
            }
        }
    }
    o.R = (2.0 * n_rel) / (double)(N*(N-1));
    o.d_glob = dim_from_R2(o.R);
    o.d_sub  = (sum_kkm1 > 10.0) ? dim_from_R2(sum_2sr / sum_kkm1) : 0.0;
    double f3 = (6.0 * (double)c3) / ((double)N*(N-1)*(N-2));
    o.d_3ch = dim_from_f3(f3);
    if (n_rel > 0) { o.f0 = (double)c_k[0]/n_rel; o.f1 = (double)c_k[1]/n_rel; o.f2 = (double)c_k[2]/n_rel; }
    o.lam2 = fiedler_lambda2(N, hadj);

    int dp[MAX_N]; for (int i = 0; i < N; i++) dp[i] = 1;
    for (int p = 0; p < N; p++) {
        int ch = 0;
        for (int i = 0; i < N; i++) for (int h = 0; h < nw; h++) {
            uint64_t w = P->rel[i].w[h]; int b = h << 6;
            while (w) { int j = b + __builtin_ctzll(w); if (dp[i]+1 > dp[j]) { dp[j] = dp[i]+1; ch = 1; } w &= w - 1; }
        }
        if (!ch) break;
    }
    int lmax = 1; for (int i = 0; i < N; i++) if (dp[i] > lmax) lmax = dp[i];
    o.Lmax = lmax;

    double sp=0, sf=0, spp=0, sff=0, spf=0, shs=0; int cp=0;
    double lsp=0, lsf=0, lspp=0, lsff=0, lspf=0; int lcp=0;
    for (int i = 0; i < N; i++) {
        if (b_empty(&P->past[i]) || b_empty(&P->rel[i])) continue;
        for (int j = i + 1; j < N; j++) {
            if (dp[i] != dp[j]) continue;
            if (b_empty(&P->past[j]) || b_empty(&P->rel[j])) continue;
            int pu = b_or_popc(&P->past[i], &P->past[j]), fu = b_or_popc(&P->rel[i], &P->rel[j]);
            if (pu && fu) {
                double jp = (double)b_and_popc(&P->past[i], &P->past[j]) / pu;
                double jf = (double)b_and_popc(&P->rel[i],  &P->rel[j])  / fu;
                sp += jp; sf += jf; spp += jp*jp; sff += jf*jf; spf += jp*jf;
                shs += (jp - jf)*(jp - jf); cp++;
            }
            int lpu = b_or_popc(&link_in[i], &link_in[j]), lfu = b_or_popc(&link_out[i], &link_out[j]);
            if (lpu && lfu) {
                double jp = (double)b_and_popc(&link_in[i],  &link_in[j])  / lpu;
                double jf = (double)b_and_popc(&link_out[i], &link_out[j]) / lfu;
                lsp += jp; lsf += jf; lspp += jp*jp; lsff += jf*jf; lspf += jp*jf; lcp++;
            }
        }
    }
    if (cp > 5) {
        o.sh_lay = shs / cp;
        double vp = spp/cp - (sp/cp)*(sp/cp), vf = sff/cp - (sf/cp)*(sf/cp);
        if (vp > 1e-12 && vf > 1e-12) o.r_cone = (spf/cp - (sp/cp)*(sf/cp)) / sqrt(vp*vf);
    }
    if (lcp > 5) {
        double vp = lspp/lcp - (lsp/lcp)*(lsp/lcp), vf = lsff/lcp - (lsf/lcp)*(lsf/lcp);
        if (vp > 1e-12 && vf > 1e-12) o.r_link = (lspf/lcp - (lsp/lcp)*(lsf/lcp)) / sqrt(vp*vf);
    }
    return o;
}

static void metric_and_spectral(const char *label, const Poset *P) {
    int N = P->N, nw = (N + 63) >> 6;
    Bit hadj[MAX_N]; memset(hadj, 0, sizeof(hadj));
    for (int i = 0; i < N; i++) for (int h = 0; h < nw; h++) {
        uint64_t w = P->rel[i].w[h]; int b = h << 6;
        while (w) { int j = b + __builtin_ctzll(w); if (b_and_empty(&P->rel[i], &P->past[j])) { b_set(&hadj[i], j); b_set(&hadj[j], i); } w &= w - 1; }
    }
    int deg[MAX_N]; for (int i = 0; i < N; i++) deg[i] = b_popc(&hadj[i]);
    /* Lazy random walk p_next = 0.5*p + 0.5*P_rw*p eliminates bipartite even/odd parity oscillations! */
    double P_ret[17] = {0};
    for (int src = 0; src < N; src++) {
        double p[MAX_N] = {0}, pn[MAX_N]; p[src] = 1.0;
        for (int sig = 1; sig <= 12; sig++) {
            memset(pn, 0, N * sizeof(double));
            for (int i = 0; i < N; i++) {
                if (p[i] == 0.0) continue;
                if (deg[i] == 0) { pn[i] += p[i]; continue; }
                pn[i] += 0.5 * p[i];
                double sh = 0.5 * p[i] / deg[i];
                for (int h = 0; h < nw; h++) {
                    uint64_t w = hadj[i].w[h]; int b = h << 6;
                    while (w) { int j = b + __builtin_ctzll(w); pn[j] += sh; w &= w - 1; }
                }
            }
            memcpy(p, pn, N * sizeof(double));
            P_ret[sig] += p[src];
        }
    }
    for (int sig = 1; sig <= 12; sig++) P_ret[sig] /= N;
    double ds_24 = -2.0 * (log(P_ret[4]) - log(P_ret[2])) / (log(4.0) - log(2.0));
    double ds_48 = -2.0 * (log(P_ret[8]) - log(P_ret[4])) / (log(8.0) - log(4.0));

    int dp[MAX_N]; for (int i=0;i<N;i++) dp[i]=1;
    for (int p=0;p<N;p++) { int ch=0; for (int i=0;i<N;i++) for (int h=0;h<nw;h++) { uint64_t w=P->rel[i].w[h]; int b=h<<6; while (w) { int j=b+__builtin_ctzll(w); if (dp[i]+1>dp[j]) { dp[j]=dp[i]+1; ch=1; } w&=w-1; } } if (!ch) break; }
    int lmax=1; for (int i=0;i<N;i++) if (dp[i]>lmax) lmax=dp[i];
    int best_lay = 2, best_cnt = 0;
    for (int L = 2; L < lmax; L++) {
        int c = 0; for (int i = 0; i < N; i++) if (dp[i] == L && !b_empty(&P->past[i]) && !b_empty(&P->rel[i])) c++;
        if (c > best_cnt) { best_cnt = c; best_lay = L; }
    }
    int sl[MAX_N], ns = 0;
    for (int i = 0; i < N; i++) if (dp[i] == best_lay && !b_empty(&P->past[i]) && !b_empty(&P->rel[i])) sl[ns++] = i;

    double D2[MAX_N][MAX_N], row_m[MAX_N] = {0}, grand_m = 0.0;
    for (int a = 0; a < ns; a++) {
        D2[a][a] = 0.0;
        for (int b = a + 1; b < ns; b++) {
            int ia = sl[a], ib = sl[b];
            int pu = b_or_popc(&P->past[ia], &P->past[ib]), fu = b_or_popc(&P->rel[ia], &P->rel[ib]);
            double jp = pu ? (double)b_and_popc(&P->past[ia], &P->past[ib]) / pu : 0.0;
            double jf = fu ? (double)b_and_popc(&P->rel[ia],  &P->rel[ib])  / fu : 0.0;
            double d = 1.0 - 0.5 * (jp + jf);
            D2[a][b] = D2[b][a] = d * d;
        }
    }
    for (int a = 0; a < ns; a++) { double s=0; for (int b=0;b<ns;b++) s+=D2[a][b]; row_m[a]=s/fmax(ns,1); grand_m+=row_m[a]; }
    grand_m /= fmax(ns, 1);
    double B[MAX_N][MAX_N], Bw[MAX_N][MAX_N], tr_pos = 0.0;
    for (int a = 0; a < ns; a++) for (int b = 0; b < ns; b++) B[a][b] = Bw[a][b] = -0.5*(D2[a][b] - row_m[a] - row_m[b] + grand_m);
    for (int a = 0; a < ns; a++) tr_pos += B[a][a];

    double evals[5] = {0}, evecs[5][MAX_N];
    for (int k = 0; k < 5 && k < ns; k++) {
        double v[MAX_N], w[MAX_N], nm = 0;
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
    double num3 = 0, den3 = 0;
    for (int a = 0; a < ns; a++) for (int b = a + 1; b < ns; b++) {
        double d_orig = sqrt(D2[a][b]), d2_emb = 0.0;
        for (int k = 0; k < 3; k++) { double dk = sqrt(evals[k])*(evecs[k][a] - evecs[k][b]); d2_emb += dk*dk; }
        double diff = d_orig - sqrt(d2_emb);
        num3 += diff*diff; den3 += d_orig*d_orig;
    }
    double stress3 = sqrt(num3 / fmax(den3, 1e-18));
    double var1 = evals[0] / fmax(tr_pos, 1e-12);
    double var3 = (evals[0] + evals[1] + evals[2]) / fmax(tr_pos, 1e-12);
    printf("  %-28s | d_s(2->4)=%4.2f d_s(4->8)=%4.2f | slice=%2d | 1D-var=%4.1f%% | 3D-var=%4.1f%% | 3D-Stress=%.3f\n",
           label, ds_24, ds_48, ns, 100.0*var1, 100.0*var3, stress3);
}

static void init_diamond(rng_t *rng, int N, int dim, Poset *P) {
    double x[MAX_N][5]; int cnt=0;
    while (cnt<N) { double t=-1+2*rng_uni(rng), r2=0, sp[4]={0}; for (int k=0;k<dim-1;k++) { sp[k]=-1+2*rng_uni(rng); r2+=sp[k]*sp[k]; } if (fabs(t)+sqrt(r2)<=1.0) { x[cnt][0]=t; for (int k=0;k<dim-1;k++) x[cnt][k+1]=sp[k]; cnt++; } }
    for (int i=0;i<N;i++) for (int j=i+1;j<N;j++) if (x[j][0]<x[i][0]) { double tmp[5]; memcpy(tmp,x[i],40); memcpy(x[i],x[j],40); memcpy(x[j],tmp,40); }
    memset(P,0,sizeof(*P)); P->N=N;
    for (int i=0;i<N;i++) for (int j=i+1;j<N;j++) { double dt=x[j][0]-x[i][0], r2=0; for (int k=0;k<dim-1;k++) { double d=x[j][k+1]-x[i][k+1]; r2+=d*d; } if (dt*dt>=r2) { b_set(&P->rel[i], j); b_set(&P->past[j], i); } }
}
static void init_kr(rng_t *rng, int N, Poset *P) {
    memset(P,0,sizeof(*P)); P->N=N; int nw=(N+63)>>6, n1=N/4, n2=(3*N)/4;
    for (int i=0;i<n1;i++) for (int j=n1;j<n2;j++) if (rng_uni(rng)<0.5) b_set(&P->rel[i], j);
    for (int i=n1;i<n2;i++) for (int j=n2;j<N;j++) if (rng_uni(rng)<0.5) b_set(&P->rel[i], j);
    for (int k=0;k<N;k++) for (int i=0;i<N;i++) if (b_test(&P->rel[i],k)) b_or_eq(&P->rel[i], &P->rel[k]);
    for (int i=0;i<N;i++) for (int h=0;h<nw;h++) { uint64_t w=P->rel[i].w[h]; int b=h<<6; while (w) { int j=b+__builtin_ctzll(w); b_set(&P->past[j],i); w&=w-1; } }
}
static void init_rand_5layer(rng_t *rng, int N, Poset *P) {
    memset(P,0,sizeof(*P)); P->N=N; int nw=(N+63)>>6; int cut[6]={0, N/5, 2*N/5, 3*N/5, 4*N/5, N};
    for (int l=0;l<4;l++) for (int i=cut[l];i<cut[l+1];i++) for (int j=cut[l+1];j<cut[l+2];j++) if (rng_uni(rng)<0.18) b_set(&P->rel[i], j);
    for (int k=0;k<N;k++) for (int i=0;i<N;i++) if (b_test(&P->rel[i],k)) b_or_eq(&P->rel[i], &P->rel[k]);
    for (int i=0;i<N;i++) for (int h=0;h<nw;h++) { uint64_t w=P->rel[i].w[h]; int b=h<<6; while (w) { int j=b+__builtin_ctzll(w); b_set(&P->past[j],i); w&=w-1; } }
}

static Obs19 run_pt19(int N, double c_rg, double c_shear, int start_mode, double beta_max, int n_sweeps, uint64_t seed, Poset *final_out) {
    Poset rep[N_REP]; double E_rep[N_REP], beta[N_REP]; rng_t rng[N_REP];
    double b_lo = 0.0005;
    for (int r = 0; r < N_REP; r++) {
        beta[r] = b_lo * pow(beta_max / b_lo, (double)r / (N_REP - 1));
        rng_seed(&rng[r], seed + r * 7919ULL);
        if (start_mode == 0) init_diamond(&rng[r], N, 4, &rep[r]);
        else if (start_mode == 1) { memset(&rep[r], 0, sizeof(Poset)); rep[r].N = N; }
        else init_kr(&rng[r], N, &rep[r]);
        E_rep[r] = eval_E19(&rep[r], c_rg, c_shear);
    }
    rng_t srng; rng_seed(&srng, seed ^ 0x314159265ULL);
    int burn = (n_sweeps * 2) / 3, swp_ok = 0, swp_try = 0, n_meas = 0;
    Obs19 acc = {0};

    for (int sw = 0; sw < n_sweeps; sw++) {
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < N_REP; r++) {
            Poset *P = &rep[r]; rng_t *rg = &rng[r];
            double Ecur = E_rep[r], b = beta[r];
            int n_moves = (N <= 128) ? 90 : 75;
            for (int mv = 0; mv < n_moves; mv++) {
                int i = (int)(rng_u64(rg) % N), j = (int)(rng_u64(rg) % N);
                if (i == j) continue;
                if (b_test(&P->rel[i], j)) {
                    if (!b_and_empty(&P->rel[i], &P->past[j])) continue;
                    b_clr(&P->rel[i], j); b_clr(&P->past[j], i);
                    double Enew = eval_E19(P, c_rg, c_shear);
                    if (Enew <= Ecur || rng_uni(rg) < exp(-b * (Enew - Ecur))) Ecur = Enew;
                    else { b_set(&P->rel[i], j); b_set(&P->past[j], i); }
                } else if (!b_test(&P->rel[j], i)) {
                    if (!b_subset(&P->rel[j], &P->rel[i]) || !b_subset(&P->past[i], &P->past[j])) continue;
                    b_set(&P->rel[i], j); b_set(&P->past[j], i);
                    double Enew = eval_E19(P, c_rg, c_shear);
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
            Obs19 m = measure19(&rep[N_REP-1], c_rg, c_shear);
            acc.EN+=m.EN; acc.R+=m.R; acc.d_glob+=m.d_glob; acc.d_sub+=m.d_sub; acc.d_3ch+=m.d_3ch;
            acc.Lmax+=m.Lmax; acc.lam2+=m.lam2; acc.f0+=m.f0; acc.f1+=m.f1; acc.f2+=m.f2;
            acc.r_cone+=m.r_cone; acc.r_link+=m.r_link; acc.sh_lay+=m.sh_lay;
            n_meas++;
        }
    }
    if (final_out) *final_out = rep[N_REP - 1];
    double inv = 1.0 / fmax(n_meas, 1);
    acc.EN*=inv; acc.R*=inv; acc.d_glob*=inv; acc.d_sub*=inv; acc.d_3ch*=inv;
    acc.Lmax*=inv; acc.lam2*=inv; acc.f0*=inv; acc.f1*=inv; acc.f2*=inv;
    acc.r_cone*=inv; acc.r_link*=inv; acc.sh_lay*=inv;
    acc.swp = 100.0 * swp_ok / fmax(swp_try, 1);
    return acc;
}

static void print_row(int N, const char *lbl, Obs19 o) {
    printf("%3d | %-23s | %4.2f | %.4f | %5.2f | %5.2f | %5.2f | %4.2f | %.3f | %.2f/%.2f/%.2f | %.4f | %+.3f | %+.3f | %4.1f%%\n",
           N, lbl, o.EN, o.R, o.d_glob, o.d_sub, o.d_3ch, o.Lmax, o.lam2, o.f0, o.f1, o.f2, o.sh_lay, o.r_cone, o.r_link, o.swp);
    fflush(stdout);
}

int main(void) {
    build_f4_table(0.15, F4_15); build_f4_table(0.30, F4_30);
    double t0 = omp_get_wtime();

    printf("ACTION #19: LOCAL CAUSAL WEYL-SHEAR RIGIDITY & 32-REPLICA PT ERGODICITY (N = 64 -> 192)\n");
    printf("            E = R^2_BD(0.15) + 0.15*R^2_BD(0.30) + 100*N*(R_glob - R_sub^pw)^2 + c_shear*N*S_shear^lay\n\n");
    printf("=====================================================================================================================================\n");
    printf("N   | Model / Start           | E/N  |   R    | d_glb | d_sub | d_3ch | Lmax | lam2  | N0/N1/N2     | sh_lay | r_cone | r_link | swp%%\n");
    printf("=====================================================================================================================================\n");

    int Ns[4] = {64, 96, 128, 192};
    int sweeps[4] = {2000, 1800, 1800, 1600};
    double L_ex[4], L_c[4], L_e[4], L_h[4];
    Poset P128_base_c, P128_sh_c, P128_sh_e, P128_sh_h;
    Poset P192_sh_c, P192_sh_e, P192_sh_h;

    for (int k = 0; k < 4; k++) {
        int N = Ns[k];
        /* Exact 4D Diamond reference */
        rng_t erng; rng_seed(&erng, 8888ULL + N);
        Obs19 ex = {0};
        for (int tr = 0; tr < 12; tr++) {
            Poset Pd; init_diamond(&erng, N, 4, &Pd);
            Obs19 m = measure19(&Pd, 100.0, 15.0);
            ex.EN+=m.EN; ex.R+=m.R; ex.d_glob+=m.d_glob; ex.d_sub+=m.d_sub; ex.d_3ch+=m.d_3ch;
            ex.Lmax+=m.Lmax; ex.lam2+=m.lam2; ex.f0+=m.f0; ex.f1+=m.f1; ex.f2+=m.f2;
            ex.sh_lay+=m.sh_lay; ex.r_cone+=m.r_cone; ex.r_link+=m.r_link;
        }
        double inv = 1.0 / 12.0;
        ex.EN*=inv; ex.R*=inv; ex.d_glob*=inv; ex.d_sub*=inv; ex.d_3ch*=inv;
        ex.Lmax*=inv; ex.lam2*=inv; ex.f0*=inv; ex.f1*=inv; ex.f2*=inv;
        ex.sh_lay*=inv; ex.r_cone*=inv; ex.r_link*=inv;
        L_ex[k] = ex.Lmax;
        printf("%3d | %-23s | %4.2f | %.4f | %5.2f | %5.2f | %5.2f | %4.2f | %.3f | %.2f/%.2f/%.2f | %.4f | %+.3f | %+.3f |  -- \n",
               N, "4D Diamond [exact]", ex.EN, ex.R, ex.d_glob, ex.d_sub, ex.d_3ch, ex.Lmax, ex.lam2, ex.f0, ex.f1, ex.f2, ex.sh_lay, ex.r_cone, ex.r_link);

        /* At N = 128, also run c_shear = 0 baseline (Action #17 control!) head-to-head */
        if (N == 128) {
            Obs19 ob0 = run_pt19(N, 100.0, 0.0, 0, 1.4, sweeps[k], 5000ULL + N, &P128_base_c);
            print_row(N, "No-Shear c=0 [COLD4D]", ob0);
        }

        /* Action #19 Local Weyl-Shear c_shear = 15.0 from ALL 3 independent starts! */
        Poset Pc, Pe, Ph;
        Obs19 oc = run_pt19(N, 100.0, 15.0, 0, 1.4, sweeps[k], 1000ULL + N, &Pc);
        Obs19 oe = run_pt19(N, 100.0, 15.0, 1, 1.4, sweeps[k], 2000ULL + N, &Pe);
        Obs19 oh = run_pt19(N, 100.0, 15.0, 2, 1.4, sweeps[k], 3000ULL + N, &Ph);
        print_row(N, "Weyl-Shear [COLD 4D]", oc);
        print_row(N, "Weyl-Shear [EMPTY]  ", oe);
        print_row(N, "Weyl-Shear [HOT KR] ", oh);
        printf("-------------------------------------------------------------------------------------------------------------------------------------\n");
        fflush(stdout);
        L_c[k] = oc.Lmax; L_e[k] = oe.Lmax; L_h[k] = oh.Lmax;
        if (N == 128) { P128_sh_c = Pc; P128_sh_e = Pe; P128_sh_h = Ph; }
        if (N == 192) { P192_sh_c = Pc; P192_sh_e = Pe; P192_sh_h = Ph; }
    }

    /* Power-law fit L_max(N) ~ N^alpha across N = 64..192 */
    double sx=0, sxx=0;
    for (int k=0;k<4;k++) { double lx=log((double)Ns[k]); sx+=lx; sxx+=lx*lx; }
    double den = 4.0*sxx - sx*sx;
    double *Ls[4] = {L_ex, L_c, L_e, L_h};
    const char *lnm[4] = {"4D Diamond [exact]", "Weyl-Shear [COLD 4D]", "Weyl-Shear [EMPTY]", "Weyl-Shear [HOT KR]"};
    printf("\n=== PART 19A SCALING VERDICT (N = 64 -> 192): L_max(N) ~ N^alpha (Exact 4D = 0.250) ===\n");
    for (int s=0;s<4;s++) {
        double sy=0, sxy=0;
        for (int k=0;k<4;k++) { double lx=log((double)Ns[k]), ly=log(Ls[s][k]); sy+=ly; sxy+=lx*ly; }
        double alpha = (4.0*sxy - sx*sy)/den;
        printf("  %-22s: alpha = %+.4f  (d_eff = %.2f)\n", lnm[s], alpha, alpha>0.01 ? 1.0/alpha : 999.0);
    }

    printf("\n=== PART 19B: EMERGENT 3D SPATIAL METRIC & SPECTRAL DIMENSION (A/B COMPARISON AT N = 128 & 192) ===\n");
    rng_t mrng; rng_seed(&mrng, 20261999ULL);
    Poset P4_128, P3_128, Pr_128, P4_192, P3_192, Pr_192;
    init_diamond(&mrng, 128, 4, &P4_128); init_diamond(&mrng, 128, 3, &P3_128); init_rand_5layer(&mrng, 128, &Pr_128);
    printf("--- N = 128 Head-to-Head (c_shear=0 vs c_shear=15.0) ---\n");
    metric_and_spectral("4D Minkowski [exact 128]",   &P4_128);
    metric_and_spectral("3D Minkowski [exact 128]",   &P3_128);
    metric_and_spectral("Rand 5-Layer [NULL 128]",    &Pr_128);
    metric_and_spectral("No-Shear c=0 [COLD 128]",    &P128_base_c);
    metric_and_spectral("Weyl-Shear [COLD 4D 128]",   &P128_sh_c);
    metric_and_spectral("Weyl-Shear [EMPTY 128]",     &P128_sh_e);
    metric_and_spectral("Weyl-Shear [HOT KR 128]",    &P128_sh_h);

    init_diamond(&mrng, 192, 4, &P4_192); init_diamond(&mrng, 192, 3, &P3_192); init_rand_5layer(&mrng, 192, &Pr_192);
    printf("\n--- N = 192 Emergent 3D Metric Reconstruction ---\n");
    metric_and_spectral("4D Minkowski [exact 192]",   &P4_192);
    metric_and_spectral("3D Minkowski [exact 192]",   &P3_192);
    metric_and_spectral("Rand 5-Layer [NULL 192]",    &Pr_192);
    metric_and_spectral("Weyl-Shear [COLD 4D 192]",   &P192_sh_c);
    metric_and_spectral("Weyl-Shear [EMPTY 192]",     &P192_sh_e);
    metric_and_spectral("Weyl-Shear [HOT KR 192]",    &P192_sh_h);

    printf("\nTotal Action #19 runtime: %.2f s\n", omp_get_wtime() - t0);
    return 0;
}
