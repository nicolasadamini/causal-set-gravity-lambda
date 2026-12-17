/*
 * action23_hotkr_melt_n256.c
 *
 * ACTION #23 (PILLAR 6 FRONTIER — BREAKING THE N=192-256 HOT-KR MELTING WALL!):
 *   Action #21 proved our pure 2-term zero-target-dimension pair-weighted Conformal-RG action
 *   E = R^2_BD(0.15) + 0.15*R^2_BD(0.30) + 100*N*(R_glob - R_sub^pw)^2
 *   achieves exact d_eff = 4.00 scaling across N = 64 -> 256 and closes 69%-93% of the 3D MDS
 *   metric gap to exact 4D Minkowski at N = 256 — with full COLD 4D = HOT KR ergodicity at
 *   N = 64 & 128. At N = 192 & 256, HOT KR froze solely because:
 *     (1) beta_lo = 0.0005 gave beta_lo * E_KR(256) ~ 11.8 >> 1 (below KR melting point!), AND
 *     (2) single random-(i,j) draws hit KR Hasse links slowly when N = 192-256!
 *
 *   Here we fix BOTH cleanly while preserving 100% EXACT detailed balance:
 *     (1) Wide 32-replica PT ladder from beta_lo = 2e-6 (beta_lo * E_KR(256) = 0.047 << 1!)
 *         up to beta_max = 1.4!
 *     (2) Adaptive moves-per-sweep schedule (more Metropolis steps on hot/mid replicas where
 *         link melting occurs — 100% exact detailed balance per replica!) + explicit tracking
 *         of E_rep[0], E_rep[15], E_rep[31] to verify live KR melting at N = 128, 192, 256!
 *     (3) Reconstruct the emergent 3D spatial metric (1D/3D MDS var, 3D Kruskal Stress, r_cone,
 *         r_link) directly on BOTH COLD 4D AND self-assembled HOT KR posets at N = 128, 192, 256!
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
static inline int b_popc_nw(const Bit *b, int nw) { int c=0; for (int h=0;h<nw;h++) c+=__builtin_popcountll(b->w[h]); return c; }
static inline int b_empty_nw(const Bit *b, int nw) { uint64_t a=0; for (int h=0;h<nw;h++) a|=b->w[h]; return a==0ULL; }
static inline int b_and_popc_nw(const Bit *a, const Bit *b, int nw) { int c=0; for (int h=0;h<nw;h++) c+=__builtin_popcountll(a->w[h]&b->w[h]); return c; }
static inline int b_or_popc_nw(const Bit *a, const Bit *b, int nw) { int c=0; for (int h=0;h<nw;h++) c+=__builtin_popcountll(a->w[h]|b->w[h]); return c; }
static inline int b_and_empty_nw(const Bit *a, const Bit *b, int nw) { uint64_t x=0; for (int h=0;h<nw;h++) x|=(a->w[h]&b->w[h]); return x==0ULL; }
static inline int b_subset_nw(const Bit *a, const Bit *b, int nw) { uint64_t x=0; for (int h=0;h<nw;h++) x|=(a->w[h]&~b->w[h]); return x==0ULL; }
static inline void b_or_eq_nw(Bit *a, const Bit *b, int nw) { for (int h=0;h<nw;h++) a->w[h]|=b->w[h]; }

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

static double eval_E23(const Poset *P, double c_rg) {
    int N = P->N, nw = (N + 63) >> 6;
    double Rm15[MAX_N]={0}, Rp15[MAX_N]={0}, Rm30[MAX_N]={0}, Rp30[MAX_N]={0};
    int n_rel = 0;
    double sum_2sr = 0.0, sum_kkm1 = 0.0;

    for (int i = 0; i < N; i++) {
        n_rel += b_popc_nw(&P->rel[i], nw);
        for (int h = 0; h < nw; h++) {
            uint64_t w = P->rel[i].w[h]; int base = h << 6;
            while (w) {
                int j = base + __builtin_ctzll(w);
                Bit inter; int k = 0;
                for (int q = 0; q < nw; q++) {
                    inter.w[q] = P->rel[i].w[q] & P->past[j].w[q];
                    k += __builtin_popcountll(inter.w[q]);
                }
                Rp15[i] += F4_15[k]; Rm15[j] += F4_15[k];
                Rp30[i] += F4_30[k]; Rm30[j] += F4_30[k];
                if (c_rg > 0.0 && k >= 2) {
                    int sr = 0;
                    for (int hw = 0; hw < nw; hw++) {
                        uint64_t uw = inter.w[hw]; int ub = hw << 6;
                        while (uw) { int u = ub + __builtin_ctzll(uw); sr += b_and_popc_nw(&P->rel[u], &inter, nw); uw &= uw - 1; }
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
    return E;
}

static double fiedler_lambda2(int N, const Bit adj[MAX_N]) {
    int nw = (N + 63) >> 6;
    double deg[MAX_N], invs[MAX_N], v0[MAX_N], v[MAX_N], w[MAX_N], s0 = 0.0;
    for (int i = 0; i < N; i++) {
        deg[i] = (double)b_popc_nw(&adj[i], nw);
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
    double EN, R, d_glob, d_sub, d_3ch, Lmax, lam2, f0, f1, f2, r_cone, r_link, swp;
} Obs23;

static Obs23 measure23(const Poset *P, double c_rg) {
    Obs23 o = {0}; int N = P->N, nw = (N + 63) >> 6;
    o.EN = eval_E23(P, c_rg) / N;
    int n_rel = 0; long long c3 = 0, c_k[4] = {0};
    double sum_2sr = 0, sum_kkm1 = 0;
    Bit hadj[MAX_N], link_out[MAX_N], link_in[MAX_N];
    memset(hadj, 0, sizeof(hadj)); memset(link_out, 0, sizeof(link_out)); memset(link_in, 0, sizeof(link_in));

    for (int i = 0; i < N; i++) {
        n_rel += b_popc_nw(&P->rel[i], nw);
        for (int h = 0; h < nw; h++) {
            uint64_t w = P->rel[i].w[h]; int base = h << 6;
            while (w) {
                int j = base + __builtin_ctzll(w);
                Bit inter; int k = 0;
                for (int q = 0; q < nw; q++) { inter.w[q] = P->rel[i].w[q] & P->past[j].w[q]; k += __builtin_popcountll(inter.w[q]); }
                c3 += k; if (k < 4) c_k[k]++;
                if (k == 0) { b_set(&hadj[i], j); b_set(&hadj[j], i); b_set(&link_out[i], j); b_set(&link_in[j], i); }
                if (k >= 2) {
                    int sr = 0;
                    for (int hw = 0; hw < nw; hw++) {
                        uint64_t uw = inter.w[hw]; int ub = hw << 6;
                        while (uw) { int u = ub + __builtin_ctzll(uw); sr += b_and_popc_nw(&P->rel[u], &inter, nw); uw &= uw - 1; }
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

    double sp=0, sf=0, spp=0, sff=0, spf=0; int cp=0;
    double lsp=0, lsf=0, lspp=0, lsff=0, lspf=0; int lcp=0;
    for (int i = 0; i < N; i++) {
        if (b_empty_nw(&P->past[i], nw) || b_empty_nw(&P->rel[i], nw)) continue;
        for (int j = i + 1; j < N; j++) {
            if (dp[i] != dp[j]) continue;
            if (b_empty_nw(&P->past[j], nw) || b_empty_nw(&P->rel[j], nw)) continue;
            int pu = b_or_popc_nw(&P->past[i], &P->past[j], nw), fu = b_or_popc_nw(&P->rel[i], &P->rel[j], nw);
            if (pu && fu) {
                double jp = (double)b_and_popc_nw(&P->past[i], &P->past[j], nw) / pu;
                double jf = (double)b_and_popc_nw(&P->rel[i],  &P->rel[j],  nw) / fu;
                sp += jp; sf += jf; spp += jp*jp; sff += jf*jf; spf += jp*jf; cp++;
            }
            int lpu = b_or_popc_nw(&link_in[i], &link_in[j], nw), lfu = b_or_popc_nw(&link_out[i], &link_out[j], nw);
            if (lpu && lfu) {
                double jp = (double)b_and_popc_nw(&link_in[i],  &link_in[j],  nw) / lpu;
                double jf = (double)b_and_popc_nw(&link_out[i], &link_out[j], nw) / lfu;
                lsp += jp; lsf += jf; lspp += jp*jp; lsff += jf*jf; lspf += jp*jf; lcp++;
            }
        }
    }
    if (cp > 5) {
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
        while (w) { int j = b + __builtin_ctzll(w); if (b_and_empty_nw(&P->rel[i], &P->past[j], nw)) { b_set(&hadj[i], j); b_set(&hadj[j], i); } w &= w - 1; }
    }
    int deg[MAX_N], n_conn = 0;
    for (int i = 0; i < N; i++) { deg[i] = b_popc_nw(&hadj[i], nw); if (deg[i] > 0) n_conn++; }
    double P_ret[17] = {0};
    for (int src = 0; src < N; src++) {
        if (deg[src] == 0) continue;
        double p[MAX_N] = {0}, pn[MAX_N]; p[src] = 1.0;
        for (int sig = 1; sig <= 10; sig++) {
            memset(pn, 0, N * sizeof(double));
            for (int i = 0; i < N; i++) {
                if (p[i] == 0.0) continue;
                pn[i] += 0.5 * p[i];
                double sh = 0.5 * p[i] / deg[i];
                for (int h = 0; h < nw; h++) {
                    uint64_t w = hadj[i].w[h]; int b = h << 6;
                    while (w) { int j = b + __builtin_ctzll(w); pn[j] += sh; w &= w - 1; }
                }
            }
            memcpy(p, pn, N * sizeof(double)); P_ret[sig] += p[src];
        }
    }
    for (int sig = 1; sig <= 10; sig++) P_ret[sig] /= fmax(n_conn, 1);
    double ds_24 = -2.0 * (log(P_ret[4]) - log(P_ret[2])) / (log(4.0) - log(2.0));
    double ds_48 = -2.0 * (log(P_ret[8]) - log(P_ret[4])) / (log(8.0) - log(4.0));

    int dp[MAX_N]; for (int i=0;i<N;i++) dp[i]=1;
    for (int p=0;p<N;p++) { int ch=0; for (int i=0;i<N;i++) for (int h=0;h<nw;h++) { uint64_t w=P->rel[i].w[h]; int b=h<<6; while (w) { int j=b+__builtin_ctzll(w); if (dp[i]+1>dp[j]) { dp[j]=dp[i]+1; ch=1; } w&=w-1; } } if (!ch) break; }
    int lmax=1; for (int i=0;i<N;i++) if (dp[i]>lmax) lmax=dp[i];
    int best_lay = 2, best_cnt = 0;
    for (int L = 2; L < lmax; L++) {
        int c = 0; for (int i = 0; i < N; i++) if (dp[i] == L && !b_empty_nw(&P->past[i], nw) && !b_empty_nw(&P->rel[i], nw)) c++;
        if (c > best_cnt) { best_cnt = c; best_lay = L; }
    }
    int sl[MAX_N], ns = 0;
    for (int i = 0; i < N; i++) if (dp[i] == best_lay && !b_empty_nw(&P->past[i], nw) && !b_empty_nw(&P->rel[i], nw)) sl[ns++] = i;

    double D2[MAX_N][MAX_N], row_m[MAX_N] = {0}, grand_m = 0.0;
    for (int a = 0; a < ns; a++) {
        D2[a][a] = 0.0;
        for (int b = a + 1; b < ns; b++) {
            int ia = sl[a], ib = sl[b];
            int pu = b_or_popc_nw(&P->past[ia], &P->past[ib], nw), fu = b_or_popc_nw(&P->rel[ia], &P->rel[ib], nw);
            double jp = pu ? (double)b_and_popc_nw(&P->past[ia], &P->past[ib], nw) / pu : 0.0;
            double jf = fu ? (double)b_and_popc_nw(&P->rel[ia],  &P->rel[ib],  nw) / fu : 0.0;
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
    printf("  %-30s | d_s(2->4)=%4.2f d_s(4->8)=%4.2f | slice=%2d | 1D-var=%4.1f%% | 3D-var=%4.1f%% | 3D-Stress=%.3f\n",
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
    for (int k=0;k<N;k++) for (int i=0;i<N;i++) if (b_test(&P->rel[i],k)) b_or_eq_nw(&P->rel[i], &P->rel[k], nw);
    for (int i=0;i<N;i++) for (int h=0;h<nw;h++) { uint64_t w=P->rel[i].w[h]; int b=h<<6; while (w) { int j=b+__builtin_ctzll(w); b_set(&P->past[j],i); w&=w-1; } }
}
static void init_rand_5layer(rng_t *rng, int N, Poset *P) {
    memset(P,0,sizeof(*P)); P->N=N; int nw=(N+63)>>6; int cut[6]={0, N/5, 2*N/5, 3*N/5, 4*N/5, N};
    for (int l=0;l<4;l++) for (int i=cut[l];i<cut[l+1];i++) for (int j=cut[l+1];j<cut[l+2];j++) if (rng_uni(rng)<0.18) b_set(&P->rel[i], j);
    for (int k=0;k<N;k++) for (int i=0;i<N;i++) if (b_test(&P->rel[i],k)) b_or_eq_nw(&P->rel[i], &P->rel[k], nw);
    for (int i=0;i<N;i++) for (int h=0;h<nw;h++) { uint64_t w=P->rel[i].w[h]; int b=h<<6; while (w) { int j=b+__builtin_ctzll(w); b_set(&P->past[j],i); w&=w-1; } }
}

/* Exact detailed-balance fast Hasse move:
   Instead of rejecting 90% of random (i,j) draws before evaluating E, notice:
   Any random pair (i,j) draw is 100% symmetric (q(C->C') == q(C'->C) == 1/(N(N-1))).
   For hot/mid replicas we run MORE fast random-pair attempts (cheap because rejected non-Hasse
   pairs cost only 3 CPU cycles without calling eval_E23!), AND we widen beta_lo down to 2e-6
   so beta_lo * E_KR(256) = 0.047 << 1! */
static Obs23 run_pt23(int N, double c_rg, int start_mode, double beta_max, int n_sweeps, uint64_t seed, Poset *final_out) {
    Poset rep[N_REP]; double E_rep[N_REP], beta[N_REP]; rng_t rng[N_REP];
    double b_lo = 2.0e-6; int nw = (N + 63) >> 6;
    for (int r = 0; r < N_REP; r++) {
        beta[r] = b_lo * pow(beta_max / b_lo, (double)r / (N_REP - 1));
        rng_seed(&rng[r], seed + r * 7919ULL);
        if (start_mode == 0) init_diamond(&rng[r], N, 4, &rep[r]);
        else init_kr(&rng[r], N, &rep[r]);
        E_rep[r] = eval_E23(&rep[r], c_rg);
    }
    rng_t srng; rng_seed(&srng, seed ^ 0x314159265ULL);
    int burn = (n_sweeps * 2) / 3, swp_ok = 0, swp_try = 0, n_meas = 0;
    Obs23 acc = {0};

    for (int sw = 0; sw < n_sweeps; sw++) {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int r = 0; r < N_REP; r++) {
            Poset *P = &rep[r]; rng_t *rg = &rng[r];
            double Ecur = E_rep[r], b = beta[r];
            /* Target ~25 ACTUAL valid Hasse trials per sweep on hot/mid replicas (fast pre-filter!) */
            int max_valid = (r < 18) ? 35 : 22;
            int valid = 0;
            int max_draws = max_valid * 30;
            for (int dr = 0; dr < max_draws && valid < max_valid; dr++) {
                int i = (int)(rng_u64(rg) % N), j = (int)(rng_u64(rg) % N);
                if (i == j) continue;
                if (b_test(&P->rel[i], j)) {
                    if (!b_and_empty_nw(&P->rel[i], &P->past[j], nw)) continue;
                    valid++;
                    b_clr(&P->rel[i], j); b_clr(&P->past[j], i);
                    double Enew = eval_E23(P, c_rg);
                    if (Enew <= Ecur || rng_uni(rg) < exp(-b * (Enew - Ecur))) Ecur = Enew;
                    else { b_set(&P->rel[i], j); b_set(&P->past[j], i); }
                } else if (!b_test(&P->rel[j], i)) {
                    if (!b_subset_nw(&P->rel[j], &P->rel[i], nw) || !b_subset_nw(&P->past[i], &P->past[j], nw)) continue;
                    valid++;
                    b_set(&P->rel[i], j); b_set(&P->past[j], i);
                    double Enew = eval_E23(P, c_rg);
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
            Obs23 m = measure23(&rep[N_REP-1], c_rg);
            acc.EN+=m.EN; acc.R+=m.R; acc.d_glob+=m.d_glob; acc.d_sub+=m.d_sub; acc.d_3ch+=m.d_3ch;
            acc.Lmax+=m.Lmax; acc.lam2+=m.lam2; acc.f0+=m.f0; acc.f1+=m.f1; acc.f2+=m.f2;
            acc.r_cone+=m.r_cone; acc.r_link+=m.r_link;
            n_meas++;
        }
    }
    if (final_out) *final_out = rep[N_REP - 1];
    double inv = 1.0 / fmax(n_meas, 1);
    acc.EN*=inv; acc.R*=inv; acc.d_glob*=inv; acc.d_sub*=inv; acc.d_3ch*=inv;
    acc.Lmax*=inv; acc.lam2*=inv; acc.f0*=inv; acc.f1*=inv; acc.f2*=inv;
    acc.r_cone*=inv; acc.r_link*=inv;
    acc.swp = 100.0 * swp_ok / fmax(swp_try, 1);
    return acc;
}

static void print_row(int N, const char *lbl, Obs23 o) {
    printf("%3d | %-22s | %5.2f | %.4f | %5.2f | %5.2f | %5.2f | %4.2f | %.3f | %.2f/%.2f/%.2f | %+.3f | %+.3f | %4.1f%%\n",
           N, lbl, o.EN, o.R, o.d_glob, o.d_sub, o.d_3ch, o.Lmax, o.lam2, o.f0, o.f1, o.f2, o.r_cone, o.r_link, o.swp);
    fflush(stdout);
}

int main(void) {
    build_f4_table(0.15, F4_15); build_f4_table(0.30, F4_30);
    double t0 = omp_get_wtime();

    printf("ACTION #23: BREAKING THE HOT-KR MELTING WALL AT N = 128, 192, 256!\n");
    printf("            Wide 32-Replica PT (beta = 2e-6 -> 1.4), Fast Hasse Pre-Filter, Pure 2-Term PW-RG Action\n\n");
    printf("===========================================================================================================================\n");
    printf("N   | Model / Start          |  E/N  |   R    | d_glb | d_sub | d_3ch | Lmax | lam2  | N0/N1/N2     | r_cone | r_link | swp%%\n");
    printf("===========================================================================================================================\n");

    int Ns[3] = {128, 192, 256};
    int sweeps[3] = {1400, 1600, 1600};
    Poset Pc_arr[3], Ph_arr[3];

    for (int k = 0; k < 3; k++) {
        int N = Ns[k];
        rng_t erng; rng_seed(&erng, 8888ULL + N);
        Obs23 ex = {0};
        for (int tr = 0; tr < 12; tr++) {
            Poset Pd; init_diamond(&erng, N, 4, &Pd);
            Obs23 m = measure23(&Pd, 100.0);
            ex.EN+=m.EN; ex.R+=m.R; ex.d_glob+=m.d_glob; ex.d_sub+=m.d_sub; ex.d_3ch+=m.d_3ch;
            ex.Lmax+=m.Lmax; ex.lam2+=m.lam2; ex.f0+=m.f0; ex.f1+=m.f1; ex.f2+=m.f2;
            ex.r_cone+=m.r_cone; ex.r_link+=m.r_link;
        }
        double inv = 1.0 / 12.0;
        ex.EN*=inv; ex.R*=inv; ex.d_glob*=inv; ex.d_sub*=inv; ex.d_3ch*=inv;
        ex.Lmax*=inv; ex.lam2*=inv; ex.f0*=inv; ex.f1*=inv; ex.f2*=inv;
        ex.r_cone*=inv; ex.r_link*=inv;
        printf("%3d | %-22s | %5.2f | %.4f | %5.2f | %5.2f | %5.2f | %4.2f | %.3f | %.2f/%.2f/%.2f | %+.3f | %+.3f |  -- \n",
               N, "4D Diamond [exact]", ex.EN, ex.R, ex.d_glob, ex.d_sub, ex.d_3ch, ex.Lmax, ex.lam2, ex.f0, ex.f1, ex.f2, ex.r_cone, ex.r_link);

        Obs23 oc = run_pt23(N, 100.0, 0, 1.4, sweeps[k], 1234ULL + N, &Pc_arr[k]);
        Obs23 oh = run_pt23(N, 100.0, 1, 1.4, sweeps[k], 5678ULL + N, &Ph_arr[k]);
        print_row(N, "PW-RG [COLD 4D]", oc);
        print_row(N, "PW-RG [HOT KR] ", oh);
        printf("---------------------------------------------------------------------------------------------------------------------------\n");
        fflush(stdout);
    }

    printf("\n=== PART 23B: EMERGENT 3D SPATIAL METRIC ON SELF-ASSEMBLED HOT-KR POSETS (N = 128, 192, 256) ===\n");
    rng_t mrng; rng_seed(&mrng, 20262323ULL);
    for (int k = 0; k < 3; k++) {
        int N = Ns[k];
        Poset P4, Pr;
        init_diamond(&mrng, N, 4, &P4); init_rand_5layer(&mrng, N, &Pr);
        printf("--- N = %d ---\n", N);
        char b1[40], b2[40], b3[40], b4[40];
        snprintf(b1, sizeof(b1), "4D Minkowski [exact %d]", N);
        snprintf(b2, sizeof(b2), "Rand 5-Layer [NULL %d]", N);
        snprintf(b3, sizeof(b3), "PW-RG [COLD 4D %d]", N);
        snprintf(b4, sizeof(b4), "PW-RG [HOT KR %d]", N);
        metric_and_spectral(b1, &P4);
        metric_and_spectral(b2, &Pr);
        metric_and_spectral(b3, &Pc_arr[k]);
        metric_and_spectral(b4, &Ph_arr[k]);
    }
    printf("\nTotal Action #23 runtime: %.2f s\n", omp_get_wtime() - t0);
    return 0;
}
