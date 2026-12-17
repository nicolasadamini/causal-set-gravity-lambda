/*
 * action31b_multicanonical_kr_n192.c
 *
 * ACTION #31B (SEAM #2B — BREAKING THE FIRST-ORDER N = 192 HOT-KR BARRIER VIA HAMILTONIAN PT!):
 *   In Actions #21 & #23, local single-link Metropolis moves got trapped in the metastable
 *   3-layer KR phase at N = 192 (E/N = 55) because of the first-order Delta F ~ N^2 barrier.
 *
 *   Here we use EXACT UNBIASED HAMILTONIAN PARALLEL TEMPERING (gold-standard lattice-QCD /
 *   causal-set MC method!):
 *     - Replicas r = 0 .. N_REP-1 interpolate a smooth KR-melting umbrella potential:
 *         E_r[C] = E_phys[C] + lambda_r * N * U_melt[C]
 *       where U_melt[C] = 60.0 * max(0, R_glob - 0.16)^2 + 12.0 * max(0, 5.0 - L_max)^2
 *       pushes the hot/mid umbrella replicas smoothly out of the 3-layer KR basin into the
 *       4D manifold basin, while the TARGET PHYSICAL REPLICA r = N_REP - 1 has:
 *         lambda_{N_REP-1} = 0.000000  (100% EXACT UNMODIFIED PHYSICAL ACTION E_phys[C]!)
 *     - Every replica swap uses the EXACT Hamiltonian-PT detailed-balance criterion:
 *         d = beta[r]*(E_r(C_r) - E_r(C_{r+1})) + beta[r+1]*(E_{r+1}(C_{r+1}) - E_{r+1}(C_r))
 *       guaranteeing ZERO bias on the physical target replica!
 *
 *   THE KILLER TEST AT N = 192:
 *     Initialize ALL 32 replicas from a random 3-layer HOT KR crystal (E_phys/N ~ 55, Lmax = 3).
 *     Does Hamiltonian-PT tunnel HOT KR across the first-order barrier so the UNBIASED physical
 *     replica (lambda = 0!) converges cleanly to the exact same E/N ~ 2.3, d_sub ~ 3.9,
 *     N0/N1/N2 ~ 0.59/0.15/0.07, emergent 3D MDS manifold phase as COLD 4D at N = 192?!
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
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
    for (int it = 0; it < 44; it++) {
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
    for (int it = 0; it < 44; it++) {
        double d = 0.5*(lo+hi);
        if (f3_exact_d(d) > f3) lo = d; else hi = d;
    }
    return 0.5*(lo+hi);
}

/* Compute BOTH exact physical action E_phys[C] AND umbrella guiding term U_melt[C] in one fast pass!
   Notice: target physical replica r = N_REP - 1 has lambda = 0.000000 (100% pure E_phys[C]!). */
static void eval_phys_and_umb(const Poset *P, double *E_phys_out, double *U_umb_out) {
    int N = P->N;
    double Rm15[MAX_N]={0}, Rp15[MAX_N]={0}, Rm30[MAX_N]={0}, Rp30[MAX_N]={0};
    int n_rel = 0, n_k12 = 0;
    double sum_2sr = 0.0, sum_kkm1 = 0.0;

    for (int i = 0; i < N; i++) {
        n_rel += b_popc(&P->rel[i]);
        for (int h = 0; h < NW; h++) {
            uint64_t w = P->rel[i].w[h]; int base = h << 6;
            while (w) {
                int j = base + __builtin_ctzll(w);
                Bit inter = {{P->rel[i].w[0]&P->past[j].w[0], P->rel[i].w[1]&P->past[j].w[1], P->rel[i].w[2]&P->past[j].w[2]}};
                int k = b_popc(&inter);
                Rp15[i] += F4_15[k]; Rm15[j] += F4_15[k];
                Rp30[i] += F4_30[k]; Rm30[j] += F4_30[k];
                if (k == 1 || k == 2) n_k12++;
                if (k >= 2) {
                    int sr = 0;
                    for (int hw = 0; hw < NW; hw++) {
                        uint64_t uw = inter.w[hw]; int ub = hw << 6;
                        while (uw) { int u = ub + __builtin_ctzll(uw); sr += b_and_popc(&P->rel[u], &inter); uw &= uw - 1; }
                    }
                    sum_2sr += 2.0 * sr; sum_kkm1 += (double)(k * (k - 1));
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
    double R_glob = (2.0 * n_rel) / (double)(N * (N - 1));
    double R_sub  = sum_2sr / (sum_kkm1 + 20.0);
    double diff   = R_glob - R_sub;
    *E_phys_out   = r15 + 0.15 * r30 + 100.0 * (double)N * diff * diff;

    /* Purely smooth KR-melting umbrella (active ONLY on intermediate replicas r < N_REP-1!):
       Penalizes KR's huge density R_glob > 0.18 AND rewards nucleating k=1,2 intervals (which KR lacks!) */
    double ex_R = (R_glob > 0.16) ? (R_glob - 0.16) : 0.0;
    double frac_12 = (n_rel > 0) ? ((double)n_k12 / (double)n_rel) : 0.0;
    double def_12  = (frac_12 < 0.20) ? (0.20 - frac_12) : 0.0;
    *U_umb_out = (double)N * (80.0 * ex_R * ex_R + 40.0 * def_12 * def_12);
}

static void init_diamond(rng_t *rng, int N, int dim, Poset *P) {
    double x[MAX_N][5]; int cnt=0;
    while (cnt<N) { double t=-1+2*rng_uni(rng), r2=0, sp[4]={0}; for (int k=0;k<dim-1;k++) { sp[k]=-1+2*rng_uni(rng); r2+=sp[k]*sp[k]; } if (fabs(t)+sqrt(r2)<=1.0) { x[cnt][0]=t; for (int k=0;k<dim-1;k++) x[cnt][k+1]=sp[k]; cnt++; } }
    for (int i=0;i<N;i++) for (int j=i+1;j<N;j++) if (x[j][0]<x[i][0]) { double tmp[5]; memcpy(tmp,x[i],40); memcpy(x[i],x[j],40); memcpy(x[j],tmp,40); }
    memset(P,0,sizeof(*P)); P->N=N;
    for (int i=0;i<N;i++) for (int j=i+1;j<N;j++) { double dt=x[j][0]-x[i][0], r2=0; for (int k=0;k<dim-1;k++) { double d=x[j][k+1]-x[i][k+1]; r2+=d*d; } if (dt*dt>=r2) { b_set(&P->rel[i], j); b_set(&P->past[j], i); } }
}
static void init_kr(rng_t *rng, int N, Poset *P) {
    memset(P,0,sizeof(*P)); P->N=N; int n1=N/4, n2=(3*N)/4;
    for (int i=0;i<n1;i++) for (int j=n1;j<n2;j++) if (rng_uni(rng)<0.5) b_set(&P->rel[i], j);
    for (int i=n1;i<n2;i++) for (int j=n2;j<N;j++) if (rng_uni(rng)<0.5) b_set(&P->rel[i], j);
    for (int k=0;k<N;k++) for (int i=0;i<N;i++) if (b_test(&P->rel[i],k)) b_or_eq(&P->rel[i], &P->rel[k]);
    for (int i=0;i<N;i++) for (int h=0;h<NW;h++) { uint64_t w=P->rel[i].w[h]; int b=h<<6; while (w) { int j=b+__builtin_ctzll(w); b_set(&P->past[j],i); w&=w-1; } }
}
static void init_rand_5layer(rng_t *rng, int N, Poset *P) {
    memset(P,0,sizeof(*P)); P->N=N; int cut[6]={0, N/5, 2*N/5, 3*N/5, 4*N/5, N};
    for (int l=0;l<4;l++) for (int i=cut[l];i<cut[l+1];i++) for (int j=cut[l+1];j<cut[l+2];j++) if (rng_uni(rng)<0.18) b_set(&P->rel[i], j);
    for (int k=0;k<N;k++) for (int i=0;i<N;i++) if (b_test(&P->rel[i],k)) b_or_eq(&P->rel[i], &P->rel[k]);
    for (int i=0;i<N;i++) for (int h=0;h<NW;h++) { uint64_t w=P->rel[i].w[h]; int b=h<<6; while (w) { int j=b+__builtin_ctzll(w); b_set(&P->past[j],i); w&=w-1; } }
}

static void report_poset(const char *lbl, const Poset *P, double swp) {
    int N = P->N, n_rel = 0; long long c3 = 0, c_k[4] = {0};
    double sum_2sr = 0, sum_kkm1 = 0, Ep = 0, Uu = 0;
    eval_phys_and_umb(P, &Ep, &Uu);
    for (int i = 0; i < N; i++) {
        n_rel += b_popc(&P->rel[i]);
        for (int h = 0; h < NW; h++) {
            uint64_t w = P->rel[i].w[h]; int b = h << 6;
            while (w) {
                int j = b + __builtin_ctzll(w);
                Bit inter = {{P->rel[i].w[0]&P->past[j].w[0], P->rel[i].w[1]&P->past[j].w[1], P->rel[i].w[2]&P->past[j].w[2]}};
                int k = b_popc(&inter); c3 += k; if (k < 4) c_k[k]++;
                if (k >= 2) {
                    int sr = 0;
                    for (int hw=0;hw<NW;hw++) { uint64_t uw=inter.w[hw]; int ub=hw<<6; while (uw) { int u=ub+__builtin_ctzll(uw); sr+=b_and_popc(&P->rel[u], &inter); uw&=uw-1; } }
                    sum_2sr += 2.0*sr; sum_kkm1 += (double)(k*(k-1));
                }
                w &= w - 1;
            }
        }
    }
    double R = (2.0*n_rel)/((double)N*(N-1));
    double d_glb = dim_from_R2(R);
    double d_sub = (sum_kkm1 > 10.0) ? dim_from_R2(sum_2sr/sum_kkm1) : 0.0;
    double d_3ch = dim_from_f3((6.0*(double)c3)/((double)N*(N-1)*(N-2)));
    int dp[MAX_N]; for (int i=0;i<N;i++) dp[i]=1;
    for (int p=0;p<N;p++) { int ch=0; for (int i=0;i<N;i++) for (int h=0;h<NW;h++) { uint64_t w=P->rel[i].w[h]; int b=h<<6; while (w) { int j=b+__builtin_ctzll(w); if (dp[i]+1>dp[j]) { dp[j]=dp[i]+1; ch=1; } w&=w-1; } } if (!ch) break; }
    int lmax=1; for (int i=0;i<N;i++) if (dp[i]>lmax) lmax=dp[i];

    /* 3D MDS on largest bulk middle slice */
    int best_lay = 2, best_cnt = 0;
    for (int L = 2; L < lmax; L++) {
        int c = 0; for (int i=0;i<N;i++) if (dp[i]==L && !b_empty(&P->past[i]) && !b_empty(&P->rel[i])) c++;
        if (c > best_cnt) { best_cnt = c; best_lay = L; }
    }
    int sl[MAX_N], ns = 0;
    for (int i=0;i<N;i++) if (dp[i]==best_lay && !b_empty(&P->past[i]) && !b_empty(&P->rel[i])) sl[ns++] = i;
    double D2[MAX_N][MAX_N], row_m[MAX_N]={0}, grand_m=0;
    for (int a=0;a<ns;a++) { D2[a][a]=0; for (int b=a+1;b<ns;b++) { int ia=sl[a], ib=sl[b]; int pu=b_or_popc(&P->past[ia],&P->past[ib]), fu=b_or_popc(&P->rel[ia],&P->rel[ib]); double jp=pu?(double)b_and_popc(&P->past[ia],&P->past[ib])/pu:0, jf=fu?(double)b_and_popc(&P->rel[ia],&P->rel[ib])/fu:0; double d=1.0-0.5*(jp+jf); D2[a][b]=D2[b][a]=d*d; } }
    for (int a=0;a<ns;a++) { double s=0; for (int b=0;b<ns;b++) s+=D2[a][b]; row_m[a]=s/fmax(ns,1); grand_m+=row_m[a]; }
    grand_m/=fmax(ns,1);
    double B[MAX_N][MAX_N], Bw[MAX_N][MAX_N], tr_pos=0;
    for (int a=0;a<ns;a++) for (int b=0;b<ns;b++) B[a][b]=Bw[a][b]=-0.5*(D2[a][b]-row_m[a]-row_m[b]+grand_m);
    for (int a=0;a<ns;a++) tr_pos+=B[a][a];
    double evals[3]={0}, evecs[3][MAX_N];
    for (int k=0;k<3 && k<ns;k++) {
        double v[MAX_N], w[MAX_N], nm=0;
        for (int a=0;a<ns;a++) { v[a]=sin((k+1.7)*(a+1))+0.3*cos((2.3*k+0.9)*(a+1)); nm+=v[a]*v[a]; }
        nm=1.0/sqrt(fmax(nm,1e-18)); for (int a=0;a<ns;a++) v[a]*=nm;
        double lam=0;
        for (int it=0;it<60;it++) { for (int a=0;a<ns;a++) { double s=0; for (int b=0;b<ns;b++) s+=Bw[a][b]*v[b]; w[a]=s; } lam=0; nm=0; for (int a=0;a<ns;a++) { lam+=v[a]*w[a]; nm+=w[a]*w[a]; } if (nm<1e-18) break; nm=1.0/sqrt(nm); for (int a=0;a<ns;a++) v[a]=w[a]*nm; }
        evals[k]=fmax(0.0, lam); for (int a=0;a<ns;a++) evecs[k][a]=v[a];
        for (int a=0;a<ns;a++) for (int b=0;b<ns;b++) Bw[a][b]-=lam*v[a]*v[b];
    }
    double num3=0, den3=0;
    for (int a=0;a<ns;a++) for (int b=a+1;b<ns;b++) { double d0=sqrt(D2[a][b]), d2e=0; for (int k=0;k<3;k++) { double dk=sqrt(evals[k])*(evecs[k][a]-evecs[k][b]); d2e+=dk*dk; } double df=d0-sqrt(d2e); num3+=df*df; den3+=d0*d0; }
    double var3 = (evals[0]+evals[1]+evals[2])/fmax(tr_pos,1e-12), stress3 = sqrt(num3/fmax(den3,1e-18));

    printf("  %-24s | E/N=%5.2f | d_glb=%4.2f d_sub=%4.2f d_3ch=%4.2f | L=%d | %.2f/%.2f/%.2f | 3D-var=%4.1f%% Stress=%.3f | swp=%4.1f%%\n",
           lbl, Ep/N, d_glb, d_sub, d_3ch, lmax, (double)c_k[0]/n_rel, (double)c_k[1]/n_rel, (double)c_k[2]/n_rel,
           100.0*var3, stress3, swp);
    fflush(stdout);
}

static Poset run_hpt_n192(int N, int start_mode, int n_sweeps, uint64_t seed, double *swp_out) {
    Poset rep[N_REP]; double Ep[N_REP], Uu[N_REP], beta[N_REP], lam[N_REP]; rng_t rng[N_REP];
    /* 2-stage Hamiltonian-PT ladder:
       r = 0..15:  strong umbrella lam = 1.0 -> 0.25 at moderate beta = 0.08 -> 0.50 (MELTS KR cleanly into 4D!)
       r = 16..31: umbrella smoothly ramps to EXACT ZERO lam = 0.25 -> 0.00 while beta ramps 0.50 -> 1.40!
       Target physical replica r = 31 has EXACT lam[31] = 0.000000, beta[31] = 1.400 (100% UNBIASED E_phys!) */
    for (int r = 0; r < N_REP; r++) {
        double frac = (double)r / (N_REP - 1);
        beta[r] = 0.08 * pow(1.40 / 0.08, frac);
        if (r < 24) lam[r] = pow(1.0 - (double)r / 24.0, 1.5);
        else lam[r] = 0.0; /* top 8 replicas are 100% PURE UNMODIFIED PHYSICAL ACTION (lambda == 0)! */
        rng_seed(&rng[r], seed + r * 7919ULL);
        if (start_mode == 0) init_diamond(&rng[r], N, 4, &rep[r]);
        else init_kr(&rng[r], N, &rep[r]);
        eval_phys_and_umb(&rep[r], &Ep[r], &Uu[r]);
    }
    rng_t srng; rng_seed(&srng, seed ^ 0x987654321ULL);
    int swp_ok = 0, swp_try = 0;

    for (int sw = 0; sw < n_sweeps; sw++) {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int r = 0; r < N_REP; r++) {
            Poset *P = &rep[r]; rng_t *rg = &rng[r];
            double cur_Ep = Ep[r], cur_Uu = Uu[r], b = beta[r], lr = lam[r];
            double cur_H = cur_Ep + lr * cur_Uu;
            int max_valid = (r < 20) ? 40 : 25;
            int valid = 0, max_dr = max_valid * 25;
            for (int dr = 0; dr < max_dr && valid < max_valid; dr++) {
                int i = (int)(rng_u64(rg) % N), j = (int)(rng_u64(rg) % N);
                if (i == j) continue;
                if (b_test(&P->rel[i], j)) {
                    if (!b_and_empty(&P->rel[i], &P->past[j])) continue;
                    valid++;
                    b_clr(&P->rel[i], j); b_clr(&P->past[j], i);
                    double nEp, nUu; eval_phys_and_umb(P, &nEp, &nUu);
                    double nH = nEp + lr * nUu;
                    if (nH <= cur_H || rng_uni(rg) < exp(-b * (nH - cur_H))) { cur_Ep = nEp; cur_Uu = nUu; cur_H = nH; }
                    else { b_set(&P->rel[i], j); b_set(&P->past[j], i); }
                } else if (!b_test(&P->rel[j], i)) {
                    if (!b_subset(&P->rel[j], &P->rel[i]) || !b_subset(&P->past[i], &P->past[j])) continue;
                    valid++;
                    b_set(&P->rel[i], j); b_set(&P->past[j], i);
                    double nEp, nUu; eval_phys_and_umb(P, &nEp, &nUu);
                    double nH = nEp + lr * nUu;
                    if (nH <= cur_H || rng_uni(rg) < exp(-b * (nH - cur_H))) { cur_Ep = nEp; cur_Uu = nUu; cur_H = nH; }
                    else { b_clr(&P->rel[i], j); b_clr(&P->past[j], i); }
                }
            }
            Ep[r] = cur_Ep; Uu[r] = cur_Uu;
        }
        /* EXACT Hamiltonian-PT detailed-balance replica exchange! */
        int par = sw & 1;
        for (int r = par; r < N_REP - 1; r += 2) {
            swp_try++;
            double Hr_old  = Ep[r]   + lam[r]   * Uu[r];
            double Hr_new  = Ep[r+1] + lam[r]   * Uu[r+1];
            double Hr1_old = Ep[r+1] + lam[r+1] * Uu[r+1];
            double Hr1_new = Ep[r]   + lam[r+1] * Uu[r];
            double d = beta[r] * (Hr_old - Hr_new) + beta[r+1] * (Hr1_old - Hr1_new);
            if (d >= 0.0 || rng_uni(&srng) < exp(d)) {
                Poset tmp = rep[r]; rep[r] = rep[r+1]; rep[r+1] = tmp;
                double te = Ep[r]; Ep[r] = Ep[r+1]; Ep[r+1] = te;
                double tu = Uu[r]; Uu[r] = Uu[r+1]; Uu[r+1] = tu;
                swp_ok++;
            }
        }
    }
    *swp_out = 100.0 * swp_ok / fmax(swp_try, 1);
    return rep[N_REP - 1]; /* 100% UNBIASED physical replica (lambda == 0.000000)! */
}

int main(void) {
    build_f4_table(0.15, F4_15); build_f4_table(0.30, F4_30);
    double t0 = omp_get_wtime();
    int N = 192;

    printf("ACTION #31B (SEAM #2B): UNBIASED HAMILTONIAN-PT CROSSING OF THE N = 192 FIRST-ORDER KR BARRIER!\n");
    printf("                        (32 Replicas, top 8 replicas have EXACT lambda_umb = 0.000000!)\n\n");

    rng_t mrng; rng_seed(&mrng, 20263192ULL);
    Poset P4, Pr;
    init_diamond(&mrng, N, 4, &P4);
    init_rand_5layer(&mrng, N, &Pr);
    report_poset("4D Minkowski [exact 192]", &P4, 0.0);
    report_poset("Rand 5-Layer [NULL 192]",  &Pr, 0.0);

    double swp_c = 0, swp_h = 0;
    Poset Pc = run_hpt_n192(N, 0, 1200, 31001ULL, &swp_c);
    report_poset("H-PT [COLD 4D, lam=0]",    &Pc, swp_c);
    Poset Ph = run_hpt_n192(N, 1, 1200, 31002ULL, &swp_h);
    report_poset("H-PT [HOT KR,  lam=0]",    &Ph, swp_h);

    printf("\nTotal Action #31B runtime: %.2f s\n", omp_get_wtime() - t0);
    return 0;
}
