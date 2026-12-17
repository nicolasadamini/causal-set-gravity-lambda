/*
 * action16_rg_scale_pt.c
 *
 * ACTION #16 (STAGE 1 -> FAST N=64 SWEEP + N=32..128 FINITE-SIZE SCALING):
 *   PURE 2-TERM COORDINATE-FREE 4D QUANTUM GRAVITY ACTION:
 *     E[C] = R^2_BD(eps=0.15) + 0.15 * R^2_BD(eps=0.30)
 *          + c_RG * N * (R_glob - R_sub)^2
 *
 *   - ZERO hard-coded target dimension d = 4
 *   - ZERO hard-coded target L_max
 *   - ZERO global clustering / covariance cheat terms
 *   - Tested from COLD 4D, EMPTY ANTICHAIN, and HOT KR with 16-replica Parallel Tempering!
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define MAX_N 128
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

typedef struct { uint64_t lo, hi; } Bit128;
static inline int b128_test(Bit128 b, int j) { return (j<64)?(int)((b.lo>>j)&1ULL):(int)((b.hi>>(j-64))&1ULL); }
static inline void b128_set(Bit128 *b, int j) { if (j<64) b->lo|=(1ULL<<j); else b->hi|=(1ULL<<(j-64)); }
static inline void b128_clr(Bit128 *b, int j) { if (j<64) b->lo&=~(1ULL<<j); else b->hi&=~(1ULL<<(j-64)); }
static inline int b128_popc(Bit128 b) { return __builtin_popcountll(b.lo) + __builtin_popcountll(b.hi); }
static inline int b128_empty(Bit128 b) { return (b.lo | b.hi) == 0ULL; }
static inline Bit128 b128_and(Bit128 a, Bit128 b) { return (Bit128){a.lo & b.lo, a.hi & b.hi}; }
static inline Bit128 b128_or(Bit128 a, Bit128 b)  { return (Bit128){a.lo | b.lo, a.hi | b.hi}; }
static inline int b128_subset(Bit128 a, Bit128 b) { return ((a.lo & ~b.lo) | (a.hi & ~b.hi)) == 0ULL; }

typedef struct { int N; Bit128 rel[MAX_N], past[MAX_N]; } Poset128;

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

static int count_components(const Poset128 *P) {
    int N = P->N; uint8_t vis[MAX_N] = {0}; int comps = 0, q[MAX_N];
    for (int s = 0; s < N; s++) {
        if (vis[s]) continue;
        comps++; int qh=0, qt=0; q[qt++]=s; vis[s]=1;
        while (qh < qt) {
            int u = q[qh++]; Bit128 nb = b128_or(P->rel[u], P->past[u]);
            for (int half=0; half<2; half++) {
                uint64_t w = half ? nb.hi : nb.lo; int base = half ? 64 : 0;
                while (w) { int v = base + __builtin_ctzll(w); if (!vis[v]) { vis[v]=1; q[qt++]=v; } w &= w-1; }
            }
        }
    }
    return comps;
}

static double eval_E16(const Poset128 *P, double c_rg) {
    int N = P->N;
    double Rm15[MAX_N]={0}, Rp15[MAX_N]={0}, Rm30[MAX_N]={0}, Rp30[MAX_N]={0};
    int n_rel = 0;
    double rsub_sum = 0.0; int rsub_cnt = 0;

    for (int i = 0; i < N; i++) {
        n_rel += b128_popc(P->rel[i]);
        for (int half = 0; half < 2; half++) {
            uint64_t w = half ? P->rel[i].hi : P->rel[i].lo; int base = half ? 64 : 0;
            while (w) {
                int j = base + __builtin_ctzll(w);
                Bit128 inter = b128_and(P->rel[i], P->past[j]);
                int k = b128_popc(inter);
                Rp15[i]+=F4_15[k]; Rm15[j]+=F4_15[k];
                Rp30[i]+=F4_30[k]; Rm30[j]+=F4_30[k];
                if (c_rg > 0.0 && k >= 3) {
                    int sr = 0;
                    uint64_t u0 = inter.lo, u1 = inter.hi;
                    while (u0) { int u=__builtin_ctzll(u0); sr+=b128_popc(b128_and(P->rel[u], inter)); u0&=u0-1; }
                    while (u1) { int u=64+__builtin_ctzll(u1); sr+=b128_popc(b128_and(P->rel[u], inter)); u1&=u1-1; }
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

typedef struct {
    double E_per_N, R, d_glob, d_sub, Lmax, comps, N0_f, N1_f, N2_f, r_cone, r_link, swp;
    int has_sub;
} Obs16;

static Obs16 measure_16(const Poset128 *P, double c_rg) {
    int N = P->N;
    int n_rel = 0, N0 = 0, N1 = 0, N2 = 0;
    double rsub_sum = 0.0; int rsub_cnt = 0;
    Bit128 plink[MAX_N], flink[MAX_N];
    memset(plink, 0, N*sizeof(Bit128)); memset(flink, 0, N*sizeof(Bit128));

    for (int i = 0; i < N; i++) {
        n_rel += b128_popc(P->rel[i]);
        for (int half = 0; half < 2; half++) {
            uint64_t w = half ? P->rel[i].hi : P->rel[i].lo; int base = half ? 64 : 0;
            while (w) {
                int j = base + __builtin_ctzll(w);
                Bit128 inter = b128_and(P->rel[i], P->past[j]);
                int k = b128_popc(inter);
                if (k == 0) { N0++; b128_set(&flink[i], j); b128_set(&plink[j], i); }
                else if (k == 1) N1++;
                else if (k == 2) N2++;
                if (k >= 3) {
                    int sr = 0;
                    uint64_t u0 = inter.lo, u1 = inter.hi;
                    while (u0) { int u=__builtin_ctzll(u0); sr+=b128_popc(b128_and(P->rel[u], inter)); u0&=u0-1; }
                    while (u1) { int u=64+__builtin_ctzll(u1); sr+=b128_popc(b128_and(P->rel[u], inter)); u1&=u1-1; }
                    rsub_sum += (2.0 * sr) / (double)(k * (k - 1));
                    rsub_cnt++;
                }
                w &= w - 1;
            }
        }
    }
    int dp[MAX_N]; for (int i=0;i<N;i++) dp[i]=1;
    for (int p=0;p<N;p++) { int ch=0; for (int i=0;i<N;i++) for (int h=0;h<2;h++) { uint64_t w=h?P->rel[i].hi:P->rel[i].lo; int b=h?64:0; while (w) { int j=b+__builtin_ctzll(w); if (dp[i]+1>dp[j]) { dp[j]=dp[i]+1; ch=1; } w&=w-1; } } if (!ch) break; }
    int lmax=1; for (int i=0;i<N;i++) if (dp[i]>lmax) lmax=dp[i];

    double sx=0, sy=0, sxx=0, syy=0, sxy=0; int cnt=0;
    double lx=0, ly=0, lxx=0, lyy=0, lxy=0; int lcnt=0;
    for (int a=0;a<N;a++) {
        if (b128_empty(P->past[a])||b128_empty(P->rel[a])) continue;
        for (int b=a+1;b<N;b++) {
            if (dp[a]!=dp[b] || b128_empty(P->past[b]) || b128_empty(P->rel[b])) continue;
            if (b128_test(P->rel[a],b) || b128_test(P->rel[b],a)) continue;
            int pu=b128_popc(b128_or(P->past[a],P->past[b])), fu=b128_popc(b128_or(P->rel[a],P->rel[b]));
            if (pu>0 && fu>0) {
                double jp=(double)b128_popc(b128_and(P->past[a],P->past[b]))/pu;
                double jf=(double)b128_popc(b128_and(P->rel[a],P->rel[b]))/fu;
                sx+=jp; sy+=jf; sxx+=jp*jp; syy+=jf*jf; sxy+=jp*jf; cnt++;
            }
            int lpu=b128_popc(b128_or(plink[a],plink[b])), lfu=b128_popc(b128_or(flink[a],flink[b]));
            if (lpu>0 && lfu>0) {
                double jp=(double)b128_popc(b128_and(plink[a],plink[b]))/lpu;
                double jf=(double)b128_popc(b128_and(flink[a],flink[b]))/lfu;
                lx+=jp; ly+=jf; lxx+=jp*jp; lyy+=jf*jf; lxy+=jp*jf; lcnt++;
            }
        }
    }
    Obs16 o;
    o.E_per_N = eval_E16(P, c_rg) / N;
    o.R = (2.0 * n_rel) / (double)(N * (N - 1));
    o.d_glob = dim_from_R2(o.R);
    o.d_sub  = (rsub_cnt > 0) ? dim_from_R2(rsub_sum / rsub_cnt) : 0.0;
    o.has_sub = (rsub_cnt > 0);
    o.Lmax = lmax;
    o.comps = count_components(P);
    o.N0_f = (n_rel>0) ? (double)N0/n_rel : 0.0;
    o.N1_f = (n_rel>0) ? (double)N1/n_rel : 0.0;
    o.N2_f = (n_rel>0) ? (double)N2/n_rel : 0.0;
    if (cnt>2) { double mx=sx/cnt, my=sy/cnt, vx=sxx/cnt-mx*mx, vy=syy/cnt-my*my, cv=sxy/cnt-mx*my; o.r_cone=(vx>1e-12&&vy>1e-12)?cv/sqrt(vx*vy):0; } else o.r_cone=0;
    if (lcnt>2){ double mx=lx/lcnt, my=ly/lcnt, vx=lxx/lcnt-mx*mx, vy=lyy/lcnt-my*my, cv=lxy/lcnt-mx*my; o.r_link=(vx>1e-12&&vy>1e-12)?cv/sqrt(vx*vy):0; } else o.r_link=0;
    o.swp = 0;
    return o;
}

static void init_4d_diamond(rng_t *rng, int N, Poset128 *P) {
    double x[MAX_N][4]; int cnt=0;
    while (cnt<N) { double t=-1+2*rng_uni(rng), a=-1+2*rng_uni(rng), b=-1+2*rng_uni(rng), c=-1+2*rng_uni(rng); if (fabs(t)+sqrt(a*a+b*b+c*c)<=1.0) { x[cnt][0]=t; x[cnt][1]=a; x[cnt][2]=b; x[cnt][3]=c; cnt++; } }
    for (int i=0;i<N;i++) for (int j=i+1;j<N;j++) if (x[j][0]<x[i][0]) { double tmp[4]; memcpy(tmp,x[i],32); memcpy(x[i],x[j],32); memcpy(x[j],tmp,32); }
    memset(P,0,sizeof(*P)); P->N=N;
    for (int i=0;i<N;i++) for (int j=i+1;j<N;j++) { double dt=x[j][0]-x[i][0], dx=x[j][1]-x[i][1], dy=x[j][2]-x[i][2], dz=x[j][3]-x[i][3]; if (dt*dt>=dx*dx+dy*dy+dz*dz) { b128_set(&P->rel[i], j); b128_set(&P->past[j], i); } }
}

static void init_hot_kr(rng_t *rng, int N, Poset128 *P) {
    memset(P,0,sizeof(*P)); P->N=N; int n1=N/4, n2=(3*N)/4;
    for (int i=0;i<n1;i++) for (int j=n1;j<n2;j++) if (rng_uni(rng)<0.5) b128_set(&P->rel[i], j);
    for (int i=n1;i<n2;i++) for (int j=n2;j<N;j++) if (rng_uni(rng)<0.5) b128_set(&P->rel[i], j);
    for (int k=0;k<N;k++) for (int i=0;i<N;i++) if (b128_test(P->rel[i],k)) P->rel[i]=b128_or(P->rel[i],P->rel[k]);
    for (int i=0;i<N;i++) for (int h=0;h<2;h++) { uint64_t w=h?P->rel[i].hi:P->rel[i].lo; int b=h?64:0; while (w) { int j=b+__builtin_ctzll(w); b128_set(&P->past[j],i); w&=w-1; } }
}

static Obs16 run_pt16(int N, double c_rg, int start_mode, double beta_max, int n_sweeps, uint64_t seed) {
    Poset128 rep[N_REP]; double E_rep[N_REP], beta[N_REP]; rng_t rng[N_REP];
    double b_lo = 0.01;
    for (int r=0; r<N_REP; r++) {
        beta[r] = b_lo * pow(beta_max / b_lo, (double)r / (N_REP - 1));
        rng_seed(&rng[r], seed + r*7919ULL);
        if (start_mode==0) init_4d_diamond(&rng[r], N, &rep[r]);
        else if (start_mode==1) { memset(&rep[r],0,sizeof(Poset128)); rep[r].N=N; }
        else init_hot_kr(&rng[r], N, &rep[r]);
        E_rep[r] = eval_E16(&rep[r], c_rg);
    }
    rng_t srng; rng_seed(&srng, seed^0x31415926ULL);
    int moves = (N <= 64) ? 160 : 240;
    long long stry=0, sacc=0;
    Obs16 acc; memset(&acc, 0, sizeof(acc));
    int nrec=0, nsub=0, therm = (2*n_sweeps)/3;

    for (int sw=0; sw<n_sweeps; sw++) {
        #pragma omp parallel for schedule(static)
        for (int r=0; r<N_REP; r++) {
            Poset128 *P=&rep[r]; double Ec=E_rep[r], br=beta[r]; rng_t *rg=&rng[r];
            for (int m=0; m<moves; m++) {
                int i=(int)(rng_u64(rg)%N), j=(int)(rng_u64(rg)%(N-1)); if (j>=i) j++;
                int is_rel=b128_test(P->rel[i],j), is_rev=b128_test(P->rel[j],i);
                if (is_rel && b128_empty(b128_and(P->rel[i],P->past[j]))) {
                    b128_clr(&P->rel[i],j); b128_clr(&P->past[j],i);
                    double En=eval_E16(P, c_rg);
                    if (En<=Ec || rng_uni(rg)<exp(-br*(En-Ec))) Ec=En; else { b128_set(&P->rel[i],j); b128_set(&P->past[j],i); }
                } else if (!is_rel && !is_rev && b128_subset(P->past[i],P->past[j]) && b128_subset(P->rel[j],P->rel[i])) {
                    b128_set(&P->rel[i],j); b128_set(&P->past[j],i);
                    double En=eval_E16(P, c_rg);
                    if (En<=Ec || rng_uni(rg)<exp(-br*(En-Ec))) Ec=En; else { b128_clr(&P->rel[i],j); b128_clr(&P->past[j],i); }
                }
            }
            E_rep[r] = Ec;
        }
        for (int r=(sw&1); r<N_REP-1; r+=2) {
            double d=(beta[r+1]-beta[r])*(E_rep[r+1]-E_rep[r]); stry++;
            if (d>=0.0 || rng_uni(&srng)<exp(d)) {
                Poset128 tmp=rep[r]; rep[r]=rep[r+1]; rep[r+1]=tmp;
                double te=E_rep[r]; E_rep[r]=E_rep[r+1]; E_rep[r+1]=te; sacc++;
            }
        }
        if (sw >= therm && (sw%6==0)) {
            Obs16 g = measure_16(&rep[N_REP-1], c_rg);
            acc.E_per_N+=g.E_per_N; acc.R+=g.R; acc.d_glob+=g.d_glob; acc.Lmax+=g.Lmax;
            acc.comps+=g.comps; acc.N0_f+=g.N0_f; acc.N1_f+=g.N1_f; acc.N2_f+=g.N2_f;
            acc.r_cone+=g.r_cone; acc.r_link+=g.r_link;
            if (g.has_sub) { acc.d_sub+=g.d_sub; nsub++; }
            nrec++;
        }
    }
    double inv=1.0/nrec;
    acc.E_per_N*=inv; acc.R*=inv; acc.d_glob*=inv; acc.Lmax*=inv; acc.comps*=inv;
    acc.N0_f*=inv; acc.N1_f*=inv; acc.N2_f*=inv; acc.r_cone*=inv; acc.r_link*=inv;
    acc.d_sub = nsub ? acc.d_sub/nsub : 0.0;
    acc.swp = 100.0*sacc/stry;
    return acc;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    omp_set_num_threads(8);
    build_f4_table(0.15, F4_15); build_f4_table(0.30, F4_30);

    printf("=== STAGE 1: N = 64 SWEEP OF CONFORMAL RG SCALE-INVARIANCE COUPLING c_RG ===\n");
    printf("c_RG | Start | E/N  |   R    | d_glob | d_sub | Lmax | cmp | N0/N1/N2     | r_cone | r_link | swp%%\n");
    double crgs[4] = {0.0, 80.0, 200.0, 450.0};
    const char *stlbl[3] = {"COLD ", "EMPTY", "KR   "};
    for (int ci = 0; ci < 4; ci++) {
        for (int sm = 0; sm < 3; sm++) {
            Obs16 o = run_pt16(64, crgs[ci], sm, 2.5, 2000, 7000ULL + ci*100 + sm*17);
            printf("%4.0f | %s | %4.2f | %.4f |  %5.2f | %5.2f | %4.2f | %.1f | %.2f/%.2f/%.2f | %+.3f | %+.3f | %4.1f%%\n",
                   crgs[ci], stlbl[sm], o.E_per_N, o.R, o.d_glob, o.d_sub, o.Lmax, o.comps,
                   o.N0_f, o.N1_f, o.N2_f, o.r_cone, o.r_link, o.swp);
        }
        printf("-----+-------+------+--------+--------+-------+------+-----+--------------+--------+--------+------\n");
    }
    return 0;
}
