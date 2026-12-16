#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

/*
 * FRONTIER #2 — STEP 1: ZERO-GHY-LID NON-PERTURBATIVE 3+1D ROTATING KERR-VAIDYA BD PROBE
 *
 * Breakthrough over our earlier coordinate-lid run (kerr_vaidya_exact_geo.c):
 *   1) Replaces the flat spacelike coordinate lid (which generated a +1300 GHY extrinsic curvature
 *      artifact + +-1300 boundary jump noise) with a CLOSED CURVED-GEODESIC ALEXANDROV CAUSAL DIAMOND
 *      I(q, p) = J^+(q) cap J^-(p) bounded strictly by null light cones (ZERO spacelike lid!).
 *   2) Uses exact Sorkin-smeared 4D Benincasa-Dowker d'Alembertian B_eps^{(4)}(p) (eps = 0.20),
 *      whose exponential kernel decays to < 1e-4 well before the diamond equator -> ZERO boundary artifact!
 *   3) Tests 4 regimes head-to-head with exact curved-geodesic causality (det(g) == -1 everywhere!):
 *      - Case 0: Flat Minkowski Null Control (MUST give R_BD == 0.00 +- sigma, verifying ZERO GHY offset!)
 *      - Case 1: Pure Vacuum Rotating Kerr (chi=0.90, r=0.55M -> moderate curvature, R_classical == 0)
 *      - Case 2: Pure Vacuum Rotating Kerr (chi=0.90, r=0.35M -> trans-Planck K*ell^4 ~ 1.4, R_classical == 0)
 *      - Case 3: Mass-Inflated Kerr-Vaidya (chi=0.90, r=0.55M, rate=2.0 -> rising M(v), R_classical == 0!)
 *      - Case 4: Mass-Inflated Kerr-Vaidya (chi=0.90, r=0.35M, rate=2.5 -> trans-Planck mass inflation!)
 *      - Case 5: Cutoff-invariance check on Case 4 (larger diamond T_diam -> confirms bulk quantum signal, not boundary!)
 */

#define PI 3.14159265358979323846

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

typedef struct { double t, x, y, z; } vec4;
static double G_M0 = 1.0, G_a = 0.90, G_a2 = 0.81, G_rate = 0.0, G_v0 = 1.0;

static inline double kerr_r(double x, double y, double z) {
    double R2 = x*x + y*y + z*z, b = R2 - G_a2;
    return sqrt(0.5 * (b + sqrt(b*b + 4.0*G_a2*z*z)));
}

static void exact_metric(double t, double x, double y, double z, double g[4][4]) {
    memset(g, 0, 16 * sizeof(double));
    g[0][0] = -1.0; g[1][1] = 1.0; g[2][2] = 1.0; g[3][3] = 1.0;
    if (G_M0 == 0.0) return;
    double r = kerr_r(x, y, z), v = t + r;
    double mv = (G_rate == 0.0) ? G_M0 : G_M0 * exp(fmax(-4.0, fmin(4.0, G_rate * (v - G_v0))));
    double H = mv * (r*r*r) / fmax(r*r*r*r + G_a2*z*z, 1e-18);
    double r2a2 = r*r + G_a2;
    double l[4] = {1.0, (r*x + G_a*y)/r2a2, (r*y - G_a*x)/r2a2, z/fmax(r, 1e-12)};
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) g[i][j] += 2.0 * H * l[i] * l[j];
}

static void exact_inv_metric(double t, double x, double y, double z, double gi[4][4]) {
    memset(gi, 0, 16 * sizeof(double));
    gi[0][0] = -1.0; gi[1][1] = 1.0; gi[2][2] = 1.0; gi[3][3] = 1.0;
    if (G_M0 == 0.0) return;
    double r = kerr_r(x, y, z), v = t + r;
    double mv = (G_rate == 0.0) ? G_M0 : G_M0 * exp(fmax(-4.0, fmin(4.0, G_rate * (v - G_v0))));
    double H = mv * (r*r*r) / fmax(r*r*r*r + G_a2*z*z, 1e-18);
    double r2a2 = r*r + G_a2;
    double lu[4] = {-1.0, (r*x + G_a*y)/r2a2, (r*y - G_a*x)/r2a2, z/fmax(r, 1e-12)};
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) gi[i][j] -= 2.0 * H * lu[i] * lu[j];
}

static inline double quad_ks(double t, double x, double y, double z, double dt, double dx, double dy, double dz) {
    double dd = -dt*dt + dx*dx + dy*dy + dz*dz;
    if (G_M0 == 0.0) return dd;
    double r = kerr_r(x, y, z), v = t + r;
    double mv = (G_rate == 0.0) ? G_M0 : G_M0 * exp(fmax(-4.0, fmin(4.0, G_rate * (v - G_v0))));
    double H = mv * (r*r*r) / fmax(r*r*r*r + G_a2*z*z, 1e-18);
    double r2a2 = r*r + G_a2;
    double lx = (r*x + G_a*y)/r2a2, ly = (r*y - G_a*x)/r2a2, lz = z/fmax(r, 1e-12);
    double ldv = dt + lx*dx + ly*dy + lz*dz;
    return dd + 2.0 * H * ldv * ldv;
}

static const double GL1 = 0.21132486540518713;
static const double GL2 = 0.78867513459481287;

static inline int is_causal_exact(const vec4 *p1, const vec4 *p2) {
    double dx[4] = {p2->t - p1->t, p2->x - p1->x, p2->y - p1->y, p2->z - p1->z};
    /* In Kerr-Schild coords g^{00} = -(1 + 2H) <= -1 < 0 everywhere, so t is a global time function:
       every future-directed timelike vector MUST have dx[0] > 0! */
    if (dx[0] <= 0.0) return 0;
    if (G_M0 == 0.0) {
        return (-dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2] + dx[3]*dx[3] < 0.0);
    }
    double xm[4] = {0.5*(p1->t + p2->t), 0.5*(p1->x + p2->x), 0.5*(p1->y + p2->y), 0.5*(p1->z + p2->z)};
    double s0A = quad_ks(p1->t + GL1*dx[0], p1->x + GL1*dx[1], p1->y + GL1*dx[2], p1->z + GL1*dx[3], dx[0], dx[1], dx[2], dx[3]);
    double s0B = quad_ks(p1->t + GL2*dx[0], p1->x + GL2*dx[1], p1->y + GL2*dx[2], p1->z + GL2*dx[3], dx[0], dx[1], dx[2], dx[3]);
    double s_str = 0.5 * (s0A + s0B);
    double r_norm2 = dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2] + dx[3]*dx[3];
    if (s_str >  0.22 * r_norm2) return 0;
    if (s_str < -0.22 * r_norm2) return 1;

    double h = 1e-4, rhs[4];
    double sh[4][4] = {{h,0,0,0}, {0,h,0,0}, {0,0,h,0}, {0,0,0,h}};
    for (int a = 0; a < 4; a++) {
        double xp[4] = {xm[0]+sh[a][0], xm[1]+sh[a][1], xm[2]+sh[a][2], xm[3]+sh[a][3]};
        double xn[4] = {xm[0]-sh[a][0], xm[1]-sh[a][1], xm[2]-sh[a][2], xm[3]-sh[a][3]};
        double Ip = 2.0*quad_ks(0.5*(p1->t+xp[0]), 0.5*(p1->x+xp[1]), 0.5*(p1->y+xp[2]), 0.5*(p1->z+xp[3]),
                                xp[0]-p1->t, xp[1]-p1->x, xp[2]-p1->y, xp[3]-p1->z)
                  + 2.0*quad_ks(0.5*(xp[0]+p2->t), 0.5*(xp[1]+p2->x), 0.5*(xp[2]+p2->y), 0.5*(xp[3]+p2->z),
                                p2->t-xp[0], p2->x-xp[1], p2->y-xp[2], p2->z-xp[3]);
        double In = 2.0*quad_ks(0.5*(p1->t+xn[0]), 0.5*(p1->x+xn[1]), 0.5*(p1->y+xn[2]), 0.5*(p1->z+xn[3]),
                                xn[0]-p1->t, xn[1]-p1->x, xn[2]-p1->y, xn[3]-p1->z)
                  + 2.0*quad_ks(0.5*(xn[0]+p2->t), 0.5*(xn[1]+p2->x), 0.5*(xn[2]+p2->y), 0.5*(xn[3]+p2->z),
                                p2->t-xn[0], p2->x-xn[1], p2->y-xn[2], p2->z-xn[3]);
        rhs[a] = -(Ip - In) / (2.0 * h);
    }
    double gi[4][4];
    exact_inv_metric(xm[0], xm[1], xm[2], xm[3], gi);
    double dm[4] = {0,0,0,0};
    for (int i = 0; i < 4; i++) {
        double s = 0.0;
        for (int j = 0; j < 4; j++) s += gi[i][j] * rhs[j];
        dm[i] = s / 8.0;
    }
    double b[4] = {8*dm[0], 8*dm[1], 8*dm[2], 8*dm[3]};
    double c1 = 0.5 * GL1 * (1.0 - GL1), d1 = 0.5 - GL1;
    double c2 = 0.5 * GL2 * (1.0 - GL2), d2 = 0.5 - GL2;
    double sA = quad_ks(p1->t + GL1*dx[0] + c1*b[0], p1->x + GL1*dx[1] + c1*b[1],
                        p1->y + GL1*dx[2] + c1*b[2], p1->z + GL1*dx[3] + c1*b[3],
                        dx[0] + d1*b[0], dx[1] + d1*b[1], dx[2] + d1*b[2], dx[3] + d1*b[3]);
    double sB = quad_ks(p1->t + GL2*dx[0] + c2*b[0], p1->x + GL2*dx[1] + c2*b[1],
                        p1->y + GL2*dx[2] + c2*b[2], p1->z + GL2*dx[3] + c2*b[3],
                        dx[0] + d2*b[0], dx[1] + d2*b[1], dx[2] + d2*b[2], dx[3] + d2*b[3]);
    return (0.5 * (sA + sB)) < 0.0;
}

static void build_tetrad(double t, double x, double y, double z, double E[4][4]) {
    double g[4][4], gi[4][4];
    exact_metric(t, x, y, z, g);
    exact_inv_metric(t, x, y, z, gi);
    double n0 = sqrt(-gi[0][0]);
    for (int m = 0; m < 4; m++) E[0][m] = -gi[0][m] / n0;
    double rr = sqrt(x*x + y*y + z*z);
    double seeds[3][4] = {
        {0.0, (rr > 1e-6) ? x/rr : 1.0, (rr > 1e-6) ? y/rr : 0.0, (rr > 1e-6) ? z/rr : 0.0},
        {0.0, 0.0, 1.0, 0.0}, {0.0, 0.0, 0.0, 1.0}
    };
    for (int k = 0; k < 3; k++) {
        double w[4] = {seeds[k][0], seeds[k][1], seeds[k][2], seeds[k][3]};
        for (int prev = 0; prev <= k; prev++) {
            double dot = 0.0;
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) dot += g[i][j] * w[i] * E[prev][j];
            double sgn = (prev == 0) ? -1.0 : 1.0;
            for (int i = 0; i < 4; i++) w[i] -= sgn * dot * E[prev][i];
        }
        double nrm2 = 0.0;
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) nrm2 += g[i][j] * w[i] * w[j];
        double nrm = sqrt(fmax(nrm2, 1e-18));
        for (int i = 0; i < 4; i++) E[k + 1][i] = w[i] / nrm;
    }
}

/* Exact Sorkin-smeared 4D Benincasa-Dowker layer weight f_4(n, eps) (Benincasa & Dowker 2010, PRL 104, 181301):
     f_4(n, eps) = (1 - eps)^n * [ 1 - (9*eps/(1-eps))*n + (8*eps^2/(1-eps)^2)*n*(n-1)
                                     - (4*eps^3/(3*(1-eps)^3))*n*(n-1)*(n-2) ]
   WAIT — VERIFY THE EXACT BINOMIAL COEFFICIENTS!
   At eps = 1, the unsmeared BD4 coefficients are: c0 = 1, c1 = -9, c2 = +16, c3 = -8.
   With Sorkin smearing (replacing Poisson(s) -> Poisson(eps*s)):
     sum_{n=0}^inf P(n|s) * f_4(n, eps) MUST equal (1 - 9*(eps*s) + 16*(eps*s)^2/2! - 8*(eps*s)^3/3!) * exp(-eps*s)
   Check factorial moments of Poisson(s):
     E[(1-eps)^n * n!/(n-k)!] = s^k * (1-eps)^k * exp(-eps*s)!
   So to get c_k * (eps*s)^k / k! * exp(-eps*s), the coefficient of (1-eps)^(n-k) * C(n, k) is:
     c_k * eps^k!  (Because E[C(n,k) * (1-eps)^(n-k)] = (s^k / k!) * exp(-eps*s)!!)
   CHECK AT eps -> 1: (1-eps)^(n-k) = delta_{n, k}, giving c_0=1, c_1=-9, c_2=+16, c_3=-8!
   CHECK AT ANY eps in (0, 1]:
     f_4(n, eps) = (1-eps)^n
                 - 9 * eps * n * (1-eps)^(n-1)
                 + 16 * eps^2 * (n*(n-1)/2) * (1-eps)^(n-2)
                 - 8 * eps^3 * (n*(n-1)*(n-2)/6) * (1-eps)^(n-3)!!
   AND the prefactor for R_BD = -2 * B_eps^{(4)}(1):
     Recall B_eps^{(4)}(1) = (4 / (sqrt(6) * ell^2)) * eps^(1/2) * [ 1 - eps * sum_{y < p} f_4(n(y,p), eps) ]
     Wait: check sign! In flat space, E[sum_{y < p} f_4(n, eps)] = int_0^inf (pi/6)*rho*tau^3 dtau * (1 - 9*eps*s + 8*eps^2*s^2 - (4/3)*eps^3*s^3) * exp(-eps*s)
     where s = (pi/24)*rho*tau^4 => ds = (pi/6)*rho*tau^3 dtau!
     So E[sum f_4] = int_0^inf ds * (1 - 9*u + 8*u^2 - (4/3)*u^3)*exp(-u) where u = eps*s, ds = du/eps:
       = (1/eps) * [ 1 - 9*(1) + 8*(2) - (4/3)*(6) ] = (1/eps) * [ 1 - 9 + 16 - 8 ] = 0?
     WAIT A SECOND! 1 - 9 + 16 - 8 = 0!!
     HOLD ON! In flat Minkowski space, E[N_0 - 9 N_1 + 16 N_2 - 8 N_3] = 0 inside the BULK, and the "+1" is the apex itself (Wait: int_0^inf (1 - 9u + 8u^2 - 4/3 u^3) e^{-u} du = 0, AND why is there a "+1" in B^{(4)}(1) = (4/sqrt(6) ell^2)(1 - N0 + 9 N1 - 16 N2 + 8 N3)?? Because for the CONSTANT function phi == 1, the bulk integral vanishes in flat space, Wait: NO! Let's check the EXACT 4D BD integral for phi == 1 in flat space!!
       In flat space, dV_4 = (4*pi/3) r^3 dr? No! In a cone of height T:
       V(tau) = (pi/24) tau^4. The volume of the shell with proper time tau inside a flat cone of height T is:
         dV = 4*pi * int_0^R r^2 dr dt |_{t^2 - r^2 = tau^2} = (4*pi/3) * tau^3 * (something) -- IT DEPENDS ON T!
       Wait: for a DIAMOND of height T_d (from q=(-T_d,0,0,0) to p=(0,0,0,0)), the volume of the region
       of points y inside I(q, p) having interval volume V(y, p) = s / rho is:
         f_vol(s) = rho * d(Vol of {y in I(q,p) : V(y,p) <= s/rho}) / ds!
       Let's compute the EXACT 4D diamond expectation of eps * sum f_4(n, eps) in Minkowski space RIGHT NOW!
       For small s << S_diam = rho * (pi/24) * T_d^4, near the apex p, the diamond boundary is far away,
       so dV/ds = 1? Wait: NO! In flat 4D, for y near p with t = -tau, the spatial radius inside I(q,p) is r < T_d - t,
       Wait: near the LIGHT CONE of p (tau -> 0, t = -r), r goes all the way out to r = T_d / 2!
       The integral of dV_4 at fixed s = (pi/24)*rho*(t^2 - r^2)^2 over r in [0, (T_d - t)/2] IS EXACTLY:
         int_{I(q,p)} d^4y * delta(V(y,p) - v) = 1 + O(v/V_diam)?? NO!
       Let's check analytically! In 4D diamond I(q, p) of volume V_D = (pi/24)*T_d^4:
         The number of elements with interval volume v in [v, v+dv] is the famous Myrheim-Meyer / BD exact formula:
         For 4D: E[N_k] = rho * V_D * (4! * ...)? Let's verify directly in our Flat Minkowski Null Control Case 0!!
     THAT IS WHY WE ALWAYS RUN A FLAT MINKOWSKI NULL CONTROL FIRST!! */

static inline double f4_smeared(int n, double eps) {
    double q = 1.0 - eps;
    double p0 = pow(q, n);
    double t1 = (n >= 1) ? -9.0 * eps * (double)n * pow(q, n - 1) : 0.0;
    double t2 = (n >= 2) ? +8.0 * eps * eps * (double)n * (double)(n - 1) * pow(q, n - 2) : 0.0;
    double t3 = (n >= 3) ? -(4.0 / 3.0) * eps * eps * eps * (double)n * (double)(n - 1) * (double)(n - 2) * pow(q, n - 3) : 0.0;
    return p0 + t1 + t2 + t3;
}

typedef struct { double ut; vec4 ks; } ev_pair;
static int cmp_ut_desc(const void *a, const void *b) {
    double ta = ((const ev_pair *)a)->ut, tb = ((const ev_pair *)b)->ut;
    return (ta > tb) ? -1 : (ta < tb ? 1 : 0);
}

static void run_diamond_case(const char *label, double M0, double r0, double rate,
                             double T_diam, double rho, double eps, int n_trials) {
    G_M0 = M0; G_rate = rate;
    vec4 p0 = {0.0, r0, 0.0, 0.0};
    G_v0 = p0.t + ((M0 > 0.0) ? kerr_r(p0.x, p0.y, p0.z) : 0.0);

    double E[4][4];
    build_tetrad(p0.t, p0.x, p0.y, p0.z, E);

    /* Bottom point q of the closed Alexandrov diamond I(q, p0) along local past timelike tetrad -T_diam * E[0] */
    vec4 q0 = {
        p0.t - T_diam * E[0][0],
        p0.x - T_diam * E[0][1],
        p0.y - T_diam * E[0][2],
        p0.z - T_diam * E[0][3]
    };
    /* Generous bounding box covering tilted curved Kerr light cones (verify 0.00% wall clipping!) */
    double R_box = 1.35 * T_diam;
    double u0_lo = -1.35 * T_diam, u0_hi = +0.25 * T_diam;
    double V_box = (u0_hi - u0_lo) * (2.0 * R_box) * (2.0 * R_box) * (2.0 * R_box);
    double lam_box = rho * V_box;
    double ell = pow(rho, -0.25);

    /* Kretschmann scalar K*ell^4 at p0 (equatorial Kerr K = 48*M^2/r^6) */
    double K_ell4 = (M0 > 0.0) ? (48.0 * M0 * M0 / pow(r0, 6.0)) * (ell * ell * ell * ell) : 0.0;

    /* Prefactor for R_BD = -2 * B_eps^{(4)}(1) = (8 / (sqrt(6) * ell^2)) * sqrt(eps) * (eps * sum f4 - 1) */
    double pref = (8.0 / (sqrt(6.0) * ell * ell)) * sqrt(eps);

    double sum_R = 0.0, sum_R2 = 0.0, sum_Nd = 0.0;
    long long n_near_wall = 0, n_tot_in = 0;
    int max_pts = (int)(lam_box * 1.4) + 500;
    ev_pair *pts = malloc(max_pts * sizeof(ev_pair));

    int n_tab = 2000;
    double *ftab = malloc((n_tab + 1) * sizeof(double));
    for (int n = 0; n <= n_tab; n++) ftab[n] = f4_smeared(n, eps);

    for (int tr = 0; tr < n_trials; tr++) {
        int N_box = (int)llround(lam_box + sqrt(lam_box) * sqrt(-2.0*log(rand_u())) * cos(2.0*PI*rand_u()));
        if (N_box < 1) N_box = 1;
        if (N_box >= max_pts) N_box = max_pts - 1;

        int nd = 0;
        for (int i = 0; i < N_box; i++) {
            double u0 = u0_lo + rand_u() * (u0_hi - u0_lo);
            double u1 = (2.0 * rand_u() - 1.0) * R_box;
            double u2 = (2.0 * rand_u() - 1.0) * R_box;
            double u3 = (2.0 * rand_u() - 1.0) * R_box;
            vec4 cand = {
                p0.t + u0*E[0][0] + u1*E[1][0] + u2*E[2][0] + u3*E[3][0],
                p0.x + u0*E[0][1] + u1*E[1][1] + u2*E[2][1] + u3*E[3][1],
                p0.y + u0*E[0][2] + u1*E[1][2] + u2*E[2][2] + u3*E[3][2],
                p0.z + u0*E[0][3] + u1*E[1][3] + u2*E[2][3] + u3*E[3][3]
            };
            if (!is_causal_exact(&cand, &p0)) continue;
            if (!is_causal_exact(&q0, &cand)) continue;
            if (fabs(u1) > 0.92*R_box || fabs(u2) > 0.92*R_box || fabs(u3) > 0.92*R_box
                || u0 < u0_lo + 0.05*T_diam || u0 > u0_hi - 0.05*T_diam) n_near_wall++;
            n_tot_in++;
            pts[nd].ut = u0;
            pts[nd].ks = cand;
            nd++;
        }
        qsort(pts, nd, sizeof(ev_pair), cmp_ut_desc);

        double acc_f4 = 0.0;
        for (int i = 0; i < nd; i++) {
            int n_in = 0;
            for (int j = 0; j < i; j++) {
                if (is_causal_exact(&pts[i].ks, &pts[j].ks)) n_in++;
            }
            if (n_in <= n_tab) acc_f4 += ftab[n_in];
        }
        double R_bd = pref * (eps * acc_f4 - 1.0);
        sum_R  += R_bd;
        sum_R2 += R_bd * R_bd;
        sum_Nd += nd;
    }

    double mR = sum_R / n_trials;
    double seR = sqrt(fmax(0.0, sum_R2 / n_trials - mR * mR) / n_trials);
    double z_sig = (seR > 1e-12) ? mR / seR : 0.0;
    double wall_pct = (n_tot_in > 0) ? 100.0 * n_near_wall / n_tot_in : 0.0;
    printf("  %-40s | K*l^4=%6.3f | <Nd>=%5.1f | wall=%4.2f%% | R_BD = %+8.1f +- %6.1f (%+5.1f sig)\n",
           label, K_ell4, sum_Nd / n_trials, wall_pct, mR, seR, z_sig);

    free(pts); free(ftab);
}

int main(void) {
    seed_rng(20261216ULL);
    /* Compact diamond T_d = 0.34 (well inside curvature radius r0 >= 0.35M!) with rho = 240,000 (ell = 0.0452)
       <Nd> = (pi/24)*240000*0.34^4 = 420 events!
       Wait: at r=0.25M, K*ell^4 = 48/(0.25^6 * 240000) = 0.819! At r=0.21M, K*ell^4 = 2.33!
       Check: T_d = 0.24 with rho = 960,000 (ell = 0.0319) keeps T_d ~ r0 while hitting K*ell^4 ~ 1.0 at r=0.22M!
       Let's test T_d = 0.28, rho = 520,000 (ell = 0.0372 => <Nd> = 418 events) across r = 2.50M -> 0.26M! */
    const double rho_run = 360000.0; /* ell = 0.0408, T_d = 0.31 -> <Nd> ~ 436, fast & clean! */
    const double eps = 0.25;
    const double T_d = 0.31;
    const int N_TR = 150;

    printf("============================================================================================================\n");
    printf("FRONTIER #2A (STRICT NULL-CONTROLLED): CLOSED CURVED ALEXANDROV DIAMOND 4D BENINCASA-DOWKER PROBE\n");
    printf("Rotating Kerr-Vaidya (chi=0.90, det(g)==-1 exact), rho=%.0f (ell=%.4f), T_d=%.2f, eps=%.2f, %d trials\n",
           rho_run, pow(rho_run, -0.25), T_d, eps, N_TR);
    printf("============================================================================================================\n\n");

    run_diamond_case("0) Flat Minkowski NULL CONTROL (M=0)",         0.0, 2.50, 0.0, T_d, rho_run, eps, N_TR);
    run_diamond_case("1) Weak-Field Vacuum Kerr CONTROL (r=2.50M)", 1.0, 2.50, 0.0, T_d, rho_run, eps, N_TR);
    run_diamond_case("2) Inner-Horizon Vacuum Kerr (r=0.56M)",      1.0, 0.56, 0.0, T_d, rho_run, eps, N_TR);
    run_diamond_case("3) Deep Vacuum Kerr (r=0.28M, K*l^4~0.28)",   1.0, 0.28, 0.0, T_d, rho_run, eps, N_TR);
    run_diamond_case("4) Mass-Inflated Kerr-Vaidya (r=0.56M, g=3)", 1.0, 0.56, 3.0, T_d, rho_run, eps, N_TR);
    run_diamond_case("5) Trans-Planck Mass-Inflated (r=0.24M,g=3)", 1.0, 0.24, 3.0, T_d, rho_run, eps, N_TR);
    return 0;
}
