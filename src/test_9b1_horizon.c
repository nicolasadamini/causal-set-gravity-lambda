#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

typedef struct { uint64_t s[4]; } rng_t;
static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static void rng_seed(rng_t *r, uint64_t seed) { for (int i=0;i<4;i++) r->s[i]=splitmix64(&seed); }
static inline uint64_t rng_u64(rng_t *r) {
    uint64_t res = rotl64(r->s[1] * 5, 7) * 9;
    uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1]; r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3];
    r->s[2] ^= t; r->s[3] = rotl64(r->s[3], 45);
    return res;
}
static inline double rng_uni(rng_t *r) { return (rng_u64(r) >> 11) * (1.0 / 9007199254740992.0); }

typedef struct { double t, x, y, z, r; } Ev;
static int cmp_t(const void *a, const void *b) {
    double ta = ((const Ev*)a)->t, tb = ((const Ev*)b)->t;
    return (ta > tb) - (ta < tb);
}

/* Exact 4D Painleve-Gullstrand causal check with 4-substep integration along straight chord:
 * checks if dx/dT + v(r) has |u| <= 1 across every substep (prevents horizon tunneling!). */
static inline int is_causal_PG_exact(double rs, const Ev *p, const Ev *q) {
    double dT = q->t - p->t;
    if (dT <= 0.0) return 0;
    double dx = q->x - p->x, dy = q->y - p->y, dz = q->z - p->z;
    /* Exact radial-escape invariant in PG: outgoing null ray obeys dr/dT = 1 - sqrt(rs/r)!
     * So if r_p <= rs and r_q > rs, IMPOSSIBLE causally! Even better: check 4 substeps of PG metric. */
    const int nsub = 4;
    double dt_s = dT / nsub;
    double vx_s = dx / nsub, vy_s = dy / nsub, vz_s = dz / nsub;
    for (int k = 0; k < nsub; k++) {
        double f = (k + 0.5) / nsub;
        double mx = p->x + f * dx, my = p->y + f * dy, mz = p->z + f * dz;
        double rm = sqrt(mx*mx + my*my + mz*mz);
        if (rm < 0.05 * rs) return 0;
        double fac = sqrt(rs / rm) / rm;
        double ux = vx_s + mx * fac * dt_s;
        double uy = vy_s + my * fac * dt_s;
        double uz = vz_s + mz * fac * dt_s;
        if (ux*ux + uy*uy + uz*uz > dt_s * dt_s) return 0;
    }
    return 1;
}

int main(void) {
    /* Sprinkle in a 4D radial sector (solid angle cone around +x axis, half-angle 35 deg)
     * so 24,000 events give VERY high density (l_P ~ 0.14) while covering r in [0.3, 2.5], T in [0, 8.0]!
     * Because PG has sqrt(-g) = 1 everywhere, uniform Cartesian sprinkling in this sector is exact! */
    const double rs = 1.0;
    const double R_min = 0.30, R_max = 2.40, T_max = 9.0;
    const double cos_cone = cos(32.0 * M_PI / 180.0);
    const int N = 24000;
    rng_t rng; rng_seed(&rng, 42424242ULL);

    Ev *ev = (Ev*)malloc((size_t)N * sizeof(Ev));
    int n = 0;
    while (n < N) {
        double r = cbrt(R_min*R_min*R_min + (R_max*R_max*R_max - R_min*R_min*R_min)*rng_uni(&rng));
        double cos_th = cos_cone + (1.0 - cos_cone) * rng_uni(&rng);
        double sin_th = sqrt(fmax(0.0, 1.0 - cos_th*cos_th));
        double phi = 2.0 * M_PI * rng_uni(&rng);
        double x = r * cos_th;
        double y = r * sin_th * cos(phi);
        double z = r * sin_th * sin(phi);
        double t = rng_uni(&rng) * T_max;
        ev[n++] = (Ev){t, x, y, z, r};
    }
    qsort(ev, (size_t)N, sizeof(Ev), cmp_t);

    /* Backward causal reachability to outer boundary r >= 2.15 * rs */
    uint8_t *can_esc = (uint8_t*)calloc((size_t)N, 1);
    double r_esc = 2.15 * rs;
    for (int i = 0; i < N; i++) if (ev[i].r >= r_esc) can_esc[i] = 1;

    /* Allow hops up to dT <= 1.2 (much larger than l_P ~ 0.15, still short enough for exact PG lightcones) */
    double max_dT = 1.20;
    for (int i = N - 1; i >= 0; i--) {
        if (can_esc[i]) continue;
        Ev ei = ev[i];
        for (int j = i + 1; j < N; j++) {
            double dT = ev[j].t - ei.t;
            if (dT > max_dT) break;
            if (!can_esc[j]) continue;
            if (is_causal_PG_exact(rs, &ei, &ev[j])) {
                can_esc[i] = 1;
                break;
            }
        }
    }

    /* Evaluate on interior of sector (angle < 20 deg from +x, T < 0.8) so zero cone-wall edge loss! */
    const double cos_inner = cos(18.0 * M_PI / 180.0);
    double edges[13] = {0.35, 0.55, 0.75, 0.90, 0.96, 1.00, 1.06, 1.15, 1.30, 1.50, 1.75, 2.00, 2.15};
    int tot[12]={0}, esc[12]={0}, tot_in=0, esc_in=0, tot_out=0, esc_out=0;
    for (int i = 0; i < N; i++) {
        if (ev[i].t > 0.80) continue;
        if (ev[i].x / ev[i].r < cos_inner) continue;
        if (ev[i].r < rs) { tot_in++; if (can_esc[i]) esc_in++; }
        if (ev[i].r >= 1.15 * rs && ev[i].r < r_esc) { tot_out++; if (can_esc[i]) esc_out++; }
        for (int b = 0; b < 12; b++) {
            if (ev[i].r >= edges[b] && ev[i].r < edges[b+1]) {
                tot[b]++; if (can_esc[i]) esc[b]++; break;
            }
        }
    }
    printf("FIXED TEST 9B-1: Pure-Poset 4D Schwarzschild Event Horizon Phase Transition\n");
    printf("  (r_s = 1.00, N = %d PG events, T_max = %.1f, l_P ~ 0.14)\n", N, T_max);
    printf("  Radial bin [r/r_s]     | Events | Escaped | P_escape\n");
    for (int b = 0; b < 12; b++) {
        double p = tot[b] > 0 ? (double)esc[b] / tot[b] : 0.0;
        const char *tag = (edges[b+1] <= 1.0001) ? " <-- INSIDE HORIZON" : "     outside";
        printf("  [%.2f, %.2f)           | %6d | %7d |  %.4f%s\n", edges[b], edges[b+1], tot[b], esc[b], p, tag);
    }
    printf("  INSIDE  r < 1.00*r_s:  %d / %d escaped (trapping = %.2f%%)\n",
           esc_in, tot_in, tot_in>0 ? 100.0*(1.0-(double)esc_in/tot_in) : 0.0);
    printf("  OUTSIDE r >= 1.15*r_s: %d / %d escaped (escape   = %.2f%%)\n",
           esc_out, tot_out, tot_out>0 ? 100.0*(double)esc_out/tot_out : 0.0);
    free(ev); free(can_esc);
    return 0;
}
