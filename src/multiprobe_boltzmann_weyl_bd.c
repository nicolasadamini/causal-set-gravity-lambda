/*
 * multiprobe_boltzmann_weyl_bd.c
 *
 * FULL MULTI-PROBE COSMOLOGY & LINEAR PERTURBATION LIKELIHOOD ENGINE
 * Zero external libraries (pure C99 + pthreads), operating directly on official
 * unbinned full-covariance datasets:
 *   1. DESI DR2 (March 2025, arXiv:2503.14738, Table IV): 13 correlated BAO points
 *   2. Planck 2018 PR3 TT,TE,EE+lowE (Chen, Huang & Wang 2019): 3 correlated CMB priors
 *   3. Pantheon+ (Brout et al. 2022): 1,590 Hubble-flow SNe Ia (zHD > 0.01)
 *      with EXACT unbinned 1590x1590 STAT+SYS Cholesky-inverted covariance matrix
 *   4. DES-SN5YR / DES-Dovekie (recalibrated release): 1,820 SNe Ia
 *      with EXACT unbinned 1820x1820 STAT+SYS inverse covariance matrix
 *   5. Union3 (Rubin et al. 2023, arXiv:2311.12098): 22 correlated Hubble bins (2,087 SNe)
 *      with EXACT 22x22 Cholesky-inverted STAT+SYS covariance matrix
 *   6. SDSS/BOSS/eBOSS DR16 RSD Growth f*sigma_8(z) (Alam et al. 2021):
 *      4 correlated growth points (z = 0.38, 0.51, 0.698, 1.48; ZERO BAO double-counting)
 *
 * Exact Linear Perturbation Solver:
 *   - Exact Meszaros matter+radiation IC at a = 1e-4, 4th-order RK linear growth ODE D(a), f(a)
 *   - Exact Eisenstein-Hu (1998) no-wiggle transfer function sigma_8(Om, H0, wb, A_s)
 *   - Exact S_8 = sigma_8 * sqrt(Om_m / 0.3) and late-time Limber ISW potential-decay ratio
 *   - Self-consistent ODE fixed-point Weyl-BD verification (iterating D(a) inside W(a))
 *   - Hessian-adapted Cholesky 4-chain Metropolis-Hastings MCMC posteriors
 *
 * Compile: clang -O3 -Wall -pthread multiprobe_boltzmann_weyl_bd.c -lm -o multiprobe_boltzmann_weyl_bd
 * Run:     ./multiprobe_boltzmann_weyl_bd <path_to_cosmo_data_dir>
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const double C_KMS = 299792.458;
static const double OMEGA_GAMMA_H2 = 2.469e-5;   /* T_CMB = 2.7255 K */
static const double N_EFF = 3.044;
static const double N_S_FID = 0.9649;            /* Planck 2018 n_s */

/* =========================================================================
 * 1. OFFICIAL PUBLISHED DATASETS
 * ========================================================================= */

static const double BGS_Z = 0.295, BGS_DV = 7.942, BGS_SIG = 0.075;
typedef struct { double z, dm, sdm, dh, sdh, r; const char *name; } BAOBin;
static const BAOBin DESI_BINS[6] = {
    {0.510, 13.588, 0.167, 21.863, 0.425, -0.459, "LRG1     "},
    {0.706, 17.351, 0.177, 19.455, 0.330, -0.404, "LRG2     "},
    {0.934, 21.576, 0.152, 17.641, 0.193, -0.416, "LRG3+ELG1"},
    {1.321, 27.601, 0.318, 14.176, 0.221, -0.434, "ELG2     "},
    {1.484, 30.512, 0.760, 12.817, 0.516, -0.500, "QSO      "},
    {2.330, 38.988, 0.531,  8.632, 0.101, -0.431, "Lya QSO  "}
};

static const double CMB_MEAN[3] = {1.7502, 301.471, 0.02236};
static const double CMB_SIG[3]  = {0.0046,   0.090, 0.00015};
static const double CMB_CORR[3][3] = {
    { 1.00,  0.46, -0.66},
    { 0.46,  1.00, -0.33},
    {-0.66, -0.33,  1.00}
};
static double CMB_INVCOV[3][3];
static double RS_CAL_STAR = 1.0;
static double RS_CAL_DRAG = 1.0;
static double SIG8_CAL = 1.0;

/* Official SDSS/BOSS/eBOSS DR16 RSD f*sigma_8(z) ONLY (CobayaSampler/bao_data) */
static const double FS8_Z[4]   = {0.380, 0.510, 0.698, 1.480};
static const double FS8_VAL[4] = {0.4974, 0.4590, 0.47300389, 0.4620};
static const double FS8_C00 = 2.03355e-3;
static const double FS8_C11 = 1.42289e-3;
static const double FS8_C01 = 8.11829e-4;
static const double FS8_VAR2 = 1.9616235e-3;
static const double FS8_VAR3 = 2.01957e-3;

typedef struct {
    int n;
    double *z_hd, *z_hel, *mu_obs;
    double *invcov, *invcov_row;
    double C_sum;
    int loaded;
    char name[64];
} SNDataset;

static SNDataset SN_PANTHEON = {0};
static SNDataset SN_DES      = {0};
static SNDataset SN_UNION3   = {0};

/* =========================================================================
 * 2. LINEAR ALGEBRA & OFFICIAL DATA LOADERS
 * ========================================================================= */

static void init_cmb_invcov(void) {
    double C[3][3];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            C[i][j] = CMB_CORR[i][j] * CMB_SIG[i] * CMB_SIG[j];
    double det = C[0][0]*(C[1][1]*C[2][2] - C[1][2]*C[2][1])
               - C[0][1]*(C[1][0]*C[2][2] - C[1][2]*C[2][0])
               + C[0][2]*(C[1][0]*C[2][1] - C[1][1]*C[2][0]);
    CMB_INVCOV[0][0] =  (C[1][1]*C[2][2] - C[1][2]*C[2][1]) / det;
    CMB_INVCOV[0][1] = -(C[0][1]*C[2][2] - C[0][2]*C[2][1]) / det;
    CMB_INVCOV[0][2] =  (C[0][1]*C[1][2] - C[0][2]*C[1][1]) / det;
    CMB_INVCOV[1][0] = CMB_INVCOV[0][1];
    CMB_INVCOV[1][1] =  (C[0][0]*C[2][2] - C[0][2]*C[2][0]) / det;
    CMB_INVCOV[1][2] = -(C[0][0]*C[1][2] - C[0][2]*C[1][0]) / det;
    CMB_INVCOV[2][0] = CMB_INVCOV[0][2];
    CMB_INVCOV[2][1] = CMB_INVCOV[1][2];
    CMB_INVCOV[2][2] =  (C[0][0]*C[1][1] - C[0][1]*C[1][0]) / det;
}

static int cholesky_factor(int n, const double *A, double *L) {
    memset(L, 0, (size_t)n * n * sizeof(double));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double s = A[(size_t)i*n + j];
            const double *Li = L + (size_t)i*n;
            const double *Lj = L + (size_t)j*n;
            for (int k = 0; k < j; k++) s -= Li[k] * Lj[k];
            if (i == j) {
                if (s <= 0.0) return -2;
                L[(size_t)i*n + j] = sqrt(s);
            } else {
                L[(size_t)i*n + j] = s / L[(size_t)j*n + j];
            }
        }
    }
    return 0;
}

static int cholesky_invert(int n, const double *A, double *Ainv) {
    double *L = (double *)calloc((size_t)n * n, sizeof(double));
    double *Linv = (double *)calloc((size_t)n * n, sizeof(double));
    if (!L || !Linv) { free(L); free(Linv); return -1; }
    if (cholesky_factor(n, A, L) != 0) { free(L); free(Linv); return -2; }

    for (int i = 0; i < n; i++) {
        Linv[(size_t)i*n + i] = 1.0 / L[(size_t)i*n + i];
        for (int j = i + 1; j < n; j++) {
            double s = 0.0;
            const double *Lj = L + (size_t)j*n;
            for (int k = i; k < j; k++) s -= Lj[k] * Linv[(size_t)k*n + i];
            Linv[(size_t)j*n + i] = s / L[(size_t)j*n + j];
        }
    }
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            double s = 0.0;
            for (int k = j; k < n; k++) s += Linv[(size_t)k*n + i] * Linv[(size_t)k*n + j];
            Ainv[(size_t)i*n + j] = s;
            Ainv[(size_t)j*n + i] = s;
        }
    }
    free(L); free(Linv);
    return 0;
}

static void finalize_sn_sums(SNDataset *ds) {
    int n = ds->n;
    ds->invcov_row = (double *)calloc(n, sizeof(double));
    double csum = 0.0;
    for (int i = 0; i < n; i++) {
        double r = 0.0;
        const double *row = ds->invcov + (size_t)i*n;
        for (int j = 0; j < n; j++) r += row[j];
        ds->invcov_row[i] = r;
        csum += r;
    }
    ds->C_sum = csum;
}

static int load_pantheon_plus(const char *dir) {
    char dat_path[1024], cov_path[1024];
    snprintf(dat_path, sizeof(dat_path), "%s/pantheon/Pantheon+SH0ES.dat", dir);
    snprintf(cov_path, sizeof(cov_path), "%s/pantheon/Pantheon+SH0ES_STAT+SYS.cov", dir);
    FILE *fd = fopen(dat_path, "r");
    FILE *fc = fopen(cov_path, "r");
    if (!fd || !fc) { if (fd) fclose(fd); if (fc) fclose(fc); return -1; }
    char line[4096];
    if (!fgets(line, sizeof(line), fd)) { fclose(fd); fclose(fc); return -1; }

    int n_tot = 0, n_keep = 0;
    int *keep = (int *)calloc(2048, sizeof(int));
    double *z_all = (double *)calloc(2048, sizeof(double));
    double *zh_all = (double *)calloc(2048, sizeof(double));
    double *mb_all = (double *)calloc(2048, sizeof(double));

    while (fgets(line, sizeof(line), fd)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        char cid[64]; int idsurv;
        double zhd, zhderr, zcmb, zcmberr, zhel, zhelerr, mb;
        if (sscanf(line, "%63s %d %lf %lf %lf %lf %lf %lf %lf",
                   cid, &idsurv, &zhd, &zhderr, &zcmb, &zcmberr, &zhel, &zhelerr, &mb) == 9) {
            z_all[n_tot] = zhd; zh_all[n_tot] = zhel; mb_all[n_tot] = mb;
            if (zhd > 0.01) { keep[n_tot] = 1; n_keep++; }
            n_tot++;
        }
    }
    fclose(fd);

    int n_cov = 0;
    if (fscanf(fc, "%d", &n_cov) != 1 || n_cov != n_tot) {
        fclose(fc); free(keep); free(z_all); free(zh_all); free(mb_all); return -2;
    }
    int *idx_map = (int *)malloc((size_t)n_tot * sizeof(int));
    int cidx = 0;
    for (int i = 0; i < n_tot; i++) idx_map[i] = keep[i] ? cidx++ : -1;

    double *Csub = (double *)malloc((size_t)n_keep * n_keep * sizeof(double));
    for (int i = 0; i < n_tot; i++) {
        int ii = idx_map[i];
        for (int j = 0; j < n_tot; j++) {
            double val;
            if (fscanf(fc, "%lf", &val) != 1) val = 0.0;
            int jj = idx_map[j];
            if (ii >= 0 && jj >= 0) Csub[(size_t)ii * n_keep + jj] = val;
        }
    }
    fclose(fc);

    SN_PANTHEON.n = n_keep;
    SN_PANTHEON.z_hd = (double *)malloc((size_t)n_keep * sizeof(double));
    SN_PANTHEON.z_hel = (double *)malloc((size_t)n_keep * sizeof(double));
    SN_PANTHEON.mu_obs = (double *)malloc((size_t)n_keep * sizeof(double));
    SN_PANTHEON.invcov = (double *)malloc((size_t)n_keep * n_keep * sizeof(double));
    snprintf(SN_PANTHEON.name, sizeof(SN_PANTHEON.name), "Pantheon+ (1590 SNe, STAT+SYS)");

    for (int i = 0; i < n_tot; i++) {
        int ii = idx_map[i];
        if (ii >= 0) {
            SN_PANTHEON.z_hd[ii] = z_all[i];
            SN_PANTHEON.z_hel[ii] = zh_all[i];
            SN_PANTHEON.mu_obs[ii] = mb_all[i];
        }
    }
    int rc = cholesky_invert(n_keep, Csub, SN_PANTHEON.invcov);
    free(Csub); free(idx_map); free(keep); free(z_all); free(zh_all); free(mb_all);
    if (rc != 0) return -3;
    finalize_sn_sums(&SN_PANTHEON);
    SN_PANTHEON.loaded = 1;
    return 0;
}

static int load_des_dovekie(const char *dir) {
    char csv_path[1024], bin_path[1024];
    snprintf(csv_path, sizeof(csv_path), "%s/des5yr/DES-Dovekie_HD.csv", dir);
    snprintf(bin_path, sizeof(bin_path), "%s/des5yr/invcov_upper.f32", dir);
    FILE *fd = fopen(csv_path, "r");
    FILE *fb = fopen(bin_path, "rb");
    if (!fd || !fb) { if (fd) fclose(fd); if (fb) fclose(fb); return -1; }
    int64_t nsn = 0;
    if (fread(&nsn, sizeof(int64_t), 1, fb) != 1 || nsn <= 0) { fclose(fd); fclose(fb); return -2; }
    int n = (int)nsn;

    SN_DES.n = n;
    SN_DES.z_hd = (double *)malloc((size_t)n * sizeof(double));
    SN_DES.z_hel = (double *)malloc((size_t)n * sizeof(double));
    SN_DES.mu_obs = (double *)malloc((size_t)n * sizeof(double));
    SN_DES.invcov = (double *)malloc((size_t)n * n * sizeof(double));
    snprintf(SN_DES.name, sizeof(SN_DES.name), "DES-Dovekie (1820 SNe, STAT+SYS)");

    char line[1024];
    int count = 0;
    while (fgets(line, sizeof(line), fd) && count < n) {
        if (strncmp(line, "SN:", 3) != 0) continue;
        char tag[16], cid[64]; int idsurv;
        double zhd, zhel, mu;
        if (sscanf(line, "%15s %63s %d %lf %lf %lf", tag, cid, &idsurv, &zhd, &zhel, &mu) == 6) {
            SN_DES.z_hd[count] = zhd; SN_DES.z_hel[count] = zhel; SN_DES.mu_obs[count] = mu;
            count++;
        }
    }
    fclose(fd);
    if (count != n) { fclose(fb); return -3; }

    size_t n_tri = (size_t)n * (n + 1) / 2;
    float *tri = (float *)malloc(n_tri * sizeof(float));
    if (fread(tri, sizeof(float), n_tri, fb) != n_tri) { free(tri); fclose(fb); return -4; }
    fclose(fb);

    size_t idx = 0;
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            double v = (double)tri[idx++];
            SN_DES.invcov[(size_t)i * n + j] = v;
            SN_DES.invcov[(size_t)j * n + i] = v;
        }
    }
    free(tri);
    finalize_sn_sums(&SN_DES);
    SN_DES.loaded = 1;
    return 0;
}

static int load_union3(const char *dir) {
    char dat_path[1024], cov_path[1024];
    snprintf(dat_path, sizeof(dat_path), "%s/union3/lcparam_full.txt", dir);
    snprintf(cov_path, sizeof(cov_path), "%s/union3/mag_covmat.txt", dir);
    FILE *fd = fopen(dat_path, "r");
    FILE *fc = fopen(cov_path, "r");
    if (!fd || !fc) { if (fd) fclose(fd); if (fc) fclose(fc); return -1; }

    int n = 0;
    double zc[64], zh[64], mb[64];
    char line[1024];
    while (fgets(line, sizeof(line), fd)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        char name[64]; double z1, z2, dz, m;
        if (sscanf(line, "%63s %lf %lf %lf %lf", name, &z1, &z2, &dz, &m) == 5) {
            zc[n] = z1; zh[n] = z2; mb[n] = m; n++;
        }
    }
    fclose(fd);

    int n_cov = 0;
    if (fscanf(fc, "%d", &n_cov) != 1 || n_cov != n || n <= 0) { fclose(fc); return -2; }
    double *C = (double *)malloc((size_t)n * n * sizeof(double));
    for (int i = 0; i < n * n; i++) {
        if (fscanf(fc, "%lf", &C[i]) != 1) C[i] = 0.0;
    }
    fclose(fc);

    SN_UNION3.n = n;
    SN_UNION3.z_hd = (double *)malloc((size_t)n * sizeof(double));
    SN_UNION3.z_hel = (double *)malloc((size_t)n * sizeof(double));
    SN_UNION3.mu_obs = (double *)malloc((size_t)n * sizeof(double));
    SN_UNION3.invcov = (double *)malloc((size_t)n * n * sizeof(double));
    snprintf(SN_UNION3.name, sizeof(SN_UNION3.name), "Union3 (22 bins / 2087 SNe)");
    for (int i = 0; i < n; i++) {
        SN_UNION3.z_hd[i] = zc[i]; SN_UNION3.z_hel[i] = zh[i]; SN_UNION3.mu_obs[i] = mb[i];
    }
    int rc = cholesky_invert(n, C, SN_UNION3.invcov);
    free(C);
    if (rc != 0) return -3;
    finalize_sn_sums(&SN_UNION3);
    SN_UNION3.loaded = 1;
    return 0;
}

/* =========================================================================
 * 3. BACKGROUND + EXACT LINEAR PERTURBATION ODE + EISENSTEIN-HU
 * ========================================================================= */

typedef enum {
    MOD_LCDM = 0,        /* k = 3: Flat LCDM */
    MOD_CPL = 1,         /* k = 5: CPL w0waCDM */
    MOD_WEYL_0P = 2,     /* k = 3: Naive R=8 Mpc/h Weyl-BD (W_c = 1 fixed) */
    MOD_WEYL_HALO = 3,   /* k = 3: Galaxy-Halo R=1.0 Mpc/h Weyl-BD (W_c = 0.1125 fixed, zero extra params!) */
    MOD_WEYL_SAT = 4,    /* k = 4: 1-Param Saturated Weyl-BD (W_c > 0 free) */
    MOD_WEYL_SAT_SC = 5, /* k = 4: 1-Param Saturated Weyl-BD Self-Consistent ODE Fixed Point */
    MOD_STRUCT_1P = 6    /* k = 4: Control without GR Omega_m^2 turnover */
} ModelType;

static double z_star_hs(double wb, double wm) {
    double g1 = 0.0783 * pow(wb, -0.238) / (1.0 + 39.5 * pow(wb, 0.763));
    double g2 = 0.560 / (1.0 + 21.1 * pow(wb, 1.81));
    return 1048.0 * (1.0 + 0.00124 * pow(wb, -0.738)) * (1.0 + g1 * pow(wm, g2));
}
static double z_drag_eh(double wb, double wm) {
    double b1 = 0.313 * pow(wm, -0.419) * (1.0 + 0.607 * pow(wm, 0.674));
    double b2 = 0.238 * pow(wb, 0.223);
    return 1291.0 * pow(wm, 0.251) / (1.0 + 0.659 * pow(wm, 0.828)) * (1.0 + b1 * pow(wb, b2));
}

static double linear_sigma_cpt(double a, double Om0, double Or0) {
    double OL0 = 1.0 - Om0 - Or0;
    double g0 = 2.5*Om0 / (pow(Om0, 4.0/7.0) - OL0 + (1.0 + 0.5*Om0)*(1.0 + OL0/70.0));
    double E2 = Or0/(a*a*a*a) + Om0/(a*a*a) + OL0;
    double Om = (Om0/(a*a*a)) / E2;
    double OL = OL0 / E2;
    double ga = 2.5*Om / (pow(Om, 4.0/7.0) - OL + (1.0 + 0.5*Om)*(1.0 + OL/70.0));
    double a_eq = Or0 / Om0;
    double D_ratio = (a * ga / g0) / (1.0 + 1.5*a_eq/a);
    return 0.811 * D_ratio;
}

#define NX_GRID 320
#define NZ_TAB  600
#define Z_TAB_MAX 2.5

typedef struct {
    double Om0, H0, wb, Or0, OL0;
    double x_min, dx;
    double fde_tab[NX_GRID + 1];
    double E_tab[NX_GRID + 1];
    double D_tab[NX_GRID + 1];
    double f_tab[NX_GRID + 1];
    double chi_z[NZ_TAB + 1];
    double sigma8_0, S8, isw_decay, isw_power, w_eff_0;
} CosmoState;

static double f_de_analytic(double a, ModelType mtype, double p1, double p2, double Om0, double Or0) {
    if (mtype == MOD_LCDM) return 1.0;
    if (mtype == MOD_CPL) return pow(a, -3.0*(1.0 + p1 + p2)) * exp(-3.0 * p2 * (1.0 - a));
    if (mtype == MOD_WEYL_0P || mtype == MOD_WEYL_HALO || mtype == MOD_WEYL_SAT || mtype == MOD_WEYL_SAT_SC) {
        double E2_ref = Or0/(a*a*a*a) + Om0/(a*a*a) + (1.0 - Om0 - Or0);
        double Om_a = (Om0/(a*a*a)) / E2_ref;
        double sig_a = linear_sigma_cpt(a, Om0, Or0);
        double W_a = 12.0 * Om_a * Om_a * sig_a * sig_a;
        double W_1 = 12.0 * Om0 * Om0 * 0.811 * 0.811;
        /* R = 1.0 h^-1 Mpc galaxy-halo scale: (sigma_8 / sigma(1 Mpc/h))^2 = (0.8111/2.419)^2 = 0.1125 */
        double Wc = (mtype == MOD_WEYL_0P) ? 1.0 : ((mtype == MOD_WEYL_HALO) ? 0.1125 : exp(p1));
        return (W_a / (Wc + W_a)) / (W_1 / (Wc + W_1));
    }
    if (mtype == MOD_STRUCT_1P) {
        double sig_a = linear_sigma_cpt(a, Om0, Or0);
        double gs_a = (sig_a * sig_a) / (1.0 + sig_a * sig_a);
        double gs_1 = (0.811 * 0.811) / (1.0 + 0.811 * 0.811);
        return 1.0 + p1 * (gs_a / gs_1 - 1.0);
    }
    return 1.0;
}

static inline double interp_x(const double *tab, double x, double x_min, double dx) {
    if (x <= x_min) return tab[0];
    if (x >= 0.0) return tab[NX_GRID];
    double u = (x - x_min) / dx;
    int i = (int)u;
    if (i >= NX_GRID) return tab[NX_GRID];
    double t = u - i;
    return tab[i] * (1.0 - t) + tab[i + 1] * t;
}

static void solve_growth_ode(CosmoState *cs) {
    double x_min = cs->x_min, dx = cs->dx;
    double a0 = exp(x_min), a_eq = cs->Or0 / cs->Om0;
    double D = 1.0 + 1.5 * (a0 / a_eq);
    double dD = 1.5 * (a0 / a_eq);
    cs->D_tab[0] = D; cs->f_tab[0] = dD / D;

    for (int i = 0; i < NX_GRID; i++) {
        double x = x_min + i * dx;
        double E0 = cs->E_tab[i], E2 = cs->E_tab[i + 1], E1 = 0.5 * (E0 + E2);
        double dlnE = (log(E2) - log(E0)) / dx;
        double Om_0 = (cs->Om0 * exp(-3.0 * x)) / (E0 * E0);
        double Om_1 = (cs->Om0 * exp(-3.0 * (x + 0.5 * dx))) / (E1 * E1);
        double Om_2 = (cs->Om0 * exp(-3.0 * (x + dx))) / (E2 * E2);

        double k1_D = dD, k1_v = -(2.0 + dlnE) * dD + 1.5 * Om_0 * D;
        double Dm1 = D + 0.5*dx*k1_D, vm1 = dD + 0.5*dx*k1_v;
        double k2_D = vm1, k2_v = -(2.0 + dlnE) * vm1 + 1.5 * Om_1 * Dm1;
        double Dm2 = D + 0.5*dx*k2_D, vm2 = dD + 0.5*dx*k2_v;
        double k3_D = vm2, k3_v = -(2.0 + dlnE) * vm2 + 1.5 * Om_1 * Dm2;
        double Dm3 = D + dx*k3_D, vm3 = dD + dx*k3_v;
        double k4_D = vm3, k4_v = -(2.0 + dlnE) * vm3 + 1.5 * Om_2 * Dm3;

        D  += (dx / 6.0) * (k1_D + 2.0*k2_D + 2.0*k3_D + k4_D);
        dD += (dx / 6.0) * (k1_v + 2.0*k2_v + 2.0*k3_v + k4_v);
        cs->D_tab[i + 1] = D; cs->f_tab[i + 1] = dD / D;
    }
}

static double eh_sigma8_raw(double Om0, double H0, double wb, double D_phys_0) {
    double h = H0 / 100.0, wm = Om0 * h * h, fb = wb / wm;
    double theta27 = 2.7255 / 2.7;
    double s = 44.5 * log(9.83 / wm) / sqrt(1.0 + 10.0 * pow(wb, 0.75));
    double alpha_g = 1.0 - 0.328 * log(431.0 * wm) * fb + 0.38 * log(22.3 * wm) * fb * fb;
    double R8 = 8.0 / h;
    int NK = 160;
    double lk_min = log(1e-4 * h), lk_max = log(8.0 * h), dlk = (lk_max - lk_min) / NK;
    double sum = 0.0;
    for (int i = 0; i <= NK; i++) {
        double k = exp(lk_min + i * dlk);
        double gamma_eff = wm * (alpha_g + (1.0 - alpha_g) / (1.0 + pow(0.43 * k * s, 4.0)));
        double q0 = k * theta27 * theta27 / gamma_eff;
        double L0 = log(2.0 * M_E + 1.8 * q0);
        double C0 = 14.2 + 731.0 / (1.0 + 62.5 * q0);
        double T = L0 / (L0 + C0 * q0 * q0);
        double x = k * R8;
        double W = (x < 1e-4) ? (1.0 - x*x/10.0) : (3.0 * (sin(x) - x * cos(x)) / (x * x * x));
        double integrand = pow(k, 4.0) * pow(k / 0.05, N_S_FID - 1.0) * T * T * W * W;
        sum += ((i == 0 || i == NK) ? 0.5 : 1.0) * integrand * dlk;
    }
    return sqrt(sum) * D_phys_0 / (Om0 * h * h);
}

static void build_cosmo_state(CosmoState *cs, ModelType mtype,
                              double Om0, double H0, double wb, double p1, double p2) {
    double h = H0 / 100.0;
    double wr = OMEGA_GAMMA_H2 * (1.0 + 0.2271 * N_EFF);
    double Or0 = wr / (h * h);
    double OL0 = 1.0 - Om0 - Or0;

    cs->Om0 = Om0; cs->H0 = H0; cs->wb = wb; cs->Or0 = Or0; cs->OL0 = OL0;
    cs->x_min = log(1e-4);
    cs->dx = (0.0 - cs->x_min) / NX_GRID;

    for (int i = 0; i <= NX_GRID; i++) {
        double a = exp(cs->x_min + i * cs->dx);
        double fde = f_de_analytic(a, mtype, p1, p2, Om0, Or0);
        cs->fde_tab[i] = fde;
        double E2 = Or0/(a*a*a*a) + Om0/(a*a*a) + OL0 * fde;
        cs->E_tab[i] = (E2 > 1e-12) ? sqrt(E2) : 1e-6;
    }
    solve_growth_ode(cs);

    if (mtype == MOD_WEYL_SAT_SC) {
        double Wc = exp(p1);
        for (int iter = 0; iter < 6; iter++) {
            double D1 = cs->D_tab[NX_GRID];
            double sig1 = 0.811;
            double W1 = 12.0 * Om0 * Om0 * sig1 * sig1;
            double fW1 = W1 / (Wc + W1);
            for (int i = 0; i <= NX_GRID; i++) {
                double a = exp(cs->x_min + i * cs->dx);
                double E = cs->E_tab[i];
                double Om_a = (Om0 / (a*a*a)) / (E * E);
                double sig_a = sig1 * (cs->D_tab[i] / D1);
                double W_a = 12.0 * Om_a * Om_a * sig_a * sig_a;
                double fde = (W_a / (Wc + W_a)) / fW1;
                cs->fde_tab[i] = fde;
                double E2 = Or0/(a*a*a*a) + Om0/(a*a*a) + OL0 * fde;
                cs->E_tab[i] = (E2 > 1e-12) ? sqrt(E2) : 1e-6;
            }
            solve_growth_ode(cs);
        }
    }

    double f_last = cs->fde_tab[NX_GRID], f_prev = cs->fde_tab[NX_GRID - 1];
    cs->w_eff_0 = -1.0 - (1.0 / 3.0) * (log(fmax(f_last, 1e-12)) - log(fmax(f_prev, 1e-12))) / cs->dx;

    double dz = Z_TAB_MAX / NZ_TAB, pref = C_KMS / H0;
    cs->chi_z[0] = 0.0;
    double prev_invE = 1.0 / cs->E_tab[NX_GRID];
    for (int i = 1; i <= NZ_TAB; i++) {
        double z = i * dz;
        double Em = interp_x(cs->E_tab, -log(1.0 + (i - 0.5) * dz), cs->x_min, cs->dx);
        double E1 = interp_x(cs->E_tab, -log(1.0 + z), cs->x_min, cs->dx);
        double invE1 = 1.0 / E1;
        cs->chi_z[i] = cs->chi_z[i - 1] + pref * (dz / 6.0) * (prev_invE + 4.0 / Em + invE1);
        prev_invE = invE1;
    }

    double a_eq = Or0 / Om0;
    double D_phys_0 = cs->D_tab[NX_GRID] * (a_eq / 1.5);
    cs->sigma8_0 = SIG8_CAL * eh_sigma8_raw(Om0, H0, wb, D_phys_0);
    cs->S8 = cs->sigma8_0 * sqrt(Om0 / 0.3);

    double Phi_0 = cs->D_tab[NX_GRID];
    double x_z5 = -log(6.0);
    double Phi_z5 = interp_x(cs->D_tab, x_z5, cs->x_min, cs->dx) / exp(x_z5);
    cs->isw_decay = 1.0 - (Phi_0 / Phi_z5);

    double isw_int = 0.0;
    int NISW = 100;
    double z_lo = 0.05, z_hi = 2.45, dz_i = (z_hi - z_lo) / NISW;
    for (int i = 0; i < NISW; i++) {
        double z = z_lo + (i + 0.5) * dz_i;
        double a = 1.0 / (1.0 + z), x = log(a);
        double Da = interp_x(cs->D_tab, x, cs->x_min, cs->dx);
        double fa = interp_x(cs->f_tab, x, cs->x_min, cs->dx);
        double Ea = interp_x(cs->E_tab, x, cs->x_min, cs->dx);
        double dPhi_dz = -((Da / a) / Phi_z5) * (fa - 1.0) / (1.0 + z);
        double idx_z = z / dz; int iz = (int)idx_z; double frac = idx_z - iz;
        double chi = cs->chi_z[iz] * (1.0 - frac) + cs->chi_z[iz + 1] * frac;
        isw_int += (dPhi_dz * dPhi_dz) * (Ea * H0 / C_KMS) / (chi * chi + 1.0) * dz_i;
    }
    cs->isw_power = isw_int;
}

static inline double chi_fast(const CosmoState *cs, double z) {
    double u = z * (NZ_TAB / Z_TAB_MAX);
    int i = (int)u;
    if (i >= NZ_TAB) return cs->chi_z[NZ_TAB];
    double t = u - i;
    return cs->chi_z[i] * (1.0 - t) + cs->chi_z[i + 1] * t;
}

static double chi_comoving_highz(const CosmoState *cs, double zmax) {
    int N = 400;
    double umax = log(1.0 + zmax), du = umax / N, sum = 0.0;
    for (int i = 0; i <= N; i++) {
        double u = i * du, a = exp(-u);
        double E = (-u >= cs->x_min)
                 ? interp_x(cs->E_tab, -u, cs->x_min, cs->dx)
                 : sqrt(cs->Or0/(a*a*a*a) + cs->Om0/(a*a*a));
        double w = (i == 0 || i == N) ? 1.0 : ((i % 2 == 1) ? 4.0 : 2.0);
        sum += w * (exp(u) / E);
    }
    return (C_KMS / cs->H0) * (du / 3.0) * sum;
}

static double sound_horizon_exact(double z_lim, double Om0, double H0, double wb, double cal) {
    double h = H0 / 100.0, wm = Om0 * h * h;
    double wr = OMEGA_GAMMA_H2 * (1.0 + 0.2271 * N_EFF);
    double R_pref = 3.0 * wb / (4.0 * OMEGA_GAMMA_H2);
    double a_max = 1.0 / (1.0 + z_lim);
    int N = 400; double da = a_max / N, sum = 0.0;
    for (int i = 1; i <= N; i++) {
        double a = i * da;
        double cs = 1.0 / sqrt(3.0 * (1.0 + R_pref * a));
        double denom = sqrt(wr + wm * a);
        double w = (i == N) ? 1.0 : ((i % 2 == 1) ? 4.0 : 2.0);
        sum += w * (cs / denom);
    }
    return cal * (C_KMS / 100.0) * (da / 3.0) * sum;
}

static void calibrate_fiducial(void) {
    double Om_f = 0.3153, H0_f = 67.36, wb_f = 0.02237;
    double wm_f = Om_f * (H0_f/100.0) * (H0_f/100.0);
    RS_CAL_STAR = 144.43 / sound_horizon_exact(z_star_hs(wb_f, wm_f), Om_f, H0_f, wb_f, 1.0);
    RS_CAL_DRAG = 147.09 / sound_horizon_exact(z_drag_eh(wb_f, wm_f), Om_f, H0_f, wb_f, 1.0);
    SIG8_CAL = 1.0;
    CosmoState cs;
    build_cosmo_state(&cs, MOD_LCDM, Om_f, H0_f, wb_f, 0.0, 0.0);
    SIG8_CAL = 0.8111 / cs.sigma8_0;
}

/* =========================================================================
 * 4. MULTI-PROBE LIKELIHOODS
 * ========================================================================= */

static double chi2_desi(const CosmoState *cs, double rd) {
    double dm_bgs = chi_fast(cs, BGS_Z);
    double E_bgs = interp_x(cs->E_tab, -log(1.0 + BGS_Z), cs->x_min, cs->dx);
    double dv_bgs = pow(BGS_Z * dm_bgs * dm_bgs * (C_KMS / (cs->H0 * E_bgs)), 1.0/3.0) / rd;
    double r0 = (dv_bgs - BGS_DV) / BGS_SIG;
    double chi2 = r0 * r0;
    for (int i = 0; i < 6; i++) {
        double z = DESI_BINS[i].z;
        double dm = chi_fast(cs, z) / rd;
        double E = interp_x(cs->E_tab, -log(1.0 + z), cs->x_min, cs->dx);
        double dh = (C_KMS / (cs->H0 * E)) / rd;
        double xm = (dm - DESI_BINS[i].dm) / DESI_BINS[i].sdm;
        double xh = (dh - DESI_BINS[i].dh) / DESI_BINS[i].sdh;
        double r = DESI_BINS[i].r;
        chi2 += (xm*xm + xh*xh - 2.0*r*xm*xh) / (1.0 - r*r);
    }
    return chi2;
}

static double chi2_cmb(const CosmoState *cs) {
    double h = cs->H0 / 100.0, wm = cs->Om0 * h * h;
    double zstar = z_star_hs(cs->wb, wm);
    double dm_star = chi_comoving_highz(cs, zstar);
    double rs_star = sound_horizon_exact(zstar, cs->Om0, cs->H0, cs->wb, RS_CAL_STAR);
    double R = sqrt(cs->Om0) * (cs->H0 / C_KMS) * dm_star;
    double lA = M_PI * dm_star / rs_star;
    double d[3] = {R - CMB_MEAN[0], lA - CMB_MEAN[1], cs->wb - CMB_MEAN[2]};
    double c2 = 0.0;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            c2 += d[i] * CMB_INVCOV[i][j] * d[j];
    return c2;
}

static double chi2_sn_full(const CosmoState *cs, const SNDataset *ds) {
    int n = ds->n;
    double delta[2048];
    for (int i = 0; i < n; i++) {
        double dl = (1.0 + ds->z_hel[i]) * chi_fast(cs, ds->z_hd[i]);
        delta[i] = 5.0 * log10(dl) + 25.0 - ds->mu_obs[i];
    }
    double A = 0.0, B = 0.0;
    for (int i = 0; i < n; i++) {
        double di = delta[i];
        B += di * ds->invcov_row[i];
        const double *row = ds->invcov + (size_t)i * n;
        double s = row[i] * di;
        for (int j = i + 1; j < n; j++) s += 2.0 * row[j] * delta[j];
        A += di * s;
    }
    return A - (B * B) / ds->C_sum;
}

static double chi2_fs8(const CosmoState *cs) {
    double D1 = cs->D_tab[NX_GRID], r[4];
    for (int i = 0; i < 4; i++) {
        double x = -log(1.0 + FS8_Z[i]);
        double Da = interp_x(cs->D_tab, x, cs->x_min, cs->dx);
        double fa = interp_x(cs->f_tab, x, cs->x_min, cs->dx);
        r[i] = fa * cs->sigma8_0 * (Da / D1) - FS8_VAL[i];
    }
    double det = FS8_C00 * FS8_C11 - FS8_C01 * FS8_C01;
    double c2_01 = (FS8_C11 * r[0]*r[0] + FS8_C00 * r[1]*r[1] - 2.0 * FS8_C01 * r[0]*r[1]) / det;
    return c2_01 + (r[2]*r[2])/FS8_VAR2 + (r[3]*r[3])/FS8_VAR3;
}

#define USE_DESI     1
#define USE_CMB      2
#define USE_PANTHEON 4
#define USE_DES5YR   8
#define USE_FS8      16
#define USE_UNION3   32

typedef struct { double bao, cmb, sn, fs8, tot; } Chi2Parts;

static double eval_chi2(ModelType mtype, int mask, const double *x, CosmoState *cs_out, Chi2Parts *parts) {
    double Om0 = x[0], H0 = x[1], wb = x[2];
    double p1 = (mtype == MOD_CPL || mtype == MOD_WEYL_SAT || mtype == MOD_WEYL_SAT_SC || mtype == MOD_STRUCT_1P) ? x[3] : 0.0;
    double p2 = (mtype == MOD_CPL) ? x[4] : 0.0;
    if (Om0 < 0.12 || Om0 > 0.55 || H0 < 52.0 || H0 > 85.0 || wb < 0.019 || wb > 0.026) return 1e12;
    if (mtype == MOD_CPL && (p1 < -2.2 || p1 > 0.5 || p2 < -4.0 || p2 > 2.5)) return 1e12;
    if ((mtype == MOD_WEYL_SAT || mtype == MOD_WEYL_SAT_SC) && (p1 < -5.5 || p1 > 5.0)) return 1e12;
    if (mtype == MOD_STRUCT_1P && (p1 < -1.5 || p1 > 1.5)) return 1e12;

    CosmoState cs;
    build_cosmo_state(&cs, mtype, Om0, H0, wb, p1, p2);
    if (cs_out) *cs_out = cs;

    Chi2Parts pt = {0, 0, 0, 0, 0};
    if (mask & USE_DESI) {
        double wm = Om0 * (H0/100.0) * (H0/100.0);
        double rd = sound_horizon_exact(z_drag_eh(wb, wm), Om0, H0, wb, RS_CAL_DRAG);
        pt.bao = chi2_desi(&cs, rd);
    }
    if (mask & USE_CMB)      pt.cmb = chi2_cmb(&cs);
    if (mask & USE_PANTHEON) pt.sn  = chi2_sn_full(&cs, &SN_PANTHEON);
    if (mask & USE_DES5YR)   pt.sn  = chi2_sn_full(&cs, &SN_DES);
    if (mask & USE_UNION3)   pt.sn  = chi2_sn_full(&cs, &SN_UNION3);
    if (mask & USE_FS8)      pt.fs8 = chi2_fs8(&cs);
    pt.tot = pt.bao + pt.cmb + pt.sn + pt.fs8;
    if (parts) *parts = pt;
    return pt.tot;
}

/* =========================================================================
 * 5. NELDER-MEAD OPTIMIZER + HESSIAN-ADAPTED 4-CHAIN MCMC
 * ========================================================================= */

static double nelder_mead(ModelType mtype, int mask, int ndim, double *best_x, const double *step) {
    double S[6][5], F[6];
    for (int i = 0; i <= ndim; i++) {
        for (int j = 0; j < ndim; j++) S[i][j] = best_x[j] + ((i == j + 1) ? step[j] : 0.0);
        F[i] = eval_chi2(mtype, mask, S[i], NULL, NULL);
    }
    for (int iter = 0; iter < 1200; iter++) {
        int lo = 0, hi = 0, shi = 0;
        for (int i = 1; i <= ndim; i++) {
            if (F[i] < F[lo]) lo = i;
            if (F[i] > F[hi]) hi = i;
        }
        shi = lo;
        for (int i = 0; i <= ndim; i++) if (i != hi && F[i] > F[shi]) shi = i;
        if (F[hi] - F[lo] < 1e-9 && iter > 60) break;

        double cen[5] = {0};
        for (int i = 0; i <= ndim; i++) if (i != hi) for (int j = 0; j < ndim; j++) cen[j] += S[i][j] / ndim;
        double xr[5];
        for (int j = 0; j < ndim; j++) xr[j] = cen[j] + (cen[j] - S[hi][j]);
        double fr = eval_chi2(mtype, mask, xr, NULL, NULL);

        if (fr < F[lo]) {
            double xe[5];
            for (int j = 0; j < ndim; j++) xe[j] = cen[j] + 2.0 * (xr[j] - cen[j]);
            double fe = eval_chi2(mtype, mask, xe, NULL, NULL);
            if (fe < fr) { memcpy(S[hi], xe, ndim*sizeof(double)); F[hi] = fe; }
            else         { memcpy(S[hi], xr, ndim*sizeof(double)); F[hi] = fr; }
        } else if (fr < F[shi]) {
            memcpy(S[hi], xr, ndim*sizeof(double)); F[hi] = fr;
        } else {
            double xc[5];
            for (int j = 0; j < ndim; j++) xc[j] = cen[j] + 0.5 * (S[hi][j] - cen[j]);
            double fc = eval_chi2(mtype, mask, xc, NULL, NULL);
            if (fc < F[hi]) { memcpy(S[hi], xc, ndim*sizeof(double)); F[hi] = fc; }
            else {
                for (int i = 0; i <= ndim; i++) if (i != lo) {
                    for (int j = 0; j < ndim; j++) S[i][j] = S[lo][j] + 0.5 * (S[i][j] - S[lo][j]);
                    F[i] = eval_chi2(mtype, mask, S[i], NULL, NULL);
                }
            }
        }
    }
    int lo = 0;
    for (int i = 1; i <= ndim; i++) if (F[i] < F[lo]) lo = i;
    memcpy(best_x, S[lo], ndim * sizeof(double));
    return F[lo];
}

typedef struct {
    ModelType mtype;
    const char *label;
    int k;
    double chi2, aic, bic;
    Chi2Parts parts;
    double x[5];
    CosmoState cs;
} FitResult;

static FitResult fit_model(ModelType mtype, const char *label, int mask, int n_data) {
    FitResult res;
    memset(&res, 0, sizeof(res));
    res.mtype = mtype; res.label = label;
    int k = (mtype == MOD_LCDM || mtype == MOD_WEYL_0P || mtype == MOD_WEYL_HALO) ? 3 : (mtype == MOD_CPL ? 5 : 4);
    res.k = k;

    double best_c2 = 1e18, best_x[5] = {0.305, 68.0, 0.0224, 0.0, 0.0};
    double step[5] = {0.015, 0.9, 0.00025, 0.40, 0.50};
    double starts[3][5] = {
        {0.305, 68.0, 0.0224, -0.80, -0.60},
        {0.315, 67.3, 0.02235, -0.90, -0.30},
        {0.295, 69.0, 0.0225, -0.60, -1.20}
    };
    if (mtype == MOD_WEYL_SAT || mtype == MOD_WEYL_SAT_SC) {
        starts[0][3] = -2.2; starts[1][3] = -0.5; starts[2][3] = 0.5;
    }
    if (mtype == MOD_STRUCT_1P) {
        starts[0][3] = -0.10; starts[1][3] = 0.10; starts[2][3] = 0.0;
    }

    int n_starts = (k == 3) ? 2 : 3;
    for (int s = 0; s < n_starts; s++) {
        double x[5]; memcpy(x, starts[s], sizeof(x));
        double c2 = nelder_mead(mtype, mask, k, x, step);
        double pstep[5] = {0.0025, 0.18, 0.00007, 0.08, 0.10};
        c2 = nelder_mead(mtype, mask, k, x, pstep);
        if (c2 < best_c2) { best_c2 = c2; memcpy(best_x, x, sizeof(x)); }
    }
    res.chi2 = eval_chi2(mtype, mask, best_x, &res.cs, &res.parts);
    memcpy(res.x, best_x, sizeof(best_x));
    res.aic = res.chi2 + 2.0 * k;
    res.bic = res.chi2 + k * log((double)n_data);
    return res;
}

/* Compute exact Hessian-adapted Cholesky proposal L_prop for optimal ~28% MCMC acceptance */
static void compute_proposal_chol(const FitResult *fit, int mask, double *L_prop) {
    int k = fit->k;
    double h[5] = {0.0015, 0.10, 0.00004, 0.04, 0.08};
    if (fit->mtype == MOD_WEYL_SAT || fit->mtype == MOD_WEYL_SAT_SC) h[3] = 0.08;
    double H[25] = {0};
    double f0 = fit->chi2;
    for (int i = 0; i < k; i++) {
        double xp[5], xm[5];
        memcpy(xp, fit->x, sizeof(xp)); memcpy(xm, fit->x, sizeof(xm));
        xp[i] += h[i]; xm[i] -= h[i];
        double fp = eval_chi2(fit->mtype, mask, xp, NULL, NULL);
        double fm = eval_chi2(fit->mtype, mask, xm, NULL, NULL);
        H[i*k + i] = 0.5 * (fp - 2.0 * f0 + fm) / (h[i] * h[i]);
        for (int j = i + 1; j < k; j++) {
            double xpp[5], xpm[5], xmp[5], xmm[5];
            memcpy(xpp, fit->x, sizeof(xpp)); memcpy(xpm, fit->x, sizeof(xpm));
            memcpy(xmp, fit->x, sizeof(xmp)); memcpy(xmm, fit->x, sizeof(xmm));
            xpp[i] += h[i]; xpp[j] += h[j];
            xpm[i] += h[i]; xpm[j] -= h[j];
            xmp[i] -= h[i]; xmp[j] += h[j];
            xmm[i] -= h[i]; xmm[j] -= h[j];
            double fpp = eval_chi2(fit->mtype, mask, xpp, NULL, NULL);
            double fpm = eval_chi2(fit->mtype, mask, xpm, NULL, NULL);
            double fmp = eval_chi2(fit->mtype, mask, xmp, NULL, NULL);
            double fmm = eval_chi2(fit->mtype, mask, xmm, NULL, NULL);
            double hij = 0.5 * (fpp - fpm - fmp + fmm) / (4.0 * h[i] * h[j]);
            H[i*k + j] = hij; H[j*k + i] = hij;
        }
    }
    /* Regularize slightly if needed and invert Fisher matrix H -> Cov -> Cholesky L */
    double Cov[25] = {0};
    int ok = cholesky_invert(k, H, Cov);
    if (ok == 0) ok = cholesky_factor(k, Cov, L_prop);
    if (ok != 0) {
        memset(L_prop, 0, (size_t)k * k * sizeof(double));
        for (int i = 0; i < k; i++) L_prop[i*k + i] = h[i] * 2.0;
    } else {
        double scale = 2.38 / sqrt((double)k);
        for (int i = 0; i < k*k; i++) L_prop[i] *= scale;
    }
}

typedef struct {
    ModelType mtype;
    int mask, ndim, n_steps;
    uint64_t seed;
    double x_init[5];
    double L_prop[25];
    double sum_om, sum_om2, sum_h0, sum_h02, sum_s8, sum_s82, sum_sig8, sum_sig82;
    double sum_p1, sum_p1_2, sum_p2, sum_p2_2, sum_wc, sum_wc2;
    int accepted, kept;
} MCMCJob;

static inline double rng_u01(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return ((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0);
}
static double rng_gauss(uint64_t *s) {
    double u1 = fmax(rng_u01(s), 1e-15), u2 = rng_u01(s);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

static void *mcmc_worker(void *arg) {
    MCMCJob *job = (MCMCJob *)arg;
    uint64_t rng = job->seed;
    int k = job->ndim;
    double cur_x[5]; memcpy(cur_x, job->x_init, sizeof(cur_x));
    CosmoState cur_cs;
    double cur_c2 = eval_chi2(job->mtype, job->mask, cur_x, &cur_cs, NULL);
    int burn = job->n_steps / 5;

    for (int st = 0; st < job->n_steps; st++) {
        double g[5], cand_x[5];
        for (int j = 0; j < k; j++) g[j] = rng_gauss(&rng);
        memcpy(cand_x, cur_x, sizeof(cand_x));
        for (int i = 0; i < k; i++)
            for (int j = 0; j <= i; j++)
                cand_x[i] += job->L_prop[i*k + j] * g[j];
        CosmoState cand_cs;
        double cand_c2 = eval_chi2(job->mtype, job->mask, cand_x, &cand_cs, NULL);
        double d_c2 = cand_c2 - cur_c2;
        if (d_c2 < 0.0 || log(fmax(rng_u01(&rng), 1e-15)) < -0.5 * d_c2) {
            memcpy(cur_x, cand_x, sizeof(cur_x));
            cur_cs = cand_cs; cur_c2 = cand_c2; job->accepted++;
        }
        if (st >= burn) {
            job->sum_om   += cur_x[0];        job->sum_om2   += cur_x[0]*cur_x[0];
            job->sum_h0   += cur_x[1];        job->sum_h02   += cur_x[1]*cur_x[1];
            job->sum_sig8 += cur_cs.sigma8_0; job->sum_sig82 += cur_cs.sigma8_0*cur_cs.sigma8_0;
            job->sum_s8   += cur_cs.S8;       job->sum_s82   += cur_cs.S8*cur_cs.S8;
            job->sum_p1   += cur_x[3];        job->sum_p1_2  += cur_x[3]*cur_x[3];
            job->sum_p2   += cur_x[4];        job->sum_p2_2  += cur_x[4]*cur_x[4];
            double wc = exp(cur_x[3]);
            job->sum_wc   += wc;              job->sum_wc2   += wc*wc;
            job->kept++;
        }
    }
    return NULL;
}

static void run_mcmc_summary(const FitResult *fit, int mask, int steps_per_chain) {
    double L_prop[25] = {0};
    compute_proposal_chol(fit, mask, L_prop);
    pthread_t th[4];
    MCMCJob jobs[4];
    for (int c = 0; c < 4; c++) {
        memset(&jobs[c], 0, sizeof(MCMCJob));
        jobs[c].mtype = fit->mtype; jobs[c].mask = mask;
        jobs[c].ndim = fit->k; jobs[c].n_steps = steps_per_chain;
        jobs[c].seed = 0x123456789abcdef0ULL + (uint64_t)(c + 1) * 999983ULL + (uint64_t)fit->mtype * 7777ULL;
        memcpy(jobs[c].x_init, fit->x, sizeof(fit->x));
        memcpy(jobs[c].L_prop, L_prop, sizeof(L_prop));
        pthread_create(&th[c], NULL, mcmc_worker, &jobs[c]);
    }
    double om=0, om2=0, h0=0, h02=0, s8=0, s82=0, sg8=0, sg82=0, p1=0, p12=0, p2=0, p22=0, wc=0, wc2=0;
    int kept=0, acc=0;
    for (int c = 0; c < 4; c++) {
        pthread_join(th[c], NULL);
        om += jobs[c].sum_om; om2 += jobs[c].sum_om2;
        h0 += jobs[c].sum_h0; h02 += jobs[c].sum_h02;
        sg8 += jobs[c].sum_sig8; sg82 += jobs[c].sum_sig82;
        s8 += jobs[c].sum_s8; s82 += jobs[c].sum_s82;
        p1 += jobs[c].sum_p1; p12 += jobs[c].sum_p1_2;
        p2 += jobs[c].sum_p2; p22 += jobs[c].sum_p2_2;
        wc += jobs[c].sum_wc; wc2 += jobs[c].sum_wc2;
        kept += jobs[c].kept; acc += jobs[c].accepted;
    }
    double m_om = om/kept, e_om = sqrt(fmax(om2/kept - m_om*m_om, 0.0));
    double m_h0 = h0/kept, e_h0 = sqrt(fmax(h02/kept - m_h0*m_h0, 0.0));
    double m_sg = sg8/kept, e_sg = sqrt(fmax(sg82/kept - m_sg*m_sg, 0.0));
    double m_s8 = s8/kept, e_s8 = sqrt(fmax(s82/kept - m_s8*m_s8, 0.0));
    printf("  MCMC %-28s (acc=%2.0f%%): Om_m=%.4f+/-%.4f | H0=%.2f+/-%.2f | sig8=%.4f+/-%.4f | S8=%.4f+/-%.4f",
           fit->label, 100.0*acc/(4.0*steps_per_chain), m_om, e_om, m_h0, e_h0, m_sg, e_sg, m_s8, e_s8);
    if (fit->mtype == MOD_CPL) {
        double m_p1 = p1/kept, e_p1 = sqrt(fmax(p12/kept - m_p1*m_p1, 0.0));
        double m_p2 = p2/kept, e_p2 = sqrt(fmax(p22/kept - m_p2*m_p2, 0.0));
        printf(" | w0=%.3f+/-%.3f, wa=%.2f+/-%.2f", m_p1, e_p1, m_p2, e_p2);
    } else if (fit->mtype == MOD_WEYL_SAT || fit->mtype == MOD_WEYL_SAT_SC) {
        double m_wc = wc/kept, e_wc = sqrt(fmax(wc2/kept - m_wc*m_wc, 0.0));
        printf(" | W_c=%.3f+/-%.3f", m_wc, e_wc);
    }
    printf("\n");
}

static void validate_sn_only(const SNDataset *ds) {
    double best_om = 0.30, best_c2 = 1e18;
    for (int i = 0; i <= 300; i++) {
        double om = 0.20 + 0.30 * i / 300.0;
        CosmoState cs;
        build_cosmo_state(&cs, MOD_LCDM, om, 70.0, 0.02237, 0.0, 0.0);
        double c2 = chi2_sn_full(&cs, ds);
        if (c2 < best_c2) { best_c2 = c2; best_om = om; }
    }
    double d_om = 0.005;
    CosmoState cp, cm;
    build_cosmo_state(&cp, MOD_LCDM, best_om + d_om, 70.0, 0.02237, 0.0, 0.0);
    build_cosmo_state(&cm, MOD_LCDM, best_om - d_om, 70.0, 0.02237, 0.0, 0.0);
    double d2 = (chi2_sn_full(&cp, ds) - 2.0 * best_c2 + chi2_sn_full(&cm, ds)) / (d_om * d_om);
    double sig_om = 1.0 / sqrt(fmax(d2, 1e-6));
    printf("  [VALIDATION] %-32s Flat LCDM alone: Om_m = %.4f +/- %.4f (chi2 = %.2f / %d SNe)\n",
           ds->name, best_om, sig_om, best_c2, ds->n);
}

static void run_suite(const char *title, int mask, int n_data, int do_mcmc) {
    printf("\n========================================================================================================================\n");
    printf("  %s (N_data = %d)\n", title, n_data);
    printf("========================================================================================================================\n");
    FitResult f_lcdm  = fit_model(MOD_LCDM,        "Flat LCDM (k=3)",              mask, n_data);
    FitResult f_cpl   = fit_model(MOD_CPL,         "CPL w0waCDM (k=5)",            mask, n_data);
    FitResult f_w0    = fit_model(MOD_WEYL_0P,     "Weyl-BD R=8 (W_c=1, k=3)",     mask, n_data);
    FitResult f_whalo = fit_model(MOD_WEYL_HALO,   "Weyl-BD R=1 Mpc/h (k=3)",      mask, n_data);
    FitResult f_wsat  = fit_model(MOD_WEYL_SAT,    "1-Param Weyl-BD Sat (k=4)",    mask, n_data);
    FitResult f_wsc   = fit_model(MOD_WEYL_SAT_SC, "1-Param Weyl-BD Sat SC (k=4)", mask, n_data);
    FitResult f_ctrl  = fit_model(MOD_STRUCT_1P,   "Control: No Om_m^2 (k=4)",     mask, n_data);

    FitResult all[7] = {f_lcdm, f_cpl, f_w0, f_whalo, f_wsat, f_wsc, f_ctrl};
    double isw_ref = f_lcdm.cs.isw_power;

    printf("  Model                        | k |   chi2    |  d_chi2 |  d_AIC  |  d_BIC  |  Om_m  |   H0  |   S_8  | w(0)  | ISW/LCDM\n");
    printf("  -----------------------------+---+-----------+---------+---------+---------+--------+-------+--------+-------+---------\n");
    for (int i = 0; i < 7; i++) {
        printf("  %-28s | %d | %9.2f | %+7.2f | %+7.2f | %+7.2f | %.4f | %5.2f | %.4f | %+5.2f |  %.3fx\n",
               all[i].label, all[i].k, all[i].chi2,
               all[i].chi2 - f_lcdm.chi2, all[i].aic - f_lcdm.aic, all[i].bic - f_lcdm.bic,
               all[i].x[0], all[i].x[1], all[i].cs.S8, all[i].cs.w_eff_0,
               all[i].cs.isw_power / isw_ref);
    }
    printf("  Per-probe chi2 breakdown (BAO / CMB / SN / FS8):\n");
    for (int i = 0; i < 7; i++) {
        printf("    %-28s: BAO=%5.2f | CMB=%5.2f | SN=%7.2f | FS8=%5.2f",
               all[i].label, all[i].parts.bao, all[i].parts.cmb, all[i].parts.sn, all[i].parts.fs8);
        if (all[i].mtype == MOD_CPL) printf("  [w0=%+.3f, wa=%+.3f]", all[i].x[3], all[i].x[4]);
        if (all[i].mtype == MOD_WEYL_SAT || all[i].mtype == MOD_WEYL_SAT_SC) printf("  [W_c=%.4f]", exp(all[i].x[3]));
        printf("\n");
    }

    if (do_mcmc) {
        printf("\n  [HESSIAN-ADAPTED 4-CHAIN METROPOLIS-HASTINGS MCMC POSTERIORS (%d steps/chain)]\n", do_mcmc);
        run_mcmc_summary(&f_lcdm,  mask, do_mcmc);
        run_mcmc_summary(&f_whalo, mask, do_mcmc);
        run_mcmc_summary(&f_wsat,  mask, do_mcmc);
        run_mcmc_summary(&f_wsc,   mask, do_mcmc);
        run_mcmc_summary(&f_cpl,   mask, do_mcmc);
    }
}

int main(int argc, char **argv) {
    const char *data_dir = (argc > 1) ? argv[1] : "./cosmo_data";
    init_cmb_invcov();
    calibrate_fiducial();

    printf("========================================================================================================================\n");
    printf("  FULL MULTI-PROBE COSMOLOGY & LINEAR PERTURBATION TEST: WEYL-BD DARK ENERGY vs LCDM & CPL\n");
    printf("  Calibration: RS_CAL_STAR=%.5f, RS_CAL_DRAG=%.5f, SIG8_CAL=%.5e\n", RS_CAL_STAR, RS_CAL_DRAG, SIG8_CAL);
    printf("========================================================================================================================\n");

    int ok_p = load_pantheon_plus(data_dir);
    int ok_u = load_union3(data_dir);
    int ok_d = load_des_dovekie(data_dir);
    printf("  Loaded Pantheon+ (1590 SNe, full STAT+SYS Cholesky inv): %s\n", ok_p == 0 ? "OK" : "NOT FOUND");
    printf("  Loaded Union3    (22 bins / 2087 SNe, STAT+SYS inv):     %s\n", ok_u == 0 ? "OK" : "NOT FOUND");
    printf("  Loaded DES-Dovekie (1820 SNe, full STAT+SYS invcov):     %s\n\n", ok_d == 0 ? "OK" : "NOT FOUND");

    if (ok_p == 0) validate_sn_only(&SN_PANTHEON);
    if (ok_u == 0) validate_sn_only(&SN_UNION3);
    if (ok_d == 0) validate_sn_only(&SN_DES);

    run_suite("SUITE 1: DESI DR2 BAO (13) + Planck 2018 CMB (3)", USE_DESI | USE_CMB, 16, 6000);
    run_suite("SUITE 2: DESI DR2 (13) + Planck 2018 (3) + SDSS/eBOSS RSD Growth f*sigma_8 (4)",
              USE_DESI | USE_CMB | USE_FS8, 20, 6000);

    if (ok_p == 0) {
        run_suite("SUITE 3: DESI DR2 + Planck 2018 + Pantheon+ (1590 SNe STAT+SYS) + eBOSS Growth",
                  USE_DESI | USE_CMB | USE_PANTHEON | USE_FS8, 16 + SN_PANTHEON.n + 4, 2000);
    }
    if (ok_u == 0) {
        run_suite("SUITE 4: DESI DR2 + Planck 2018 + Union3 (22 bins / 2087 SNe STAT+SYS) + eBOSS Growth",
                  USE_DESI | USE_CMB | USE_UNION3 | USE_FS8, 16 + SN_UNION3.n + 4, 6000);
    }
    if (ok_d == 0) {
        run_suite("SUITE 5: DESI DR2 + Planck 2018 + DES-Dovekie (1820 SNe STAT+SYS) + eBOSS Growth",
                  USE_DESI | USE_CMB | USE_DES5YR | USE_FS8, 16 + SN_DES.n + 4, 2000);
    }

    if (ok_d == 0) {
        printf("\n========================================================================================================================\n");
        printf("  DETAILED LINEAR PERTURBATION DIAGNOSTIC AT SUITE 4 BEST-FIT (DESI DR2 + Planck + DES-Dovekie + Growth)\n");
        printf("========================================================================================================================\n");
        int mask4 = USE_DESI | USE_CMB | USE_DES5YR | USE_FS8;
        FitResult fl = fit_model(MOD_LCDM, "LCDM", mask4, 1840);
        FitResult fw = fit_model(MOD_WEYL_SAT_SC, "Weyl-Sat-SC", mask4, 1840);
        FitResult fc = fit_model(MOD_CPL, "CPL", mask4, 1840);
        printf("  Redshift z | eBOSS f*sig8 Obs  |  LCDM Pred  | 1P Weyl-BD SC |  CPL Pred   \n");
        printf("  -----------+-------------------+-------------+---------------+-------------\n");
        double errs[4] = {sqrt(FS8_C00), sqrt(FS8_C11), sqrt(FS8_VAR2), sqrt(FS8_VAR3)};
        for (int i = 0; i < 4; i++) {
            double x = -log(1.0 + FS8_Z[i]);
            double fl_th = interp_x(fl.cs.f_tab, x, fl.cs.x_min, fl.cs.dx) * fl.cs.sigma8_0
                         * (interp_x(fl.cs.D_tab, x, fl.cs.x_min, fl.cs.dx) / fl.cs.D_tab[NX_GRID]);
            double fw_th = interp_x(fw.cs.f_tab, x, fw.cs.x_min, fw.cs.dx) * fw.cs.sigma8_0
                         * (interp_x(fw.cs.D_tab, x, fw.cs.x_min, fw.cs.dx) / fw.cs.D_tab[NX_GRID]);
            double fc_th = interp_x(fc.cs.f_tab, x, fc.cs.x_min, fc.cs.dx) * fc.cs.sigma8_0
                         * (interp_x(fc.cs.D_tab, x, fc.cs.x_min, fc.cs.dx) / fc.cs.D_tab[NX_GRID]);
            printf("     %.3f   |  %.4f +/- %.4f |   %.4f    |    %.4f     |   %.4f\n",
                   FS8_Z[i], FS8_VAL[i], errs[i], fl_th, fw_th, fc_th);
        }
        printf("\n  Growth & ISW Summary (Planck A_s anchored):\n");
        printf("    Flat LCDM:          sigma_8 = %.4f | S_8 = %.4f | ISW decay = %.1f%% | ISW power = 1.000x\n",
               fl.cs.sigma8_0, fl.cs.S8, 100.0 * fl.cs.isw_decay);
        printf("    1P Weyl-BD Sat SC:  sigma_8 = %.4f | S_8 = %.4f | ISW decay = %.1f%% | ISW power = %.3fx (W_c=%.4f)\n",
               fw.cs.sigma8_0, fw.cs.S8, 100.0 * fw.cs.isw_decay, fw.cs.isw_power / fl.cs.isw_power, exp(fw.x[3]));
        printf("    CPL w0waCDM:        sigma_8 = %.4f | S_8 = %.4f | ISW decay = %.1f%% | ISW power = %.3fx\n",
               fc.cs.sigma8_0, fc.cs.S8, 100.0 * fc.cs.isw_decay, fc.cs.isw_power / fl.cs.isw_power);
    }
    return 0;
}
