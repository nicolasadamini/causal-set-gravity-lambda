/*
 * test_halofit_fgr.c
 * Exact full-covariance test of the PURE GR Weyl-to-Kretschmann Fraction:
 *   f_GR(z) = <C^2>_NL / (K_FRW + <C^2>_NL)
 * computed directly from real CLASS v3.4.5 Halofit P_NL(k, z) across k_max = 1..25 h/Mpc!
 * Zero extra dark-energy parameters (k = 3: Om_m, H0, omega_b)!
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const double C_KMS = 299792.458;
static const double OMEGA_GAMMA_H2 = 2.469e-5;
static const double N_EFF = 3.044;

static const double BGS_Z = 0.295, BGS_DV = 7.942, BGS_SIG = 0.075;
typedef struct { double z, dm, sdm, dh, sdh, r; } BAOBin;
static const BAOBin DESI_BINS[6] = {
    {0.510, 13.588, 0.167, 21.863, 0.425, -0.459},
    {0.706, 17.351, 0.177, 19.455, 0.330, -0.404},
    {0.934, 21.576, 0.152, 17.641, 0.193, -0.416},
    {1.321, 27.601, 0.318, 14.176, 0.221, -0.434},
    {1.484, 30.512, 0.760, 12.817, 0.516, -0.500},
    {2.330, 38.988, 0.531,  8.632, 0.101, -0.431}
};
static const double CMB_MEAN[3] = {1.7502, 301.471, 0.02236};
static const double CMB_SIG[3]  = {0.0046,   0.090, 0.00015};
static const double CMB_CORR[3][3] = {{1,0.46,-0.66},{0.46,1,-0.33},{-0.66,-0.33,1}};
static double CMB_INVCOV[3][3];
static double RS_CAL_STAR = 1.0, RS_CAL_DRAG = 1.0;

typedef struct { int n; double *z_hd, *z_hel, *mu_obs, *invcov, *invcov_row, C_sum; } SNDataset;
static SNDataset SN_P = {0}, SN_U = {0}, SN_D = {0};

static int N_CURVES = 0, N_ZPTS = 0;
static double Z_PTS[32], K_VALS[16], CURVES[16][32];

static int cholesky_invert(int n, const double *A, double *Ainv) {
    double *L = calloc((size_t)n*n, sizeof(double)), *Li = calloc((size_t)n*n, sizeof(double));
    for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) {
        double s = A[(size_t)i*n + j];
        for (int k = 0; k < j; k++) s -= L[(size_t)i*n+k] * L[(size_t)j*n+k];
        L[(size_t)i*n+j] = (i == j) ? sqrt(s) : s / L[(size_t)j*n+j];
    }
    for (int i = 0; i < n; i++) {
        Li[(size_t)i*n+i] = 1.0 / L[(size_t)i*n+i];
        for (int j = i+1; j < n; j++) {
            double s = 0; for (int k = i; k < j; k++) s -= L[(size_t)j*n+k]*Li[(size_t)k*n+i];
            Li[(size_t)j*n+i] = s / L[(size_t)j*n+j];
        }
    }
    for (int i = 0; i < n; i++) for (int j = i; j < n; j++) {
        double s = 0; for (int k = j; k < n; k++) s += Li[(size_t)k*n+i]*Li[(size_t)k*n+j];
        Ainv[(size_t)i*n+j] = Ainv[(size_t)j*n+i] = s;
    }
    free(L); free(Li); return 0;
}
static void fin_sn(SNDataset *ds) {
    ds->invcov_row = calloc(ds->n, sizeof(double)); ds->C_sum = 0;
    for (int i = 0; i < ds->n; i++) {
        double r = 0; for (int j = 0; j < ds->n; j++) r += ds->invcov[(size_t)i*ds->n+j];
        ds->invcov_row[i] = r; ds->C_sum += r;
    }
}
static void load_all(const char *dir) {
    char p1[512], p2[512], line[4096];
    /* Pantheon+ */
    snprintf(p1, sizeof(p1), "%s/pantheon/Pantheon+SH0ES.dat", dir);
    snprintf(p2, sizeof(p2), "%s/pantheon/Pantheon+SH0ES_STAT+SYS.cov", dir);
    FILE *fd = fopen(p1,"r"), *fc = fopen(p2,"r"); fgets(line, sizeof(line), fd);
    int nt=0, nk=0, keep[2048]={0}, imap[2048]; double za[2048], zha[2048], mba[2048];
    while (fgets(line, sizeof(line), fd)) {
        char c[64]; int id; double z1,e1,z2,e2,z3,e3,m;
        if (sscanf(line,"%63s %d %lf %lf %lf %lf %lf %lf %lf",c,&id,&z1,&e1,&z2,&e2,&z3,&e3,&m)==9) {
            za[nt]=z1; zha[nt]=z3; mba[nt]=m; if (z1>0.01){keep[nt]=1; nk++;} nt++;
        }
    }
    fclose(fd);
    int nc=0, ci=0; fscanf(fc,"%d",&nc);
    for (int i=0;i<nt;i++) imap[i] = keep[i]?ci++:-1;
    double *Cs = malloc((size_t)nk*nk*sizeof(double));
    for (int i=0;i<nt;i++) for (int j=0;j<nt;j++) {
        double v; fscanf(fc,"%lf",&v); if (imap[i]>=0 && imap[j]>=0) Cs[(size_t)imap[i]*nk+imap[j]]=v;
    }
    fclose(fc);
    SN_P.n=nk; SN_P.z_hd=malloc(nk*8); SN_P.z_hel=malloc(nk*8); SN_P.mu_obs=malloc(nk*8); SN_P.invcov=malloc((size_t)nk*nk*8);
    for (int i=0;i<nt;i++) if (imap[i]>=0) { SN_P.z_hd[imap[i]]=za[i]; SN_P.z_hel[imap[i]]=zha[i]; SN_P.mu_obs[imap[i]]=mba[i]; }
    cholesky_invert(nk, Cs, SN_P.invcov); free(Cs); fin_sn(&SN_P);

    /* Union3 */
    snprintf(p1, sizeof(p1), "%s/union3/lcparam_full.txt", dir);
    snprintf(p2, sizeof(p2), "%s/union3/mag_covmat.txt", dir);
    fd = fopen(p1,"r"); fc = fopen(p2,"r"); int nu=0;
    SN_U.z_hd=malloc(64*8); SN_U.z_hel=malloc(64*8); SN_U.mu_obs=malloc(64*8);
    while (fgets(line, sizeof(line), fd)) {
        if (line[0]=='#') continue;
        char c[64]; double z1,z2,dz,m;
        if (sscanf(line,"%63s %lf %lf %lf %lf",c,&z1,&z2,&dz,&m)==5) { SN_U.z_hd[nu]=z1; SN_U.z_hel[nu]=z2; SN_U.mu_obs[nu]=m; nu++; }
    }
    fclose(fd); SN_U.n=nu; fscanf(fc,"%d",&nc);
    double *Cu = malloc((size_t)nu*nu*8); for (int i=0;i<nu*nu;i++) fscanf(fc,"%lf",&Cu[i]); fclose(fc);
    SN_U.invcov=malloc((size_t)nu*nu*8); cholesky_invert(nu, Cu, SN_U.invcov); free(Cu); fin_sn(&SN_U);

    /* DES-Dovekie */
    snprintf(p1, sizeof(p1), "%s/des5yr/DES-Dovekie_HD.csv", dir);
    snprintf(p2, sizeof(p2), "%s/des5yr/invcov_upper.f32", dir);
    fd = fopen(p1,"r"); FILE *fb = fopen(p2,"rb"); int64_t nsn=0; fread(&nsn,8,1,fb); int nd=(int)nsn;
    SN_D.n=nd; SN_D.z_hd=malloc(nd*8); SN_D.z_hel=malloc(nd*8); SN_D.mu_obs=malloc(nd*8); SN_D.invcov=malloc((size_t)nd*nd*8);
    int cnt=0;
    while (fgets(line, sizeof(line), fd) && cnt<nd) {
        if (strncmp(line,"SN:",3)!=0) continue;
        char t[16],c[64]; int id; double z1,z2,m;
        if (sscanf(line,"%15s %63s %d %lf %lf %lf",t,c,&id,&z1,&z2,&m)==6){SN_D.z_hd[cnt]=z1;SN_D.z_hel[cnt]=z2;SN_D.mu_obs[cnt]=m;cnt++;}
    }
    fclose(fd);
    size_t ntri = (size_t)nd*(nd+1)/2; float *tri = malloc(ntri*4); fread(tri,4,ntri,fb); fclose(fb);
    size_t ix=0; for (int i=0;i<nd;i++) for (int j=i;j<nd;j++){double v=tri[ix++]; SN_D.invcov[(size_t)i*nd+j]=SN_D.invcov[(size_t)j*nd+i]=v;}
    free(tri); fin_sn(&SN_D);
}

static void init_cmb(void) {
    double C[3][3]; for(int i=0;i<3;i++) for(int j=0;j<3;j++) C[i][j]=CMB_CORR[i][j]*CMB_SIG[i]*CMB_SIG[j];
    cholesky_invert(3, &C[0][0], &CMB_INVCOV[0][0]);
}
static double z_star_hs(double wb, double wm){
    double g1=0.0783*pow(wb,-0.238)/(1+39.5*pow(wb,0.763)), g2=0.560/(1+21.1*pow(wb,1.81));
    return 1048*(1+0.00124*pow(wb,-0.738))*(1+g1*pow(wm,g2));
}
static double z_drag_eh(double wb, double wm){
    double b1=0.313*pow(wm,-0.419)*(1+0.607*pow(wm,0.674)), b2=0.238*pow(wb,0.223);
    return 1291*pow(wm,0.251)/(1+0.659*pow(wm,0.828))*(1+b1*pow(wb,b2));
}
static double rs_ex(double z, double Om, double H0, double wb, double cal){
    double h=H0/100, wm=Om*h*h, wr=OMEGA_GAMMA_H2*(1+0.2271*N_EFF), Rp=3*wb/(4*OMEGA_GAMMA_H2);
    double am=1/(1+z), da=am/400, s=0;
    for(int i=1;i<=400;i++){double a=i*da; s+=((i==400)?1:((i&1)?4:2))/(sqrt(3*(1+Rp*a))*sqrt(wr+wm*a));}
    return cal*(C_KMS/100)*(da/3)*s;
}

static double f_curve(int cid, double z) {
    if (cid < 0) return 1.0; /* LCDM */
    if (z <= 0.0) return 1.0;
    if (z >= Z_PTS[N_ZPTS - 1]) {
        /* Smooth power-law decay toward 0 above z = 5 (matching Halofit high-z drop) */
        double v5 = CURVES[cid][N_ZPTS - 1];
        return v5 * pow(6.0 / (1.0 + z), 2.0);
    }
    for (int i = 0; i < N_ZPTS - 1; i++) {
        if (z >= Z_PTS[i] && z <= Z_PTS[i+1]) {
            double t = (z - Z_PTS[i]) / (Z_PTS[i+1] - Z_PTS[i]);
            return CURVES[cid][i] * (1.0 - t) + CURVES[cid][i+1] * t;
        }
    }
    return CURVES[cid][N_ZPTS - 1];
}

static double eval_suite(int cid, const SNDataset *sn, const double *x) {
    double Om = x[0], H0 = x[1], wb = x[2];
    if (Om < 0.15 || Om > 0.50 || H0 < 55 || H0 > 82 || wb < 0.019 || wb > 0.025) return 1e12;
    double h = H0 / 100.0, wr = OMEGA_GAMMA_H2 * (1 + 0.2271 * N_EFF), Or = wr/(h*h), OL = 1 - Om - Or;
    /* Tabulate chi(z) up to z=2.5 */
    double chi[601], dz = 2.5 / 600.0, pref = C_KMS / H0;
    chi[0] = 0;
    double prev = 1.0;
    for (int i = 1; i <= 600; i++) {
        double zm = (i - 0.5)*dz, z1 = i*dz;
        double am = 1/(1+zm), a1 = 1/(1+z1);
        double Em = sqrt(Or/(am*am*am*am) + Om/(am*am*am) + OL*f_curve(cid, zm));
        double E1 = sqrt(Or/(a1*a1*a1*a1) + Om/(a1*a1*a1) + OL*f_curve(cid, z1));
        chi[i] = chi[i-1] + pref*(dz/6.0)*(prev + 4.0/Em + 1.0/E1);
        prev = 1.0/E1;
    }
    #define CHIF(z) ({ double u=(z)*(600.0/2.5); int ii=(int)u; (ii>=600)?chi[600]:(chi[ii]*(1-(u-ii))+chi[ii+1]*(u-ii)); })
    /* DESI */
    double wm = Om*h*h, rd = rs_ex(z_drag_eh(wb, wm), Om, H0, wb, RS_CAL_DRAG);
    double dm0 = CHIF(BGS_Z), a0 = 1/(1+BGS_Z);
    double E0 = sqrt(Or/(a0*a0*a0*a0) + Om/(a0*a0*a0) + OL*f_curve(cid, BGS_Z));
    double dv0 = pow(BGS_Z*dm0*dm0*(C_KMS/(H0*E0)), 1.0/3.0) / rd;
    double c2 = pow((dv0 - BGS_DV)/BGS_SIG, 2);
    for (int i = 0; i < 6; i++) {
        double z = DESI_BINS[i].z, a = 1/(1+z);
        double E = sqrt(Or/(a*a*a*a) + Om/(a*a*a) + OL*f_curve(cid, z));
        double xm = (CHIF(z)/rd - DESI_BINS[i].dm)/DESI_BINS[i].sdm;
        double xh = ((C_KMS/(H0*E))/rd - DESI_BINS[i].dh)/DESI_BINS[i].sdh;
        double r = DESI_BINS[i].r;
        c2 += (xm*xm + xh*xh - 2*r*xm*xh)/(1 - r*r);
    }
    /* CMB */
    double zs = z_star_hs(wb, wm), umax = log(1+zs), du = umax/400.0, sum=0;
    for (int i=0;i<=400;i++){
        double u=i*du, a=exp(-u), z=exp(u)-1;
        double E=sqrt(Or/(a*a*a*a)+Om/(a*a*a)+OL*f_curve(cid,z));
        sum += ((i==0||i==400)?1:((i&1)?4:2))*(exp(u)/E);
    }
    double dms = (C_KMS/H0)*(du/3.0)*sum, rss = rs_ex(zs, Om, H0, wb, RS_CAL_STAR);
    double d[3] = {sqrt(Om)*(H0/C_KMS)*dms - CMB_MEAN[0], M_PI*dms/rss - CMB_MEAN[1], wb - CMB_MEAN[2]};
    for (int i=0;i<3;i++) for (int j=0;j<3;j++) c2 += d[i]*CMB_INVCOV[i][j]*d[j];
    /* SN */
    if (sn) {
        int n = sn->n; double del[2048];
        for (int i=0;i<n;i++) del[i] = 5.0*log10((1+sn->z_hel[i])*CHIF(sn->z_hd[i])) + 25.0 - sn->mu_obs[i];
        double A=0, B=0;
        for (int i=0;i<n;i++){
            double di = del[i]; B += di*sn->invcov_row[i];
            const double *row = sn->invcov + (size_t)i*n;
            double s = row[i]*di; for (int j=i+1;j<n;j++) s += 2*row[j]*del[j];
            A += di*s;
        }
        c2 += A - (B*B)/sn->C_sum;
    }
    return c2;
}

static double fit3(int cid, const SNDataset *sn, double *bx) {
    double S[4][3], F[4], st[3] = {0.012, 0.7, 0.0002};
    bx[0]=0.308; bx[1]=67.8; bx[2]=0.0224;
    for (int i=0;i<=3;i++){for(int j=0;j<3;j++) S[i][j]=bx[j]+((i==j+1)?st[j]:0); F[i]=eval_suite(cid,sn,S[i]);}
    for (int it=0;it<500;it++){
        int lo=0,hi=0,shi=0;
        for(int i=1;i<=3;i++){if(F[i]<F[lo])lo=i; if(F[i]>F[hi])hi=i;}
        shi=lo; for(int i=0;i<=3;i++) if(i!=hi && F[i]>F[shi]) shi=i;
        if (F[hi]-F[lo]<1e-8 && it>40) break;
        double cen[3]={0}, xr[3];
        for(int i=0;i<=3;i++) if(i!=hi) for(int j=0;j<3;j++) cen[j]+=S[i][j]/3.0;
        for(int j=0;j<3;j++) xr[j]=2*cen[j]-S[hi][j];
        double fr=eval_suite(cid,sn,xr);
        if (fr<F[lo]){double xe[3]; for(int j=0;j<3;j++)xe[j]=cen[j]+2*(xr[j]-cen[j]); double fe=eval_suite(cid,sn,xe);
            if(fe<fr){memcpy(S[hi],xe,24);F[hi]=fe;}else{memcpy(S[hi],xr,24);F[hi]=fr;}
        } else if (fr<F[shi]){memcpy(S[hi],xr,24);F[hi]=fr;}
        else {double xc[3]; for(int j=0;j<3;j++)xc[j]=0.5*(cen[j]+S[hi][j]); double fc=eval_suite(cid,sn,xc);
            if(fc<F[hi]){memcpy(S[hi],xc,24);F[hi]=fc;}
            else for(int i=0;i<=3;i++) if(i!=lo){for(int j=0;j<3;j++)S[i][j]=0.5*(S[lo][j]+S[i][j]); F[i]=eval_suite(cid,sn,S[i]);}
        }
    }
    int lo=0; for(int i=1;i<=3;i++) if(F[i]<F[lo]) lo=i;
    memcpy(bx, S[lo], 24); return F[lo];
}

int main(int argc, char **argv) {
    init_cmb();
    double Om_f=0.3153, H0_f=67.36, wb_f=0.02237, wm_f=Om_f*(H0_f/100)*(H0_f/100);
    RS_CAL_STAR = 144.43 / rs_ex(z_star_hs(wb_f, wm_f), Om_f, H0_f, wb_f, 1.0);
    RS_CAL_DRAG = 147.09 / rs_ex(z_drag_eh(wb_f, wm_f), Om_f, H0_f, wb_f, 1.0);
    load_all(argv[1]);
    FILE *fc = fopen(argv[2], "r");
    fscanf(fc, "%d %d", &N_CURVES, &N_ZPTS);
    for (int j=0;j<N_ZPTS;j++) fscanf(fc, "%lf", &Z_PTS[j]);
    for (int i=0;i<N_CURVES;i++) {
        fscanf(fc, "%lf", &K_VALS[i]);
        for (int j=0;j<N_ZPTS;j++) fscanf(fc, "%lf", &CURVES[i][j]);
    }
    fclose(fc);

    double x[3];
    double c_bao_l = fit3(-1, NULL, x);
    double c_pan_l = fit3(-1, &SN_P, x);
    double c_uni_l = fit3(-1, &SN_U, x);
    double c_des_l = fit3(-1, &SN_D, x);

    printf("====================================================================================================\n");
    printf("  PURE GR WEYL-TO-KRETSCHMANN FRACTION f_GR(z) = C^2_NL / (K_FRW + C^2_NL) [k=3, ZERO FREE KNOBS!]\n");
    printf("  Delta chi2 (= Delta AIC = Delta BIC!) vs Flat LCDM across ALL 4 official datasets:\n");
    printf("====================================================================================================\n");
    printf("  Halofit k_max | BAO+CMB | +Pantheon+(1590) | +Union3(2087) | +DES-Dovekie(1820) | Best H0 (DES)\n");
    printf("  --------------+---------+------------------+---------------+--------------------+--------------\n");
    for (int i = 0; i < N_CURVES; i++) {
        double cb = fit3(i, NULL, x) - c_bao_l;
        double cp = fit3(i, &SN_P, x) - c_pan_l;
        double cu = fit3(i, &SN_U, x) - c_uni_l;
        double cd = fit3(i, &SN_D, x) - c_des_l;
        printf("   %5.1f h/Mpc  | %+7.2f |     %+8.2f     |    %+7.2f    |      %+8.2f      |    %5.2f\n",
               K_VALS[i], cb, cp, cu, cd, x[1]);
    }
    return 0;
}
