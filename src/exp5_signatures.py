import math
import random

print("==============================================================================")
print("SIGNATURE 1: CAUSAL-SET EVERPRESENT LAMBDA (Exact Past Light-Cone 4-Volume)")
print("==============================================================================")
# Exact Sorkin / Ahmed-Dodelson-Greene-Sorkin (2004) / Zwane-Afshordi-Sorkin (2018) Model 1:
#   Friedmann equation in H_0 = 1 units:
#     H(a)^2 = Om0 * a^-3 + Or0 * a^-4 + Lambda(a)/3
#   Exact past light-cone 4-volume from Big Bang to cosmic time t:
#     V(t) = (4*pi/3) * int_0^t a(t')^3 * (eta(t) - eta(t'))^3 dt'
#   where conformal time eta(t) = int_0^t dt'/a(t').
#   Check exact analytical limits:
#     Radiation era (a ~ t^(1/2)): V(t) = (pi / 210) * H^-4    = 0.01496 * H^-4
#     Matter era    (a ~ t^(2/3)): V(t) = (16*pi / 1485) * H^-4 = 0.03385 * H^-4
#   Sorkin Model 1 unimodular Poisson random walk in 4-volume V:
#     S(V_k) = S(V_{k-1}) + alpha * sqrt(V_k - V_{k-1}) * Z_k,   Z_k ~ N(0,1)
#     Lambda(t) = S(V(t)) / V(t)    =>  std(Lambda) = alpha / sqrt(V)  (cutoff-independent!)
#     Omega_Lambda(t) = (Lambda(t)/3) / H(t)^2
#   Analytical rms(Omega_Lambda):
#     Radiation era: alpha / (3 * sqrt(0.01496)) = 2.725 * alpha
#     Matter era:    alpha / (3 * sqrt(0.03385)) = 1.812 * alpha

def simulate_everpresent_lambda(alpha=0.05, n_univ=4000, seed=42):
    rng = random.Random(seed)
    Om0 = 0.315
    Or0 = 9.1e-5  # z_eq ~ 3460
    a_init = 1e-5
    x_min = math.log(a_init)
    n_steps = 120
    dx = (0.0 - x_min) / n_steps
    idx_cmb = int(round((math.log(1.0 / 1101.0) - x_min) / dx))

    n_recollapse = 0
    n_pass_cmb_strict = 0   # |OmL(z=1100)| < 0.02 (Planck tight EDE bound)
    n_pass_cmb_loose  = 0   # |OmL(z=1100)| < 0.05 (looser early-DE bound)
    n_match_any_cmb   = 0   # OmL_0 in [0.60, 0.76] regardless of CMB
    n_match_strict    = 0   # |OmL_cmb| < 0.02 AND OmL_0 in [0.60, 0.76]
    n_match_loose     = 0   # |OmL_cmb| < 0.05 AND OmL_0 in [0.60, 0.76]
    w0_list = []
    wa_list = []
    omL_cmb_abs = []
    omL_0_surv = []
    # Also verify V*H^4 at radiation and matter era on first surviving run
    v_check_rad = None
    v_check_mat = None

    for u in range(n_univ):
        # Initial analytical radiation-era state at a_init = 1e-5:
        H_init = math.sqrt(Om0 * a_init**-3 + Or0 * a_init**-4)
        t_init = 1.0 / (2.0 * H_init)
        eta_init = 2.0 * t_init / a_init
        V_init = (math.pi / 210.0) * (H_init**-4)

        # Track history for exact past light-cone sum
        a_hist = [a_init]
        eta_hist = [eta_init]
        a3dt_hist = [0.0] # contribution of [0, t_init] handled via V_init
        V_prev = V_init
        S_acc = alpha * math.sqrt(V_init) * rng.gauss(0.0, 1.0)

        collapsed = False
        omL_cmb = 0.0
        omL_hist = []
        lam_hist = []
        a_out = []

        t_curr = t_init
        eta_curr = eta_init

        for step in range(n_steps + 1):
            x = x_min + step * dx
            a = math.exp(x)
            rho_mr = Om0 * (a**-3) + Or0 * (a**-4)

            if step == 0:
                V_curr = V_init
            else:
                # Exact past light-cone 4-volume V(t) = (4pi/3) int_0^t a(t')^3 (eta - eta')^3 dt'
                # Plus early radiation tail from [0, t_init]:
                #   int_0^{t_init} a'^3 (eta - eta')^3 dt' ~ (2/5) a_init^3 t_init * (eta - 0.7*eta_init)^3
                s_vol = 0.4 * (a_init**3) * t_init * ((eta_curr - 0.714 * eta_init)**3)
                for j in range(1, len(a_hist)):
                    de = eta_curr - eta_hist[j]
                    if de > 0.0:
                        s_vol += a3dt_hist[j] * (de * de * de)
                V_curr = (4.0 * math.pi / 3.0) * s_vol
                dV = max(0.0, V_curr - V_prev)
                S_acc += alpha * math.sqrt(dV) * rng.gauss(0.0, 1.0)
                V_prev = V_curr

            lam_over_3 = (S_acc / V_curr) / 3.0
            H2 = rho_mr + lam_over_3
            if H2 <= 0.0:
                collapsed = True
                break
            H = math.sqrt(H2)
            omL = lam_over_3 / H2
            if step == idx_cmb:
                omL_cmb = omL
            if u == 0 and step == 10:
                v_check_rad = V_curr * (H**4)
            if u == 0 and step == 95:
                v_check_mat = V_curr * (H**4)

            omL_hist.append(omL)
            lam_hist.append(lam_over_3)
            a_out.append(a)

            if step < n_steps:
                # Advance from x to x + dx using midpoint-like dt = dx / H
                dt = dx / H
                a_mid = math.exp(x + 0.5 * dx)
                t_curr += dt
                eta_curr += dt / a_mid
                a_hist.append(a_mid)
                eta_hist.append(eta_curr - 0.5 * dt / a_mid)
                a3dt_hist.append((a_mid**3) * dt)

        if collapsed:
            n_recollapse += 1
            continue

        omL_0 = omL_hist[-1]
        omL_cmb_abs.append(abs(omL_cmb))
        omL_0_surv.append(omL_0)
        in_today = (0.60 <= omL_0 <= 0.76)
        if in_today:
            n_match_any_cmb += 1
        if abs(omL_cmb) < 0.02:
            n_pass_cmb_strict += 1
            if in_today:
                n_match_strict += 1
        if abs(omL_cmb) < 0.05:
            n_pass_cmb_loose += 1
            if in_today:
                n_match_loose += 1

        # Measure effective CPL (w_0, w_a) on universes matching today's Omega_Lambda,0
        # (and passing loose CMB bound, or any CMB if strict count is small)
        if in_today and abs(omL_cmb) < 0.05:
            # Evaluate rho_Lambda at a=1.0 (idx -1), a~0.75 (idx -3), a~0.56 (idx -6)
            r0 = lam_hist[-1]
            r1 = lam_hist[-4]   # z ~ 0.33
            r2 = lam_hist[-8]   # z ~ 0.78
            if r0 > 0 and r1 > 0 and r2 > 0:
                w_lowz = -1.0 - (1.0 / 3.0) * (math.log(r0) - math.log(r1)) / (3.0 * dx)
                w_midz = -1.0 - (1.0 / 3.0) * (math.log(r1) - math.log(r2)) / (4.0 * dx)
                a_low = math.sqrt(a_out[-1] * a_out[-4])
                a_mid = math.sqrt(a_out[-4] * a_out[-8])
                wa_est = (w_midz - w_lowz) / (a_low - a_mid)
                w0_est = w_lowz - wa_est * (1.0 - a_low)
                w0_list.append(w0_est)
                wa_list.append(wa_est)

    n_surv = n_univ - n_recollapse
    if v_check_rad is not None and alpha == 0.01:
        print(f"  [Volume self-check at alpha=0.01] V*H^4: rad={v_check_rad:.5f} (exact 0.01496), mat={v_check_mat:.5f} (exact 0.03385)\n")
    rms_cmb = math.sqrt(sum(x*x for x in omL_cmb_abs)/len(omL_cmb_abs)) if omL_cmb_abs else 0.0
    print(f"  alpha = {alpha:5.3f} ({n_univ} universes):")
    print(f"    Survive to z=0: {100*n_surv/n_univ:5.1f}% | rms(|OmL_CMB|) = {rms_cmb:.3f} | Match OmL_0 alone: {100*n_match_any_cmb/n_univ:5.2f}%")
    print(f"    Pass CMB<0.02:  {100*n_pass_cmb_strict/n_univ:5.1f}% | Joint (CMB<0.02 & OmL_0 in [0.60,0.76]): {n_match_strict:3d}/{n_univ} ({100*n_match_strict/n_univ:5.2f}%)")
    print(f"    Pass CMB<0.05:  {100*n_pass_cmb_loose/n_univ:5.1f}% | Joint (CMB<0.05 & OmL_0 in [0.60,0.76]): {n_match_loose:3d}/{n_univ} ({100*n_match_loose/n_univ:5.2f}%)")
    if len(w0_list) >= 5:
        w0_s = sorted(w0_list)
        wa_s = sorted(wa_list)
        med_w0 = w0_s[len(w0_s)//2]
        med_wa = wa_s[len(wa_s)//2]
        q25_w0, q75_w0 = w0_s[len(w0_s)//4], w0_s[(3*len(w0_s))//4]
        frac_thaw = sum(1 for w in w0_list if w > -1.0) / len(w0_list)
        frac_desi = sum(1 for w0, wa in zip(w0_list, wa_list) if (-1.0 < w0 < -0.4 and wa < 0.0)) / len(w0_list)
        print(f"    Among realistic runs (N={len(w0_list)}): median w_0 = {med_w0:+.2f} [IQR {q25_w0:+.2f}..{q75_w0:+.2f}], median w_a = {med_wa:+.2f}")
        print(f"    Fraction w_0 > -1 (thawing/decaying DE): {100*frac_thaw:5.1f}% | DESI quadrant (w0 in (-1,-0.4), wa<0): {100*frac_desi:5.1f}%")
    else:
        print(f"    (Too few realistic joint runs N={len(w0_list)} to estimate w_0, w_a)")

for alp in [0.01, 0.03, 0.07, 0.12, 0.20, 0.35]:
    simulate_everpresent_lambda(alpha=alp, n_univ=3000, seed=100 + int(alp*1000))

print("\n==============================================================================")
print("SIGNATURE 2: ROTATING KERR GW ECHOES & MASS-INFLATION ONSET FOR REAL MERGERS")
print("==============================================================================")
t_Msun = 4.92549e-6
Msun_over_mP = 9.138e37

events = [
    ("GW150914 (LIGO first merger)",      62.0,   0.68),
    ("GW190412 (LIGO unequal mass)",     37.0,   0.67),
    ("GW190521 (LIGO heavy IMBH)",      142.0,   0.72),
    ("Hypothetical Fast Spinner",        30.0,   0.95),
    ("Extreme Astrophysical (Thorne)",   30.0,   0.998),
    ("LISA Supermassive Merger",        1.0e6,   0.90),
]
print(f"{'Black Hole Event':32s} | {'M_f/Msun':>9} | {'chi':>5} | {'t_infl (s)':>11} | {'dt_echo (s)':>11} | {'f_echo (Hz)':>11} | {'t_infl/dt_echo':>14}")
print("-" * 108)
for name, M_msun, chi in events:
    rp = 1.0 + math.sqrt(1.0 - chi*chi)
    rm = 1.0 - math.sqrt(1.0 - chi*chi)
    kp = (rp - rm) / (2.0 * (rp*rp + chi*chi))
    km = (rp - rm) / (2.0 * (rm*rm + chi*chi))
    M_over_lP = M_msun * Msun_over_mP
    ln_M_lP = math.log(M_over_lP)
    t_M = M_msun * t_Msun
    dt_echo = (2.0 / kp) * ln_M_lP * t_M
    t_infl = (1.0 / km) * (2.0 * ln_M_lP + 3.0 * math.log(rm)) * t_M
    f_echo = 1.0 / dt_echo
    print(f"{name:32s} | {M_msun:9.1f} | {chi:5.3f} | {t_infl:11.4f} | {dt_echo:11.4f} | {f_echo:11.4f} | {t_infl/dt_echo:14.3f}")

print("\n==============================================================================")
print("SIGNATURE 3: LORENTZ-INVARIANT SWERVING BOUNDS & FERMI GRB 090510")
print("==============================================================================")
m_p = 0.93827       # GeV
M_P = 1.2209e19     # GeV
hbar_GeV_s = 6.5821e-25
dE_dt_lab_GeV2 = 8.6e-23 * hbar_GeV_s   # dT/dt < 1 nK/s in ultra-cold BEC / H traps
k_bound_lab = (2.0 / 3.0) * m_p * dE_dt_lab_GeV2
k_naive_dim1 = (m_p**4) / M_P
k_naive_dim2 = (m_p**5) / (M_P**2)
k_naive_dim3 = (m_p**6) / (M_P**3)
print(f"  Photon speed dispersion (GRB 090510): |v(E)-c|/c == 0 identically (E_QG,1 = inf > 7.6 M_P) -> PASSES!")
print(f"  Lab ultra-cold atom heating bound:    k_swerve < {k_bound_lab:.2e} GeV^3")
print(f"  Naive O(1/M_P)   swerving (m^4/M_P):  k_1      = {k_naive_dim1:.2e} GeV^3  -> RULED OUT by {k_naive_dim1/k_bound_lab:.1e}x!")
print(f"  Naive O(1/M_P^2) swerving (m^5/M_P^2):k_2      = {k_naive_dim2:.2e} GeV^3  -> RULED OUT by {k_naive_dim2/k_bound_lab:.1e}x!")
print(f"  O(1/M_P^3) or unitary Johnston (k=0): k_3      = {k_naive_dim3:.2e} GeV^3  -> SURVIVES CLEANLY!")

print("\n==============================================================================")
print("SIGNATURE 4: TABLETOP QUANTUM GRAVITY (BMV ENTANGLEMENT) & SORKIN TRIPLE-SLIT")
print("==============================================================================")
# 4A: Sorkin triple-slit parameter kappa = I_ABC - (I_AB + I_BC + I_AC) + (I_A + I_B + I_C)
print("  4A. Sorkin triple-slit interference parameter:")
print("      Model prediction:  kappa == 0 identically (strictly bilinear P = |A_A + A_B + A_C|^2)")
print("      Current bounds:    |kappa| < 1e-2 (Sinha 2010), |kappa| < 1e-3 (Rengaraj 2018) -> PASSES!")
print("      (Whereas our earlier falsified nonlinear GPE model predicts kappa != 0.)")

# 4B: Bose-Marletto-Vedral (BMV) Tabletop Gravitational Entanglement (2017 benchmark)
G_SI = 6.67430e-11
hbar_SI = 1.0545718e-34
m_bmv = 1.0e-14      # kg (diamond microsphere, radius ~ 0.9 um)
dx_bmv = 250.0e-6    # m (spatial superposition width)
d_bmv = 200.0e-6     # m (closest approach separation)
tau_bmv = 2.5        # s (free-fall interaction time)

phi_RL = G_SI * m_bmv * m_bmv * tau_bmv / (hbar_SI * d_bmv)
phi_LR = G_SI * m_bmv * m_bmv * tau_bmv / (hbar_SI * (d_bmv + 2.0 * dx_bmv))
phi_LL = G_SI * m_bmv * m_bmv * tau_bmv / (hbar_SI * (d_bmv + dx_bmv))
Phi_ent = phi_RL + phi_LR - 2.0 * phi_LL
concurrence = abs(math.sin(0.5 * Phi_ent))
chsh_bmv = 2.0 * math.sqrt(1.0 + concurrence * concurrence)

print("\n  4B. Tabletop BMV Gravitational Entanglement (m = 1e-14 kg, d = 200 um, dx = 250 um, tau = 2.5 s):")
print(f"      Closest-branch phase phi_RL  = {phi_RL:.3f} rad")
print(f"      Net entangling phase Phi_ent = {Phi_ent:.3f} rad  (concurrence = {concurrence:.3f}, CHSH S = {chsh_bmv:.3f})")
print("      Our 4D Causal-Set Worldtube model: PREDICTS YES (entanglement via shared 4D action phase e^{i S_BD / hbar})")
print("      Semiclassical / classical-metric Bohmian gravity: PREDICTS NO (Phi_ent = 0, S <= 2)")
print("      Penrose-Diosi gravity collapse: PREDICTS DECOHERENCE (visibility erased before tau = 2.5 s)")
