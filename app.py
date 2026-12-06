"""
MINI-PROJET GSR1 - ENSA Tanger (Mod-M115)
Propagation d'une onde électromagnétique à l'interface air–solution aqueuse de NaCl
Étude des coefficients de Fresnel (Γ, T, R, T') et application au dosage d'une solution saline

Notations conformes au cours M115 (Chapitres 1, 2 et 3 — Prof. A. El Mamouni) :
- Impédances intrinsèques : η0 (air/vide) et η (solution dissipative)
- Coefficients de Fresnel en amplitude : Γ = (η - η0)/(η + η0) et T = 2η/(η + η0)
- Coefficients en énergie (puissance) : R = |Γ|² et T' = Re(η0/η)·|T|² avec R + T' = 1
- Constante de propagation : γ = α + jβ  ;  Épaisseur de pénétration : δ = 1/α
- Permittivité relative complexe : ε_r = ε' - j(ε'' + σ/(ωε0)) = ε' - j·ε''_eff
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.widgets import Slider, Button, RadioButtons

# ==============================================================================
# 1. CONSTANTES PHYSIQUES ET MODÈLE DE PERMITTIVITÉ (STOGRYN 1971, T = 25 °C)
# ==============================================================================
EPS0 = 8.854187817e-12            # Permittivité du vide ε0 (F/m)
MU0 = 4.0 * np.pi * 1e-7          # Perméabilité du vide μ0 (H/m)
C0 = 1.0 / np.sqrt(MU0 * EPS0)    # Célérité de la lumière c (m/s)
ETA0 = np.sqrt(MU0 / EPS0)        # Impédance intrinsèque du vide η0 (~376.73 Ω)
EPS_INF = 4.9                     # Permittivité optique de l'eau à très haute fréquence
T_REF = 25.0                      # Température de référence (°C)


def proprietes_solution_nacl(f_hz, C_mol_L):
    """
    Calcule les propriétés électromagnétiques d'une solution aqueuse de NaCl à 25 °C
    selon le modèle empirique de Stogryn (1971) / Klein & Swift (1977),
    ainsi que les grandeurs de propagation et les coefficients de Fresnel en incidence normale
    avec les notations du cours M115 (η0, η, Γ, T, R, T', γ = α + jβ, δ = 1/α).

    Convention harmonique : exp(+j * omega * t)
    """
    f_hz = np.asarray(f_hz, dtype=float)
    C = np.asarray(C_mol_L, dtype=float)

    # 1. Permittivité statique de l'eau pure à 25 °C (78.29) et correction saline a(N)
    eps_s_w = (87.74
               - 0.4008 * T_REF
               + 9.398e-4 * (T_REF ** 2)
               - 1.410e-6 * (T_REF ** 3))
    a_N = 1.0 - 0.2551 * C + 5.151e-2 * (C ** 2) - 6.889e-3 * (C ** 3)
    eps_s = eps_s_w * a_N

    # 2. Temps de relaxation dipolaire à 25 °C (8.10 ps) et correction saline b(N, T)
    two_pi_tau_w = (1.1109e-10
                    - 3.824e-12 * T_REF
                    + 6.938e-14 * (T_REF ** 2)
                    - 5.096e-16 * (T_REF ** 3))
    tau_w = two_pi_tau_w / (2.0 * np.pi)
    b_N = (1.0
           + 0.1463e-2 * T_REF * C
           - 0.04896 * C
           - 0.02967 * (C ** 2)
           + 5.644e-3 * (C ** 3))
    tau = tau_w * b_N

    # 3. Conductivité ionique σ(C, 25 °C) en S/m
    sigma = C * (10.394
                 - 2.3776 * C
                 + 0.68258 * (C ** 2)
                 - 0.13538 * (C ** 3)
                 + 1.0086e-2 * (C ** 4))

    # 4. Permittivité relative complexe : ε_r = ε' - j·(ε''_Debye + σ/(ωε0))
    omega = 2.0 * np.pi * f_hz
    eps_debye = EPS_INF + (eps_s - EPS_INF) / (1.0 + 1j * omega * tau)
    eps_r = eps_debye - 1j * sigma / (omega * EPS0)

    # 5. Constante de propagation γ = α + jβ, épaisseur de pénétration δ et impédance η
    n_complex = np.sqrt(eps_r)                # Indice complexe : Re(n) > 0, Im(n) < 0
    k0 = omega / C0                           # Nombre d'onde dans l'air k0 = ω/c (rad/m)
    gamma = 1j * k0 * n_complex               # γ = α + jβ (Chapitre 2)
    alpha = np.real(gamma)                    # Constante d'atténuation α (Np/m)
    beta = np.imag(gamma)                     # Constante de phase β (rad/m)
    delta = 1.0 / np.maximum(alpha, 1e-30)    # Épaisseur de pénétration δ = 1/α (m)
    eta = (1j * omega * MU0) / gamma          # Impédance complexe η = jωμ0/γ = η0/√ε_r (Ω)

    # 6. Coefficients de Fresnel en amplitude sous incidence normale (Chapitres 1 & 2)
    Gamma = (eta - ETA0) / (eta + ETA0)       # Coefficient de réflexion Γ = E_r^0 / E_i^0
    T_amp = (2.0 * eta) / (eta + ETA0)        # Coefficient de transmission T = E_t^0 / E_i^0

    # 7. Coefficients de Fresnel en énergie (vecteur de Poynting moyen <S>)
    R = np.abs(Gamma) ** 2                                  # Réflectance R = <S_r>/<S_i> = |Γ|²
    T_prime = (np.abs(T_amp) ** 2) * np.real(ETA0 / eta)    # Transmittance T' = <S_t>/<S_i>

    return {
        "eps_s": eps_s,
        "tau": tau,
        "sigma": sigma,
        "eps_r": eps_r,
        "eps_prime": np.real(eps_r),
        "eps_second": -np.imag(eps_r),
        "n_complex": n_complex,
        "eta": eta,
        "k0": k0,
        "gamma": gamma,
        "alpha": alpha,
        "beta": beta,
        "delta": delta,
        "Gamma": Gamma,
        "T_amp": T_amp,
        "R": R,
        "T_prime": T_prime,
    }


def trouver_frequence_optimale():
    """
    Recherche la fréquence optimale f_opt maximisant la sensibilité S(f) = |∂|Γ|/∂C|
    autour de C0 = 0.10 mol/L sur la bande [10 MHz, 50 GHz].
    """
    freqs = np.logspace(7, 10.7, 3000)
    G_09 = np.abs(proprietes_solution_nacl(freqs, 0.09)["Gamma"])
    G_11 = np.abs(proprietes_solution_nacl(freqs, 0.11)["Gamma"])
    S_G = np.abs(G_11 - G_09) / 0.02
    idx_opt = int(np.argmax(S_G))
    return freqs, S_G, freqs[idx_opt], S_G[idx_opt]


def format_freq(f_hz):
    if f_hz >= 1e9:
        return f"{f_hz / 1e9:.3f} GHz"
    return f"{f_hz / 1e6:.1f} MHz"


# ==============================================================================
# 2. PRÉ-CALCULS STATIQUES (POUR FLUIDITÉ MAXIMALE DES CURSEURS)
# ==============================================================================
_, _, F_OPT_HZ, S_MAX = trouver_frequence_optimale()
FREQS_GRID = np.logspace(7, 10.7, 550)
FREQS_GHZ = FREQS_GRID / 1e9
SPEC_PURE = proprietes_solution_nacl(FREQS_GRID, 0.0)
SENS_GRID = np.abs(
    np.abs(proprietes_solution_nacl(FREQS_GRID, 0.11)["Gamma"])
    - np.abs(proprietes_solution_nacl(FREQS_GRID, 0.09)["Gamma"])
) / 0.02
DELTA_G_001 = np.abs(
    np.abs(proprietes_solution_nacl(FREQS_GRID, 0.11)["Gamma"])
    - np.abs(proprietes_solution_nacl(FREQS_GRID, 0.10)["Gamma"])
)
CONCS_DEMO = [0.00, 0.05, 0.08, 0.10, 0.12, 0.15]
COLORS_DEMO = ["#718096", "#3182ce", "#38a169", "#1a202c", "#dd6b20", "#c53030"]
G_CURVES_DEMO = [np.abs(proprietes_solution_nacl(FREQS_GRID, c_v)["Gamma"]) for c_v in CONCS_DEMO]

C_CAL = np.linspace(0.05, 0.15, 101)
C_PTS = np.arange(0.05, 0.151, 0.01)


# ==============================================================================
# 3. INITIALISATION DE L'INTERFACE RESPONSIVE MATPLOTLIB (BLITTING ULTRA-FLUIDE)
# ==============================================================================
plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 11.4,
    "axes.titleweight": "bold",
    "axes.titlepad": 7,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

BASE_W, BASE_H = 14.4, 8.6
fig = plt.figure(figsize=(BASE_W, BASE_H), facecolor="#ffffff")
try:
    fig.canvas.manager.set_window_title(
        "Mini-Projet GSR1 — Dosage NaCl par Coefficients de Fresnel (ENSA Tanger)"
    )
except Exception:
    pass

# Titre principal et bandeau de validation (cadre statique + texte blitted)
title_text = fig.text(
    0.5, 0.984,
    "Propagation d'une onde électromagnétique à l'interface air–solution aqueuse de NaCl",
    ha="center", va="top", fontsize=14.8, fontweight="bold", color="#1a2530"
)
banner_box = FancyBboxPatch(
    (0.085, 0.898), 0.83, 0.038,
    boxstyle="round,pad=0.004,rounding_size=0.010",
    transform=fig.transFigure, facecolor="#eef6fc", edgecolor="#2b6cb0", lw=1.2, zorder=1
)
fig.patches.append(banner_box)
banner_text = fig.text(
    0.5, 0.917, "", ha="center", va="center", fontsize=10.5, fontweight="bold",
    color="#1a202c", animated=True, zorder=2
)

# Panneau latéral gauche : Navigation (bien espacé sous le bandeau)
ax_radio = plt.axes([0.012, 0.635, 0.222, 0.195], facecolor="#f8fafc")
radio_title = ax_radio.set_title("Navigation", fontsize=12.2, fontweight="bold", pad=7)
radio_vues = RadioButtons(
    ax_radio,
    (
        "1. Ondes & Atténuation",
        "2. Spectre & Fresnel",
        "3. Sensibilité & f_opt",
        "4. Étalonnage & Dosage",
    ),
    active=0,
    activecolor="#2b6cb0"
)

# Panneau latéral gauche : Validation Physique (notations du cours M115)
ax_val = plt.axes([0.012, 0.215, 0.222, 0.340], facecolor="#f7fafc")
ax_val.set_xticks([])
ax_val.set_yticks([])
for spine in ax_val.spines.values():
    spine.set_edgecolor("#cbd5e0")
    spine.set_linewidth(1.1)

val_title = ax_val.set_title("Validation Physique", fontsize=12.2, fontweight="bold", pad=7)
f_opt_latex = (
    f"{F_OPT_HZ / 1e9:.3f}\\ \\mathrm{{GHz}}"
    if F_OPT_HZ >= 1e9
    else f"{F_OPT_HZ / 1e6:.1f}\\ \\mathrm{{MHz}}"
)
val_formulas_text = ax_val.text(
    0.065, 0.5,
    "• Continuité de $\\underline{E}$ :  $1 + \\Gamma = T$\n"
    "• Continuité de $\\underline{H}$ :  $\\frac{1 - \\Gamma}{\\eta_0} = \\frac{T}{\\eta}$\n"
    "• Conservation :  $R + T' = 1$\n"
    "• Milieu semi-infini :  $L > 3\\,\\delta$\n"
    "• Eau pure ($25\\,^\\circ\\mathrm{C}$) :\n"
    "   $\\varepsilon_s = 78{,}29$, $\\tau = 8{,}10\\ \\mathrm{ps}$\n"
    "   ($f_r = 19{,}65\\ \\mathrm{GHz}$)\n"
    f"• Fréquence opt. :  $f_{{\\mathrm{{opt}}}} \\approx {f_opt_latex}$",
    transform=ax_val.transAxes,
    va="center", ha="left", fontsize=11.6, linespacing=1.78, color="#1a202c"
)

# Zones graphiques principales alignées proprement avec le panneau gauche
RECT_TOP_FULL  = [0.292, 0.585, 0.691, 0.245]
RECT_TOP_LEFT  = [0.292, 0.585, 0.305, 0.245]
RECT_TOP_RIGHT = [0.675, 0.585, 0.308, 0.245]
RECT_BOT_LEFT  = [0.292, 0.242, 0.305, 0.228]
RECT_BOT_RIGHT = [0.675, 0.242, 0.308, 0.228]

ax_top = plt.axes(RECT_TOP_FULL)
ax_top_right = plt.axes(RECT_TOP_RIGHT)
ax_top_right.set_visible(False)
ax_bot_left = plt.axes(RECT_BOT_LEFT)
ax_bot_right = plt.axes(RECT_BOT_RIGHT)

# Sliders contextuels en bas à gauche (organisés selon la vue active)
SLIDER_2_POS = (
    [0.175, 0.112, 0.395, 0.028],
    [0.175, 0.044, 0.395, 0.028],
)
SLIDER_3_POS = (
    [0.175, 0.128, 0.395, 0.025],
    [0.175, 0.078, 0.395, 0.025],
    [0.175, 0.028, 0.395, 0.025],
)

ax_f     = plt.axes(SLIDER_2_POS[0])
ax_C     = plt.axes(SLIDER_2_POS[1])
ax_C_inc = plt.axes(SLIDER_3_POS[1])
ax_bruit = plt.axes(SLIDER_3_POS[2])

slider_f     = Slider(ax_f,     "log10(f [Hz])",      7.0, 10.7,  valinit=np.log10(F_OPT_HZ), valstep=0.005)
slider_C     = Slider(ax_C,     "Conc. C (mol/L)",    0.00, 0.20,  valinit=0.10,  valstep=0.002)
slider_C_inc = Slider(ax_C_inc, "C_inconnue (mol/L)", 0.050, 0.150, valinit=0.114, valstep=0.001)
slider_bruit = Slider(ax_bruit, "Bruit VNA σ_|Γ|",    0.0000, 0.0100, valinit=0.0020, valstep=0.0002)

SLIDERS = (slider_f, slider_C, slider_C_inc, slider_bruit)
for sl in SLIDERS:
    sl.drawon = False
    sl.poly.set_animated(True)
    sl.valtext.set_animated(True)
    if hasattr(sl, "_handle") and sl._handle is not None:
        sl._handle.set_animated(True)
    if hasattr(sl, "vline") and sl.vline is not None:
        sl.vline.set_visible(False)

# Boutons contextuels en bas à droite (2 boutons sans superposition)
RECT_BTN_TOP    = [0.675, 0.096, 0.308, 0.058]
RECT_BTN_BOTTOM = [0.675, 0.022, 0.308, 0.056]
RECT_BTN_CENTER = [0.675, 0.056, 0.308, 0.064]

ax_btn_opt = plt.axes(RECT_BTN_TOP)
btn_opt    = Button(ax_btn_opt, f"Aller à f_opt ({format_freq(F_OPT_HZ)})", color="#e6fffa", hovercolor="#b2f5ea")

ax_btn_ctx = plt.axes(RECT_BTN_BOTTOM)
btn_ctx    = Button(ax_btn_ctx, "Échelle spatiale z : Zoom solution (2.5·δ)", color="#ebf8ff", hovercolor="#bee3f8")

# État interne et cache d'artistes Matplotlib
rng = np.random.default_rng(42)
state = {
    "noise_z": rng.standard_normal(),
    "view_idx": 0,
    "wide_z": False,
    "scale": 1.0,
    "scale_w": 1.0,
    "cached_C": None,
    "spec_sal": None,
    "cached_f_cal": None,
    "cal_data": None,
    "bg": None,
    "in_full_draw": False,
}
artists = {}


def update_context_controls():
    """Affiche et organise les curseurs et boutons utiles pour la vue active."""
    view = state["view_idx"]

    # 1. Répartition des curseurs par vue
    if view in (0, 1):
        # Vues 1 & 2 : Fréquence f + Concentration C
        active_sliders = [slider_f, slider_C]
        positions = SLIDER_2_POS
    elif view == 2:
        # Vue 3 : Fréquence f + Bruit VNA
        active_sliders = [slider_f, slider_bruit]
        positions = SLIDER_2_POS
    else:
        # Vue 4 : Fréquence f + C_inconnue + Bruit VNA
        active_sliders = [slider_f, slider_C_inc, slider_bruit]
        positions = SLIDER_3_POS

    for sl in SLIDERS:
        is_vis = sl in active_sliders
        sl.ax.set_visible(is_vis)
        sl.set_active(is_vis)
        sl.eventson = is_vis

    for sl, rect in zip(active_sliders, positions):
        sl.ax.set_position(rect)

    # 2. Répartition des boutons à droite par vue
    if view == 0:
        ax_btn_opt.set_position(RECT_BTN_TOP)
        ax_btn_opt.set_visible(True)
        ax_btn_ctx.set_position(RECT_BTN_BOTTOM)
        ax_btn_ctx.set_visible(True)
        btn_ctx.set_active(True)
        btn_ctx.color = "#ebf8ff"
        btn_ctx.hovercolor = "#bee3f8"
        ax_btn_ctx.set_facecolor("#ebf8ff")
        if state["wide_z"]:
            btn_ctx.label.set_text("Échelle spatiale z : Étendue air (1.2·λ0)")
        else:
            btn_ctx.label.set_text("Échelle spatiale z : Zoom solution (2.5·δ)")
    elif view == 3:
        ax_btn_opt.set_position(RECT_BTN_TOP)
        ax_btn_opt.set_visible(True)
        ax_btn_ctx.set_position(RECT_BTN_BOTTOM)
        ax_btn_ctx.set_visible(True)
        btn_ctx.set_active(True)
        btn_ctx.color = "#edf2f7"
        btn_ctx.hovercolor = "#e2e8f0"
        ax_btn_ctx.set_facecolor("#edf2f7")
        btn_ctx.label.set_text("Nouveau tirage bruit aléatoire")
    else:
        ax_btn_opt.set_position(RECT_BTN_CENTER)
        ax_btn_opt.set_visible(True)
        ax_btn_ctx.set_visible(False)
        btn_ctx.set_active(False)


def get_spec_sal(C):
    if state["cached_C"] != C:
        state["cached_C"] = C
        state["spec_sal"] = proprietes_solution_nacl(FREQS_GRID, C)
    return state["spec_sal"]


def get_cal_data(f_hz):
    if state["cached_f_cal"] != f_hz:
        state["cached_f_cal"] = f_hz
        G_cal = np.abs(proprietes_solution_nacl(f_hz, C_CAL)["Gamma"])
        G_pts = np.abs(proprietes_solution_nacl(f_hz, C_PTS)["Gamma"])
        diffs = np.diff(G_cal)
        is_mono = bool(np.all(diffs > 0) or np.all(diffs < 0))
        state["cal_data"] = (G_cal, G_pts, is_mono)
    return state["cal_data"]


# ==============================================================================
# 4. CONSTRUCTION D'UNE VUE (UNIQUEMENT AU CHANGEMENT D'ONGLET)
# ==============================================================================
def build_view():
    ax_top.clear()
    ax_top_right.clear()
    ax_bot_left.clear()
    ax_bot_right.clear()
    artists.clear()

    update_context_controls()

    for ax in (ax_top, ax_top_right, ax_bot_left, ax_bot_right):
        ax.title.set_animated(False)
        ax.xaxis.set_animated(False)
        ax.yaxis.set_animated(False)

    sc = state["scale"]
    view = state["view_idx"]
    if view == 1:
        ax_top.set_position(RECT_TOP_LEFT)
        ax_top_right.set_visible(True)
    else:
        ax_top.set_position(RECT_TOP_FULL)
        ax_top_right.set_visible(False)

    if view == 0:
        l_inc, = ax_top.plot([], [], "--", color="#718096", lw=1.2, label="Onde incidente Ei (air)", animated=True)
        l_ref, = ax_top.plot([], [], ":", color="#dd6b20", lw=1.4, label="Onde réfléchie Er (air)", animated=True)
        l_tot, = ax_top.plot([], [], color="#2b6cb0", lw=2.2, label="Champ total air Ei + Er", animated=True)
        l_tra, = ax_top.plot([], [], color="#c53030", lw=2.2, label="Onde transmise Et (solution)", animated=True)
        l_envp, = ax_top.plot([], [], "--", color="#2f855a", lw=1.3, label="Enveloppe ±|Et⁰|·exp(-αz)", animated=True)
        l_envm, = ax_top.plot([], [], "--", color="#2f855a", lw=1.3, animated=True)
        ax_top.axvline(0.0, color="black", lw=1.8, label="Dioptre z = 0")
        v_dp = ax_top.axvline(0.0, color="#805ad5", linestyle="-.", lw=1.5, label="Épaisseur de peau δ", animated=True)
        ax_top.set_xlabel("Position z (cm)   [z < 0 : Air (η0)   |   z > 0 : Solution NaCl (η)]")
        ax_top.set_ylabel("Champ Re(E) (V/m)")
        ax_top.set_ylim(-2.1, 2.1)
        ax_top.legend(loc="upper right", ncol=2, fontsize=9.5 * sc)
        ax_top.title.set_animated(True)
        ax_top.xaxis.set_animated(True)

        l_pt, = ax_bot_left.plot([], [], color="#c53030", lw=2.2,
                                 label="Puissance transmise : $\\langle S_t(z)\\rangle / \\langle S_i\\rangle$ (%)", animated=True)
        l_pa, = ax_bot_left.plot([], [], color="#2f855a", lw=2.2,
                                 label="Puissance dissipée : $P_{\\mathrm{abs}}(z) / \\langle S_i\\rangle$ (%)", animated=True)
        h_pr = ax_bot_left.axhline(0.0, color="#dd6b20", linestyle="--", lw=1.6,
                                   label="Puissance réfléchie : $R = \\langle S_r\\rangle / \\langle S_i\\rangle$ (%)", animated=True)
        ax_bot_left.set_title("Bilan énergétique de Poynting $\\langle S \\rangle$ ($z > 0$)")
        ax_bot_left.set_xlabel("Profondeur z dans la solution (cm)")
        ax_bot_left.set_ylabel("Part de puissance (%)")
        ax_bot_left.set_ylim(0, 105)
        ax_bot_left.legend(loc="center right", fontsize=8.8 * sc)
        ax_bot_left.xaxis.set_animated(True)

        ax_bot_right.plot(FREQS_GHZ, SPEC_PURE["alpha"], "--", color="#718096", lw=1.5, label="α eau pure (Np/m)")
        l_al, = ax_bot_right.plot(FREQS_GHZ, SPEC_PURE["alpha"], color="#c53030", lw=2.2, label="α NaCl (Np/m)", animated=True)
        l_be, = ax_bot_right.plot(FREQS_GHZ, SPEC_PURE["beta"], color="#2b6cb0", lw=2.0, label="β phase (rad/m)", animated=True)
        v_f3 = ax_bot_right.axvline(1.0, color="#805ad5", linestyle=":", lw=1.6, animated=True)
        ax_bot_right.set_xscale("log")
        ax_bot_right.set_yscale("log")
        ax_bot_right.set_title("Constante de propagation γ(f) = α(f) + j·β(f)")
        ax_bot_right.set_xlabel("Fréquence f (GHz) [échelle log]")
        ax_bot_right.set_ylabel("α (Np/m) et β (rad/m)")
        ax_bot_right.legend(loc="upper left", fontsize=9.2 * sc)

        artists.update(dict(
            l_inc=l_inc, l_ref=l_ref, l_tot=l_tot, l_tra=l_tra,
            l_envp=l_envp, l_envm=l_envm, v_dp=v_dp,
            l_pt=l_pt, l_pa=l_pa, h_pr=h_pr,
            l_al=l_al, l_be=l_be, v_f3=v_f3,
        ))

    elif view == 1:
        l_G, = ax_top.plot(FREQS_GHZ, np.abs(SPEC_PURE["Gamma"]), color="#dd6b20", lw=2.2, label="|Γ(f)| réflexion (NaCl)", animated=True)
        l_Tamp, = ax_top.plot(FREQS_GHZ, np.abs(SPEC_PURE["T_amp"]), color="#2b6cb0", lw=2.2, label="|T(f)| transmission (NaCl)", animated=True)
        ax_top.plot(FREQS_GHZ, np.abs(SPEC_PURE["Gamma"]), "--", color="#718096", lw=1.4, label="|Γ(f)| eau pure")
        v1 = ax_top.axvline(1.0, color="#c53030", linestyle=":", lw=1.6, label="f active", animated=True)
        ax_top.set_xscale("log")
        ax_top.set_xlabel("Fréquence f (GHz)")
        ax_top.set_ylabel("Module |Γ|, |T|")
        ax_top.set_ylim(0.0, 1.05)
        ax_top.legend(loc="center right", fontsize=9.2 * sc)
        ax_top.title.set_animated(True)

        l_R, = ax_top_right.plot(FREQS_GHZ, SPEC_PURE["R"], color="#dd6b20", lw=2.2, label="Réflectance R(f) = |Γ|²", animated=True)
        l_Tp, = ax_top_right.plot(FREQS_GHZ, SPEC_PURE["T_prime"], color="#2b6cb0", lw=2.2, label="Transmittance T'(f)", animated=True)
        l_RTp, = ax_top_right.plot(FREQS_GHZ, SPEC_PURE["R"] + SPEC_PURE["T_prime"], "--", color="#2f855a", lw=1.9,
                                   label="Conservation R + T' = 1", animated=True)
        v2 = ax_top_right.axvline(1.0, color="#c53030", linestyle=":", lw=1.6, animated=True)
        ax_top_right.set_xscale("log")
        ax_top_right.set_title("Bilan énergétique au dioptre R(f) + T'(f) = 1")
        ax_top_right.set_xlabel("Fréquence f (GHz)")
        ax_top_right.set_ylabel("Coefficient en énergie")
        ax_top_right.set_ylim(-0.05, 1.12)
        ax_top_right.legend(loc="center left", fontsize=9.2 * sc, framealpha=0.95)

        ax_bot_left.plot(FREQS_GHZ, SPEC_PURE["eps_prime"], "--", color="#718096", lw=1.5, label="ε' eau pure")
        l_ep, = ax_bot_left.plot(FREQS_GHZ, SPEC_PURE["eps_prime"], color="#2b6cb0", lw=2.2, label="ε' NaCl", animated=True)
        v3 = ax_bot_left.axvline(1.0, color="#c53030", linestyle=":", lw=1.5, animated=True)
        ax_bot_left.set_xscale("log")
        ax_bot_left.set_title("Permittivité réelle ε'(f) (stockage)")
        ax_bot_left.set_xlabel("Fréquence f (GHz)")
        ax_bot_left.set_ylabel("ε'")
        ax_bot_left.legend(loc="lower left", fontsize=9.4 * sc)

        ax_bot_right.plot(FREQS_GHZ, SPEC_PURE["eps_second"], "--", color="#718096", lw=1.5, label="ε'' eau pure (Debye)")
        l_es, = ax_bot_right.plot(FREQS_GHZ, SPEC_PURE["eps_second"], color="#c53030", lw=2.2, label="ε''_eff NaCl", animated=True)
        v4 = ax_bot_right.axvline(1.0, color="#2b6cb0", linestyle=":", lw=1.5, animated=True)
        ax_bot_right.set_xscale("log")
        ax_bot_right.set_yscale("log")
        ax_bot_right.set_ylim(2e-2, 3e3)
        ax_bot_right.set_title("Pertes ε''_eff(f) = ε'' + σ/(ωε0)")
        ax_bot_right.set_xlabel("Fréquence f (GHz)")
        ax_bot_right.set_ylabel("ε''_eff")
        ax_bot_right.legend(loc="lower right", fontsize=9.4 * sc)

        artists.update(dict(
            l_G=l_G, l_Tamp=l_Tamp, l_R=l_R, l_Tp=l_Tp, l_RTp=l_RTp,
            l_ep=l_ep, l_es=l_es, v1=v1, v2=v2, v3=v3, v4=v4,
        ))

    elif view == 2:
        for c_val, col, g_curve in zip(CONCS_DEMO, COLORS_DEMO, G_CURVES_DEMO):
            lw_c = 2.4 if np.isclose(c_val, 0.10) else 1.5
            ls_c = "--" if c_val == 0.00 else "-"
            ax_top.plot(FREQS_GHZ, g_curve, linestyle=ls_c, color=col, lw=lw_c, label=f"C = {c_val:.2f} M")

        ax_top.axvline(F_OPT_HZ / 1e9, color="#2f855a", linestyle="-.", lw=1.8,
                       label=f"f_opt = {format_freq(F_OPT_HZ)}")
        v1 = ax_top.axvline(1.0, color="#805ad5", linestyle=":", lw=1.7, label="f active", animated=True)
        ax_top.set_xscale("log")
        ax_top.set_title("Comparaison des réponses fréquentielles |Γ(f)| pour différentes concentrations")
        ax_top.set_xlabel("Fréquence f (GHz)")
        ax_top.set_ylabel("Module |Γ|")
        ax_top.set_ylim(0.55, 1.01)
        ax_top.legend(loc="lower left", ncol=4, fontsize=9.2 * sc)

        ax_bot_left.plot(FREQS_GHZ, SENS_GRID, color="#2f855a", lw=2.2, label="S(f) = |∂|Γ|/∂C| à 0.10 M")
        ax_bot_left.scatter([F_OPT_HZ / 1e9], [S_MAX], color="#c53030", zorder=5,
                            label=f"Max à {format_freq(F_OPT_HZ)} ({S_MAX:.3f} L/mol)")
        v2 = ax_bot_left.axvline(1.0, color="#805ad5", linestyle=":", lw=1.6, animated=True)
        ax_bot_left.set_xscale("log")
        ax_bot_left.set_title("Critère 1 : Sensibilité S(f) autour de 0.10 mol/L")
        ax_bot_left.set_xlabel("Fréquence f (GHz)")
        ax_bot_left.set_ylabel("Sensibilité S (L/mol)")
        ax_bot_left.legend(loc="upper right", fontsize=9.2 * sc)

        ax_bot_right.plot(FREQS_GHZ, DELTA_G_001 * 1e3, color="#2b6cb0", lw=2.2,
                          label="|Δ|Γ|| pour ΔC = 0.01 M ($\\times 10^{-3}$)")
        h_noise = ax_bot_right.axhline(2.0, color="#c53030", linestyle="--", lw=1.7,
                                       label="Bruit VNA σ_|Γ| ($\\times 10^{-3}$)", animated=True)
        v3 = ax_bot_right.axvline(1.0, color="#805ad5", linestyle=":", lw=1.6, animated=True)
        ax_bot_right.set_xscale("log")
        ax_bot_right.set_title("Résolution 0.01 mol/L : Signal utile vs Bruit VNA")
        ax_bot_right.set_xlabel("Fréquence f (GHz)")
        ax_bot_right.set_ylabel("Variation ($\\times 10^{-3}$)")
        ax_bot_right.legend(loc="upper right", fontsize=9.2 * sc)

        artists.update(dict(v1=v1, v2=v2, v3=v3, h_noise=h_noise))

    elif view == 3:
        l_cal, = ax_top.plot(C_CAL, np.zeros_like(C_CAL), color="#2b6cb0", lw=2.3, label="Courbe d'étalonnage |Γ|(C)", animated=True)
        sc_pts = ax_top.scatter(C_PTS, np.zeros_like(C_PTS), color="#1a365d", s=36, zorder=4,
                                label="Points d'étalonnage (pas 0.01 M)", animated=True)
        h_rm = ax_top.axhline(0.0, color="#c53030", linestyle="--", lw=1.5, label="|Γ|_mesuré", animated=True)
        v_ce = ax_top.axvline(0.1, color="#2f855a", linestyle="-.", lw=1.7, label="C_estimée", animated=True)
        sc_true = ax_top.scatter([0.1], [0.0], color="#dd6b20", s=75, marker="D", zorder=6, label="C_vraie", animated=True)
        ax_top.set_xlabel("Concentration en NaCl C (mol/L)")
        ax_top.set_ylabel("Coefficient de réflexion |Γ|")
        ax_top.legend(loc="best", ncol=2, fontsize=9.4 * sc)
        ax_top.title.set_animated(True)
        ax_top.yaxis.set_animated(True)

        step_labels = [f"{C_PTS[i]:.2f}-{C_PTS[i+1]:.2f}" for i in range(len(C_PTS) - 1)]
        bars = ax_bot_left.bar(range(len(step_labels)), np.zeros(len(step_labels)),
                               color="#3182ce", alpha=0.85, label="|Δ|Γ|| par pas de 0.01 M")
        for rect in bars:
            rect.set_animated(True)
        h_bn = ax_bot_left.axhline(2.0, color="#c53030", linestyle="--", lw=1.7, label="Bruit VNA σ_|Γ|", animated=True)
        ax_bot_left.set_xticks(range(len(step_labels)))
        ax_bot_left.set_xticklabels(step_labels, rotation=38, ha="right", fontsize=8.5 * sc)
        ax_bot_left.set_title("Écart |Δ|Γ|| ($\\times 10^{-3}$) pour ΔC = 0.01 mol/L")
        ax_bot_left.set_ylabel("Δ|Γ| ($\\times 10^{-3}$)")
        ax_bot_left.legend(loc="upper right", fontsize=9.2 * sc)
        ax_bot_left.yaxis.set_animated(True)

        ax_bot_right.axis("off")
        txt_rep = ax_bot_right.text(
            0.02, 0.98, "", transform=ax_bot_right.transAxes,
            va="top", ha="left", fontsize=9.6 * sc, family="monospace",
            bbox=dict(boxstyle="round,pad=0.50", facecolor="#f0fff4", edgecolor="#2f855a", lw=1.3),
            animated=True
        )

        artists.update(dict(
            l_cal=l_cal, sc_pts=sc_pts, h_rm=h_rm, v_ce=v_ce, sc_true=sc_true,
            bars=bars, h_bn=h_bn, txt_rep=txt_rep,
        ))

    apply_fonts()
    state["bg"] = None


# ==============================================================================
# 5. RENDU INSTANTANÉ PAR BLITTING + MISE À JOUR DES DONNÉES
# ==============================================================================
def draw_animated_artists():
    """Dessine uniquement les éléments dynamiques visibles (sliders, bandeau, courbes)."""
    fig.draw_artist(banner_text)

    for sl in SLIDERS:
        if sl.ax.get_visible():
            sl.ax.draw_artist(sl.poly)
            if hasattr(sl, "_handle") and sl._handle is not None:
                sl.ax.draw_artist(sl._handle)
            sl.ax.draw_artist(sl.valtext)

    if not artists:
        return

    view = state["view_idx"]
    if view == 0:
        ax_top.draw_artist(ax_top.xaxis)
        ax_top.draw_artist(ax_top.title)
        for key in ("l_inc", "l_ref", "l_tot", "l_tra", "l_envp", "l_envm", "v_dp"):
            ax_top.draw_artist(artists[key])

        ax_bot_left.draw_artist(ax_bot_left.xaxis)
        for key in ("l_pt", "l_pa", "h_pr"):
            ax_bot_left.draw_artist(artists[key])

        for key in ("l_al", "l_be", "v_f3"):
            ax_bot_right.draw_artist(artists[key])

    elif view == 1:
        ax_top.draw_artist(ax_top.title)
        for key in ("l_G", "l_Tamp", "v1"):
            ax_top.draw_artist(artists[key])
        for key in ("l_R", "l_Tp", "l_RTp", "v2"):
            ax_top_right.draw_artist(artists[key])
        for key in ("l_ep", "v3"):
            ax_bot_left.draw_artist(artists[key])
        for key in ("l_es", "v4"):
            ax_bot_right.draw_artist(artists[key])

    elif view == 2:
        ax_top.draw_artist(artists["v1"])
        ax_bot_left.draw_artist(artists["v2"])
        ax_bot_right.draw_artist(artists["h_noise"])
        ax_bot_right.draw_artist(artists["v3"])

    elif view == 3:
        ax_top.draw_artist(ax_top.yaxis)
        ax_top.draw_artist(ax_top.title)
        for key in ("l_cal", "sc_pts", "h_rm", "v_ce", "sc_true"):
            ax_top.draw_artist(artists[key])

        ax_bot_left.draw_artist(ax_bot_left.yaxis)
        for rect in artists["bars"]:
            ax_bot_left.draw_artist(rect)
        ax_bot_left.draw_artist(artists["h_bn"])

        ax_bot_right.draw_artist(artists["txt_rep"])


def render_fast(full_redraw=False):
    if full_redraw or state["bg"] is None or not getattr(fig.canvas, "supports_blit", False):
        state["in_full_draw"] = True
        fig.canvas.draw()
        state["in_full_draw"] = False
        if getattr(fig.canvas, "supports_blit", False):
            state["bg"] = fig.canvas.copy_from_bbox(fig.bbox)
        draw_animated_artists()
        if getattr(fig.canvas, "supports_blit", False):
            fig.canvas.blit(fig.bbox)
        return

    fig.canvas.restore_region(state["bg"])
    draw_animated_artists()
    fig.canvas.blit(fig.bbox)


def update(_=None, full_redraw=False):
    f_hz = 10.0 ** slider_f.val
    C = slider_C.val
    C_inc = slider_C_inc.val
    sigma_noise = slider_bruit.val

    slider_f.valtext.set_text(format_freq(f_hz))
    slider_C.valtext.set_text(f"{C:.3f} mol/L")
    slider_C_inc.valtext.set_text(f"{C_inc:.3f} mol/L")
    slider_bruit.valtext.set_text(f"±{sigma_noise:.4f}")

    view = state["view_idx"]
    C_active = C_inc if view == 3 else C
    C_lbl = "C_inc" if view == 3 else "C"
    res = proprietes_solution_nacl(f_hz, C_active)

    err_E = np.abs((1.0 + res["Gamma"]) - res["T_amp"])
    err_H = np.abs((1.0 - res["Gamma"]) / ETA0 - res["T_amp"] / res["eta"])
    bilan_P = res["R"] + res["T_prime"]
    dp_mm = res["delta"] * 1e3

    banner_text.set_text(
        f"f = {format_freq(f_hz)}  |  {C_lbl} = {C_active:.3f} mol/L (σ = {res['sigma']:.3f} S/m)  |  "
        f"|Γ| = {np.abs(res['Gamma']):.4f} (∠{np.degrees(np.angle(res['Gamma'])):.1f}°)  |  "
        f"|T| = {np.abs(res['T_amp']):.4f}  |  R + T' = {bilan_P:.6f}  |  "
        f"δ = {dp_mm:.2f} mm (3δ = {3*dp_mm:.1f} mm)  |  "
        f"Err. E = {err_E:.1e} / H = {err_H:.1e}"
    )

    if not artists:
        build_view()
        full_redraw = True

    if view == 0:
        if state["wide_z"]:
            lambda_air = C0 / f_hz
            z_max = float(np.clip(1.2 * lambda_air, 0.05, 2.5))
        else:
            z_max = float(np.clip(2.5 * res["delta"], 0.03, 0.25))

        z_air = np.linspace(-z_max, 0.0, 220)
        z_sol = np.linspace(0.0, z_max, 250)

        E_inc = np.real(np.exp(-1j * res["k0"] * z_air))
        E_ref = np.real(res["Gamma"] * np.exp(+1j * res["k0"] * z_air))
        E_air_tot = E_inc + E_ref

        E_trans = np.real(res["T_amp"] * np.exp(-res["gamma"] * z_sol))
        env_pos = np.abs(res["T_amp"]) * np.exp(-res["alpha"] * z_sol)

        z_air_cm = z_air * 100.0
        z_sol_cm = z_sol * 100.0
        artists["l_inc"].set_data(z_air_cm, E_inc)
        artists["l_ref"].set_data(z_air_cm, E_ref)
        artists["l_tot"].set_data(z_air_cm, E_air_tot)
        artists["l_tra"].set_data(z_sol_cm, E_trans)
        artists["l_envp"].set_data(z_sol_cm, env_pos)
        artists["l_envm"].set_data(z_sol_cm, -env_pos)

        dp_cm = res["delta"] * 100.0
        artists["v_dp"].set_xdata([dp_cm, dp_cm])
        artists["v_dp"].set_visible(res["delta"] <= z_max)

        ax_top.set_xlim(-z_max * 100.0, z_max * 100.0)
        ax_top.set_title(
            f"Propagation spatiale et continuité de E au dioptre z = 0 (f = {format_freq(f_hz)}, C = {C:.3f} M)"
        )

        z_poy_max = float(np.clip(3.5 * res["delta"], 0.02, 0.30))
        z_poy = np.linspace(0.0, z_poy_max, 180)
        P_trans_z = res["T_prime"] * np.exp(-2.0 * res["alpha"] * z_poy) * 100.0
        P_abs_z = res["T_prime"] * (1.0 - np.exp(-2.0 * res["alpha"] * z_poy)) * 100.0
        artists["l_pt"].set_data(z_poy * 100.0, P_trans_z)
        artists["l_pa"].set_data(z_poy * 100.0, P_abs_z)
        r_pct = res["R"] * 100.0
        artists["h_pr"].set_ydata([r_pct, r_pct])
        ax_bot_left.set_xlim(0.0, z_poy_max * 100.0)

        spec_sal = get_spec_sal(C)
        artists["l_al"].set_ydata(spec_sal["alpha"])
        artists["l_be"].set_ydata(spec_sal["beta"])
        f_ghz = f_hz / 1e9
        artists["v_f3"].set_xdata([f_ghz, f_ghz])

    elif view == 1:
        spec_sal = get_spec_sal(C)
        f_ghz = f_hz / 1e9
        artists["l_G"].set_ydata(np.abs(spec_sal["Gamma"]))
        artists["l_Tamp"].set_ydata(np.abs(spec_sal["T_amp"]))
        artists["l_R"].set_ydata(spec_sal["R"])
        artists["l_Tp"].set_ydata(spec_sal["T_prime"])
        artists["l_RTp"].set_ydata(spec_sal["R"] + spec_sal["T_prime"])
        artists["l_ep"].set_ydata(spec_sal["eps_prime"])
        artists["l_es"].set_ydata(spec_sal["eps_second"])
        ax_top.set_title(f"Coefficients de Fresnel en amplitude |Γ|, |T| (C = {C:.3f} M)")
        for key in ("v1", "v2", "v3", "v4"):
            artists[key].set_xdata([f_ghz, f_ghz])

    elif view == 2:
        f_ghz = f_hz / 1e9
        for key in ("v1", "v2", "v3"):
            artists[key].set_xdata([f_ghz, f_ghz])
        n_val = sigma_noise * 1e3
        artists["h_noise"].set_ydata([n_val, n_val])

    elif view == 3:
        G_cal, G_pts, is_monotone = get_cal_data(f_hz)
        G_true = float(np.abs(proprietes_solution_nacl(f_hz, C_inc)["Gamma"]))
        G_meas = G_true + state["noise_z"] * sigma_noise

        if is_monotone:
            if G_cal[-1] > G_cal[0]:
                C_est = float(np.interp(G_meas, G_cal, C_CAL))
            else:
                C_est = float(np.interp(G_meas, G_cal[::-1], C_CAL[::-1]))
        else:
            C_est = float(C_CAL[int(np.argmin(np.abs(G_cal - G_meas)))])

        err_abs = abs(C_est - C_inc)
        err_rel = (err_abs / C_inc) * 100.0

        artists["l_cal"].set_ydata(G_cal)
        artists["sc_pts"].set_offsets(np.column_stack([C_PTS, G_pts]))
        artists["h_rm"].set_ydata([G_meas, G_meas])
        artists["v_ce"].set_xdata([C_est, C_est])
        artists["sc_true"].set_offsets(np.array([[C_inc, G_true]]))

        y_min = min(float(G_cal.min()), G_meas) - 0.005
        y_max = max(float(G_cal.max()), G_meas) + 0.005
        ax_top.set_ylim(y_min, y_max)
        etat_mono = "Monotone (sans ambiguïté)" if is_monotone else "NON MONOTONE (ambiguïté !)"
        ax_top.set_title(f"Courbe d'étalonnage |Γ|(C) à f = {format_freq(f_hz)} — {etat_mono}")

        step_dG = np.abs(np.diff(G_pts)) * 1e3
        for rect, h in zip(artists["bars"], step_dG):
            rect.set_height(float(h))
        n_val = sigma_noise * 1e3
        artists["h_bn"].set_ydata([n_val, n_val])
        ax_bot_left.set_ylim(0.0, max(float(step_dG.max()), n_val) * 1.22 + 0.2)

        if not is_monotone:
            verdict = "ÉCHEC : Courbe non monotone à cette fréquence\n(ambiguïté d'étalonnage)."
            box_col, edge_col = "#fff5f5", "#c53030"
        elif err_abs < 0.005:
            verdict = "SUCCÈS : Résolution 0.01 mol/L atteinte\n(erreur < 0.005 mol/L)."
            box_col, edge_col = "#f0fff4", "#2f855a"
        elif err_abs < 0.01:
            verdict = "LIMITE : Erreur proche de 0.01 mol/L\n(sensible au bruit instrumental)."
            box_col, edge_col = "#fffff0", "#d69e2e"
        else:
            verdict = "INSUFFISANT : Le bruit masque l'écart\nde 0.01 mol/L (|ΔC| ≥ 0.01 M)."
            box_col, edge_col = "#fff5f5", "#c53030"

        rapport_dosage = (
            f"RÉSULTATS DU DOSAGE SIMULÉ\n"
            f"────────────────────────────────────────\n"
            f"• Fréquence de mesure : {format_freq(f_hz)}\n"
            f"• Concentration vraie  : {C_inc:.4f} mol/L\n"
            f"• |Γ| théorique        : {G_true:.5f}\n"
            f"• |Γ| mesuré (+bruit)  : {G_meas:.5f}\n"
            f"• Concentration estimée: {C_est:.4f} mol/L\n"
            f"• Erreur absolue |ΔC|  : {err_abs:.4f} mol/L\n"
            f"• Erreur relative      : {err_rel:.2f} %\n"
            f"────────────────────────────────────────\n"
            f"{verdict}"
        )
        txt_rep = artists["txt_rep"]
        txt_rep.set_text(rapport_dosage)
        txt_rep.get_bbox_patch().set_facecolor(box_col)
        txt_rep.get_bbox_patch().set_edgecolor(edge_col)

    render_fast(full_redraw=full_redraw)


def apply_fonts():
    sc = state["scale"]
    sc_w = state["scale_w"]

    title_text.set_fontsize(14.8 * sc_w)
    banner_text.set_fontsize(10.5 * sc_w)
    radio_title.set_fontsize(12.2 * sc)
    val_title.set_fontsize(12.2 * sc)
    val_formulas_text.set_fontsize(11.6 * sc)

    for lbl in radio_vues.labels:
        lbl.set_fontsize(11.0 * sc)
        lbl.set_fontweight("medium")

    for sl in SLIDERS:
        sl.label.set_fontsize(11.0 * sc)
        sl.label.set_fontweight("bold")
        sl.valtext.set_fontsize(11.0 * sc)
        sl.valtext.set_fontweight("bold")

    for btn in (btn_opt, btn_ctx):
        btn.label.set_fontsize(10.6 * sc)
        btn.label.set_fontweight("bold")

    for ax in (ax_top, ax_top_right, ax_bot_left, ax_bot_right):
        ax.title.set_fontsize(11.4 * sc)
        ax.xaxis.label.set_fontsize(10.4 * sc)
        ax.yaxis.label.set_fontsize(10.4 * sc)
        ax.tick_params(labelsize=9.8 * sc)
        leg = ax.get_legend()
        if leg is not None:
            for t_leg in leg.get_texts():
                t_leg.set_fontsize(9.3 * sc)

    if "txt_rep" in artists:
        artists["txt_rep"].set_fontsize(9.6 * sc)


def on_draw(_event):
    """Recapture automatiquement l'arrière-plan statique après zoom/resize."""
    if state["in_full_draw"]:
        return
    if getattr(fig.canvas, "supports_blit", False):
        state["bg"] = fig.canvas.copy_from_bbox(fig.bbox)
        draw_animated_artists()


def on_resize(event):
    """Adapte dynamiquement toutes les polices quand la fenêtre change de taille."""
    w_in = event.width / fig.dpi
    h_in = event.height / fig.dpi
    sc = float(np.clip(min(w_in / BASE_W, h_in / BASE_H), 0.68, 1.40))
    sc_w = float(np.clip(w_in / BASE_W, 0.64, 1.35))
    state["bg"] = None
    if abs(sc - state["scale"]) < 0.02 and abs(sc_w - state["scale_w"]) < 0.02:
        return
    state["scale"] = sc
    state["scale_w"] = sc_w
    apply_fonts()


def on_radio_clicked(label):
    state["view_idx"] = int(label.strip()[0]) - 1
    build_view()
    update(full_redraw=True)


def on_slide(_val):
    update(full_redraw=False)


def on_opt_clicked(_event):
    slider_f.set_val(np.log10(F_OPT_HZ))
    update(full_redraw=False)


def on_ctx_clicked(_event):
    """Action contextuelle du bouton inférieur selon la vue active."""
    view = state["view_idx"]
    if view == 0:
        state["wide_z"] = not state["wide_z"]
        if state["wide_z"]:
            btn_ctx.label.set_text("Échelle spatiale z : Étendue air (1.2·λ0)")
        else:
            btn_ctx.label.set_text("Échelle spatiale z : Zoom solution (2.5·δ)")
        update(full_redraw=True)
    elif view == 3:
        state["noise_z"] = rng.standard_normal()
        update(full_redraw=False)


radio_vues.on_clicked(on_radio_clicked)
for sl in SLIDERS:
    sl.on_changed(on_slide)
fig.canvas.mpl_connect("draw_event", on_draw)
fig.canvas.mpl_connect("resize_event", on_resize)
btn_opt.on_clicked(on_opt_clicked)
btn_ctx.on_clicked(on_ctx_clicked)

# Premier rendu initial
build_view()
update(full_redraw=True)

if __name__ == "__main__":
    plt.show()