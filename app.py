import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="Propagation OEM & Dosage NaCl — ENSA Tanger",
    layout="wide",
)

# Style personnalisé pour rendre les boutons bien visibles
st.markdown(
    """
    <style>
    /* Bouton principal dans la sidebar (Aller à f_opt) : Bleu vif */
    section[data-testid="stSidebar"] button[kind="primary"] {
        background-color: #1d4ed8 !important;
        border-color: #1d4ed8 !important;
        color: #ffffff !important;
        font-weight: 600 !important;
    }
    section[data-testid="stSidebar"] button[kind="primary"]:hover {
        background-color: #1e40af !important;
        border-color: #1e40af !important;
    }
    /* Bouton principal dans la zone centrale (Nouveau tirage bruit) : Vert émeraude */
    section.main button[kind="primary"] {
        background-color: #047857 !important;
        border-color: #047857 !important;
        color: #ffffff !important;
        font-weight: 600 !important;
    }
    section.main button[kind="primary"]:hover {
        background-color: #065f46 !important;
        border-color: #065f46 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Constantes physiques (SI)
C0_LIGHT = 299792458.0
MU0 = 4.0 * np.pi * 1e-7
EPS0 = 1.0 / (MU0 * C0_LIGHT**2)
ETA0 = np.sqrt(MU0 / EPS0)
EPS_INF = 4.9


def debye_stogryn_params(C):
    """Paramètres diélectriques de Debye-Stogryn pour NaCl aqueux à T = 25 °C."""
    N = C
    eps_sw = 78.29
    a_eps = 1.0 - 0.2551 * N + 0.05151 * N**2 - 0.006889 * N**3
    eps_s = eps_sw * a_eps

    tau_w = 8.10e-12
    b_tau = 1.0 - 0.04896 * N + 0.02967 * N**2 - 0.005644 * N**3
    tau = tau_w * b_tau

    sigma = N * (
        10.394
        - 2.3776 * N
        + 0.68258 * N**2
        - 0.13538 * N**3
        + 0.010086 * N**4
    )
    return eps_s, tau, sigma


def solve_em(f, C):
    """Résout la propagation OEM et les coefficients de Fresnel à l'interface air-NaCl."""
    w = 2.0 * np.pi * f
    eps_s, tau, sigma = debye_stogryn_params(C)

    eps_r = (
        EPS_INF
        + (eps_s - EPS_INF) / (1.0 + 1j * w * tau)
        - 1j * sigma / (w * EPS0)
    )
    eps_prime = np.real(eps_r)
    eps_double_prime_eff = -np.imag(eps_r)

    sqrt_eps = np.sqrt(eps_r)
    gamma = 1j * (w / C0_LIGHT) * sqrt_eps
    alpha = np.real(gamma)
    beta = np.imag(gamma)
    delta = np.where(alpha > 0, 1.0 / alpha, np.inf)

    eta = ETA0 / sqrt_eps
    Gamma = (eta - ETA0) / (eta + ETA0)
    T = (2.0 * eta) / (eta + ETA0)

    R = np.abs(Gamma) ** 2
    T_prime = np.real(ETA0 / eta) * (np.abs(T) ** 2)

    return {
        "eps_s": eps_s,
        "tau": tau,
        "sigma": sigma,
        "eps_r": eps_r,
        "eps_prime": eps_prime,
        "eps_double_prime_eff": eps_double_prime_eff,
        "gamma": gamma,
        "alpha": alpha,
        "beta": beta,
        "delta": delta,
        "eta": eta,
        "Gamma": Gamma,
        "T": T,
        "R": R,
        "T_prime": T_prime,
    }


def fmt_freq(f: float) -> str:
    return f"{f / 1e9:.2f} GHz" if f >= 1e9 else f"{f / 1e6:.1f} MHz"


def set_f_opt():
    st.session_state.log_f = float(np.log10(144.0e6))


st.subheader("Propagation d'une onde électromagnétique à l'interface air–solution aqueuse de NaCl")
st.caption("ENSA Tanger — Filière GSR1 | Module : Propagation Libre | Réalisé par : Soulaimane Laabi")

with st.sidebar:
    st.header("Navigation")
    vue = st.radio(
        "Choisir une vue d'analyse :",
        [
            "1. Ondes & Atténuation (A & B)",
            "2. Spectre & Fresnel (Partie C)",
            "3. Sensibilité & f_opt (Partie D)",
            "4. Étalonnage & Dosage (Partie E)",
        ],
        key="vue_active",
    )

    st.divider()
    st.header("Paramètres physiques")

    if "log_f" not in st.session_state:
        st.session_state.log_f = float(np.log10(144.0e6))

    st.button(
        "Aller à f_opt (144.0 MHz)",
        on_click=set_f_opt,
        type="primary",
        use_container_width=True,
    )

    log_f = st.slider(
        "Fréquence (échelle log10)",
        min_value=7.0,
        max_value=float(np.log10(50e9)),
        step=0.001,
        key="log_f",
        format="%.3f",
    )
    f_val = 10.0**log_f
    st.info(f"Fréquence sélectionnée : **{fmt_freq(f_val)}**")

    C_val = st.slider(
        "Concentration C en NaCl (mol/L)",
        min_value=0.00,
        max_value=0.20,
        value=0.10,
        step=0.005,
        key="C_val",
        format="%.3f",
    )

    st.divider()
    st.subheader("Validation physique")
    st.markdown(
        """
        - **Continuité de $E$** : $1 + \\Gamma = T$
        - **Continuité de $H$** : $(1 - \\Gamma)/\\eta_0 = T/\\eta$
        - **Conservation** : $R + T' = 1$
        - **Milieu semi-infini** : $L > 3\\delta$
        - **Eau pure (25 °C)** : $\\varepsilon_s = 78{,}29$, $\\tau = 8{,}10\\,\\mathrm{ps}$
        """
    )

res = solve_em(f_val, C_val)
abs_G = float(np.abs(res["Gamma"]))
ang_G = float(np.angle(res["Gamma"], deg=True))
abs_T = float(np.abs(res["T"]))
delta_val = float(res["delta"])

col1, col2, col3 = st.columns(3)
col1.metric("Fréquence f", fmt_freq(f_val))
col2.metric("Conductivité σ", f"{res['sigma']:.3f} S/m")
col3.metric("Réflexion |Γ|", f"{abs_G:.4f}", f"{ang_G:.1f}°")

col4, col5 = st.columns(2)
col4.metric("Transmission |T|", f"{abs_T:.4f}")
col5.metric("Épaisseur de peau δ", f"{delta_val * 1000:.2f} mm")

st.divider()

f_grid = np.logspace(7, np.log10(50e9), 400)
res_grid_nacl = solve_em(f_grid, C_val)
res_grid_eau = solve_em(f_grid, 0.0)

# ==============================================================================
# VUE 1 : ONDES & ATTÉNUATION (PARTIES A & B)
# ==============================================================================
if vue.startswith("1."):
    z_max_cm = float(np.clip(delta_val * 250.0, 8.0, 25.0))
    z_air_cm = np.linspace(-z_max_cm, 0.0, 300)
    z_sol_cm = np.linspace(0.0, z_max_cm, 300)
    z_air = z_air_cm / 100.0
    z_sol = z_sol_cm / 100.0

    k0 = 2.0 * np.pi * f_val / C0_LIGHT
    Ei = np.real(np.exp(-1j * k0 * z_air))
    Er = np.real(res["Gamma"] * np.exp(1j * k0 * z_air))
    Etot_air = Ei + Er

    Et = np.real(res["T"] * np.exp(-res["gamma"] * z_sol))
    env = abs_T * np.exp(-res["alpha"] * z_sol)

    fig1, ax1 = plt.subplots(figsize=(11, 3.8))
    ax1.plot(z_air_cm, Ei, "--", color="gray", label="Onde incidente $E_i$ (air)")
    ax1.plot(z_air_cm, Er, ":", color="darkorange", label="Onde réfléchie $E_r$ (air)")
    ax1.plot(z_air_cm, Etot_air, color="royalblue", lw=2, label="Champ total air $E_i + E_r$")
    ax1.plot(z_sol_cm, Et, color="crimson", lw=2, label="Onde transmise $E_t$ (solution)")
    ax1.plot(z_sol_cm, env, "--", color="seagreen", lw=1.2, label="Enveloppe $\\pm |T|e^{-\\alpha z}$")
    ax1.plot(z_sol_cm, -env, "--", color="seagreen", lw=1.2)
    ax1.axvline(0.0, color="black", lw=1.5, label="Dioptre $z = 0$")
    if delta_val * 100.0 <= z_max_cm:
        ax1.axvline(delta_val * 100.0, color="purple", ls="-.", label=f"Épaisseur de peau $\\delta = {delta_val*100:.2f}$ cm")
    ax1.set_title(f"Propagation spatiale et continuité de Re(E) au dioptre (f = {fmt_freq(f_val)}, C = {C_val:.3f} mol/L)")
    ax1.set_xlabel("Position z (cm)   [z < 0 : Air  |  z > 0 : Solution NaCl]")
    ax1.set_ylabel("Champ électrique Re(E) (V/m)")
    ax1.set_ylim(-2.0, 2.0)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", ncol=2, fontsize=8.5)
    st.pyplot(fig1)
    plt.close(fig1)

    c_left, c_right = st.columns(2)
    with c_left:
        fig2, ax2 = plt.subplots(figsize=(6, 3.8))
        p_trans = res["T_prime"] * np.exp(-2.0 * res["alpha"] * z_sol) * 100.0
        p_abs = res["T_prime"] * (1.0 - np.exp(-2.0 * res["alpha"] * z_sol)) * 100.0
        p_ref = np.full_like(z_sol_cm, res["R"] * 100.0)
        ax2.plot(z_sol_cm, p_ref, "--", color="darkorange", lw=2, label="Puissance réfléchie $R$ (%)")
        ax2.plot(z_sol_cm, p_trans, color="crimson", lw=2, label="Puissance transmise $\\langle S_t \\rangle / \\langle S_i \\rangle$ (%)")
        ax2.plot(z_sol_cm, p_abs, color="seagreen", lw=2, label="Puissance dissipée $P_{\\mathrm{abs}} / \\langle S_i \\rangle$ (%)")
        ax2.set_title("Bilan énergétique de Poynting (z > 0)")
        ax2.set_xlabel("Profondeur z dans la solution (cm)")
        ax2.set_ylabel("Part de puissance (%)")
        ax2.set_ylim(0, 105)
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=8.5)
        st.pyplot(fig2)
        plt.close(fig2)

    with c_right:
        fig3, ax3 = plt.subplots(figsize=(6, 3.8))
        ax3.loglog(f_grid, res_grid_eau["alpha"], "--", color="gray", label="$\\alpha$ eau pure (Np/m)")
        ax3.loglog(f_grid, res_grid_nacl["alpha"], color="crimson", lw=2, label="$\\alpha$ NaCl (Np/m)")
        ax3.loglog(f_grid, res_grid_nacl["beta"], color="royalblue", lw=2, label="$\\beta$ phase (rad/m)")
        ax3.axvline(f_val, color="purple", ls=":", lw=1.5)
        ax3.set_title("Constante de propagation $\\gamma(f) = \\alpha(f) + j\\beta(f)$")
        ax3.set_xlabel("Fréquence f (Hz)")
        ax3.set_ylabel("$\\alpha$ (Np/m), $\\beta$ (rad/m)")
        ax3.grid(True, which="both", alpha=0.3)
        ax3.legend(fontsize=8.5)
        st.pyplot(fig3)
        plt.close(fig3)

# ==============================================================================
# VUE 2 : SPECTRE & FRESNEL (PARTIE C)
# ==============================================================================
elif vue.startswith("2."):
    c1, c2 = st.columns(2)
    with c1:
        fig1, ax1 = plt.subplots(figsize=(6, 3.6))
        ax1.semilogx(f_grid, np.abs(res_grid_nacl["Gamma"]), color="orangered", lw=2, label="$|\\Gamma(f)|$ réflexion (NaCl)")
        ax1.semilogx(f_grid, np.abs(res_grid_nacl["T"]), color="royalblue", lw=2, label="$|T(f)|$ transmission (NaCl)")
        ax1.semilogx(f_grid, np.abs(res_grid_eau["Gamma"]), "--", color="gray", label="$|\\Gamma(f)|$ eau pure")
        ax1.axvline(f_val, color="crimson", ls=":")
        ax1.set_title("Coefficients de Fresnel en amplitude")
        ax1.set_xlabel("Fréquence f (Hz)")
        ax1.set_ylabel("Module $|\\Gamma|$, $|T|$")
        ax1.set_ylim(0, 1.05)
        ax1.grid(True, which="both", alpha=0.3)
        ax1.legend(fontsize=8.5)
        st.pyplot(fig1)
        plt.close(fig1)

        fig3, ax3 = plt.subplots(figsize=(6, 3.6))
        ax3.semilogx(f_grid, res_grid_eau["eps_prime"], "--", color="gray", label="$\\varepsilon'$ eau pure")
        ax3.semilogx(f_grid, res_grid_nacl["eps_prime"], color="royalblue", lw=2, label="$\\varepsilon'$ NaCl")
        ax3.axvline(f_val, color="crimson", ls=":")
        ax3.set_title("Permittivité réelle $\\varepsilon'(f)$ (stockage)")
        ax3.set_xlabel("Fréquence f (Hz)")
        ax3.set_ylabel("$\\varepsilon'(f)$")
        ax3.grid(True, which="both", alpha=0.3)
        ax3.legend(fontsize=8.5)
        st.pyplot(fig3)
        plt.close(fig3)

    with c2:
        fig2, ax2 = plt.subplots(figsize=(6, 3.6))
        ax2.semilogx(f_grid, res_grid_nacl["R"], color="orangered", lw=2, label="Réflectance $R(f) = |\\Gamma|^2$")
        ax2.semilogx(f_grid, res_grid_nacl["T_prime"], color="royalblue", lw=2, label="Transmittance $T'(f)$")
        ax2.semilogx(f_grid, res_grid_nacl["R"] + res_grid_nacl["T_prime"], "--", color="seagreen", label="Conservation $R + T' = 1$")
        ax2.axvline(f_val, color="crimson", ls=":")
        ax2.set_title("Bilan énergétique au dioptre $R(f) + T'(f) = 1$")
        ax2.set_xlabel("Fréquence f (Hz)")
        ax2.set_ylabel("Coefficient en énergie")
        ax2.set_ylim(0, 1.1)
        ax2.grid(True, which="both", alpha=0.3)
        ax2.legend(fontsize=8.5)
        st.pyplot(fig2)
        plt.close(fig2)

        fig4, ax4 = plt.subplots(figsize=(6, 3.6))
        ax4.loglog(f_grid, res_grid_eau["eps_double_prime_eff"], "--", color="gray", label="$\\varepsilon''$ eau pure (Debye)")
        ax4.loglog(f_grid, res_grid_nacl["eps_double_prime_eff"], color="crimson", lw=2, label="$\\varepsilon''_{\\mathrm{eff}}$ NaCl (Debye + $\\sigma$)")
        ax4.axvline(f_val, color="royalblue", ls=":")
        ax4.set_title("Pertes effectives $\\varepsilon''_{\\mathrm{eff}}(f) = \\varepsilon'' + \\sigma/(\\omega\\varepsilon_0)$")
        ax4.set_xlabel("Fréquence f (Hz)")
        ax4.set_ylabel("$\\varepsilon''_{\\mathrm{eff}}(f)$")
        ax4.grid(True, which="both", alpha=0.3)
        ax4.legend(fontsize=8.5)
        st.pyplot(fig4)
        plt.close(fig4)

# ==============================================================================
# VUE 3 : SENSIBILITÉ & FRÉQUENCE OPTIMALE (PARTIE D)
# ==============================================================================
elif vue.startswith("3."):
    fig1, ax1 = plt.subplots(figsize=(11, 3.6))
    for c_item, col_c, ls_c, lbl_c in [
        (0.00, "gray", "--", "C = 0.00 mol/L (eau pure)"),
        (0.05, "royalblue", "-", "C = 0.05 mol/L"),
        (0.10, "black", "-", "C = 0.10 mol/L"),
        (0.15, "crimson", "-", "C = 0.15 mol/L"),
    ]:
        g_c = np.abs(solve_em(f_grid, c_item)["Gamma"])
        ax1.semilogx(f_grid, g_c, color=col_c, ls=ls_c, lw=2, label=lbl_c)
    ax1.axvline(144.0e6, color="seagreen", ls="-.", lw=1.8, label="$f_{\\mathrm{opt}} = 144{,}0\\,\\mathrm{MHz}$")
    ax1.axvline(f_val, color="purple", ls=":", lw=1.5)
    ax1.set_title("Comparaison des réponses fréquentielles $|\\Gamma(f)|$ pour différentes concentrations")
    ax1.set_xlabel("Fréquence f (Hz)")
    ax1.set_ylabel("Module $|\\Gamma|$")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(ncol=3, fontsize=8.5)
    st.pyplot(fig1)
    plt.close(fig1)

    g_plus = np.abs(solve_em(f_grid, 0.105)["Gamma"])
    g_minus = np.abs(solve_em(f_grid, 0.095)["Gamma"])
    sens = np.abs(g_plus - g_minus) / 0.01
    delta_G_01 = sens * 0.01 * 1000.0

    c1, c2 = st.columns(2)
    with c1:
        fig2, ax2 = plt.subplots(figsize=(6, 3.6))
        ax2.semilogx(f_grid, sens, color="seagreen", lw=2, label="$S(f) = |\\partial|\\Gamma|/\\partial C|$ autour de 0,10 mol/L")
        ax2.axvline(144.0e6, color="crimson", ls="--", label="Maximum à $f_{\\mathrm{opt}} = 144{,}0\\,\\mathrm{MHz}$")
        ax2.set_title("Critère 1 : Sensibilité $S(f)$")
        ax2.set_xlabel("Fréquence f (Hz)")
        ax2.set_ylabel("Sensibilité $S$ (L/mol)")
        ax2.grid(True, which="both", alpha=0.3)
        ax2.legend(fontsize=8.5)
        st.pyplot(fig2)
        plt.close(fig2)

    with c2:
        fig3, ax3 = plt.subplots(figsize=(6, 3.6))
        ax3.semilogx(f_grid, delta_G_01, color="royalblue", lw=2, label="$|\\Delta|\\Gamma||$ pour $\\Delta C = 0{,}01$ mol/L")
        ax3.axhline(2.0, color="crimson", ls="--", label="Bruit VNA $\\sigma_{|\\Gamma|} = 2{,}0 \\times 10^{-3}$")
        ax3.set_title("Résolution 0,01 mol/L : Signal utile vs Bruit VNA")
        ax3.set_xlabel("Fréquence f (Hz)")
        ax3.set_ylabel("Variation $|\\Delta|\\Gamma||$ ($\\times 10^{-3}$)")
        ax3.grid(True, which="both", alpha=0.3)
        ax3.legend(fontsize=8.5)
        st.pyplot(fig3)
        plt.close(fig3)

# ==============================================================================
# VUE 4 : ÉTALONNAGE & DOSAGE (PARTIE E)
# ==============================================================================
else:
    if "noise_z" not in st.session_state:
        st.session_state.noise_z = 0.25

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        C_inconnue = st.slider(
            "Concentration inconnue C_vraie (mol/L)",
            min_value=0.050,
            max_value=0.150,
            value=0.114,
            step=0.001,
            key="C_inconnue",
            format="%.3f",
        )
    with col_d2:
        sigma_bruit = st.slider(
            "Bruit instrumental VNA σ_|Γ|",
            min_value=0.0000,
            max_value=0.0060,
            value=0.0020,
            step=0.0002,
            key="sigma_bruit",
            format="%.4f",
        )

    pts_C = np.linspace(0.05, 0.15, 11)
    pts_G = np.abs(solve_em(f_val, pts_C)["Gamma"])

    G_vrai = float(np.abs(solve_em(f_val, C_inconnue)["Gamma"]))
    G_mes = G_vrai + st.session_state.noise_z * sigma_bruit
    C_est = float(np.interp(G_mes, pts_G, pts_C))
    err_abs = abs(C_est - C_inconnue)
    err_rel = (err_abs / C_inconnue) * 100.0

    fig1, ax1 = plt.subplots(figsize=(11, 3.6))
    ax1.plot(pts_C, pts_G, "o-", color="royalblue", lw=2, label="Courbe d'étalonnage $|\\Gamma|(C)$")
    ax1.axhline(G_mes, color="crimson", ls="--", label=f"$|\\Gamma|_{{\\mathrm{{mesuré}}}} = {G_mes:.5f}$")
    ax1.axvline(C_est, color="seagreen", ls="-.", lw=2, label=f"$C_{{\\mathrm{{estimée}}}} = {C_est:.4f}$ mol/L")
    ax1.plot([C_inconnue], [G_vrai], "D", color="darkorange", markersize=8, label=f"$C_{{\\mathrm{{vraie}}}} = {C_inconnue:.4f}$ mol/L")
    ax1.set_title(f"Courbe d'étalonnage $|\\Gamma|(C)$ à f = {fmt_freq(f_val)} — Monotone sur [0,05 ; 0,15] mol/L")
    ax1.set_xlabel("Concentration en NaCl C (mol/L)")
    ax1.set_ylabel("Coefficient de réflexion $|\\Gamma|$")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5)
    st.pyplot(fig1)
    plt.close(fig1)

    c1, c2 = st.columns(2)
    with c1:
        diffs = np.diff(pts_G) * 1000.0
        labels_pas = [f"{pts_C[i]:.2f}-{pts_C[i+1]:.2f}" for i in range(len(diffs))]
        fig2, ax2 = plt.subplots(figsize=(6, 3.5))
        ax2.bar(labels_pas, diffs, color="cornflowerblue", label="$|\\Delta|\\Gamma||$ par pas de 0,01 M")
        ax2.axhline(sigma_bruit * 1000.0, color="crimson", ls="--", lw=1.8, label=f"Bruit VNA $\\sigma_{{|\\Gamma|}} = {sigma_bruit*1000:.1f}\\times 10^{{-3}}$")
        ax2.set_title("Écart $|\\Delta|\\Gamma||$ ($\\times 10^{-3}$) par pas de $\\Delta C = 0{,}01$ mol/L")
        ax2.set_ylabel("$\\Delta|\\Gamma|$ ($\\times 10^{-3}$)")
        ax2.tick_params(axis="x", rotation=45, labelsize=8)
        ax2.grid(True, axis="y", alpha=0.3)
        ax2.legend(fontsize=8.5)
        st.pyplot(fig2)
        plt.close(fig2)

    with c2:
        st.subheader("Résultats du dosage simulé")
        if st.button("Nouveau tirage aléatoire", type="primary", use_container_width=True):
            st.session_state.noise_z = float(np.random.normal(0.0, 1.0))
            st.rerun()
        st.code(
            f"Fréquence de mesure   : {fmt_freq(f_val)}\n"
            f"Concentration vraie   : {C_inconnue:.4f} mol/L\n"
            f"|Γ| théorique         : {G_vrai:.5f}\n"
            f"|Γ| mesuré (+bruit)   : {G_mes:.5f}\n"
            f"Concentration estimée : {C_est:.4f} mol/L\n"
            f"Erreur absolue |ΔC|   : {err_abs:.4f} mol/L\n"
            f"Erreur relative       : {err_rel:.2f} %",
            language="text",
        )
        if err_abs < 0.005:
            st.success("SUCCÈS : Résolution 0,01 mol/L atteinte (erreur < 0,005 mol/L).")
        else:
            st.error("ATTENTION : Bruit trop élevé à cette fréquence, ambiguïté possible.")
