# Propagation d'une onde électromagnétique à l'interface air–solution de NaCl

Simulation numérique réalisée dans le cadre du module **Propagation Libre** (Filière GSR1 — ENSA Tanger).

* **Outils utilisés :** Python, Streamlit, NumPy, Matplotlib

---

## Présentation du projet

Ce projet modélise la propagation d'une onde électromagnétique plane arrivant sous incidence normale depuis l'air sur une solution aqueuse de chlorure de sodium ($\mathrm{NaCl}$) à $25\,^\circ\mathrm{C}$, puis exploite la réflexion au dioptre pour le dosage de la concentration en sel.

La solution saline étant un milieu diélectrique dispersif et conducteur, la simulation couple le **modèle de Debye–Stogryn** aux **coefficients de Fresnel** et au **bilan énergétique de Poynting**.

### Vues interactives de l'application

1. **Ondes & Atténuation :** Tracé spatial des champs électrique incident, réfléchi et transmis de part et d'autre du dioptre ($z = 0$), visualisation de l'épaisseur de peau $\delta$, bilan énergétique de Poynting et spectre de $\gamma(f) = \alpha(f) + j\beta(f)$.
2. **Spectre & Fresnel :** Évolution de $|\Gamma(f)|$, $|T(f)|$, $R(f)$, $T'(f)$ et de la permittivité complexe $\underline{\varepsilon}_r(f)$ sur la bande $[10\ \mathrm{MHz},\ 50\ \mathrm{GHz}]$.
3. **Sensibilité & $f_{\mathrm{opt}}$ :** Comparaison des réponses $|\Gamma(f)|$ pour plusieurs concentrations, calcul de la sensibilité $S(f) = |\partial|\Gamma|/\partial C|$ et détermination de la fréquence optimale de mesure ($f_{\mathrm{opt}} = 144{,}0\ \mathrm{MHz}$) face au bruit d'un VNA.
4. **Étalonnage & Dosage :** Construction de la courbe d'étalonnage $|\Gamma|(C)$ sur $[0{,}05\,;\,0{,}15]\ \mathrm{mol/L}$ et estimation d'une concentration inconnue en présence d'un bruit gaussien simulé.

---

## Structure du dépôt

```text
├── app.py                # Application interactive Streamlit
├── requirements.txt      # Dépendances Python
└── README.md             # Présentation du projet
```

---

## Exécution en local

1. **Cloner le dépôt ou extraire l'archive :**
   ```bash
   git clone https://github.com/Soulaimane-Laabi/propagation-oem-nacl.git
   cd propagation-oem-nacl
   ```

2. **Installer les dépendances :**
   ```bash
   pip install -r requirements.txt
   ```

3. **Démarrer l'application :**
   ```bash
   streamlit run app.py
   ```