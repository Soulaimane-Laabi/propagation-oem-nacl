# Propagation d'une onde électromagnétique à l'interface air–solution de NaCl

Projet réalisé dans le cadre du module **Propagation Libre** (Filière GSR1 — ENSA Tanger).

* **Auteur :** Soulaimane Laabi (Apogée : `25009364`)
* **Outils utilisés :** Python, Streamlit, NumPy, Matplotlib, SciPy

---

## À propos du projet

L'objectif de ce mini-projet est de simuler numériquement le comportement d'une onde électromagnétique plane arrivant sous incidence normale depuis l'air sur une solution aqueuse de chlorure de sodium ($\mathrm{NaCl}$) à $25\,^\circ\mathrm{C}$, puis d'appliquer ces résultats au dosage de la concentration en sel.

Pour modéliser la solution saline (milieu dissipatif), l'application couple le **modèle diélectrique de Debye–Stogryn** aux **équations de Fresnel**.

### Fonctionnalités de l'application

L'interface interactive est divisée en 4 vues principales :

1. **Ondes & Atténuation :** Tracé de la propagation spatiale des champs électrique et magnétique de part et d'autre du dioptre ($z = 0$), vérification de l'épaisseur de peau $\delta$ et bilan énergétique via le vecteur de Poynting ($R + T' = 1$).
2. **Spectre & Coefficients de Fresnel :** Évolution de $\vert{}\Gamma(f)\vert{}$, $\vert{}T(f)\vert{}$, $R(f)$, $T'(f)$ et de la permittivité complexe $\underline{\varepsilon}_r(f)$ sur la bande $[10\ \mathrm{MHz},\ 50\ \mathrm{GHz}]$.
3. **Sensibilité & Fréquence optimale :** Comparaison des courbes pour différentes concentrations afin d'identifier la fréquence optimale de mesure ($f_{\mathrm{opt}} \approx 144\ \mathrm{MHz}$) par rapport au bruit d'un analyseur de réseau (VNA).
4. **Étalonnage & Dosage :** Simulation d'une courbe d'étalonnage sur $[0{,}05\,;\,0{,}15]\ \mathrm{mol/L}$ et estimation d'une concentration inconnue en ajoutant un bruit de mesure aléatoire.

---

## Structure du projet

```text
LAABI_Soulaimane_25009364.zip
├── app.py                # Code principal de l'application Streamlit
├── requirements.txt      # Liste des bibliothèques Python nécessaires
└── README.md             # Ce fichier de présentation
```

---

## Installation et lancement en local

Pour exécuter l'application sur votre machine :

1. **Cloner le dépôt ou extraire l'archive ZIP :**
   ```bash
   git clone https://github.com/Soulaimane-Laabi/propagation-oem-nacl.git
   cd propagation-oem-nacl
   ```

2. **Installer les dépendances :**
   ```bash
   pip install -r requirements.txt
   ```

3. **Lancer l'application Streamlit :**
   ```bash
   streamlit run app.py
   ```
   L'application s'ouvrira automatiquement dans votre navigateur à l'adresse `http://localhost:8501`.

---

## Déploiement

L'application est déployée en ligne via **Streamlit Community Cloud** directement depuis ce dépôt GitHub (`main` / `app.py`).