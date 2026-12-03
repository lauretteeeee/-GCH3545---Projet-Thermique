"""PISTES DE RÉFLEXION de l'énoncé (partie B) : la conception dépend-elle de la grille, du
contraste k1/k0, de phi_max, de la carte de départ ?   python pistes_reflexions.py

Il faut d'abord avoir lancé optimiser_carte.py : ce script lit carte_optimisee.csv.
Sa taille donne la GRILLE DE RÉFÉRENCE (par exemple 81 x 81).

Cinq études, que l'on active ou non dans les paramètres ci-dessous :
  A) MAILLAGE    : la MÊME carte est réévaluée sur d'autres grilles (21, 41, 81, 161). Pas de réoptimisation.
  B) CONTRASTE   : la MÊME carte est réévaluée pour k1/k0 = 10, 100, 1000. Pas de réoptimisation.
  C) DÉPARTS     : on RÉOPTIMISE depuis 4 départs (vide sans germe, vide + germe fixe, vide avec
                   bande libre, carte fournie avec bande libre) et on compare la température moyenne.
  D) GRILLE DE CONCEPTION : on RÉOPTIMISE sur plusieurs grilles pour voir si la performance converge.
  E) PHI_MAX     : on RÉOPTIMISE pour plusieurs fractions de conducteur autorisées.

Sorties dans resultats_pistes/ (dossier vidé et recréé à chaque exécution : rien ne s'accumule).
Durée avec tout activé et une grille de référence 81 : environ 11 minutes (voir chaque étude).
"""

# =====================================================================================
#  PARAMÈTRES À MODIFIER
# =====================================================================================
# Carte à analyser (CSV dans le MÊME dossier que ce script). Sa taille = grille de référence.
CARTE_A_ANALYSER = "carte_optimisee.csv"

# Quelles études lancer (True = oui, False = non)
ETUDE_MAILLAGE = True            # A) rapide (quelques secondes)
ETUDE_CONTRASTE = True           # B) rapide (quelques secondes)
ETUDE_DEPARTS = True             # C) réoptimise 4 fois (environ 3 min à 81 x 81)
ETUDE_GRILLE_CONCEPTION = True   # D) réoptimise sur chaque grille de GRILLES_CONCEPTION (environ 5 min avec 161)
ETUDE_PHI_MAX = True             # E) réoptimise pour chaque valeur de PHI_MAX_LISTE (environ 3 min)

# Grilles de l'étude A (noeuds par direction ; n - 1 multiple de 20)
MAILLAGES = [(21, 21), (41, 41), (81, 81), (161, 161)]
# Contrastes k1/k0 de l'étude B (k1 = 1)
CONTRASTES = [10, 100, 1000]
# Grilles de l'étude D (n - 1 multiple de 20). La grille 161 prend environ 4 minutes à elle seule ;
# l'enlever de la liste pour aller plus vite.
GRILLES_CONCEPTION = [21, 41, 81, 161]
# Fractions maximales de conducteur de l'étude E
PHI_MAX_LISTE = [0.2, 0.3, 0.4, 0.5]

# Carte de départ de l'étude C (ligne « carte fournie »). Mettre None pour ne pas la faire.
CARTE_DEPART_ETUDE_C = "carte_test_valide.csv"

# Réglages de l'optimisation pour les études C, D, E (les mêmes que dans optimiser_carte.py)
N_AJOUT = 8            # noeuds ajoutés par itération sur la grille de référence ; il est multiplié
                       # automatiquement par (n-1)^2 / (n_ref-1)^2 pour les autres grilles
N_ITER_ECHANGE = 40    # itérations d'échange maximales (phase 2)
# =====================================================================================

import os
import sys
import time

# --- Réglages techniques (ne pas modifier) -----------------------------------------------
# Les modules (solveur, conditions limites, etc.) sont dans fichiers_fonctions/.
DOSSIER_PROJET = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(DOSSIER_PROJET, "fichiers_fonctions"))
os.chdir(DOSSIER_PROJET)
# ------------------------------------------------------------------------------------------

from copy import copy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")              # figures sauvegardées, aucune fenêtre ne bloque l'exécution
import matplotlib.pyplot as plt
import numpy as np

from gestion_cartes import lire_carte, evaluer_carte, adapter_carte
from solveur import PRM_DEFAUT, assembler_systeme, resoudre
from conditions_limites import creer_cl_thermique, mesurer_performance
from opti_glouton import optimiser_glouton, germe_au_puits
from utilitaires import preparer_dossier

DOSSIER_RESULTATS = Path("resultats_pistes")


# ==========================================================================================
#  FONCTIONS DES ÉTUDES A ET B (reprises d'etudes_sensibilites.py, sans modification)
#  adapter_carte est maintenant dans gestion_cartes.py.
# ==========================================================================================

def resoudre_et_mesurer(chi, prm):
    """Resout le probleme et retourne T (2D), T_moy, T_max et phi."""
    ny, nx = chi.shape
    cl = creer_cl_thermique(nx, ny, prm.Ly)
    A, b = assembler_systeme(chi, cl, prm)
    sol = resoudre(A, b)

    T_moy, T_max, phi = mesurer_performance(sol, chi, prm)
    T = np.asarray(sol).reshape((ny, nx))
    return T, T_moy, T_max, phi


def verifier_admissibilite(chi, description):
    """Arrete l'etude si la carte ne respecte pas les contraintes du projet."""
    if not evaluer_carte(chi):
        ny, nx = chi.shape
        raise ValueError(
            f"{description} inadmissible ({nx}x{ny}). "
            "Verifier phi <= 0.4, les bandes de 3 noeuds et la grille."
        )


def tracer_carte_temperature(chi, T, titre, chemin):
    """Enregistre la carte chi et le champ de temperature cote a cote."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    im0 = axes[0].imshow(
        chi, origin="lower", extent=[0, 1, 0, 1],
        interpolation="nearest", aspect="equal", vmin=0, vmax=1
    )
    axes[0].set_title(r"Carte de materiau $\chi$")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.colorbar(im0, ax=axes[0], ticks=[0, 1])

    im1 = axes[1].imshow(
        T, origin="lower", extent=[0, 1, 0, 1],
        interpolation="nearest", aspect="equal"
    )
    axes[1].set_title("Temperature $T$")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")
    fig.colorbar(im1, ax=axes[1])

    fig.suptitle(titre)
    fig.tight_layout()
    fig.savefig(chemin, dpi=200, bbox_inches="tight")
    plt.close(fig)


def etude_maillage(chi_reference, nom_carte):
    """Evalue la meme conception physique sur 21x21, 41x41 et 81x81."""
    dossier = DOSSIER_RESULTATS / nom_carte / "maillage"
    dossier.mkdir(parents=True, exist_ok=True)
    resultats = []

    for nx, ny in MAILLAGES:
        prm = copy(PRM_DEFAUT)
        chi = adapter_carte(chi_reference, nx, ny)
        verifier_admissibilite(chi, f"Carte adaptee au maillage {nx}x{ny}")

        T, T_moy, T_max, phi = resoudre_et_mesurer(chi, prm)
        resultats.append({
            "nx": nx, "ny": ny,
            "T_moy": T_moy, "T_max": T_max, "phi": phi
        })

        tracer_carte_temperature(
            chi, T, f"{nom_carte} — maillage {nx}x{ny}",
            dossier / f"carte_temperature_{nx}x{ny}.png"
        )
        print(
            f"Maillage {nx}x{ny} : "
            f"T_moy={T_moy:.6g}, T_max={T_max:.6g}, phi={phi:.6g}"
        )

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(
        [r["nx"] for r in resultats],
        [r["T_moy"] for r in resultats],
        marker="o"
    )
    ax.set_xlabel("Nombre de noeuds par direction")
    ax.set_ylabel("Temperature moyenne")
    ax.set_title(f"Sensibilite au maillage — {nom_carte}")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(dossier / "sensibilite_maillage.png", dpi=200)
    plt.close(fig)

    return resultats


def etude_contraste(chi_reference, nom_carte):
    """Evalue une meme carte pour les contrastes k1/k0 = 10, 100 et 1000."""
    dossier = DOSSIER_RESULTATS / nom_carte / "contraste"
    dossier.mkdir(parents=True, exist_ok=True)
    verifier_admissibilite(chi_reference, "Carte de reference")
    resultats = []

    for contraste in CONTRASTES:
        prm = copy(PRM_DEFAUT)
        prm.k1 = 1.0
        prm.k0 = prm.k1 / contraste

        T, T_moy, T_max, phi = resoudre_et_mesurer(chi_reference, prm)
        resultats.append({
            "contraste": contraste, "k0": prm.k0, "k1": prm.k1,
            "T_moy": T_moy, "T_max": T_max, "phi": phi
        })

        tracer_carte_temperature(
            chi_reference, T,
            f"{nom_carte} — contraste k1/k0={contraste}",
            dossier / f"carte_temperature_contraste_{contraste}.png"
        )
        print(
            f"Contraste {contraste} : k0={prm.k0:g}, k1={prm.k1:g}, "
            f"T_moy={T_moy:.6g}, T_max={T_max:.6g}, phi={phi:.6g}"
        )

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(
        [r["contraste"] for r in resultats],
        [r["T_moy"] for r in resultats],
        marker="o", label="$T_{moy}$"
    )
    ax.plot(
        [r["contraste"] for r in resultats],
        [r["T_max"] for r in resultats],
        marker="s", label="$T_{max}$"
    )
    ax.set_xscale("log")
    ax.set_xlabel("Contraste de conductivite $k_1/k_0$")
    ax.set_ylabel("Temperature")
    ax.set_title(f"Sensibilite au contraste — {nom_carte}")
    ax.grid(True, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(dossier / "sensibilite_contraste.png", dpi=200)
    plt.close(fig)

    return resultats


def sauvegarder_csv(resultats, chemin, colonnes):
    """Ecrit les resultats dans un fichier CSV."""
    with open(chemin, "w", encoding="utf-8") as fichier:
        fichier.write(",".join(colonnes) + "\n")
        for resultat in resultats:
            fichier.write(
                ",".join(str(resultat[c]) for c in colonnes) + "\n"
            )


# ==========================================================================================
#  FONCTIONS DES ÉTUDES C, D, E : elles RÉOPTIMISENT (nouveau)
# ==========================================================================================

def n_ajout_pour(n, n_ref):
    """n_ajout adapté à la grille n : proportionnel au nombre de noeuds, donc (n-1)^2."""
    return max(1, round(N_AJOUT * ((n - 1) / (n_ref - 1)) ** 2))


def optimiser_depuis(chi_depart, n, n_ref, bande_libre, prm=PRM_DEFAUT):
    """Lance l'optimisation gloutonne depuis chi_depart sur la grille n x n. Retourne un dict de résultats."""
    cl = creer_cl_thermique(n, n, prm.Ly)
    t0 = time.time()
    chi, h_Tmoy, h_Tmax, h_phi = optimiser_glouton(
        chi_depart, cl, prm, n_ajout=n_ajout_pour(n, n_ref), n_iter_echange=N_ITER_ECHANGE,
        bande_libre=bande_libre)
    return dict(chi=chi, h_Tmoy=h_Tmoy, T_moy=h_Tmoy[-1], T_max=h_Tmax[-1], phi=h_phi[-1],
                temps=time.time() - t0, adm=evaluer_carte(chi, prm.phi_max))


def etude_departs(n_ref, dossier):
    """Étude C : quatre départs pour la grille de référence. Réponse à : le départ et la bande comptent-ils ?"""
    dossier.mkdir(parents=True, exist_ok=True)
    n = n_ref
    cl = creer_cl_thermique(n, n, PRM_DEFAUT.Ly)
    vide = np.zeros((n, n), dtype=int)
    # (nom, carte de départ, bande libre ?)   -- pas de virgule dans les noms : ils vont dans un CSV
    departs = [
        ("Vide - bande gelee (sans germe)", vide, False),
        ("Vide + germe fixe au puits", germe_au_puits(vide, cl), False),
        ("Vide - bande libre", vide, True),
    ]
    if CARTE_DEPART_ETUDE_C is not None:
        carte = lire_carte(CARTE_DEPART_ETUDE_C)
        if evaluer_carte(carte):
            departs.append(("Carte fournie - bande libre", adapter_carte(carte, n, n), True))
        else:
            print(f"  (carte {CARTE_DEPART_ETUDE_C} inadmissible : ligne « carte fournie » ignorée)")

    resultats = []
    for nom, chi0, bande in departs:
        print(f"  Optimisation : {nom} ...", flush=True)
        r = optimiser_depuis(chi0, n, n_ref, bande)
        r["nom"] = nom
        resultats.append(r)

    print(f"\n  {'Départ':34s} {'T_moy':>9s} {'T_max':>9s} {'phi':>7s} {'temps [s]':>10s}  admissible")
    for r in resultats:
        print(f"  {r['nom']:34s} {r['T_moy']:9.4f} {r['T_max']:9.4f} {r['phi']:7.3f} {r['temps']:10.1f}  {r['adm']}")
    sauvegarder_csv([dict(r, temps=round(r["temps"], 1)) for r in resultats], dossier / "departs.csv",
                    ["nom", "T_moy", "T_max", "phi", "temps", "adm"])

    plt.figure(figsize=(8, 5))
    for r in resultats:
        plt.plot(r["h_Tmoy"], linewidth=2, label=f"{r['nom']} (final : {r['T_moy']:.3f})")
    plt.xlabel("Itération")
    plt.ylabel(r"Température moyenne $\overline{T}$")
    plt.yscale("log")
    plt.title(f"Comparaison des départs (n = {n})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(dossier / "comparaison_departs.png", dpi=200)
    plt.close()
    return resultats


def etude_grille_conception(n_ref, dossier):
    """Étude D : on réoptimise (départ vide, bande libre) sur plusieurs grilles. La performance converge-t-elle ?"""
    dossier.mkdir(parents=True, exist_ok=True)
    resultats = []
    for n in GRILLES_CONCEPTION:
        print(f"  Optimisation sur {n} x {n} (n_ajout = {n_ajout_pour(n, n_ref)}) ...", flush=True)
        r = optimiser_depuis(np.zeros((n, n), dtype=int), n, n_ref, True)
        r["n"] = n
        resultats.append(r)
        print(f"    T_moy = {r['T_moy']:.4f} | T_max = {r['T_max']:.4f} | phi = {r['phi']:.4f} | {r['temps']:.0f} s")
    sauvegarder_csv(resultats, dossier / "grille_conception.csv", ["n", "T_moy", "T_max", "phi"])

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r["n"] for r in resultats], [r["T_moy"] for r in resultats], marker="o")
    ax.set_xlabel("Nombre de noeuds par direction")
    ax.set_ylabel("Temperature moyenne de la conception")
    ax.set_title("Convergence en grille de la conception (réoptimisée)")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(dossier / "grille_conception.png", dpi=200)
    plt.close(fig)
    return resultats


def etude_phi_max(n_ref, dossier):
    """Étude E : on réoptimise (départ vide, bande libre) pour plusieurs phi_max sur la grille de référence."""
    dossier.mkdir(parents=True, exist_ok=True)
    resultats = []
    for pm in PHI_MAX_LISTE:
        prm = copy(PRM_DEFAUT)
        prm.phi_max = pm
        print(f"  Optimisation pour phi_max = {pm} ...", flush=True)
        r = optimiser_depuis(np.zeros((n_ref, n_ref), dtype=int), n_ref, n_ref, True, prm)
        r["phi_max"] = pm
        resultats.append(r)
        print(f"    T_moy = {r['T_moy']:.4f} | T_max = {r['T_max']:.4f} | phi = {r['phi']:.4f} | {r['temps']:.0f} s")
    sauvegarder_csv(resultats, dossier / "phi_max.csv", ["phi_max", "T_moy", "T_max", "phi"])

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(PHI_MAX_LISTE, [r["T_moy"] for r in resultats], marker="o", label="$T_{moy}$")
    ax.plot(PHI_MAX_LISTE, [r["T_max"] for r in resultats], marker="s", label="$T_{max}$")
    ax.set_xlabel("Fraction maximale de conducteur $\\phi_{max}$")
    ax.set_ylabel("Temperature")
    ax.set_title("Sensibilité à $\\phi_{max}$ (conception réoptimisée)")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(dossier / "phi_max.png", dpi=200)
    plt.close(fig)
    return resultats


# ==========================================================================================
#  PROGRAMME PRINCIPAL
# ==========================================================================================

def main():
    t_debut = time.time()
    preparer_dossier(str(DOSSIER_RESULTATS))      # vide le dossier : les anciens résultats sont remplacés

    # Lecture de la carte à analyser : sa taille = grille de référence
    try:
        chi = lire_carte(CARTE_A_ANALYSER)
    except ValueError as e:
        sys.exit(f"{e}\n-> Lancer d'abord optimiser_carte.py, ou changer CARTE_A_ANALYSER en haut de ce fichier.")
    verifier_admissibilite(chi, "Carte à analyser")
    ny, nx = chi.shape
    if nx != ny:
        sys.exit("La carte doit être carrée (nx = ny).")
    n_ref = nx
    nom_carte = Path(CARTE_A_ANALYSER).stem
    print(f"Carte {CARTE_A_ANALYSER} : {nx} x {ny}  -> grille de référence = {n_ref}")

    dossier = DOSSIER_RESULTATS / nom_carte
    dossier.mkdir(parents=True, exist_ok=True)

    if ETUDE_MAILLAGE:
        print("\n=== A) Maillage : même carte, autres grilles ===")
        res = etude_maillage(chi, nom_carte)
        sauvegarder_csv(res, dossier / "resultats_maillage.csv", ["nx", "ny", "T_moy", "T_max", "phi"])
    if ETUDE_CONTRASTE:
        print("\n=== B) Contraste k1/k0 : même carte ===")
        res = etude_contraste(chi, nom_carte)
        sauvegarder_csv(res, dossier / "resultats_contraste.csv",
                        ["contraste", "k0", "k1", "T_moy", "T_max", "phi"])
    if ETUDE_DEPARTS:
        print(f"\n=== C) Départs de l'optimisation (grille {n_ref} x {n_ref}) ===")
        etude_departs(n_ref, DOSSIER_RESULTATS / "departs")
    if ETUDE_GRILLE_CONCEPTION:
        print("\n=== D) Convergence en grille de la conception (réoptimisée) ===")
        etude_grille_conception(n_ref, DOSSIER_RESULTATS / "grille_conception")
    if ETUDE_PHI_MAX:
        print(f"\n=== E) Sensibilité à phi_max (grille {n_ref} x {n_ref}) ===")
        etude_phi_max(n_ref, DOSSIER_RESULTATS / "phi_max")

    print(f"\nTerminé en {time.time() - t_debut:.0f} s. Résultats dans {DOSSIER_RESULTATS}/")


if __name__ == "__main__":
    main()
