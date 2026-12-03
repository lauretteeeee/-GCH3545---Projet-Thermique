"""OPTIMISER UNE CARTE (partie B) : produit la conception recommandée.

Usage :   python optimiser_carte.py

Ce que le script fait :
  1. Prépare la carte de départ : soit une carte CSV fournie (lue, validée, ramenée à la
     grille de référence), soit une grille vide (aucun conducteur).
  2. Lance l'algorithme glouton guidé par |grad T|^2 (fichiers_fonctions/opti_glouton.py) :
        phase 1 = ajouter du conducteur là où le gradient est le plus grand, jusqu'à phi = 0,4
                  (si BANDE_LIBRE : les lignes de la bande de bord gauche sont aussi candidates)
        phase 2 = échanger des noeuds à phi constant tant que la température moyenne baisse
  3. Écrit la conception dans carte_optimisee.csv (format imposé par l'énoncé).
  4. Relit ce fichier comme le fera la correction : règles de la carte + performance.

Sorties (à côté de ce script ; remplacées à chaque exécution) :
  carte_optimisee.csv
  resultats_optimisation/ : convergence_optimisation.png, carte_optimisee_et_temperature.png

Les comparaisons (départ vide ou carte, bande libre ou non, grille, phi_max) sont dans
pistes_reflexions.py. Durée : environ 45 s pour la grille 81 x 81.
"""

# =====================================================================================
#  PARAMÈTRES À MODIFIER
# =====================================================================================
# Carte de départ.
#   None                   -> on part d'une GRILLE VIDE (aucun fichier nécessaire)
#   "nom_de_la_carte.csv"  -> on part de cette carte (fichier dans le MÊME dossier que ce script).
#                             Elle doit être admissible ; sinon le script s'arrête avec un message.
#                             Sa taille peut différer de la grille de référence : elle est ramenée à
#                             GRILLE_REFERENCE (plus proche voisin).
CARTE_DEPART = None

# Grille de référence : nombre de noeuds par direction. (n - 1) doit être un multiple de 20.
#   21 = rapide (essais) ; 81 = valeur de travail ; 161 = fin (compter environ 4 min).
GRILLE_REFERENCE = 81

# Noeuds de conducteur ajoutés à chaque itération de la phase 1 (aussi : nombre d'échanges au
# départ de la phase 2). Petit = plus fin mais plus lent.
# Repère : 8 pour la grille 81 ; si on change de grille, le multiplier par (n-1)^2 / 80^2
# (donc environ 2 pour 41 et 32 pour 161) pour garder le même nombre d'itérations.
N_AJOUT = 8

# Nombre maximal d'itérations d'échange (phase 2).
N_ITER_ECHANGE = 40

# True  : l'algorithme choisit aussi quelles lignes de la bande de bord gauche deviennent conductrices.
# False : la bande de 3 noeuds reste entièrement isolante (version initiale ; le conducteur ne peut
#         alors jamais toucher le puits et T moyenne est très mauvaise : ne servir que de comparaison).
BANDE_LIBRE = True

# Nom du fichier de sortie (CSV au format imposé).
FICHIER_SORTIE = "carte_optimisee.csv"
# =====================================================================================

import os
import sys
import time

# --- Réglages techniques (ne pas modifier) ---------------------------------------------
# Les modules (solveur, conditions limites, etc.) sont dans fichiers_fonctions/.
# Tous les fichiers lus et écrits sont relatifs au dossier de ce script.
DOSSIER_PROJET = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(DOSSIER_PROJET, "fichiers_fonctions"))
os.chdir(DOSSIER_PROJET)
# ----------------------------------------------------------------------------------------

import numpy as np
import matplotlib
matplotlib.use("Agg")                  # on sauvegarde les figures : aucune fenêtre ne bloque l'exécution
import matplotlib.pyplot as plt

from solveur import PRM_DEFAUT, assembler_systeme, resoudre
from conditions_limites import creer_cl_thermique, mesurer_performance
from opti_glouton import optimiser_glouton
import gestion_cartes as gc
from utilitaires import preparer_dossier

DOSSIER_RESULTATS = "resultats_optimisation"


def preparer_carte_depart(n):
    """Retourne la carte de départ (n x n) : grille vide, ou carte fournie lue, validée et adaptée."""
    if CARTE_DEPART is None:
        print("Départ : grille vide (aucun conducteur)")
        return np.zeros((n, n), dtype=int)

    print(f"Départ : carte {CARTE_DEPART}")
    try:
        chi = gc.lire_carte(CARTE_DEPART)          # erreur explicite si le fichier est mal formaté
    except ValueError as e:
        sys.exit(f"ERREUR DE FORMAT dans {CARTE_DEPART} : {e}")
    if not gc.evaluer_carte(chi):                  # règles : taille, bandes de 3 noeuds, phi <= 0,4
        sys.exit(f"La carte de départ {CARTE_DEPART} n'est pas admissible : optimisation annulée.")
    chi = gc.adapter_carte(chi, n, n)              # ramène la carte sur la grille de référence
    if not gc.evaluer_carte(chi):                  # le rééchantillonnage peut modifier phi
        sys.exit(f"La carte {CARTE_DEPART} n'est plus admissible une fois ramenée à {n} x {n}.")
    return chi


def tracer_figures(chi, h_Tmoy, cl, n):
    """Figure 1 : convergence de T moyenne ; figure 2 : carte optimisée et champ de température."""
    plt.figure(figsize=(8, 5))
    plt.plot(h_Tmoy, linewidth=2)
    plt.xlabel("Itération")
    plt.ylabel(r"Température moyenne $\overline{T}$")
    plt.yscale("log")
    plt.title(f"Convergence de l'optimisation (n = {n}, final : {h_Tmoy[-1]:.3f})")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(DOSSIER_RESULTATS, "convergence_optimisation.png"), dpi=200)
    plt.close()

    A, b = assembler_systeme(chi, cl, PRM_DEFAUT)
    T = resoudre(A, b).reshape((n, n))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    im0 = axes[0].imshow(chi, origin="lower", extent=[0, 1, 0, 1], cmap="Greys")
    axes[0].set_title("Matériaux optimisés")
    axes[0].set_xlabel("x"); axes[0].set_ylabel("y")
    plt.colorbar(im0, ax=axes[0], label=r"$\chi$ (0 = base, 1 = conducteur)")
    X, Y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    im1 = axes[1].contourf(X, Y, T, levels=25, cmap="inferno")
    axes[1].set_title(rf"Température $T(x,y)$ ($\overline{{T}}={h_Tmoy[-1]:.3f}$)")
    axes[1].set_xlabel("x"); axes[1].set_ylabel("y")
    plt.colorbar(im1, ax=axes[1], label="Température T")
    plt.tight_layout()
    plt.savefig(os.path.join(DOSSIER_RESULTATS, "carte_optimisee_et_temperature.png"), dpi=200)
    plt.close()


def main():
    t_debut = time.time()
    preparer_dossier(DOSSIER_RESULTATS)       # vide le dossier : les anciennes figures sont remplacées
    n = GRILLE_REFERENCE
    cl = creer_cl_thermique(n, n, Ly=PRM_DEFAUT.Ly)
    print(f"=== Optimisation sur la grille {n} x {n} (n_ajout = {N_AJOUT}, bande libre : {BANDE_LIBRE}) ===")

    # 1) Carte de départ
    chi_depart = preparer_carte_depart(n)

    # 2) Optimisation gloutonne (phase 1 + phase 2) ; elle retourne aussi l'historique de T moyenne
    chi_opt, h_Tmoy, h_Tmax, h_phi = optimiser_glouton(
        chi_depart, cl, PRM_DEFAUT, n_ajout=N_AJOUT, n_iter_echange=N_ITER_ECHANGE,
        bande_libre=BANDE_LIBRE)

    # 3) Écriture du fichier remis (CSV sans en-tête, 0 et 1, première ligne = j = 0).
    #    Le fichier existant est REMPLACÉ.
    gc.ecrire_carte(FICHIER_SORTIE, chi_opt)

    # 4) Vérification comme le fera la correction : on RELIT le fichier, on contrôle les règles
    #    (taille, bandes uniformes, phi <= 0,40) puis on recalcule la performance.
    print(f"\n=== Vérification du fichier {FICHIER_SORTIE} (relu depuis le disque) ===")
    gc.verifier_conception(FICHIER_SORTIE)
    chi = gc.lire_carte(FICHIER_SORTIE)
    A, b = assembler_systeme(chi, cl, PRM_DEFAUT)
    T_moy, T_max, phi = mesurer_performance(resoudre(A, b), chi, PRM_DEFAUT)
    print(f"\n  >>> Performance : T_moy = {T_moy:.5f} | T_max = {T_max:.5f} | phi = {phi:.4f}")

    tracer_figures(chi_opt, h_Tmoy, cl, n)
    print(f"\nTerminé en {time.time() - t_debut:.0f} s. Fichier remis : {FICHIER_SORTIE} | figures : {DOSSIER_RESULTATS}/")


if __name__ == "__main__":
    main()
