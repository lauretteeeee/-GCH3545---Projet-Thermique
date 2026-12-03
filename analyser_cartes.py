"""ANALYSER UNE OU PLUSIEURS CARTES CSV (aucune optimisation).

Pour chaque carte : lecture -> vérification des règles -> si admissible, résolution du
problème thermique et affichage de T moyenne, T max et phi.

Usage :
    python analyser_cartes.py                         -> analyse la liste CARTES_A_ANALYSER ci-dessous
    python analyser_cartes.py carte1.csv carte2.csv   -> analyse les cartes données (ignore la liste)
Aucun fichier n'est créé : les résultats sont seulement affichés à l'écran.
"""

# =====================================================================================
#  PARAMÈTRES À MODIFIER
# =====================================================================================
# Cartes à analyser (noms de fichiers CSV placés dans le MÊME dossier que ce script).
# Pour analyser la conception finale, remplacer par :  ["carte_optimisee.csv"]
# Pour en ajouter : ["carte_a.csv", "carte_b.csv", ...]
CARTES_A_ANALYSER = ["carte_test_valide.csv",
                     "carte_test_non_binaire.csv",
                     "carte_test_invalide.csv"]
# =====================================================================================

import os
import sys

# --- Réglages techniques (ne pas modifier) ---------------------------------------------
# Les modules (solveur, conditions limites, etc.) sont dans le dossier fichiers_fonctions/.
# Les cartes données en ligne de commande sont converties en chemins absolus AVANT de se
# placer dans le dossier du projet, pour que des chemins relatifs fonctionnent toujours.
ARGUMENTS = [os.path.abspath(a) for a in sys.argv[1:]]
DOSSIER_PROJET = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(DOSSIER_PROJET, "fichiers_fonctions"))
os.chdir(DOSSIER_PROJET)       # les cartes de la liste sont lues dans le dossier du projet
# ----------------------------------------------------------------------------------------

import numpy as np
from gestion_cartes import lire_carte, evaluer_carte
from solveur import PRM_DEFAUT, assembler_systeme, resoudre
from conditions_limites import creer_cl_thermique, mesurer_performance

# Cartes à traiter : celles de la ligne de commande si elles existent, sinon la liste du haut
cartes = ARGUMENTS if ARGUMENTS else CARTES_A_ANALYSER

for chemin in cartes:
    print(f"\n=== {os.path.basename(chemin)}")

    # 1) Lecture : une erreur de format arrête le traitement de cette carte
    #    (lire_carte refuse les valeurs autres que 0 et 1, les lignes de longueur différente, etc.)
    try:
        chi = lire_carte(chemin)
    except ValueError as e:
        print("ERREUR DE FORMAT :", e)
        continue
    ny, nx = chi.shape
    print(f"Lecture OK : {nx} x {ny} noeuds")

    # 2) Admissibilité : taille (n-1 multiple de 20), bandes de 3 noeuds, phi <= 0,4.
    #    Si la carte ne respecte pas les critères, on ne la résout pas.
    if not evaluer_carte(chi):
        print("Carte INADMISSIBLE")
        continue
    print("Carte ADMISSIBLE")

    # 3) Résolution et performance
    cl = creer_cl_thermique(nx, ny)
    A, b = assembler_systeme(chi, cl, PRM_DEFAUT)
    T_moy, T_max, phi = mesurer_performance(resoudre(A, b), chi, PRM_DEFAUT)
    print(f"T moyenne = {T_moy:.3f}   T max = {T_max:.3f}   phi = {phi:.4f}")
