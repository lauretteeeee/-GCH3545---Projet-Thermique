"""Génère la conception finale recommandée et l'écrit dans conception_finale.csv.

Ce script ne compare pas les stratégies (c'est le rôle de optimisation.py) : il refait
uniquement la stratégie retenue, de bout en bout, pour que la correction puisse
reproduire le fichier remis.

Stratégie retenue : algorithme glouton guidé par |grad T|^2 (opti_glouton.py), parti de la
carte CSV de référence ramenée à la grille de référence, avec un germe de conducteur collé
au puits (voir plus bas).

Usage :  python conception_finale.py
Sortie  : conception_finale.csv (à la racine) + performance affichée à l'écran.
"""
import time
import numpy as np

from solveur import PRM_DEFAUT, assembler_systeme, resoudre
from conditions_limites import creer_cl_thermique, mesurer_performance
from opti_glouton import optimiser_glouton
from etudes_sensibilites import adapter_carte
import gestion_cartes as gc

# ----------------------------------------------------------------------------------
# PARAMÈTRES (les seuls à changer si on change de grille ou de réglage)
# ----------------------------------------------------------------------------------
N_REFERENCE = 81            # noeuds par direction ; n - 1 doit être un multiple de 20
N_AJOUT = 8                 # noeuds de conducteur ajoutés par itération (phase 1)
                            #   petit = plus fin mais plus lent
N_ITER_ECHANGE = 40         # nombre maximal d'itérations d'échange (phase 2)
CARTE_DEPART = "carte_test_valide.csv"   # carte CSV de départ (21 x 21, carré central)
FICHIER_SORTIE = "conception_finale.csv"


def germe_au_puits(chi, cl):
    """Place du conducteur sur les 3 premiers noeuds du bord gauche, aux lignes du puits.

    Pourquoi ? L'algorithme glouton ne modifie que l'intérieur de la grille (il laisse les
    3 noeuds de chaque bord inchangés, voir noeuds_autorises). Sans germe, il y aurait donc
    toujours 3 noeuds d'isolant entre le conducteur et le puits, et la chaleur devrait les
    traverser (l'isolant conduit 100 fois moins bien).

    Est-ce permis ? Oui : l'énoncé exige que le matériau soit UNIFORME sur les 3 premiers
    noeuds de chaque bord (les 3 noeuds d'une même ligne ont la même valeur), pas qu'il soit
    isolant. Ici chi[j, 0] = chi[j, 1] = chi[j, 2] = 1 : la règle est respectée.
    """
    chi = chi.copy()
    for j in range(chi.shape[0]):
        if cl["gauche"]["type"][j] == "D":        # ligne j appartient au puits (T = 0)
            chi[j, 0:3] = 1
    return chi


def construire_conception():
    n = N_REFERENCE
    cl = creer_cl_thermique(n, n, Ly=PRM_DEFAUT.Ly)

    # 1) Carte de départ : la carte CSV de référence, ramenée à la grille n x n.
    #    adapter_carte réechantillonne (plus proche voisin) et garde les bandes de 3 noeuds uniformes.
    chi_depart = adapter_carte(gc.lire_carte(CARTE_DEPART), n, n)

    # 2) Germe de conducteur collé au puits.
    chi_depart = germe_au_puits(chi_depart, cl)

    # 3) Optimisation gloutonne en 2 phases (voir opti_glouton.py) :
    #      phase 1 : on ajoute du conducteur là où |grad T|^2 est le plus grand, jusqu'à phi = 0,40
    #      phase 2 : on échange les noeuds conducteurs les moins utiles contre des noeuds isolants
    #                critiques, à phi constant, tant que la température moyenne baisse
    t0 = time.time()
    chi_opt, h_Tmoy, h_Tmax, h_phi = optimiser_glouton(
        chi_depart, cl, PRM_DEFAUT, n_ajout=N_AJOUT, n_iter_echange=N_ITER_ECHANGE)
    duree = time.time() - t0
    return chi_opt, cl, duree


if __name__ == "__main__":
    chi_opt, cl, duree = construire_conception()
    n = chi_opt.shape[0]

    # 4) Écriture du fichier remis (format imposé : CSV sans en-tête, 0 et 1, première ligne = j = 0).
    gc.ecrire_carte(FICHIER_SORTIE, chi_opt)

    # 5) Vérification comme le fera la correction : on RELIT le fichier, on contrôle les règles
    #    (taille, bandes uniformes, phi <= 0,40) puis on recalcule la performance.
    gc.verifier_conception(FICHIER_SORTIE)
    chi = gc.lire_carte(FICHIER_SORTIE)
    A, b = assembler_systeme(chi, cl, PRM_DEFAUT)
    T_moy, T_max, phi = mesurer_performance(resoudre(A, b), chi, PRM_DEFAUT)

    print(f"\nGrille de référence : {n} x {n}")
    print(f"Temps de calcul de l'optimisation : {duree:.1f} s")
    print(f"Performance : T_moy = {T_moy:.5f} | T_max = {T_max:.5f} | phi = {phi:.4f}")