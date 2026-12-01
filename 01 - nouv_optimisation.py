"""Script principal de la partie B : compare les stratégies de départ de l'algorithme
glouton, choisit la meilleure conception, l'exporte en CSV et produit les figures.

Ce script COMPARE les stratégies. Le fichier remis (conception_finale.csv) est produit par
conception_finale.py, qui refait uniquement la stratégie retenue.

Usage :  python optimisation.py
Sorties (dossier resultats/) : comparaison_convergence.png, carte_optimale_et_temperature.png,
tableau_recapitulatif.csv.
"""
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")                  # on sauvegarde les figures : aucune fenêtre ne bloque l'exécution
import matplotlib.pyplot as plt

from solveur import PRM_DEFAUT, assembler_systeme, resoudre
from conditions_limites import creer_cl_thermique, mesurer_performance
from opti_glouton import optimiser_glouton
from etudes_sensibilites import adapter_carte
import gestion_cartes as gc

# Paramètres et fonction germe_au_puits : définis UNE seule fois, dans conception_finale.py
from conception_finale import (N_REFERENCE, N_AJOUT, N_ITER_ECHANGE, CARTE_DEPART,
                               germe_au_puits)

DOSSIER = "resultats"


def evaluer(chi, cl):
    """Résout le problème et retourne (T_moy, T_max, phi)."""
    A, b = assembler_systeme(chi, cl, PRM_DEFAUT)
    return mesurer_performance(resoudre(A, b), chi, PRM_DEFAUT)


def lancer_comparaison():
    os.makedirs(DOSSIER, exist_ok=True)
    n = N_REFERENCE
    cl = creer_cl_thermique(n, n, Ly=PRM_DEFAUT.Ly)

    # Cartes de départ
    chi_vide = np.zeros((n, n), dtype=int)
    chi_csv = adapter_carte(gc.lire_carte(CARTE_DEPART), n, n)    # carte CSV ramenée à la grille n x n
    departs = {
        "Vide sans germe (version initiale)": chi_vide,
        "Vide + germe au puits": germe_au_puits(chi_vide, cl),
        "Carte CSV + germe au puits": germe_au_puits(chi_csv, cl),
    }

    # Optimisation depuis chaque départ
    resultats = {}
    for nom, chi_depart in departs.items():
        print(f"Optimisation : {nom} (n = {n}) ...")
        t0 = time.time()
        chi_opt, h_Tmoy, h_Tmax, h_phi = optimiser_glouton(
            chi_depart, cl, PRM_DEFAUT, n_ajout=N_AJOUT, n_iter_echange=N_ITER_ECHANGE)
        duree = time.time() - t0
        resultats[nom] = dict(chi=chi_opt, h_Tmoy=h_Tmoy, Tmoy=h_Tmoy[-1], Tmax=h_Tmax[-1],
                              phi=h_phi[-1], duree=duree, adm=gc.evaluer_carte(chi_opt))

    # Tableau récapitulatif
    print(f"\n{'Départ':38s} {'T_moy':>9s} {'T_max':>9s} {'phi':>7s} {'temps [s]':>10s}  admissible")
    lignes = ["depart,T_moy,T_max,phi,temps_s,admissible"]
    for nom, r in resultats.items():
        print(f"{nom:38s} {r['Tmoy']:9.4f} {r['Tmax']:9.4f} {r['phi']:7.3f} {r['duree']:10.1f}  {r['adm']}")
        lignes.append(f"{nom},{r['Tmoy']:.6f},{r['Tmax']:.6f},{r['phi']:.6f},{r['duree']:.1f},{r['adm']}")
    with open(os.path.join(DOSSIER, "tableau_recapitulatif.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(lignes) + "\n")

    # Sélection : meilleure T_moy parmi les cartes admissibles
    admissibles = {nom: r for nom, r in resultats.items() if r["adm"]}
    nom_gagnant = min(admissibles, key=lambda nom: admissibles[nom]["Tmoy"])
    chi_gagnant = admissibles[nom_gagnant]["chi"]
    print(f"\n-> Meilleure conception : {nom_gagnant}")

    # Performance recalculée de la conception gagnante
    Tmoy, Tmax, phi = evaluer(chi_gagnant, cl)
    print(f"Performance recalculée : T_moy = {Tmoy:.5f} | T_max = {Tmax:.5f} | phi = {phi:.4f}")
    print("Le fichier conception_finale.csv est produit par conception_finale.py.\n")

    # --- FIGURE 1 : convergence de T_moy
    plt.figure(figsize=(8, 5))
    for nom, r in resultats.items():
        plt.plot(r["h_Tmoy"], linewidth=2, label=f"{nom} (final : {r['Tmoy']:.3f})")
    plt.xlabel("Itération")
    plt.ylabel(r"Température moyenne $\overline{T}$")
    plt.yscale("log")
    plt.title(f"Comparaison des stratégies d'initialisation (n = {n})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(DOSSIER, "comparaison_convergence.png"), dpi=200)
    plt.close()

    # --- FIGURE 2 : carte optimale et champ de température
    A, b = assembler_systeme(chi_gagnant, cl, PRM_DEFAUT)
    T_opt = resoudre(A, b).reshape((n, n))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    im0 = axes[0].imshow(chi_gagnant, origin="lower", extent=[0, 1, 0, 1], cmap="Greys")
    axes[0].set_title(f"Matériaux optimaux ({nom_gagnant})")
    axes[0].set_xlabel("x"); axes[0].set_ylabel("y")
    plt.colorbar(im0, ax=axes[0], label=r"$\chi$ (0 = base, 1 = conducteur)")
    X, Y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    im1 = axes[1].contourf(X, Y, T_opt, levels=25, cmap="inferno")
    axes[1].set_title(rf"Température $T(x,y)$ ($\overline{{T}}={Tmoy:.3f}$)")
    axes[1].set_xlabel("x"); axes[1].set_ylabel("y")
    plt.colorbar(im1, ax=axes[1], label="Température T")
    plt.tight_layout()
    plt.savefig(os.path.join(DOSSIER, "carte_optimale_et_temperature.png"), dpi=200)
    plt.close()


if __name__ == "__main__":
    lancer_comparaison()