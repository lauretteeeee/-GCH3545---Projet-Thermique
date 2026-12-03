import os
import numpy as np
import matplotlib.pyplot as plt

from solveur import PRM_DEFAUT, assembler_systeme, resoudre
from conditions_limites import creer_cl_thermique, mesurer_performance
from opti_glouton import optimiser_glouton
import gestion_cartes as gc


def lancer_comparaison():
    # Création du dossier de sortie
    os.makedirs("resultats", exist_ok=True)

    # Taille de la grille (n - 1 multiple de 20 : 21, 41, 61, 81)
    n = 21
    cl = creer_cl_thermique(n, n, Ly=PRM_DEFAUT.Ly)

    # Paramètres adaptés à la grille 41x41 (selon le message du Membre 2)
    n_ajout = 4
    n_iter_echange = 40

    # --- SCÉNARIO 1 : Départ grille vide (tout isolant) ---
    print("1. Lancement de l'optimisation depuis une grille vide...")
    chi_vide = np.zeros((n, n), dtype=int)
    chi_opt_vide, h_Tmoy_vide, h_Tmax_vide, h_phi_vide = optimiser_glouton(
        chi_vide, cl, PRM_DEFAUT, n_ajout=n_ajout, n_iter_echange=n_iter_echange
    )

    # --- SCÉNARIO 2 : Départ depuis une carte CSV (Membre 1) ---
    print("2. Lancement de l'optimisation depuis la carte CSV initiale...")
    
    chi_init_csv = gc.lire_carte("carte_test_valide.csv")
    
    chi_opt_csv, h_Tmoy_csv, h_Tmax_csv, h_phi_csv = optimiser_glouton(
        chi_init_csv, cl, PRM_DEFAUT, n_ajout=n_ajout, n_iter_echange=n_iter_echange
    )

    # --- SÉLECTION DE LA MEILLEURE CARTE ---
    Tmoy_1, Tmax_1, phi_1 = h_Tmoy_vide[-1], h_Tmax_vide[-1], h_phi_vide[-1]
    Tmoy_2, Tmax_2, phi_2 = h_Tmoy_csv[-1], h_Tmax_csv[-1], h_phi_csv[-1]

    print(f"\nRésultat Départ Vide : T_moy = {Tmoy_1:.5f} | T_max = {Tmax_1:.5f} | phi = {phi_1:.3f}")
    print(f"Résultat Départ CSV  : T_moy = {Tmoy_2:.5f} | T_max = {Tmax_2:.5f} | phi = {phi_2:.3f}")

    if Tmoy_1 <= Tmoy_2:
        print("-> La meilleure conception est : Départ Vide")
        chi_gagnant, nom_gagnant = chi_opt_vide, "Départ Vide"
    else:
        print("-> La meilleure conception est : Départ CSV")
        chi_gagnant, nom_gagnant = chi_opt_csv, "Départ CSV"

    print("Carte gagnante valide selon evaluer_carte :", gc.evaluer_carte(chi_gagnant))
    # Sauvegarde pour le Membre 3 (études de sensibilité) et Membre 5
    np.save("resultats/chi_optimal.npy", chi_gagnant)

    # --- FIGURE 1 : Courbes de convergence (Départ vide vs Départ CSV) ---
    plt.figure(figsize=(8, 5))
    plt.plot(h_Tmoy_vide, label=f"Départ vide (final: {Tmoy_1:.4f})", linewidth=2)
    plt.plot(h_Tmoy_csv, "--", label=f"Départ CSV (final: {Tmoy_2:.4f})", linewidth=2)
    plt.xlabel("Itération")
    plt.ylabel(r"Température moyenne $\overline{T}$")
    plt.title("Comparaison des stratégies d'initialisation")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("resultats/comparaison_convergence.png", dpi=200)

    # --- FIGURE 2 : Carte optimale (chi) et champ de température (T) ---
    A, b = assembler_systeme(chi_gagnant, cl, PRM_DEFAUT)
    T_opt = resoudre(A, b).reshape((n, n))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Sous-graphique gauche : Répartition des matériaux
    im0 = axes[0].imshow(chi_gagnant, origin="lower", extent=[0, 1, 0, 1], cmap="Greys")
    axes[0].set_title(f"Matériaux optimaux ({nom_gagnant})")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    plt.colorbar(im0, ax=axes[0], label=r"$\chi$ (0=isolant, 1=conducteur)")

    # Sous-graphique droit : Champ de température
    X, Y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    im1 = axes[1].contourf(X, Y, T_opt, levels=25, cmap="inferno")
    axes[1].set_title(rf"Température $T(x,y)$ ($\overline{{T}}={min(Tmoy_1, Tmoy_2):.4f}$)")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")
    plt.colorbar(im1, ax=axes[1], label="Température T")

    plt.tight_layout()
    plt.savefig("resultats/carte_optimale_et_temperature.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    lancer_comparaison()