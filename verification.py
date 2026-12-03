"""VÉRIFICATION DU LOGICIEL (partie A).   python verification_partie_A.py

(L'énoncé impose la commande « python verification.py » : le petit fichier verification.py
 à côté de celui-ci se contente de lancer ce script. Voir son commentaire.)

Sections : 1) solution manufacturée (ordre 2)   2) bilan d'énergie
           3) monotonie                          4) deux couches (solution exacte 1D)
Les modules sont dans fichiers_fonctions/ ; la figure est écrite dans resultats_verification/
(dossier vidé à chaque exécution). Durée : environ 15 s. Aucun paramètre à modifier.

Ce fichier contient aussi les fonctions de la solution manufacturée :
  generer_solution_manufacturee : construit T_m, le terme source Q_m et les dérivées avec SymPy
  construire_cl_manufacturees   : conditions aux limites tirées de T_m (Dirichlet haut/bas, Neumann côtés)
  etude_convergence             : résout sur 4 grilles et calcule les erreurs L2, Linf et l'ordre
Les trois tests physiques (bilan, monotonie, deux couches) sont dans fichiers_fonctions/tests_physiques.py.
"""
import os
import sys

# --- Réglages techniques (ne pas modifier) : les modules sont dans fichiers_fonctions/ ---
DOSSIER_PROJET = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(DOSSIER_PROJET, "fichiers_fonctions"))
os.chdir(DOSSIER_PROJET)
# -------------------------------------------------------------------------------------

from solveur import PRM_DEFAUT, assembler_systeme, resoudre
from conditions_limites import creer_cl_thermique
import tests_physiques
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use("Agg")          # figures sauvegardées, aucune fenêtre ne bloque l'exécution
import matplotlib.pyplot as plt
from utilitaires import preparer_dossier

def generer_solution_manufacturee(k_val) :
    """Retourne les fonctions Python (Tm, Qm, dTm_dx, dTm_dy) pour k constant."""
    x, y = sp.symbols("x y")
    # Fonction lisse non polynomiale
    Tm_expr = sp.sin(sp.pi * x) * sp.cos(sp.pi * y)

    # Terme source de l'ÉDP : Q = -div(k * grad(T)) = -k * (d2T/dx2 + d2T/dy2)
    Qm_expr = -k_val * (sp.diff(Tm_expr, x, 2) + sp.diff(Tm_expr, y, 2))
    dTm_dx_expr = sp.diff(Tm_expr, x)
    dTm_dy_expr = sp.diff(Tm_expr, y)

    # Conversion en fonctions NumPy rapides test
    Tm = sp.lambdify((x, y), Tm_expr, "numpy")
    Qm = sp.lambdify((x, y), Qm_expr, "numpy")
    dTm_dx = sp.lambdify((x, y), dTm_dx_expr, "numpy")
    dTm_dy = sp.lambdify((x, y), dTm_dy_expr, "numpy")
    return Tm, Qm, dTm_dx, dTm_dy

def construire_cl_manufacturees(nx, ny, k_val, Tm, dTm_dx, dTm_dy, Lx=1.0, Ly=1.0):
    """Construit le dictionnaire cl (Dirichlet en bas/haut, Neumann à gauche/droite)."""
    x = np.linspace(0, Lx, nx)
    y = np.linspace(0, Ly, ny)

    # Flux sortant qn = -k * dT/dn (normale sortante : -x à gauche, +x à droite). 
    qn_gauche = -k_val * (-dTm_dx(0.0, y))
    qn_droite = -k_val * (+dTm_dx(Lx, y))

    cl = {
        "bas": {"type": np.full(nx, "D"), "valeur": Tm(x, 0.0)},
        "haut": {"type": np.full(nx, "D"), "valeur": Tm(x, Ly)},
        "gauche": {"type": np.full(ny, "N"), "valeur": qn_gauche},
        "droite": {"type": np.full(ny, "N"), "valeur": qn_droite},
    }
    return cl


def etude_convergence(chi_val, label):
    # Exécute la convergence sur 4 grilles pour chi uniforme (0 ou 1)
    k0 = PRM_DEFAUT.k0
    k1 = PRM_DEFAUT.k1
    Lx = PRM_DEFAUT.Lx
    Ly = PRM_DEFAUT.Ly
    k_val = k1 if chi_val == 1 else k0

    Tm, Qm, dTm_dx, dTm_dy = generer_solution_manufacturee(k_val)

    # 4 grilles successives (n - 1 multiple de 20)
    tailles = [21, 41, 81, 161]
    hs, err_L2, err_Linf = [], [], []

    for n in tailles:
        h = Lx / (n - 1)
        chi = np.full((n, n), chi_val, dtype=int)
        cl = construire_cl_manufacturees(n, n, k_val, Tm, dTm_dx, dTm_dy, Lx=Lx, Ly=Ly)

        A, b = assembler_systeme(chi, cl, PRM_DEFAUT, terme_source=Qm)
        T_num = resoudre(A, b).reshape((n, n))

        X, Y = np.meshgrid(np.linspace(0, Lx, n), np.linspace(0, Ly, n))
        erreur = T_num - Tm(X, Y)

        hs.append(h)
        err_L2.append(np.sqrt(h**2 * np.sum(erreur**2)))
        err_Linf.append(np.max(np.abs(erreur)))

    # Affichage des résultats et ordres p = ln(e_h / e_{h/2}) / ln(2)
    print(f"\n--- Vérification MSM ({label}, k = {k_val}) ---")
    for i in range(len(tailles)):
        if i == 0:
            print(f"n={tailles[i]:3d} | h={hs[i]:.5f} | L2={err_L2[i]:.3e} | Linf={err_Linf[i]:.3e}")
        else:
            p2 = np.log(err_L2[i - 1] / err_L2[i]) / np.log(2)
            pinf = np.log(err_Linf[i - 1] / err_Linf[i]) / np.log(2)
            print(f"n={tailles[i]:3d} | h={hs[i]:.5f} | L2={err_L2[i]:.3e} (p={p2:.2f}) | Linf={err_Linf[i]:.3e} (p={pinf:.2f})")

    return hs, err_L2, err_Linf

if __name__ == "__main__":
    # ==================================================================================
    # 1) SOLUTION MANUFACTURÉE (MSM)
    #    On choisit une solution connue T_m = sin(pi x) cos(pi y), on calcule le terme source
    #    qui la produit, puis on vérifie que le solveur la retrouve avec une erreur qui
    #    diminue en h^2 (ordre 2). On le fait deux fois : chi = 1 partout, puis chi = 0 partout.
    #    Résultat attendu : ordre p ~ 2,0 pour les normes L2 et Linf.
    # ==================================================================================
    hs, L2_1, Linf_1 = etude_convergence(chi_val=1, label="Conducteur")
    _, L2_0, Linf_0 = etude_convergence(chi_val=0, label="Isolant")

    # Figure du rapport : erreur L2 en fonction de h (échelle log-log) avec la pente 2 de référence
    plt.figure()
    plt.loglog(hs, L2_1, "o-", linewidth=2.5, markersize=8, label=r"$L_2$ ($\chi=1$, $k=k_1$)")
    plt.loglog(hs, L2_0, "s--", linewidth=1.5, markersize=5, label=r"$L_2$ ($\chi=0$, $k=k_0$)")
    plt.loglog(hs, [L2_1[0] * (h / hs[0])**2 for h in hs], "k--", label="Pente 2")
    plt.xlabel("Pas de grille $h$")
    plt.ylabel("Erreur")
    plt.legend()
    plt.grid(True, which="both")
    preparer_dossier("resultats_verification")      # vide le dossier : la figure est remplacée à chaque exécution
    plt.savefig(os.path.join("resultats_verification", "convergence_msm.png"), dpi=200)
    plt.close()

    # ==================================================================================
    # 2) BILAN D'ÉNERGIE (tests_physiques.verifier_bilan_energie)
    #    Toute la chaleur produite (Q x aire = 1) doit sortir par le puits. On calcule le flux
    #    aux noeuds du puits et on le compare à 1. L'écart diminue avec le raffinement, mais à
    #    l'ordre ~0,5 seulement : le flux est singulier aux extrémités du puits, ce qui ralentit
    #    l'intégration par trapèzes (ce n'est pas un défaut du solveur).
    # ==================================================================================
    print("\n=== Bilan d'énergie (chi = 0 partout) ===")
    erreur_precedente = None
    for n in [41, 81, 161, 321]:
        chi = np.zeros((n, n))                       # aucune zone conductrice
        cl = creer_cl_thermique(n, n)                # conditions aux limites du projet (puits à gauche)
        A, b = assembler_systeme(chi, cl, PRM_DEFAUT)
        sol = resoudre(A, b)
        q_produit, q_sortant, erreur = tests_physiques.verifier_bilan_energie(sol, chi, PRM_DEFAUT)
        if erreur_precedente is None:
            print(f"n = {n:3d} : q produit = {q_produit:.3f} | q sortant = {q_sortant:.4f} | erreur = {erreur:.3e}")
        else:
            ordre = np.log(erreur_precedente / erreur) / np.log(2)      # ordre observé entre deux grilles
            print(f"n = {n:3d} : q produit = {q_produit:.3f} | q sortant = {q_sortant:.4f} | erreur = {erreur:.3e} | ordre = {ordre:.2f}")
        erreur_precedente = erreur

    # ==================================================================================
    # 3) MONOTONIE (tests_physiques.verifier_monotonie)
    #    On ajoute des blocs de conducteur un par un : la température moyenne ne doit jamais
    #    augmenter. Ce test détecte une inversion k0/k1 ou une erreur de signe.
    # ==================================================================================
    print("\n=== Monotonie (ajout de blocs de conducteur) ===")
    if tests_physiques.verifier_monotonie(PRM_DEFAUT):
        print("Test réussi : T_moy ne remonte jamais.")
    else:
        print("ÉCHEC : T_moy a augmenté en ajoutant du conducteur.")

    # ==================================================================================
    # 4) DEUX COUCHES (tests_physiques.verifier_deux_couches)
    #    Deux bandes de matériaux (base puis conducteur) rendent le problème 1D, dont la solution
    #    exacte est connue. Ce test sollicite la moyenne harmonique de la conductivité à
    #    l'interface, que la MSM (k uniforme) ne teste pas. On le fait avec les couches selon
    #    x puis selon y. Résultat attendu : ordre ~2.
    # ==================================================================================
    print("\n=== Deux couches (solution exacte 1D) ===")
    for orientation in ["x", "y"]:
        erreur_precedente = None
        for n in [41, 81, 161]:
            erreur = tests_physiques.verifier_deux_couches(PRM_DEFAUT, n, orientation)
            if erreur_precedente is None:
                print(f"couches selon {orientation}, n = {n:3d} : erreur relative = {erreur:.3e}")
            else:
                ordre = np.log(erreur_precedente / erreur) / np.log(2)
                print(f"couches selon {orientation}, n = {n:3d} : erreur relative = {erreur:.3e} | ordre = {ordre:.2f}")
            erreur_precedente = erreur
