from gestion_cartes import verifier_conception, grille_vide, carte_reference, evaluer_carte

# 1) Vérification de la conception finale
verifier_conception("carte_test_valide.csv")

# 2) Grille vide
chi0 = grille_vide(21)
print("Grille vide :", chi0.shape, "nb de 1 =", chi0.sum(), "admissible =", evaluer_carte(chi0))

# 3) Carte de référence
chi_ref = carte_reference("carte_test_valide.csv")
print("Carte de référence :", chi_ref.shape, "admissible =", evaluer_carte(chi_ref))
