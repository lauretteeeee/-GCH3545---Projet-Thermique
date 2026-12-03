"""UTILITAIRES communs aux scripts à lancer.

preparer_dossier : supprime puis recrée un dossier de résultats, pour que chaque exécution
                   REMPLACE les anciens fichiers au lieu de s'ajouter à eux.
"""
import os
import shutil


def preparer_dossier(nom):
    """Vide (supprime puis recrée) le dossier de résultats `nom`, situé à la racine du projet.

    Sécurité : on n'accepte qu'un nom simple (pas de chemin absolu, pas de '..'), car cette
    fonction SUPPRIME le dossier. Les scripts font os.chdir(racine du projet) avant de l'appeler.
    """
    if os.path.isabs(nom) or ".." in nom or nom in ("", "."):
        raise ValueError(f"Nom de dossier de résultats non autorisé : {nom!r}")
    if os.path.isdir(nom):
        shutil.rmtree(nom)
    os.makedirs(nom)
