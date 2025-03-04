import numpy as np

def normalize_by_row(matrix):
    """Normalise chaque ligne de la matrice pour que la somme des éléments de chaque ligne soit égale à 1."""
    row_sums = matrix.sum(axis=1, keepdims=True)#Calcule la somme des éléments de chaque ligne et conserve la dimension de la matrice d'origine.
    row_sums = np.where(row_sums == 0, 1e-8, row_sums) #Remplace les sommes nulles par une petite constante (1e-8) pour éviter la division par zéro
    return matrix / row_sums #Divise chaque élément de la matrice par la somme de sa ligne respective, normalisant ainsi chaque ligne


def normalize_by_column(matrix):
    """Normalise chaque colonne de la matrice pour que la somme des éléments de chaque colonne soit égale à 1."""
    col_sums = matrix.sum(axis=0, keepdims=True)  # Calcule la somme des éléments de chaque colonne et conserve la dimension de la matrice d'origine
    col_sums = np.where(col_sums == 0, 1e-8, col_sums)  # Remplace les sommes nulles par une petite constante (1e-8) pour éviter la division par zéro.
    return matrix / col_sums  # Divise chaque élément de la matrice par la somme de sa colonne respective, normalisant ainsi chaque colonne

def normalize_z_score(matrix):
    """Normalise chaque élément de la matrice en utilisant la normalisation Z-score."""
    mean = matrix.mean(axis=0, keepdims=True) #Calcule la moyenne des éléments de chaque colonne et conserve la dimension de la matrice d'origine.
    std = matrix.std(axis=0, keepdims=True) + 1e-8  # Ajouter une petite constante pour éviter la division par zéro
    return (matrix - mean) / std # transforme chaque élément en soustrayant la moyenne de sa colonne et en divisant par l'écart-type de sa colonne
    