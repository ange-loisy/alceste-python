import spacy
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
import matplotlib.pyplot as plt
import numpy as np
import time
# Charger le modèle spaCy pour le français
nlp = spacy.load("fr_core_news_sm")

def preprocess_text(text):
    doc = nlp(text.lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]
    return " ".join(tokens)


def normalisation_sinkhorn_knopp(M, max_iter=40, tol=1e-6):
    """
    Applique l'algorithme de Sinkhorn-Knopp pour normaliser la matrice M
    afin que la somme des lignes et des colonnes soit égale à 1.

    Paramètres :
        M : ndarray
            Matrice d'occurrence non-négative.
        max_iter : int
            Nombre maximal d'itérations.
        tol : float
            Tolérance pour la convergence.

    Retourne :
        M_normalized : ndarray
            Matrice normalisée.
    """
    # Copie de la matrice pour éviter de modifier l'original
    #M = np.array(M, dtype=np.float64)

    for _ in range(max_iter):
        #Normalisation sur les lignes
        row_sums = M.sum(axis=1)
        M_normalized_rows = M.div(row_sums, axis=0)


        # Normalisation sur les colonnes
        col_sums = M_normalized_rows.sum(axis=0)
        M_normalized = M_normalized_rows.div(col_sums, axis=1)
        # Vérification de la convergence
        if np.allclose(M.sum(axis=1), 1, atol=tol) and np.allclose(M.sum(axis=0), 1, atol=tol):
            print("Convergence atteinte après {} itérations.".format(_ + 1))
            break

    return M_normalized






corpus = [
    "ara Les acteurs sociaux négocient le sens de l'intelligence artificielle dans la société.",
    "ara ara La réglementation de l'IA par la Commission Européenne est un enjeu majeur.",
    "Les entreprises technologiques investissent massivement dans l'innovation.",
    "Le débat sur l'éthique de l'intelligence artificielle est complexe et multidimensionnel.",
    "Les politiques publiques influencent les stratégies des organisations dans le domaine de l'IA.",
    "Le caca est cuit.",
    "L’objectif de l’ADS est d’étudier la proximité et les relations entre les éléments d’un ensemble, sous"
    "forme d’arbres maximum : le nombre de liens entre deux items évoluant « comme le carré du nombre"
    "de sommets » (Flament & Rouquette, 2003 : 88) [2], l’ADS cherche à réduire le nombre de ces liens"
    "pour aboutir à « un graphe connexe et sans cycle » (Degenne & Vergès, 1973 : 473) [3]. L’arbre"
    "maximum est donc l’arbre créé par les arêtes les plus fortes du graphique des relations totales. C’est"
    "l’arbre le plus simple que l’on peut obtenir, mais c’est aussi le plus lourd (en termes d’information)."
]

corpus_clean = [preprocess_text(doc) for doc in corpus]

# Construction de la matrice document-terme 
vectorizer = CountVectorizer(binary=False)  
X = vectorizer.fit_transform(corpus_clean)
M = pd.DataFrame(X.toarray(), columns=vectorizer.get_feature_names_out())
#print("Matrice document-terme :")
print(M,"fin de matrice doc terme") # Bonne matrice d'occurence pour le corpus


# Normalisation sur les colonnes
col_sums = M.sum(axis=0)
M_normalized = M.div(col_sums, axis=1)

# Ensure M_normalized is real
M_normalized = M_normalized.astype(float)

print(M_normalized)
print("\nSomme des lignes :", M_normalized.sum(axis=1))
print("Somme des colonnes :", M_normalized.sum(axis=0))

# ✅ 2. Décomposition en Valeurs Singulières (SVD)
U, S, Vt = np.linalg.svd(M_normalized, full_matrices=False)

# ✅ 3. Sélection des 2 premiers axes pour les mots (ligne de Vt)
P_mots = Vt[:2, :]  # On prend les 2 premiers vecteurs propres des mots
"""print(P_mots.shape,"cghchch")
time.sleep(2548097)

# ✅ 2. Décomposition en Valeurs Singulières (SVD)
U, S, Vt = np.linalg.svd(M_normalized, full_matrices=False)

# ✅ 3. Sélection des 2 premiers axes factoriels
top2_V = Vt[:2, :]  # On prend les 2 premiers vecteurs propres
print(Vt.shape, top2_V.shape)
print("\nDeux premiers vecteurs propres :\n", top2_V)
# ✅ 4. Projection des mots dans l’espace des axes principaux
P = top2_V @ M_normalized.T  # P a maintenant la bonne taille
print("P est",P)"""



"""# Calcul de la transposée multipliée par elle-même
M_transposed_M = M_normalized.T @ M_normalized
print("\nMatrice transposée multipliée par elle-même :", M_transposed_M)
print(M_normalized.shape, M_transposed_M.shape,M_normalized.T.shape)
# Affichage graphique des résultats sur les deux axes principaux (à revoir)
eigenvalues, eigenvectors = np.linalg.eig(M_transposed_M)
# Ensure eigenvalues and eigenvectors are real
eigenvalues = np.real(eigenvalues)
eigenvectors = np.real(eigenvectors)
idx = np.argsort(eigenvalues)[::-1]
print(idx)
top2_eigenvalues = eigenvalues[idx[:2]]
print("Deux plus grandes valeurs propres :", top2_eigenvalues)
top2_eigenvectors = eigenvectors[:, idx[:2]] # Deux plus grandes valeurs propres sélectionnées

# Ensure P is calculated correctly
P = top2_eigenvectors.T @ M_normalized"""

x_coords = P_mots[0, :]
y_coords = P_mots[1, :]
print(x_coords)
print(x_coords.shape,"eezdfe")
labels = vectorizer.get_feature_names_out() # Les mots du corpus distincts après prétraitement

plt.figure(figsize=(6, 6))
plt.axhline(0, color='grey', linestyle='--')
plt.axvline(0, color='grey', linestyle='--')
plt.scatter(x_coords, y_coords, color='blue')
for i, label in enumerate(labels):
    plt.text(x_coords[i], y_coords[i], label, fontsize=12, ha='right') # On affiche chaque mot en ses coordonnées dans le plan
plt.xlabel("Axe 1")
plt.ylabel("Axe 2")
plt.title("Projection des mots sur le plan factoriel principal")
plt.show()