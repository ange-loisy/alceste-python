import spacy
import os
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
import numpy as np
import matplotlib.pyplot as plt


#nlp = spacy.load("fr_core_news_lg")
nlp=spacy.load("fr_core_news_sm")
def preprocess_text(text):
    doc = nlp(text.lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]
    return " ".join(tokens)


def clean_corpus(folder):
    corpus = []
    for filename in os.listdir(folder):
        file_path = os.path.join(folder, filename)

        if filename.endswith(".txt"):
            with open(file_path, "r", encoding="utf-8") as file:
                lines = file.read().split("\n")
                corpus.extend([line for line in lines if len(line) > 0])  
    corpus_clean = [preprocess_text(doc) for doc in corpus]
    return corpus_clean

def create_matrix(corpus):
    vectorizer = CountVectorizer(binary=False)
    X = vectorizer.fit_transform(corpus)
    M = pd.DataFrame(X.toarray(), columns=vectorizer.get_feature_names_out())
    M.index = [f"texte n{i+1}" for i in range(M.shape[0])]
    return M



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


def get_top2_eigenvectors(M_normalized):
    M_transposed_M = M_normalized.T @ M_normalized


    # Affichage graphique des résultats sur les deux axes principaux (à revoir)
    eigenvalues, eigenvectors = np.linalg.eig(M_transposed_M)
    idx = np.argsort(eigenvalues)[::-1]
    top2_eigenvectors = eigenvectors[:, idx[:2]] # Deux plus grandes valeurs propres sélectionnées
    return top2_eigenvectors


def projection_and_plot(M_normalized, top2_eigenvectors, corpus_clean):
    P = top2_eigenvectors.T @ M_normalized
    x_coords = P[0, :]
    y_coords = P[1, :]
    vectorizer = CountVectorizer(binary=False)  
    labels = vectorizer.fit_transform(corpus_clean) # Les mots du corpus distincts aprés prétraitement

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