import spacy
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from adjustText import adjust_text
from sklearn.feature_extraction.text import CountVectorizer
from scipy.cluster.hierarchy import linkage, fcluster
import matplotlib.colors as mcolors

# Charger le modèle français
nlp = spacy.load("fr_core_news_sm")
nlp.max_length = 20000000

def preprocess_text(text):
    doc = nlp(text.lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]
    return " ".join(tokens)

def clean_corpus(folder):
    corpus_clean = []
    filenames = []
    valid_extensions = (".txt", ".weechatlog")
    
    for filename in os.listdir(folder):
        file_path = os.path.join(folder, filename)
        if filename.endswith(valid_extensions):
            with open(file_path, "r", encoding="utf-8") as file:
                text = file.read()
            processed_text = preprocess_text(text)
            corpus_clean.append(processed_text)
            filenames.append(filename)
    
    return corpus_clean, filenames

def create_matrix(corpus):
    vectorizer = CountVectorizer(binary=False)
    X = vectorizer.fit_transform(corpus)
    return pd.DataFrame(X.toarray(), columns=vectorizer.get_feature_names_out()), vectorizer

def calc_afc(data):
    # Calcul des sommes marginales
    row_sums = data.sum(axis=1)
    col_sums = data.sum(axis=0)
    n = data.values.sum()
    
    # Matrice des profils
    P = data / n
    r = row_sums / n
    c = col_sums / n
    
    # Matrice des résidus standardisés
    E = np.outer(r, c)
    S = (P - E) / np.sqrt(E)
    
    # SVD
    U, D, Vt = np.linalg.svd(S, full_matrices=False)
    
    # Coordonnées factorielles
    F = U * D
    G = Vt.T * D
    
    # Contributions et qualités de représentation
    contrib_row = (F**2) / np.sum(F**2, axis=0)
    contrib_col = (G**2) / np.sum(G**2, axis=0)
    
    return F, G, col_sums, contrib_col

# Chemin du dossier
folder_path = "../corpus_litterature"

# Nettoyage et préparation des données
corpus, filenames = clean_corpus(folder_path)
data_matrix, vectorizer = create_matrix(corpus)

# Calcul de l'AFC
F, G, word_weights, contrib_words = calc_afc(data_matrix)

# Extraction des mots
words = vectorizer.get_feature_names_out()

# Clustering des mots basé sur leurs coordonnées factorielles
Z_words = linkage(G[:, :2], method="ward")
num_clusters = 4  # Ajustez selon vos besoins
word_clusters = fcluster(Z_words, num_clusters, criterion="maxclust")

# Préparer les couleurs pour les clusters
colors = ['green', 'purple', 'red', 'cyan', 'orange', 'blue']  # Ajoutez plus de couleurs si nécessaire
cluster_colors = {i+1: colors[i % len(colors)] for i in range(num_clusters)}

# Calculer l'inertie expliquée par chaque axe
explained_variance = np.round(100 * np.square(G).sum(axis=0) / np.square(G).sum(), 2)

# Préparer la figure
plt.figure(figsize=(22, 18))
plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
plt.axvline(x=0, color='k', linestyle='-', alpha=0.3)

# Étiquettes des axes
plt.xlabel(f'Facteur 1 - {explained_variance[0]}%', fontsize=14)
plt.ylabel(f'Facteur 2 - {explained_variance[1]}%', fontsize=14)
plt.title('Analyse Factorielle des Correspondances', fontsize=18)

# Filtrer les mots à afficher - équilibrage entre densité et lisibilité
min_weight = np.percentile(word_weights, 50)  # Ajustez pour contrôler le nombre de mots
max_words_to_show = 400  # Nombre raisonnable pour éviter les chevauchements

significant_words_idx = np.where(word_weights > min_weight)[0]
if len(significant_words_idx) > max_words_to_show:
    significant_words_idx = np.argsort(-word_weights)[:max_words_to_show]

# Afficher les mots sur le graphique
texts = []
for idx in significant_words_idx:
    x, y = G[idx, 0], G[idx, 1]
    cluster = word_clusters[idx]
    color = cluster_colors[cluster]
    
    # Calculer la taille du texte en fonction de son poids/contribution
    weight_normalized = (word_weights[idx] - min_weight) / (word_weights.max() - min_weight)
    # Réduire légèrement la plage de taille des polices pour permettre plus de mots
    text_size = 8 + 12 * weight_normalized
    
    # Afficher le mot avec une taille et une couleur selon son importance et son cluster
    t = plt.text(x, y, words[idx], fontsize=text_size, color=color, ha='center', va='center', 
                alpha=min(0.8 + 0.2 * weight_normalized, 1.0))
    texts.append(t)

# Ajuster les positions des textes avec des paramètres équilibrés
adjust_text(texts, 
           arrowprops=dict(arrowstyle='-', color='none'),  # Lignes invisibles
           expand_text=(1.03, 1.03),     # Expansion modérée 
           expand_points=(1.02, 1.02),   # Expansion modérée
           force_text=(0.4, 0.4),        # Force moyenne pour éviter les chevauchements
           force_points=(0.4, 0.4),      # Force moyenne
           only_move={'points':'xy', 'texts':'xy'},  # Permet le déplacement dans toutes les directions
           lim=500)                       # Plus d'itérations pour un meilleur ajustement

# Afficher la grille
plt.grid(True, linestyle='--', alpha=0.3)

# Ajouter une légende pour les clusters de mots
from matplotlib.lines import Line2D
legend_elements = [Line2D([0], [0], marker='o', color='w', markerfacecolor=color, 
                         markersize=10, label=f'Groupe {i+1}') 
                  for i, color in enumerate(colors[:num_clusters])]
plt.legend(handles=legend_elements, loc='upper right')

# Ajuster les limites du graphique pour un bon équilibre
x_range = G[:, 0].max() - G[:, 0].min()
y_range = G[:, 1].max() - G[:, 1].min()
plt.xlim(G[:, 0].min() - 0.1 * x_range, G[:, 0].max() + 0.1 * x_range)
plt.ylim(G[:, 1].min() - 0.1 * y_range, G[:, 1].max() + 0.1 * y_range)

plt.tight_layout()
plt.show()