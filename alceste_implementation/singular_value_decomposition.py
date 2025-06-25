import utils
import io
import contextlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import linkage, fcluster

def calc_afc(data):
    """
    data : DataFrame pandas (documents x termes) avec des entiers >= 0
    Retourne : 
       F, G, col_sums, contrib_col
    """

    # Sommes de lignes et de colonnes
    row_sums = data.sum(axis=1)   # Series (taille = nombre de documents)
    col_sums = data.sum(axis=0)   # Series (taille = nombre de termes)
    n = data.values.sum()         # scalaire

    # Supprimer toute colonne dont la somme est nulle
    #    (col_sums > 0) renvoie un Series de booléens qu'on utilise pour filtrer
    non_zero_cols = col_sums[col_sums > 0].index
    data = data.loc[:, non_zero_cols]
    col_sums = col_sums.loc[non_zero_cols]  # on réactualise après filtre

    # (Optionnel mais conseillé) : vérifier qu'il reste bien des colonnes
    if col_sums.empty:
        print("⚠️ Après suppression des colonnes nulles, plus aucune colonne à analyser.")
        return None, None, None, None

    # Recalculer P, r, c
    P = data / n               # DataFrame de fréquences (documents × termes)
    r = row_sums / n           # Series (documents)
    c = col_sums / n           # Series (termes non nuls)

    # Matrice des effectifs attendus
    E = np.outer(r, c)         # numpy.ndarray (n_docs × n_terms_non_nuls)

    # Pour éviter sqrt(0), on ajoute un epsilon infime
    epsilon = 1e-8
    E_safe = E + epsilon

    # Calcul des écarts normalisés
    #    S est un numpy.ndarray obtenu en retirant E de P puis en normalisant
    S = (P.values - E_safe) / np.sqrt(E_safe)

    # Vérifier l’absence de NaN / inf (diagnostic rapide)
    if np.isnan(S).any() or np.isinf(S).any():
        print("⚠️ La matrice S contient encore des NaN ou inf. Impossible de calculer la SVD.")
        return None, None, None, None

    # Décomposition SVD
    U, D, Vt = np.linalg.svd(S, full_matrices=False)

    # Calcul des coordonnées factorielles
    F = U * D            # F : coordonnées des documents
    G = Vt.T * D         # G : coordonnées des termes

    # Calcul des contributions
    contrib_row = (F**2) / np.sum(F**2, axis=0)
    contrib_col = (G**2) / np.sum(G**2, axis=0)

    return F, G, col_sums, contrib_col


def process_svd(corpus, max_mots, q=0.75, expo=2, n_iter=50, shift_frac=0.02):
    # AFC (on masque la sortie console)
    with contextlib.redirect_stdout(io.StringIO()):
        data_matrix, vectorizer = utils.create_matrix(corpus)
        F, G, word_weights_ser, _ = calc_afc(data_matrix)
        words = vectorizer.get_feature_names_out()

    # Convertir la Series en array pour indexer par position
    word_weights = word_weights_ser.values

    # Vérif qu’on a au moins 2 dimensions
    if G.shape[1] < 2:
        print("⚠️ Pas assez de composantes pour tracer.")
        return

    # Clustering
    Z = linkage(G[:, :2], method="ward")
    clusters = fcluster(Z, 4, criterion="maxclust")

    # Seuil et sélection
    seuil = np.percentile(word_weights, 100 * q)
    max_w = word_weights.max()
    idxs = np.where(word_weights > seuil)[0]
    if len(idxs) > max_mots:
        idxs = np.argsort(-word_weights)[:max_mots]

    # Préparation du colormap discret
    base_colors = plt.cm.tab10.colors

    # Tracé initial
    fig, ax = plt.subplots(figsize=(12,8), dpi=120)

    # Placement initial des textes
    alpha = 0.5
    min0, max0 = 8, 50
    min_limit = 4
    max_limit = 30
    A_min = (min0 - min_limit) * (max_mots ** alpha)
    A_max = (max0 - max_limit) * (max_mots ** alpha)

    min_size = min_limit + A_min * (max_mots ** -alpha)
    max_size = max_limit + A_max * (max_mots ** -alpha)
    texts = []
    for i in idxs:
        x, y = G[i, 0], G[i, 1]
        w0 = (word_weights[i] - seuil) / (max_w - seuil)
        w_adj = w0**expo
        sz = min_size + (max_size - min_size) * w_adj

        col = base_colors[ clusters[i] % len(base_colors) ]

        txt = ax.text(
            x, y, words[i],
            fontsize=sz,
            color=col,
            ha='center', va='center'
        )
        texts.append(txt)

    # Répulsion manuelle très légère
    renderer = fig.canvas.get_renderer()
    for _ in range(n_iter):
        bboxes = [txt.get_window_extent(renderer) for txt in texts]
        moved = False
        for i in range(len(texts)):
            for j in range(i+1, len(texts)):
                if bboxes[i].overlaps(bboxes[j]):
                    ci = bboxes[i].get_points().mean(axis=0)
                    cj = bboxes[j].get_points().mean(axis=0)
                    d = ci - cj
                    if np.allclose(d, 0):
                        d = np.random.randn(2)
                    d /= np.linalg.norm(d)
                    dx, dy = d * shift_frac
                    xi, yi = texts[i].get_position()
                    xj, yj = texts[j].get_position()
                    texts[i].set_position((xi + dx, yi + dy))
                    texts[j].set_position((xj - dx, yj - dy))
                    moved = True
        if not moved:
            break

    # Finitions : grille, légende, marges
    ax.grid(True, linestyle='--', alpha=0.3)
    handles = [
        Line2D([0],[0], marker='o', color='w',
               markerfacecolor=base_colors[k], markersize=10,
               label=f"Groupe {k+1}")
        for k in range(4)
    ]

    xs = [t.get_position()[0] for t in texts]
    ys = [t.get_position()[1] for t in texts]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)

    pad_frac = 40/max_mots
    dx = (x1 - x0) * pad_frac
    dy = (y1 - y0) * pad_frac

    ax.set_xlim(x0 - dx, x1 + dx)
    ax.set_ylim(y0 - dy, y1 + dy)
    #ax.set_aspect('equal', adjustable='datalim')

    ax.margins(2,2)

    plt.tight_layout()
    plt.show()

'''
corpus1 = utils.load_corpus_from_path("../corpus_de_textes/corpus_IA/corpusJSON")
process_svd(corpus1,
            150,
            q=0.5,
            expo=1.4,
            n_iter=500,
            shift_frac=0.02)

corpus2 = utils.load_corpus_from_path("../corpus_de_textes/testjson")
process_svd(corpus2,
            150,
            q=0.5,
            expo=1.4,
            n_iter=500,
            shift_frac=0.02)
'''

# corpus = utils.load_corpus_from_path("../corpus_de_textes/testjson", "English")
# corpus = utils.load_corpus_from_path("../corpus_de_textes/speech.txt", "French")

# process_svd(corpus,
#             100,
#             q=0.5,
#             expo=1.4,
#             n_iter=500,
#             shift_frac=0.02)

# corpus = utils.load_corpus_from_path("../../../../Downloads/cnews/remasterise/1000articles.txt", language="French", ignore_words=["être", "doc", "ne", "qu", "dernier", "faire", "an"])
#corpus = utils.load_corpus_from_path("../../../../Downloads/fr_covid_news_8k.csv", language="French", ignore_words=["être", "doc", "ne", "qu", "dernier", "faire", "an"], text_column="maintext", sep=",")
# corpus = utils.load_corpus_from_path("../../../../Downloads/articledb_part1.csv", language="English", ignore_words=["the", "and", "to", "of", "a", "in", "is", "that", "it", "for"], text_column="Article Contents", sep=",")
# corpus = utils.load_corpus_from_path("../../../../Downloads/trump_tweets.csv", language="English", ignore_words=["the", "and", "to", "of", "a", "in", "is", "that", "it", "for", "rt"], text_column="text", sep=",")
# print(process_svd(corpus, 200,
#                              q=0.5,
#                              expo=1.5,
#                              n_iter=500,
#                              shift_frac=0.002))