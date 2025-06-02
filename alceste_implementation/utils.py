import spacy
import os
import json
import io
import contextlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import linkage, fcluster
from adjustText import adjust_text
from sklearn.feature_extraction.text import CountVectorizer

nlp = spacy.load("fr_core_news_sm")
nlp.max_length = 20000000

def preprocess_text(text):
    doc = nlp(text.lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]
    return " ".join(tokens)

def get_words_from_json(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
    except (IOError, json.JSONDecodeError) as e:
        print(f"Error reading JSON file: {e}")
        return []

    if isinstance(json_data, list):
        documents = []
        for entry in json_data:
            if isinstance(entry, dict) and 'words' in entry:
                words = entry.get("words", [])
                documents.append(" ".join(words))
        return documents
    else:
        print("Unexpected JSON structure. Expected a list at root.")
        return []

def extract_chat_messages(file_path):
    messages = []

    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if len(line) < 10 or " -- " in line or "http" in line:
                    continue
                parts = line.split(maxsplit=3)
                if len(parts) >= 4:
                    message = parts[3].strip()
                    if message:
                        messages.append(message)
    except Exception as e:
        print(f"Error reading log file {file_path}: {e}")

    return ' '.join(messages)

def extract_text_from_file(file_path):
    if file_path.endswith(".json"):
        documents = get_words_from_json(file_path)
        return documents 
    elif file_path.endswith(".weechatlog"):
        return [extract_chat_messages(file_path)]
    elif file_path.endswith(".txt"):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return [f.read()]
        except Exception as e:
            print(f"Error reading text file {file_path}: {e}")
    return []

def extract_corpus_from_folder(folder, valid_extensions=(".txt", ".weechatlog", ".json")):
    corpus = []
    filenames = []

    for filename in sorted(os.listdir(folder)):
        if filename.endswith(valid_extensions):
            file_path = os.path.join(folder, filename)
            docs = extract_text_from_file(file_path)  # now always a list
            for i, doc in enumerate(docs):
                if doc.strip():
                    corpus.append(doc)
                    filenames.append(f"{filename}#{i}")
    return corpus, filenames

def clean_corpus(folder):
    raw_corpus, filenames = extract_corpus_from_folder(folder)
    cleaned_corpus = [preprocess_text(text) for text in raw_corpus]
    return cleaned_corpus, filenames

def create_matrix(corpus):
    vectorizer = CountVectorizer(binary=False)
    X = vectorizer.fit_transform(corpus)
    return pd.DataFrame(X.toarray(), columns=vectorizer.get_feature_names_out()), vectorizer

def calc_afc(data):
    row_sums = data.sum(axis=1)
    col_sums = data.sum(axis=0)
    n = data.values.sum()
    
    P = data / n
    r = row_sums / n
    c = col_sums / n
    
    E = np.outer(r, c)
    S = (P - E) / np.sqrt(E)
    
    U, D, Vt = np.linalg.svd(S, full_matrices=False)
    
    F = U * D
    G = Vt.T * D
    
    contrib_row = (F**2) / np.sum(F**2, axis=0)
    contrib_col = (G**2) / np.sum(G**2, axis=0)
    
    return F, G, col_sums, contrib_col

def process_svd(corpus,max):
    # Suppress verbose output during SVD computation
    with contextlib.redirect_stdout(io.StringIO()):
        data_matrix, vectorizer = create_matrix(corpus)
        F, G, word_weights, contrib_words = calc_afc(data_matrix)
        words = vectorizer.get_feature_names_out()
        # Perform hierarchical clustering on the first two SVD dimensions
        Z_words = linkage(G[:, :2], method="ward")
        num_clusters = 4
        word_clusters = fcluster(Z_words, num_clusters, criterion="maxclust")
    
    # Define colors for clusters
    colors = ['green', 'purple', 'red', 'cyan', 'orange', 'blue']
    cluster_colors = {i+1: colors[i % len(colors)] for i in range(num_clusters)}
    
    # Calculate explained variance for display purposes
    explained_variance = np.round(100 * np.square(G).sum(axis=0) / np.square(G).sum(), 2)
    # Ensure explained_variance has at least 2 values (2 factors)
    if len(explained_variance) < 2:
        explained_variance = np.append(explained_variance, 0.0)
    
    plt.figure(figsize=(22, 18))
    plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    plt.axvline(x=0, color='k', linestyle='-', alpha=0.3)
    plt.xlabel(f'Facteur 1 - {explained_variance[0]}%', fontsize=14)
    plt.ylabel(f'Facteur 2 - {explained_variance[1]}%', fontsize=14)
    plt.title('Analyse Factorielle des Correspondances', fontsize=18)
    
    # Filter for words with weight above the 50th percentile
    min_weight = np.percentile(word_weights, 50)
    max_words_to_show = max
    significant_words_idx = np.where(word_weights > min_weight)[0]
    if len(significant_words_idx) > max_words_to_show:
        significant_words_idx = np.argsort(-word_weights)[:max_words_to_show]
    
    texts = []
    for idx in significant_words_idx:
        x, y = G[idx, 0], G[idx, 1]
        cluster = word_clusters[idx]
        color = cluster_colors[cluster]
        weight_normalized = (word_weights[idx] - min_weight) / (word_weights.max() - min_weight)
        text_size = 8 + 12 * weight_normalized
        t = plt.text(x, y, words[idx], fontsize=text_size, color=color,
                     ha='center', va='center', alpha=min(0.8 + 0.2 * weight_normalized, 1.0))
        texts.append(t)
    
    # Adjust texts to reduce overlap
    adjust_text(texts, 
                arrowprops=dict(arrowstyle='-', color='none'),
                expand_text=(1.03, 1.03),     
                expand_points=(1.02, 1.02),  
                force_text=(0.4, 0.4),        
                force_points=(0.4, 0.4),      
                only_move={'points':'xy', 'texts':'xy'},  
                lim=500)
    plt.grid(True, linestyle='--', alpha=0.3)
    
    # Build legend for clusters
    legend_elements = [Line2D([0], [0], marker='o', color='w', 
                              markerfacecolor=cluster_colors[i+1],
                              markersize=10, label=f'Groupe {i+1}') 
                       for i in range(num_clusters)]
    plt.legend(handles=legend_elements, loc='upper right')
    
    # Set limits with a small margin
    x_range = G[:, 0].max() - G[:, 0].min()
    y_range = G[:, 1].max() - G[:, 1].min()
    plt.xlim(G[:, 0].min() - 0.1*x_range, G[:, 0].max() + 0.1*x_range)
    plt.ylim(G[:, 1].min() - 0.1*y_range, G[:, 1].max() + 0.1*y_range)
    
    plt.tight_layout()
    plt.show()


def process_svd_v2(corpus, max):
    # Preprocess documents before creating the matrix
    processed_docs = [preprocess_text(doc) for doc in corpus]
    data, _ = create_matrix(processed_docs)
    
    F, G, col_sums, _ = calc_afc(data)
    
    # Select the top "max" words by importance (col_sums)
    if isinstance(col_sums, pd.Series):
        top_indices = col_sums.nlargest(max).index
    else:
        top_indices = np.argsort(-col_sums)[:max]
    
    # Extract coordinates for the selected words (assumed to correspond by index)
    top_G = G[top_indices, :2]
    x_coords, y_coords = top_G[:, 0], top_G[:, 1]
    labels = [data.columns[i] for i in top_indices]  # Use column names as labels
    
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(x_coords, y_coords, alpha=0)
    
    texts = [ax.text(x, y, label, fontsize=12) for x, y, label in zip(x_coords, y_coords, labels)]
    adjust_text(texts, arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))
    
    ax.set_xlabel("Facteur 1")
    ax.set_ylabel("Facteur 2")
    ax.set_title(f"Représentation des mots selon l'AFC (Top {max} mots)")
    
    plt.show()


def process_svd_v3(corpus,max):
    with contextlib.redirect_stdout(io.StringIO()):
        data_matrix, vectorizer = create_matrix(corpus)
        F, G, word_weights, contrib_words = calc_afc(data_matrix)
        words = vectorizer.get_feature_names_out()
    
    # Guard: If we don't have at least 2 dimensions, stop and warn
    if G.shape[1] < 2:
        print("⚠️ Not enough dimensions in SVD output (only one component). Cannot plot 2D projection.")
        return

    Z_words = linkage(G[:, :2], method="ward")
    num_clusters = 4
    word_clusters = fcluster(Z_words, num_clusters, criterion="maxclust")

    colors = ['green', 'purple', 'red', 'cyan', 'orange', 'blue']
    cluster_colors = {i+1: colors[i % len(colors)] for i in range(num_clusters)}
    
    explained_variance = np.round(100 * np.square(G).sum(axis=0) / np.square(G).sum(), 2)
    if len(explained_variance) < 2:
        explained_variance = np.append(explained_variance, 0.0)
    
    plt.figure(figsize=(22, 18))
    plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    plt.axvline(x=0, color='k', linestyle='-', alpha=0.3)
    plt.xlabel(f'Facteur 1 - {explained_variance[0]}%', fontsize=14)
    plt.ylabel(f'Facteur 2 - {explained_variance[1]}%', fontsize=14)
    plt.title("Analyse Factorielle des Correspondances", fontsize=18)
    
    min_weight = np.percentile(word_weights, 50)
    max_words_to_show = max
    significant_words_idx = np.where(word_weights > min_weight)[0]
    if len(significant_words_idx) > max_words_to_show:
        significant_words_idx = np.argsort(-word_weights)[:max_words_to_show]

    for idx in significant_words_idx:
        x, y = G[idx, 0], G[idx, 1]
        cluster = word_clusters[idx]
        color = cluster_colors[cluster]
        weight_normalized = (word_weights[idx] - min_weight) / (word_weights.max() - min_weight)
        min_size, max_size = 8, 50
        text_size = min_size + (max_size - min_size) * weight_normalized
        plt.text(x, y, words[idx], fontsize=text_size, color=color,
                 ha='center', va='center', alpha=min(0.8 + 0.2 * weight_normalized, 1.0))

    plt.grid(True, linestyle='--', alpha=0.3)
    legend_elements = [Line2D([0], [0], marker='o', color='w',
                              markerfacecolor=cluster_colors[i+1],
                              markersize=10, label=f'Groupe {i+1}') 
                       for i in range(num_clusters)]
    plt.legend(handles=legend_elements, loc='upper right')

    x_range = G[:, 0].max() - G[:, 0].min()
    y_range = G[:, 1].max() - G[:, 1].min()
    plt.xlim(G[:, 0].min() - 0.1*x_range, G[:, 0].max() + 0.1*x_range)
    plt.ylim(G[:, 1].min() - 0.1*y_range, G[:, 1].max() + 0.1*y_range)

    plt.tight_layout()
    plt.show()


from adjustText import adjust_text
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import linkage, fcluster
import contextlib, io

def process_svd_v4(corpus, max_mots, q=0.75, expo=2):
    # 1. AFC (on masque la sortie console)
    with contextlib.redirect_stdout(io.StringIO()):
        data_matrix, vectorizer = create_matrix(corpus)
        F, G, word_weights, contrib_words = calc_afc(data_matrix)
        words = vectorizer.get_feature_names_out()

    # 2. Vérifier qu’on a au moins 2 composantes
    if G.shape[1] < 2:
        print("⚠️ Pas assez de composantes pour une projection 2D.")
        return

    # 3. Clustering hiérarchique
    Z = linkage(G[:, :2], method="ward")
    num_clusters = 4
    clusters = fcluster(Z, num_clusters, criterion="maxclust")

    # 4. Couleurs et variance expliquée
    palette = ['green', 'purple', 'red', 'cyan', 'orange', 'blue']
    cluster_colors = {i+1: palette[i % len(palette)] for i in range(num_clusters)}
    var_exp = np.round(100 * np.square(G).sum(axis=0) / np.square(G).sum(), 2)
    if len(var_exp) < 2:
        var_exp = np.append(var_exp, 0.0)

    # 5. Seuil et sélection des mots
    seuil = np.percentile(word_weights, 100 * q)
    max_w = word_weights.max()
    idxs = np.where(word_weights > seuil)[0]
    if len(idxs) > max_mots:
        idxs = np.argsort(-word_weights)[:max_mots]

    # 6. Tracé initial
    fig, ax = plt.subplots(figsize=(22, 18))
    ax.axhline(0, color='k', alpha=0.3)
    ax.axvline(0, color='k', alpha=0.3)
    ax.set_xlabel(f"Facteur 1 – {var_exp[0]} %", fontsize=14)
    ax.set_ylabel(f"Facteur 2 – {var_exp[1]} %", fontsize=14)
    ax.set_title("Analyse factorielle des correspondances", fontsize=18)

    # 7. Placement des mots et collecte des Text objects
    min_size, max_size = 8, 50
    textes = []
    for i in idxs:
        x, y = G[i, 0], G[i, 1]
        w0    = (word_weights[i] - seuil) / (max_w - seuil)
        w_adj = w0**expo
        taille = min_size + (max_size - min_size) * w_adj

        txt = ax.text(
            x, y, words[i],
            fontsize=taille,
            color=cluster_colors[clusters[i]],
            ha='center', va='center',
            alpha=min(0.8 + 0.2 * w_adj, 1.0)
        )
        textes.append(txt)

    # 8. Ajustement très léger pour préserver la position d'origine
    adjust_text(
        textes,
        only_move={'texts': 'xy'},
        expand_text=(1.01, 1.01),
        expand_points=(1.01, 1.01),
        force_text=(0.05, 0.05),
        force_points=(0.05, 0.05),
        lim=50,
        precision=0.5,
        arrowprops=None
    )

    # 9. Grille et légende
    ax.grid(True, linestyle='--', alpha=0.3)
    legend_handles = [
        Line2D([0], [0], marker='o', color='w',
               markerfacecolor=cluster_colors[i+1], markersize=10,
               label=f'Groupe {i+1}')
        for i in range(num_clusters)
    ]
    ax.legend(handles=legend_handles, loc='upper right')

    # 10. Recalage des limites pour englober les mots déplacés
    ax.relim()
    ax.autoscale_view()
    ax.margins(0.1, 0.1)

    plt.tight_layout()
    plt.show()

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import linkage, fcluster
import contextlib, io

def process_svd_v5(corpus, max_mots, q=0.75, expo=2, n_iter=50, shift_frac=0.02):
    # 1. AFC (on masque la sortie console)
    with contextlib.redirect_stdout(io.StringIO()):
        data_matrix, vectorizer = create_matrix(corpus)
        F, G, word_weights_ser, _ = calc_afc(data_matrix)
        words = vectorizer.get_feature_names_out()

    # Convertir la Series en array pour indexer par position
    word_weights = word_weights_ser.values

    # 2. Vérif qu’on a au moins 2 dimensions
    if G.shape[1] < 2:
        print("⚠️ Pas assez de composantes pour tracer.")
        return

    # 3. Clustering
    Z = linkage(G[:, :2], method="ward")
    clusters = fcluster(Z, 4, criterion="maxclust")

    # 4. Seuil et sélection
    seuil = np.percentile(word_weights, 100 * q)
    max_w = word_weights.max()
    idxs = np.where(word_weights > seuil)[0]
    if len(idxs) > max_mots:
        idxs = np.argsort(-word_weights)[:max_mots]

    # 5. Préparation du colormap discret
    base_colors = plt.cm.tab10.colors

    # 6. Tracé initial
    fig, ax = plt.subplots(figsize=(20,16))
    ax.axhline(0, color='k', alpha=0.3)
    ax.axvline(0, color='k', alpha=0.3)

    # 7. Placement initial des textes
    min_size, max_size = 8, 50
    texts = []
    for i in idxs:
        x, y = G[i, 0], G[i, 1]
        w0 = (word_weights[i] - seuil) / (max_w - seuil)
        w_adj = w0**expo
        sz = min_size + (max_size - min_size) * w_adj

        # choisir une couleur dans tab10
        col = base_colors[ clusters[i] % len(base_colors) ]

        txt = ax.text(
            x, y, words[i],
            fontsize=sz,
            color=col,
            ha='center', va='center'
        )
        texts.append(txt)

    # 8. Répulsion manuelle très légère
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

    # 9. Finitions : grille, légende, marges
    ax.grid(True, linestyle='--', alpha=0.3)
    handles = [
        Line2D([0],[0], marker='o', color='w',
               markerfacecolor=base_colors[k], markersize=10,
               label=f"Groupe {k+1}")
        for k in range(4)
    ]
    ax.legend(handles=handles, loc='upper right')

    ax.relim()
    ax.autoscale_view()
    ax.margins(2, 2)

    plt.tight_layout()
    plt.show()

#A TOI DE JOUER CANDIDE
def treatment_mp3(mp3_path):
    return