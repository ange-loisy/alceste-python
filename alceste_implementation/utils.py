import spacy
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from adjustText import adjust_text
from sklearn.feature_extraction.text import CountVectorizer
from scipy.cluster.hierarchy import linkage, fcluster
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import requests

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

def get_corpus_from_AI():
    url = "https://mapaie.telecom-paris.fr/mapaie-dataset.json"
    response = requests.get(url)
    json_data = response.json()
    corpus = []

    for item in json_data:
        if isinstance(item, dict) and 'words' in item and isinstance(item['words'], list):
            texte = ' '.join(item['words']) 
            corpus.append(texte)

    return corpus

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

def perform_clustering(G, num_clusters):
    Z_words = linkage(G[:, :2], method="ward")
    word_clusters = fcluster(Z_words, num_clusters, criterion="maxclust")
    return word_clusters

def get_cluster_colors(num_clusters):
    colors = ['green', 'purple', 'red', 'cyan', 'orange', 'blue']  
    return {i+1: colors[i % len(colors)] for i in range(num_clusters)}

def plot_afc(G, words, word_weights, word_clusters, cluster_colors):
    explained_variance = np.round(100 * np.square(G).sum(axis=0) / np.square(G).sum(), 2)

    plt.figure(figsize=(22, 18))
    plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    plt.axvline(x=0, color='k', linestyle='-', alpha=0.3)

    plt.xlabel(f'Facteur 1 - {explained_variance[0]}%', fontsize=14)
    plt.ylabel(f'Facteur 2 - {explained_variance[1]}%', fontsize=14)
    plt.title('Analyse Factorielle des Correspondances', fontsize=18)

    min_weight = np.percentile(word_weights, 50)  
    max_words_to_show = 400  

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

        t = plt.text(x, y, words[idx], fontsize=text_size, color=color, ha='center', va='center', 
                    alpha=min(0.8 + 0.2 * weight_normalized, 1.0))
        texts.append(t)

    adjust_text(texts, 
               arrowprops=dict(arrowstyle='-', color='none'),
               expand_text=(1.03, 1.03),     
               expand_points=(1.02, 1.02),  
               force_text=(0.4, 0.4),        
               force_points=(0.4, 0.4),      
               only_move={'points':'xy', 'texts':'xy'},  
               lim=500)                      

    plt.grid(True, linestyle='--', alpha=0.3)

    legend_elements = [Line2D([0], [0], marker='o', color='w', markerfacecolor=color, 
                             markersize=10, label=f'Groupe {i+1}') 
                      for i, color in enumerate(cluster_colors.values())]
    plt.legend(handles=legend_elements, loc='upper right')

    x_range = G[:, 0].max() - G[:, 0].min()
    y_range = G[:, 1].max() - G[:, 1].min()
    plt.xlim(G[:, 0].min() - 0.1 * x_range, G[:, 0].max() + 0.1 * x_range)
    plt.ylim(G[:, 1].min() - 0.1 * y_range, G[:, 1].max() + 0.1 * y_range)

    plt.tight_layout()
    plt.show()

