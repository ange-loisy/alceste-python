import spacy
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from adjustText import adjust_text
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, fcluster
import requests
import contextlib
import io
from matplotlib.lines import Line2D

# Initialize spacy model
nlp = spacy.load("fr_core_news_sm")
nlp.max_length = 20000000

def preprocess_text(text):
    """Process text by lemmatizing and removing stop words"""
    doc = nlp(text.lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]
    return " ".join(tokens)

def clean_corpus(folder):
    """Clean a corpus of text files from a folder"""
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
    """Create a document-term matrix from corpus"""
    vectorizer = CountVectorizer(binary=False)
    X = vectorizer.fit_transform(corpus)
    return pd.DataFrame(X.toarray(), columns=vectorizer.get_feature_names_out()), vectorizer

def calc_afc(data):
    """Calculate correspondence analysis"""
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

def extraire_chats_depuis_fichier(chemin_fichier):
    """
    Extract chat messages from a .weechatlog or IRC file
    Returns a concatenated string of all messages without usernames and timestamps
    """
    messages = []

    with open(chemin_fichier, "r", encoding="utf-8", errors="ignore") as f:
        for ligne in f:
            ligne = ligne.strip()
            if len(ligne) < 10:
                continue

            try:
                # Skip system messages and notices that don't follow the standard pattern
                if " -- " in ligne or "http" in ligne:
                    continue
                
                # Format is typically: [date] [time] [username] [message]
                parts = ligne.split(maxsplit=3)
                
                # Ensure there are enough parts and extract just the message
                if len(parts) >= 4:
                    message = parts[3]
                    if message:
                        messages.append(message)
            except Exception:
                continue

    return ' '.join(messages)

def extraire_corpus_depuis_dossier(dossier_logs):
    """
    Process all .weechatlog and IRC files in a directory and return a corpus
    Returns a list of strings, one per file
    """
    corpus = []

    for nom_fichier in sorted(os.listdir(dossier_logs)):
        if nom_fichier.endswith((".weechatlog", ".txt", ".log", ".irc")):
            chemin_complet = os.path.join(dossier_logs, nom_fichier)
            texte = extraire_chats_depuis_fichier(chemin_complet)
            if texte:
                corpus.append(texte)

    return corpus

def get_corpus_from_AI():
    """Download and preprocess AI dataset from external source"""
    url = "https://mapaie.telecom-paris.fr/mapaie-dataset.json"
    response = requests.get(url)
    json_data = response.json()
    corpus = []

    for item in json_data:
        if isinstance(item, dict) and 'words' in item and isinstance(item['words'], list):
            texte = ' '.join(item['words'])
            corpus.append(texte)

    return corpus

def process_svd(corpus):
    """Process corpus using SVD with hierarchical clustering and word weighting"""
    # Suppress output during processing
    with contextlib.redirect_stdout(io.StringIO()):
        data_matrix, vectorizer = create_matrix(corpus)
        F, G, word_weights, contrib_words = calc_afc(data_matrix)
        words = vectorizer.get_feature_names_out()

        Z_words = linkage(G[:, :2], method="ward")
        num_clusters = 4 
        word_clusters = fcluster(Z_words, num_clusters, criterion="maxclust")

    # Continue with visualization
    colors = ['green', 'purple', 'red', 'cyan', 'orange', 'blue']  
    cluster_colors = {i+1: colors[i % len(colors)] for i in range(num_clusters)}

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
                    for i, color in enumerate(colors[:num_clusters])]
    plt.legend(handles=legend_elements, loc='upper right')

    x_range = G[:, 0].max() - G[:, 0].min()
    y_range = G[:, 1].max() - G[:, 1].min()
    plt.xlim(G[:, 0].min() - 0.1 * x_range, G[:, 0].max() + 0.1 * x_range)
    plt.ylim(G[:, 1].min() - 0.1 * y_range, G[:, 1].max() + 0.1 * y_range)

    plt.tight_layout()
    plt.show()



def process_svd_v2(corpus):
    """Process corpus using SVD with top N words and adjust_text"""
    data, _ = create_matrix([preprocess_text(doc) for doc in corpus])

    F, G, col_sums, _ = calc_afc(data)

    top_n = 50
    top_indices = col_sums.nlargest(top_n).index
    top_G = G[:len(top_indices), :2]  

    x_coords, y_coords = top_G[:, 0], top_G[:, 1]
    labels = top_indices

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(x_coords, y_coords, alpha=0)

    texts = [ax.text(x, y, label, fontsize=12) for x, y, label in zip(x_coords, y_coords, labels)]

    adjust_text(texts, arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))

    ax.set_xlabel("Facteur 1")
    ax.set_ylabel("Facteur 2")
    ax.set_title("Représentation des mots selon l'AFC")

    plt.show()

def process_svd_v3(corpus):
    """Process corpus using SVD with hierarchical clustering and word weighting"""
    # Suppress output during processing
    with contextlib.redirect_stdout(io.StringIO()):
        data_matrix, vectorizer = create_matrix(corpus)
        F, G, word_weights, contrib_words = calc_afc(data_matrix)
        words = vectorizer.get_feature_names_out()

        Z_words = linkage(G[:, :2], method="ward")
        num_clusters = 4 
        word_clusters = fcluster(Z_words, num_clusters, criterion="maxclust")

    # Continue with visualization
    colors = ['green', 'purple', 'red', 'cyan', 'orange', 'blue']  
    cluster_colors = {i+1: colors[i % len(colors)] for i in range(num_clusters)}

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

    plt.grid(True, linestyle='--', alpha=0.3)

    
    legend_elements = [Line2D([0], [0], marker='o', color='w', markerfacecolor=color, 
                            markersize=10, label=f'Groupe {i+1}') 
                    for i, color in enumerate(colors[:num_clusters])]
    plt.legend(handles=legend_elements, loc='upper right')

    x_range = G[:, 0].max() - G[:, 0].min()
    y_range = G[:, 1].max() - G[:, 1].min()
    plt.xlim(G[:, 0].min() - 0.1 * x_range, G[:, 0].max() + 0.1 * x_range)
    plt.ylim(G[:, 1].min() - 0.1 * y_range, G[:, 1].max() + 0.1 * y_range)

    plt.tight_layout()
    plt.show()







