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
import embedding_word2vec as em
#import whisper


def get_spacy_model(language):
    """
    Retourne un objet nlp spaCy selon la langue choisie.
    """
    if language=="French":
        model_name = "fr_core_news_sm"
    else:
        model_name = "en_core_web_lg"
    nlp = spacy.load(model_name)
    nlp.max_length = 20000000
    print(f"Using spaCy model: {model_name}")
    return nlp

def preprocess_text(text, nlp):
    """
    Lemmatisation, suppression des stop-words et ne garder que les tokens alphabétiques.
    """
    doc = nlp(text.lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]
    return " ".join(tokens)


def get_words_from_json(file_path):
    """
    Si le fichier est un JSON avec, au premier niveau, une liste d'objets contenant chacun une clé 'words',
    on reconstitue un document par entrée JSON via la liste de mots.
    """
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
    """
    Extraction spécifique pour les logs Weechat : on ignore les lignes trop courtes, celles
    contenant " -- " (systèmes) et les URL, puis on regroupe les messages utilisateur.
    """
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
    """
    1. Si .json → appel à get_words_from_json → retourne liste de documents
    2. Si .weechatlog → appel à extract_chat_messages → retourne une liste à un seul élément
    3. Si .txt → lit tout le texte brut et le retourne comme unique document
    """
    if file_path.endswith(".json"):
        return get_words_from_json(file_path)
    elif file_path.endswith(".weechatlog"):
        return [extract_chat_messages(file_path)]
    elif file_path.endswith(".txt"):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return [f.read()]
        except Exception as e:
            print(f"Error reading text file {file_path}: {e}")
    return []


def split_txt_on_markers(file_path, marker="****"):
    """
    Lit un fichier .txt unique et le sépare en plusieurs blocs dès qu'une ligne
    commence par le marqueur "****". On réintègre la ligne de métadonnées "**** ..." dans chaque bloc.
    Retourne une liste de documents bruts.
    """
    docs = []
    current_doc = None

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip().startswith(marker):
                    # Dès qu'on trouve "****", on démarre un nouveau document
                    if current_doc is not None:
                        docs.append(current_doc.strip())
                    current_doc = line
                else:
                    if current_doc is not None:
                        current_doc += line
        # Ne pas oublier d'ajouter le dernier document
        if current_doc is not None:
            docs.append(current_doc.strip())
        print(f"Split {len(docs)} documents from {file_path}")
    except Exception as e:
        print(f"Error splitting TXT file {file_path}: {e}")

    return docs


def extract_corpus_from_folder(folder, valid_extensions=(".txt", ".weechatlog", ".json")):
    """
    Parcourt tous les fichiers du dossier (extension .txt, .weechatlog ou .json).
    - Pour chaque .txt : on découpe sur les marqueurs "****" pour générer plusieurs documents.
    - Pour les autres extensions : on utilise extract_text_from_file.
    Retourne deux listes en parallèle :
      - corpus = [texte_doc1, texte_doc2, ...]
      - filenames = ["nomfichier#0", "nomfichier#1", ...]
    """
    corpus = []
    filenames = []

    for filename in sorted(os.listdir(folder)):
        if not filename.endswith(valid_extensions):
            continue
        file_path = os.path.join(folder, filename)

        
        docs = extract_text_from_file(file_path)

        for i, doc in enumerate(docs):
            if doc.strip():
                corpus.append(doc)
                filenames.append(f"{filename}#{i}")
    return corpus, filenames


def extract_corpus(path, valid_extensions=(".txt", ".weechatlog", ".json")):
    """
    Si 'path' est un fichier :
      - Si extension .txt → on split sur les marqueurs "****" pour générer plusieurs documents
      - Sinon (.json/.weechatlog) → appel à extract_text_from_file pour obtenir une liste (souvent à 1 élément)
    Si 'path' est un dossier :
      → appel à extract_corpus_from_folder
    En cas de chemin invalide : retourne [], [].
    """
    if os.path.isfile(path):
        if path.endswith(".txt"):
            docs = split_txt_on_markers(path)
            filenames = [f"{os.path.basename(path)}#{i}" for i in range(len(docs))]
            return docs, filenames
        else:
            docs = extract_text_from_file(path)
            filenames = [os.path.basename(path) + f"#{i}" for i in range(len(docs))]
            return docs, filenames
    elif os.path.isdir(path):
        return extract_corpus_from_folder(path, valid_extensions=valid_extensions)
    else:
        print(f"Path '{path}' does not exist.")
        return [], []


def clean_corpus(path, language="English"):
    """
    Appelle extract_corpus(path) puis applique preprocess_text sur chaque document brut.
    Retourne :
      - cleaned_corpus = [texte_nettoyé_doc1, texte_nettoyé_doc2, ...]
      - filenames       = [ "nom#0", "nom#1", ... ]
    """
    raw_corpus, filenames = extract_corpus(path)  # <-- Correction ici !
    nlp = get_spacy_model(language)
    cleaned_corpus = [preprocess_text(text, nlp) for text in raw_corpus]
    return cleaned_corpus, filenames


# Exemple d'utilisation :

# 1) Pour un dossier :
#    cleaned, names = clean_corpus("mon_dossier_de_textes")

# 2) Pour un fichier .txt unique contenant plusieurs documents séparés par "****" :
#    cleaned, names = clean_corpus("mon_fichier_separe_par_markers.txt")

# Chaque élément de `cleaned` correspondra à un document distinct,
# découpé automatiquement là où la ligne commençait par "****".


def create_matrix(corpus):
    vectorizer = CountVectorizer(binary=False)
    X = vectorizer.fit_transform(corpus)
    return pd.DataFrame(X.toarray(), columns=vectorizer.get_feature_names_out()), vectorizer


def calc_afc(data):
    """
    data : DataFrame pandas (documents × termes) avec des entiers >= 0
    Retourne : 
       F, G, col_sums, contrib_col
    """

    # 1) Sommes de lignes et de colonnes
    row_sums = data.sum(axis=1)   # Series (taille = nombre de documents)
    col_sums = data.sum(axis=0)   # Series (taille = nombre de termes)
    n = data.values.sum()         # scalaire

    # 2) Supprimer toute colonne dont la somme est nulle
    #    (col_sums > 0) renvoie un Series de booléens qu'on utilise pour filtrer
    non_zero_cols = col_sums[col_sums > 0].index
    data = data.loc[:, non_zero_cols]
    col_sums = col_sums.loc[non_zero_cols]  # on réactualise après filtre

    # (Optionnel mais conseillé) : vérifier qu'il reste bien des colonnes
    if col_sums.empty:
        print("⚠️ Après suppression des colonnes nulles, plus aucune colonne à analyser.")
        return None, None, None, None

    # 3) Recalculer P, r, c
    P = data / n               # DataFrame de fréquences (documents × termes)
    r = row_sums / n           # Series (documents)
    c = col_sums / n           # Series (termes non nuls)

    # 4) Matrice des effectifs attendus
    E = np.outer(r, c)         # numpy.ndarray (n_docs × n_terms_non_nuls)

    # 5) Pour éviter sqrt(0), on ajoute un epsilon infime
    epsilon = 1e-8
    E_safe = E + epsilon

    # 6) Calcul des écarts normalisés
    #    S est un numpy.ndarray obtenu en retirant E de P puis en normalisant
    S = (P.values - E_safe) / np.sqrt(E_safe)

    # 7) Vérifier l’absence de NaN / inf (diagnostic rapide)
    if np.isnan(S).any() or np.isinf(S).any():
        print("⚠️ La matrice S contient encore des NaN ou inf. Impossible de calculer la SVD.")
        return None, None, None, None

    # 8) Décomposition SVD dense (plus robuste qu'ARPACK sur petits/tailles moyennes)
    U, D, Vt = np.linalg.svd(S, full_matrices=False)

    # 9) Calcul des coordonnées factorielles
    F = U * D            # F : coordonnées des documents
    G = Vt.T * D         # G : coordonnées des termes

    # 10) Calcul des contributions
    contrib_row = (F**2) / np.sum(F**2, axis=0)
    contrib_col = (G**2) / np.sum(G**2, axis=0)

    return F, G, col_sums, contrib_col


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
    fig, ax = plt.subplots(figsize=(12,8), dpi=120)

    # 7. Placement initial des textes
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

    xs = [t.get_position()[0] for t in texts]
    ys = [t.get_position()[1] for t in texts]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    # marge en % de l'étendue
    pad_frac = 60/max_mots
    dx = (x1 - x0) * pad_frac
    dy = (y1 - y0) * pad_frac

    ax.set_xlim(x0 - dx, x1 + dx)
    ax.set_ylim(y0 - dy, y1 + dy)
    ax.set_aspect('equal', adjustable='datalim')

    ax.margins(2,2)

    plt.tight_layout()
    plt.show()

def treatment_mp3(mp3_path):
    """
    fichier_audio = mp3_path
    modele = whisper.load_model("small")
    resultat = modele.transcribe(fichier_audio, language="fr")
    f = open(mp3_path+".txt","w")
    f.write(resultat["text"])
    f.close
    return resultat["text"]
    """
