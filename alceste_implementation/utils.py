import os
import json
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
import spacy
import re

def get_spacy_model(language):
    """
    Retourne un objet nlp spaCy selon la langue choisie.
    """
    if language=="French":
        model_name = "fr_dep_news_trf"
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
    Lit un fichier JSON contenant une liste d'objets.
    - Si 'words' est présent, on les utilise directement.
    - Sinon, si 'text', 'content', etc. sont présents, on extrait les mots depuis le champ texte.
    """

    def extract_text_from_entry(entry):
        if not isinstance(entry, dict):
            return None

        if 'words' in entry and isinstance(entry['words'], list):
            return " ".join(entry['words'])

        for key in ["text", "content", "body", "description", "reader_review"]:
            if key in entry and isinstance(entry[key], str):
                words = re.findall(r'\b[\w_]+\b', entry[key])
                return " ".join(words)

        return None

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
    except (IOError, json.JSONDecodeError) as e:
        print(f"Error reading JSON file: {e}")
        return []

    if isinstance(json_data, list):
        documents = []
        for entry in json_data:
            doc = extract_text_from_entry(entry)
            if doc is not None:
                documents.append(doc)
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


def extract_text_from_file(file_path, text_column=None, sep=","):
    """
    1. Si .json → appel à get_words_from_json → retourne liste de documents
    2. Si .weechatlog → appel à extract_chat_messages → retourne une liste à un seul élément
    3. Si .txt → lit tout le texte brut et le retourne comme unique document
    """
    if file_path.endswith(".json"):
        return get_words_from_json(file_path)
    elif file_path.endswith(".weechatlog"):
        return [extract_chat_messages(file_path)]
    elif file_path.endswith(".csv"):
        return extract_articles_from_csv(file_path, text_column=text_column, sep=sep)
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

def load_corpus_from_path(path, language="English", ignore_words=None, text_column=None, sep=","):
    """
    Charge le corpus depuis un chemin qui peut être soit un dossier,
    soit un fichier texte (.txt par exemple). 
    - Si c'est un dossier : on appelle utils.clean_corpus(path), 
      qui itère sur tous les .txt/.json/.weechatlog du dossier.
    - Si c'est un fichier : on appelle utils.clean_corpus(path) 
      (qui gère désormais un unique fichier .txt contenant des documents séparés par "****" ou un JSON).
    """
    print("Language:", language)
    if os.path.isdir(path):
        print(f"Loading corpus from folder: {path}")
        corpus, _ = clean_corpus(path, language, ignore_words=ignore_words, text_column=text_column, sep=sep)
        return corpus
    elif os.path.isfile(path):
        print(f"Loading corpus from file: {path}")
        corpus, _ = clean_corpus(path, language, ignore_words=ignore_words, text_column=text_column, sep=sep)
        return corpus
    else:
        print("The selected path is neither a directory nor a file.")
        return None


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


def extract_corpus(path, valid_extensions=(".txt", ".weechatlog", ".json"), text_column=None, sep=","):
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
            docs = split_txt_on_empty_line(path) if len(docs) == 0 else docs
            filenames = [f"{os.path.basename(path)}#{i}" for i in range(len(docs))]
            return docs, filenames
        else:
            docs = extract_text_from_file(path, text_column=text_column, sep=sep)
            filenames = [os.path.basename(path) + f"#{i}" for i in range(len(docs))]
            return docs, filenames
    elif os.path.isdir(path):
        return extract_corpus_from_folder(path, valid_extensions=valid_extensions)
    else:
        print(f"Path '{path}' does not exist.")
        return [], []


def clean_corpus(path, language="English", ignore_words=None, text_column=None, sep=","):
    """
    Appelle extract_corpus(path) puis applique preprocess_text sur chaque document brut.
    Ignore les mots présents dans `ignore_words` après le prétraitement.
    
    Retourne :
      - cleaned_corpus = [texte_nettoyé_doc1, texte_nettoyé_doc2, ...]
      - filenames       = [ "nom#0", "nom#1", ... ]
    """
    raw_corpus, filenames = extract_corpus(path, text_column=text_column, sep=sep)
    nlp = get_spacy_model(language)
    ignore_words = set(word.lower() for word in (ignore_words or []))

    cleaned_corpus = []
    for text in raw_corpus:
        preprocessed = preprocess_text(text, nlp)
        if ignore_words:
            # Suppression des mots à ignorer
            filtered = " ".join(
                word for word in preprocessed.split() if word.lower() not in ignore_words
            )
            cleaned_corpus.append(filtered)
        else:
            cleaned_corpus.append(preprocessed)

    return cleaned_corpus, filenames

def create_matrix(corpus):
    vectorizer = CountVectorizer(binary=False)
    X = vectorizer.fit_transform(corpus)
    return pd.DataFrame(X.toarray(), columns=vectorizer.get_feature_names_out()), vectorizer


#raw_corpus = get_words_from_json("../corpus_de_textes/testjson2/french_books_reviews.json")
#raw_corpus = get_words_from_json("../corpus_de_textes/corpus_IA/corpusJSON/corpusIA.json")

# nlp = get_spacy_model("French")
# raw_corpus, _ = extract_corpus("../corpus_de_textes/speech.txt")
# print([preprocess_text(text, nlp) for text in raw_corpus])

def split_txt_on_empty_line(file_path, max_docs=1500):
    """
    Lit un fichier .txt et le divise en blocs dès qu'une ligne vide est rencontrée.
    Ajoute un compteur à chaque document. Stoppe après `max_docs` documents.
    Retourne une liste de documents bruts.
    """
    docs = []
    current_doc = []
    doc_count = 0

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip() == "":
                    if current_doc:
                        doc_count += 1
                        print(f"Document {doc_count} created.")
                        docs.append(f"[DOC {doc_count}]\n" + "\n".join(current_doc).strip())
                        current_doc = []
                        if doc_count >= max_docs:
                            print(f"Stopped at {max_docs} documents.")
                            break
                else:
                    current_doc.append(line.rstrip())
            # Ajouter le dernier bloc si on n’a pas atteint la limite
            if current_doc and doc_count < max_docs:
                doc_count += 1
                docs.append(f"[DOC {doc_count}]\n" + "\n".join(current_doc).strip())

        print(f"Split {len(docs)} documents from {file_path}")
    except Exception as e:
        print(f"Error splitting TXT file {file_path}: {e}")

    return docs


#print(split_txt_on_empty_line("../../../../Downloads/cnews/remasterise/1000articles.txt"))
#print(split_txt_on_markers("../corpus_de_textes/speech.txt"))

import pandas as pd

def extract_articles_from_csv(file_path, text_column="content", sep=",", max_articles=100):
    """
    Lit un fichier CSV et extrait le contenu textuel des articles depuis la colonne spécifiée.
    Limite à `max_articles` articles.

    Paramètres :
        file_path (str)       : chemin vers le fichier CSV
        text_column (str)     : nom de la colonne contenant le texte des articles
        sep (str)             : séparateur du CSV ("," par défaut, ";" pour fichiers FR)
        max_articles (int)    : nombre maximum d'articles à retourner

    Retourne :
        articles (list[str])  : liste des articles (texte brut, 1 article = 1 string)
    """
    try:
        df = pd.read_csv(file_path, sep=sep)
        if text_column not in df.columns:
            raise ValueError(f"Colonne '{text_column}' introuvable dans le fichier.")
        
        articles = df[text_column].dropna().astype(str).tolist()
        articles = articles[:max_articles]
        
        print(f"{len(articles)} articles extraits depuis : {file_path}")
        return articles

    except Exception as e:
        print(f"Erreur : {e}")
        return []

#print(extract_articles_from_csv("../../../../Downloads/articledb_part1.csv", text_column="Article Contents", sep=","))
#print(clean_corpus("../../../../Downloads/articledb_part1.csv", language="English", ignore_words=["the", "and", "to", "of"], text_column="Article Contents", sep=","))

#print(extract_articles_from_csv("../../../../Downloads/trump_tweets.csv", text_column="text", sep=","))
#print(clean_corpus("../../../../Downloads/trump_tweets.csv", language="English", ignore_words=["the", "and", "to", "of"], text_column="text", sep=","))

#print(extract_articles_from_csv("../../../../Downloads/fr_covid_news_8k.csv", text_column="maintext", sep=","))