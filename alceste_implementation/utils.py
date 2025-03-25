import spacy
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from adjustText import adjust_text
from sklearn.feature_extraction.text import CountVectorizer

nlp = spacy.load("fr_core_news_sm")

def preprocess_text(text):
    doc = nlp(text.lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]
    return " ".join(tokens)

def clean_corpus(folder):
    corpus_clean = []
    for filename in os.listdir(folder):
        file_path = os.path.join(folder, filename)
        if filename.endswith(".txt"):
            with open(file_path, "r", encoding="utf-8") as file:
                text = file.read()
                processed_text = preprocess_text(text)
                corpus_clean.append(processed_text)
    return corpus_clean

def create_matrix(corpus):
    vectorizer = CountVectorizer(binary=False)
    X = vectorizer.fit_transform(corpus)
    return pd.DataFrame(X.toarray(), columns=vectorizer.get_feature_names_out())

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
    return F, G, col_sums

"""folder_path = "../corpus_litterature"
corpus = clean_corpus(folder_path)
data = create_matrix(corpus)

F, G, col_sums = calc_afc(data)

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
"""