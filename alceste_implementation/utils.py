import spacy
import os
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

nlp = spacy.load("fr_core_news_lg")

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
    return M
