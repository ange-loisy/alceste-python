import spacy
import os

nlp = spacy.load("fr_core_news_lg")

def preprocess_text(text):
    doc = nlp(text.lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]
    print(tokens)
    return " ".join(tokens)

folder = "corpus_litterature"
corpus = []  

for filename in os.listdir(folder):
    file_path = os.path.join(folder, filename)

    if filename.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as file:
            lines = file.read().split("\n")
            corpus.extend([line for line in lines if len(line) > 0])  

corpus_clean = [preprocess_text(doc) for doc in corpus]
# print(corpus_clean)


