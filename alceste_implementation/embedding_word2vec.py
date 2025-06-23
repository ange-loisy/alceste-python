from gensim.models import KeyedVectors
import math as m
import numpy as np
import spacy
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import random

# Il est possible d'installer le .bin de 2Gb le plus performant depuis ce lien https://embeddings.net/embeddings/frWac_no_postag_phrase_500_cbow_cut10.bin
# Il y a un modèle de base disponible sur le git
print("Chargement du modèle de vecteurs de mots...")
#

nlp = spacy.load("fr_dep_news_trf")
nlp.max_length = 20000000

def preprocess_text(text):
    doc = nlp(text.lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]
    return " ".join(tokens)

#

def distincts(text) :
    preprocessed_text = preprocess_text(text)
    ts = preprocessed_text.split(" ")
    res = {}
    for word in ts :
        if res.__contains__(word) :
            res[word] = res[word] + 1
        else :
            res[word] = 1 
    return res

# Changer le string par "...cut10.bin" pour le bin de 2GB
model = KeyedVectors.load_word2vec_format("frWac_no_postag_phrase_500_cbow_cut100.bin", binary=True, unicode_errors="ignore")
# Paramètre de restriction aléatoire, compris entre 1 et 500 plus on est grand plus on est précis mais plus le temps de calcul est long
coords_size = 100
# Choisi le nombre de mots affichés au final
n_print = 50


def randn (n) :
    res = [i for i in range (500)]
    np.random.shuffle(res)
    return res[0:n]

def init_rand ():
    return randn(coords_size)

def distance_n (tab,x,y) :
    res = 0
    x = model.get_vector(x)
    y = model.get_vector(y)
    for i in tab :
        res += (x[i]- y[i])**2
    return m.sqrt(res)

def distance_v (v1,v2) :
    res = 0
    for i in range (500) :
        res += (v1[i] - v2[i])**2
    return m.sqrt(res)

def dimension_reduction(X) :
    tsne = TSNE(n_components=2, random_state=42, perplexity=5, init="pca")
    X_tsne = tsne.fit_transform(X)
    tsne.kl_divergence_
    return X_tsne

def closest_elem_from_one_in_list(list,x) :
    res = ""
    minx = 100000000
    for i in list :
        tmp = distance_v(x,model.get_vector(i))
        if tmp < minx :
            minx = tmp
            res = i
    return res

#

#Implémentation des dictionnaires

def create_elem (uf,key,noc,vec) :
    uf[key] = {"rang":noc, "centre":vec, "elems":[key]}

def union(uf,key1,key2) :
    if key1 != key2 :
        rang1 = uf[key1]["rang"]
        rang2 = uf[key2]["rang"]
        if rang2 > rang1 :
            uf[key2]["rang"] = rang1 + rang2
            uf[key2]["centre"] = uf[key2]["centre"] * rang2 / (rang1 + rang2) + uf[key1]["centre"] * rang1 / (rang1 + rang2)
            uf[key2]["elems"] = uf[key2]["elems"] + uf[key1]["elems"]
            del uf[key1]
        else :
            uf[key1]["rang"] = rang1 + rang2
            uf[key1]["centre"] = uf[key2]["centre"] * rang2 / (rang1 + rang2) + uf[key1]["centre"] * rang1 / (rang1 + rang2)
            uf[key1]["elems"] = uf[key2]["elems"] + uf[key1]["elems"]
            del uf[key2]

def init_dict(dataset) :
    res_dict = {}
    for s,noc in dataset.items() :
        try :
            create_elem(res_dict,s,noc,model.get_vector(s))
        except :
            ()
    return res_dict

def merge_closest_elems(classes,n) :
    res1 = ""
    res2 = ""
    minx = 1000000000
    s1 = random.choice(list(classes.keys()))
    while classes[s1]["rang"] > n/16                                             :
        s1 = random.choice(list(classes.keys()))
    for s2 in classes.keys() :
        if s2 != s1 :
            if classes[s2]["rang"] < n/16 :
                tmp = distance_v(classes[s1]["centre"],classes[s2]["centre"])
                if tmp < minx :
                    res1 = s1
                    res2 = s2
                    minx = tmp
    union(classes,res1,res2)

#

def cha_main (text) :
    dataset = distincts(text)
    classes = init_dict(dataset)
    print("initialisation terminée")
    n_classes_initiales = dataset.__len__()
    n_classes = n_classes_initiales
    while n_classes > n_print :
        merge_closest_elems(classes,n_classes_initiales)
        n_classes -= 1
    print("phase de fusion terminée")
    strings = []
    sizes = []
    vectors = []
    for key in classes.keys() :
        mot_assoc = closest_elem_from_one_in_list(classes[key]["elems"],classes[key]["centre"])
        v_assoc = model.get_vector(mot_assoc)
        strings.append(mot_assoc)
        sizes.append(classes[key]["rang"])
        vectors.append(v_assoc)
    strings_array = np.array(strings)
    sizes_array = np.array(sizes)
    vectors_array = np.array(vectors)
    vectors_array = dimension_reduction(vectors_array)
    return strings_array,vectors_array,sizes_array
    
text_path= "C:/Users/angel/Desktop/analyse-texte/corpus_de_textes/speech.txt"
def main():
    with open(text_path, "r", encoding="utf-8") as file:
        text = file.read()
    print("Traitement du texte...")
    strings, vectors, sizes = cha_main(text)
    print("Strings:", strings)
    print("Vectors:", vectors)
    print("Sizes:", sizes)

if __name__ == "__main__":
    main()
