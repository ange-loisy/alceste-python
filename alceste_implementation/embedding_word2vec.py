from gensim.models import KeyedVectors
import math as m
import numpy as np
import unionfind as uf
# Il est possible d'installer le .bin de 2Gb le plus performant depuis ce lien https://embeddings.net/embeddings/frWac_no_postag_phrase_500_cbow_cut10.bin
# Il y a un modèle de base disponible sur le git

# Changer le string par "...cut10.bin" pour le bin de 2GB
model = KeyedVectors.load_word2vec_format("frWac_no_postag_phrase_500_cbow_cut100.bin", binary=True, unicode_errors="ignore")
# Paramètre de restriction aléatoire, compris entre 1 et 500 plus on est grand plus on est précis mais plus le temps de calcul est long
coords_size = 32
# Choisi le nombre de mots affichés au final
n_print = 50
# Prend en entrée 2 strings et calcule la distance entre 2 mots, renvoie un flottant
def distance (x,y) : 
    model.distance(x,y)

# Prend en entrée un string et renvoie le vecteur en dimension 32 associé
def vec (x) :
    model.get_vector(x)

def randn () :
    res = [i for i in range (500)]
    np.random.shuffle(res)
    return res[0:coords_size]

coords = randn()

# Prend en entrée un dataset sous la forme de : une liste de couples string + int nb d'occurences et renvoie la matrice de distance et les dictionnaires associés aux données
def dists_deter(dataset) :
    n = dataset.len()
    intstring = {}
    intnoc = {}
    dists = np.zeros((n,n))
    count = 0
    sorted_list = []
    for s,noc in dataset :
        intstring[s] = count
        intnoc[count] = noc
        count = count + 1
    for key1,s1 in intstring :
        for key2,s2 in intstring :
            if key1 != key2 :
                if dists[key1][key2] == 0 :
                    tmp = distance(s1,s2)
                    sorted_list.append((tmp,key1,key2))
                    dists[key1][key2] = tmp
                    dists[key2][key1] = tmp
    return n,intstring,intnoc,sorted_list.sort()

# Applique l'algorithme de classification hiérarchique ascendante de manière déterministe et renvoie le dictionnaire résultat de union find avec 50 classes restantes
def cha_deter(dataset) :
    n,intstring,intnoc,sorted_dists = dists_deter(dataset)
    for s,key in intstring :
        uf.create_elem(key,intnoc(key))
    for d,key1,key2 in sorted_dists :
        if uf.find(key1) == key1 :
            if uf.find(key2) == key2 :
                uf.union(key1,key2)
                n = n-1
        if n == n_print :
            break
    return uf,intstring

    






#print(vec("été"))
#print(dist32(vec("bonjour"),vec("journée")))
#print(distance("bonjour","journée"))