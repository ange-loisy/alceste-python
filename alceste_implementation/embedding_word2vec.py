from gensim.models import KeyedVectors
import requests
# Il est possible d'installer le .bin de 2Gb le plus performant depuis ce lien https://embeddings.net/embeddings/frWac_no_postag_phrase_500_cbow_cut10.bin
# Il y a un modèle de base disponible sur le git

# Changer le string par "...cut10.bin" pour le bin de 2GB
model = KeyedVectors.load_word2vec_format("frWac_no_postag_phrase_500_cbow_cut100.bin", binary=True, unicode_errors="ignore")

# Prend en entrée 2 strings et calcule la distance entre 2 mots, renvoie un flottant
def distance (x,y) : 
    model.distance(x,y)

# Prend en entrée un string et renvoie le vecteur en dimension 32 associé
def vec (x) :
    model.get_vector(x)
