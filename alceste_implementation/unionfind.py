# Ce fichier implémente une structure de union find utilisant des dictionnaires utilisés pour embedding_word2vec
def create_elem (uf,key,noc) :
    uf[key] = dict(parent=key, rang=noc)

def union(uf,key1,key2) :
    rep1 = find(uf,key1)
    rep2 = find(uf,key2)
    if rep1 != rep2 :
        rang1 = uf[rep1]["rang"]
        rang2 = uf[rep2]["rang"]
        if rang2 > rang1 :
            uf[rep1]["parent"] = rep2 
            uf[rep2]["rang"] = rang1 + rang2
        else :
            uf[rep2]["parent"] = rep1
            uf[rep1]["rang"] = rang1 + rang2

def find(uf,key):
    if uf[key]["parent"] == key :
        return key
    else :
        rep = find(uf,uf[key]["parent"])
        uf[key]["parent"] = rep
        return rep
    