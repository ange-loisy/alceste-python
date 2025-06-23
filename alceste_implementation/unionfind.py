# Ce fichier implémente une structure de union find utilisant des dictionnaires utilisés pour embedding_word2vec
def create_elem (uf,key,noc,vec) :
    uf[key] = {"parent":key, "rang":noc, "centre":vec, "elems":[key]}

def union(uf,key1,key2) :
    rep1 = find(uf,key1)
    rep2 = find(uf,key2)
    if rep1 != rep2 :
        rang1 = uf[rep1]["rang"]
        rang2 = uf[rep2]["rang"]
        if rang2 > rang1 :
            uf[rep1]["parent"] = rep2 
            uf[rep2]["rang"] = rang1 + rang2
            uf[rep2]["centre"] = uf[rep2]["centre"] * rang2 / (rang1 + rang2) + uf[rep1]["centre"] * rang1 / (rang1 + rang2)
            uf[rep2]["elems"] = uf[rep2]["elems"] + uf[rep1]["elems"]
        else :
            uf[rep2]["parent"] = rep1
            uf[rep1]["rang"] = rang1 + rang2
            uf[rep1]["centre"] = uf[rep2]["centre"] * rang2 / (rang1 + rang2) + uf[rep1]["centre"] * rang1 / (rang1 + rang2)
            uf[rep1]["elems"] = uf[rep2]["elems"] + uf[rep1]["elems"]

def find(uf,key):
    if uf[key]["parent"] == key :
        return key
    else :
        rep = find(uf,uf[key]["parent"])
        del uf[key]
        uf[key]["parent"] = rep
        return rep
    