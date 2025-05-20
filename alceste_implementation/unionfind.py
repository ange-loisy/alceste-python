uf = {}

def create_elem (key,noc) :
    uf[key] = dict(parent=key, rang=noc)

def union(key1,key2) :
    rep1 = find(key1)
    rep2 = find(key2)
    if rep1 != rep2 :
        rang1 = uf[rep1]["rang"]
        rang2 = uf[rep2]["rang"]
        if rang2 > rang1 :
            uf[rep1]["parent"] = rep2 
            uf[rep2]["rang"] = rang1 + rang2
        else :
            uf[rep2]["parent"] = rep1
            uf[rep1]["rang"] = rang1 + rang2

def find(key):
    if uf[key]["parent"] == key :
        return key
    else :
        rep = find(uf[key]["parent"])
        uf[key]["parent"] = rep
        return rep
    