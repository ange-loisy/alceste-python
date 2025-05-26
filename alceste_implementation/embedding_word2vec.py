from gensim.models import KeyedVectors
import math as m
import numpy as np
import unionfind as uf
import spacy
# Il est possible d'installer le .bin de 2Gb le plus performant depuis ce lien https://embeddings.net/embeddings/frWac_no_postag_phrase_500_cbow_cut10.bin
# Il y a un modèle de base disponible sur le git

#

nlp = spacy.load("fr_core_news_sm")
nlp.max_length = 20000000

def preprocess_text(text):
    doc = nlp(text.lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]
    return " ".join(tokens)

#

text = preprocess_text("Quand le corbillard vint, Eugène fit remonter la bière, la décloua et plaça religieusement sur la poitrine du bonhomme une image qui se rapportait à un temps où Delphine et Anastasie étaient jeunes, vierges et pures, et ne raisonnaient pas, comme il l'avait dit dans ses cris d'agonisant. Rastignac et Christophe accompagnèrent seuls, avec deux croque-morts, le char qui menait le pauvre homme à Saint-Étienne-du-Mont, église peu distante de la rue Neuve-Sainte-Geneviève. Arrivé là, le corps fut présenté à une petite chapelle basse et sombre, autour de laquelle l'étudiant chercha vainement les deux filles du père Goriot ou leurs maris. Il fut seul avec Christophe, qui se croyait obligé de rendre les derniers devoirs à un homme qui lui avait fait gagner quelques bons pourboires. En attendant les deux prêtres, l'enfant de chœur et le bedeau, Rastignac serra la main de Christophe, sans pouvoir prononcer une parole.— Oui, monsieur Eugène, dit Christophe, c'était un brave et honnête homme, qui n'a jamais dit une parole plus haut que l'autre, qui ne nuisait à personne et n'a jamais fait de mal.Les deux prêtres, l'enfant de chœur et le bedeau vinrent et donnèrent tout ce qu'on peut avoir pour soixante-dix francs dans une époque où la religion n'est pas assez riche pour prier gratis. Les gens du clergé chantèrent un psaume, le Libera, le De profundis. Le service dura vingt minutes. Il n'y avait qu'une seule voiture de deuil pour un prêtre et un enfant de chœur, qui consentirent à recevoir avec eux Eugène et Christophe.— Il n'y a point de suite, dit le prêtre, nous pourrons aller vite, afin de ne pas nous attarder, il est cinq heures et demie.Cependant, au moment où le corps fut placé dans le corbillard, deux voitures armoriées, mais vides, celle du comte de Restaud et celle du baron de Nucingen, se présentèrent et suivirent le convoi jusqu'au Père-Lachaise. À six heures, le corps du père Goriot fut descendu dans sa fosse, autour de laquelle étaient les gens de ses filles, qui disparurent avec le clergé aussitôt que fut dite la courte prière due au bonhomme pour l'argent de l'étudiant. Quand les deux fossoyeurs eurent jeté quelques pelletées de terre sur la bière pour la cacher, ils se relevèrent et l'un d'eux, s'adressant à Rastignac, lui demanda leur pourboire. Eugène fouilla dans sa poche et n'y trouva rien ; il fut forcé d'emprunter vingt sous à Christophe. Ce fait, si léger en lui-même, détermina chez Rastignac un accès d'horrible tristesse. Le jour tombait, un humide crépuscule agaçait les nerfs. Il regarda la tombe et y ensevelit sa dernière larme de jeune homme, cette larme arrachée par les saintes émotions d'un cœur pur, une de ces larmes qui, de la terre où elles tombent, rejaillissent jusque dans les cieux.Il se croisa les bras, contempla les nuages, et le voyant ainsi, Christophe le quitta. Rastignac, resté seul, fit quelques pas vers le haut du cimetière et vit Paris, tortueusement couché le long des deux rives de la Seine, où commençaient à briller les lumières. Ses yeux s'attachèrent presque avidement entre la colonne de la place Vendôme et le dôme des Invalides, là où vivait ce beau monde dans lequel il avait voulu pénétrer. Il lança sur cette ruche bourdonnante un regard qui semblait par avance en pomper le miel, et dit ces mots grandioses :— À nous deux maintenant !Et pour premier acte du défi qu'il portait à la Société, Rastignac alla dîner chez Mme de Nucingen.")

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
coords_size = 32
# Choisi le nombre de mots affichés au final
n_print = 40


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
        res += x[i]**2 - y[i]**2
    return m.sqrt(res)


# Prend en entrée un dataset sous la forme de : une liste de couples string + int nb d'occurences et renvoie la matrice de distance et les dictionnaires associés aux données
def dists_deter(dataset) :
    n = dataset.__len__()
    intstring = {}
    intnoc = {}
    count = 0
    sorted_list = []
    for s,noc in dataset.items() :
        intstring[s] = count
        intnoc[count] = noc
        count = count + 1
    for key1,s1 in intstring.items() :
        for key2,s2 in intstring.items() :
            if key2 > key1 :
                tmp = model.distance(s1,s2)
                sorted_list.append((tmp,key1,key2))
    sorted_list.sort()
    return n,intstring,intnoc,sorted_list

def dists_proba(dataset) :
    n = dataset.__len__()
    intstring = {}
    intnoc = {}
    count = 0
    sorted_list = []
    coords_tab = init_rand()
    for s,noc in dataset.items() :
        intstring[s] = count
        intnoc[count] = noc
        count = count + 1
    for key1,s1 in intstring.items() :
        for key2,s2 in intstring.items() :
            if key2 > key1 :
                tmp = distance_n(coords_tab,s1,s2)
                sorted_list.append((tmp,key1,key2))
    sorted_list.sort()
    return n,intstring,intnoc,sorted_list

# Applique l'algorithme de classification hiérarchique ascendante de manière déterministe et renvoie le dictionnaire résultat de union find avec 50 classes restantes
def cha_deter(dataset) :
    uf_dict = {}
    n,intstring,intnoc,sorted_dists = dists_deter(dataset)
    for s,key in intstring.items() :
        uf.create_elem(uf_dict,s,intnoc[key])
    for d,key1,key2 in sorted_dists :
        if uf.find(uf_dict,key1) == key1 :
            if uf.find(uf_dict,key2) == key2 :
                uf.union(uf_dict,key1,key2)
                n = n-1
        if n == n_print :
            break
    return uf_dict

def cha_proba(dataset) :
    uf_dict = {}
    n,intstring,intnoc,sorted_dists = dists_proba(dataset)
    decount = n
    for s,key in intstring :
        uf.create_elem(uf_dict,key,intnoc(key))
    for d,key1,key2 in sorted_dists :
        if uf.find(uf_dict,key1) == key1 :
            if uf.find(uf_dict,key2) == key2 :
                if key1 != "homme" :
                    if key2 != "homme" :
                        uf.union(uf_dict,key1,key2)
                        decount -= 1
        if decount == n_print :
            break
    return uf_dict
    
dict_from_uf = cha_deter(distincts(text))
count = 0
for key,e in dict_from_uf.items() :
    if dict_from_uf[key]["parent"] == key :
        print(key)
        print(e)
        count += 1
print(count)





#print(vec("été"))
#print(dist32(vec("bonjour"),vec("journée")))
#print(distance("bonjour","journée"))