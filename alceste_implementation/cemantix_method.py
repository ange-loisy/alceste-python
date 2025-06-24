from gensim.models import KeyedVectors
import math as m
import numpy as np
import utils
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import random
import os

# Il est possible d'installer le .bin de 2Gb le plus performant depuis ce lien https://embeddings.net/embeddings/frWac_no_postag_phrase_500_cbow_cut10.bin
# Il y a un modèle de base disponible sur le git

print("Module chargé. Prêt à traiter le texte et charger les modèles à la demande.")

def optimize(tab):
    n = tab.__len__()
    print(n)
    l = sorted(tab.items(), key=lambda item: item[1])
    l = l[int(9 * n/10):]
    tab = dict(l)
    print(tab.__len__())
    return tab


def distincts(text, nlp):
    preprocessed_text = utils.preprocess_text(text, nlp)
    ts = preprocessed_text.split(" ")
    res = {}
    for word in ts:
        if word in res:
            res[word] = res[word] + 1
        else:
            res[word] = 1
    res = optimize(res)
    return res


# Changer le string par "...cut10.bin" pour le bin de 2GB
#model = KeyedVectors.load_word2vec_format("frWac_no_postag_phrase_500_cbow_cut100.bin", binary=True, unicode_errors="ignore")

def distance_500(v1, v2):
    res = 0
    for i in range(500):
        res += (v1[i] - v2[i]) ** 2
    return m.sqrt(res)


def dimension_reduction(X) :
    tsne = TSNE(n_components=2, random_state=42, perplexity=20, init="pca", learning_rate=200, metric="cosine", n_iter=2000)
    X_tsne = tsne.fit_transform(X)
    tsne.kl_divergence_
    return X_tsne


def closest_elem_from_one_in_list(list, x, model):
    res = ""
    minx = 100000000
    for i in list:
        tmp = distance_500(x, model.get_vector(i))
        if tmp < minx:
            minx = tmp
            res = i
    return res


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


def init_dict(dataset, model):
    res_dict = {}
    for s,noc in dataset.items() :
        try :
            create_elem(res_dict,s,noc,model.get_vector(s))
        except :
            ()
    return res_dict


def merge_closest_elems(classes, n, model):
    res1 = ""
    res2 = ""
    minx = 1000000000
    s1 = random.choice(list(classes.keys()))
    while classes[s1]["rang"] > n/16:
        s1 = random.choice(list(classes.keys()))
    for s2 in classes.keys() :
        if s2 != s1 :
            if classes[s2]["rang"] < n/16 :
                tmp = distance_500(classes[s1]["centre"],classes[s2]["centre"])
                if tmp < minx :
                    res1 = s1
                    res2 = s2
                    minx = tmp
    union(classes,res1,res2)


def max_array(vectors_array) :
    res1 = vectors_array[0][0]
    res2 = vectors_array[0][1]
    for i in range(len(vectors_array)) :
        if vectors_array[i][0] > res1 :
            res1 = vectors_array[i][0]
        if vectors_array[i][1] > res2 :
            res2 = vectors_array[i][1]
    return res1,res2

def normalize_data(vectors_array) :
    maxx,maxy = max_array(vectors_array)
    for i in range(len(vectors_array)) :
        vectors_array[i][0] = vectors_array[i][0]/maxx 
        vectors_array[i][1] = vectors_array[i][1]/maxy


def cha_main(text, nlp, model,max_words):
    """
    Applique l'algorithme de classification hiérarchique ascendante, en séparant et comptant les mots distincts, les vectorisants avec la base de donnée de JP Fauconnier 
    utilisé pour Cemantix, et en les rapprochant à partir de cette distance.
    Renvoie les classes restantes, avec les mots réduits en dimension 2 grâce à l'algorithme T-SNE, et le nombre des dits mots à l'intérieur des classes.
    """
    dataset = distincts(text, nlp)
    classes = init_dict(dataset, model)
    print("initialisation terminée")
    n_classes_initiales = dataset.__len__()
    n_classes = n_classes_initiales
    while n_classes > max_words :
        merge_closest_elems(classes, n_classes_initiales, model)
        print("Nombre de classes restantes : " + str(n_classes))
        n_classes -= 1
    print("phase de fusion terminée")
    strings = []
    sizes = []
    vectors = []
    for key in classes.keys():
        mot_assoc = closest_elem_from_one_in_list(classes[key]["elems"], classes[key]["centre"], model)
        v_assoc = model.get_vector(mot_assoc)
        strings.append(mot_assoc)
        sizes.append(classes[key]["rang"])
        vectors.append(v_assoc)
    strings_array = np.array(strings)
    sizes_array = np.array(sizes)
    vectors_array = np.array(vectors)
    v_scaled = StandardScaler().fit_transform(vectors_array)
    v_pcaed = PCA(n_components=50).fit_transform(v_scaled)
    vectors_array = dimension_reduction(v_pcaed)
    normalize_data(vectors_array)
    return strings_array, vectors_array, sizes_array


def cemantix_method(path, max_words,language):
    """
    Charge le texte depuis le chemin donné (fichier texte), applique la méthode cemantix,
    puis effectue le clustering et l'affichage 2D comme dans process_svd.
    """
    print("Chargement du modèle de vecteurs de mots...")
    model = KeyedVectors.load_word2vec_format("frWac_no_postag_phrase_500_cbow_cut100.bin", binary=True, unicode_errors="ignore")
    print("Chargement du modèle spaCy...")
    nlp=utils.get_spacy_model(language)
    if os.path.isdir(path):
        text = ""
        for filename in os.listdir(path):
            file_path = os.path.join(path, filename)
            if os.path.isfile(file_path) and filename.lower().endswith(('.txt',)):
                with open(file_path, "r", encoding="utf-8") as file:
                    text += file.read() + "\n"
        print(f"Traitement du dossier, {len(os.listdir(path))} fichiers lus...")
    else:
        with open(path, "r", encoding="utf-8") as file:
            text = file.read()
        print("Traitement du texte...")
    strings, vectors, sizes = cha_main(text, nlp, model,max_words)
    print("Strings:", strings)
    print("Vectors:", vectors)
    print("Sizes:", sizes)
    # --- CLUSTERING & AFFICHAGE (reprend process_svd) ---
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from scipy.cluster.hierarchy import linkage, fcluster
    from adjustText import adjust_text
    import numpy as np
    base_colors = plt.cm.tab10.colors
    n_words = max_words
    # Clustering Ward sur les coordonnées 2D
    Z = linkage(vectors[:, :2], method="ward")
    n_clusters = 4
    clusters = fcluster(Z, n_clusters, criterion="maxclust")
    # Paramètres de taille similaires à process_svd
    alpha = 0.5
    min0, max0 = 8, 50
    min_limit = 4
    max_limit = 30
    A_min = (min0 - min_limit) * (n_words ** alpha)
    A_max = (max0 - max_limit) * (n_words ** alpha)
    min_size = min_limit + A_min * (n_words ** -alpha)
    max_size = max_limit + A_max * (n_words ** -alpha)
    # Normalisation des tailles
    sizes = np.array(sizes)
    sizes_norm = (sizes - sizes.min()) / (sizes.max() - sizes.min()  )
    sizes_plot = min_size + (max_size - min_size) * sizes_norm
    print("Taille des mots (normalisée) :", sizes_plot)
    fig, ax = plt.subplots(figsize=(12,8), dpi=120)
    texts = []
    for i, (word, (x, y), sz) in enumerate(zip(strings, vectors, sizes_plot)):
        col = base_colors[clusters[i] % len(base_colors)]
        txt = ax.text(x, y, word, fontsize=sz, color=col, ha='center', va='center')
        texts.append(txt)
    ax.scatter(vectors[:,0], vectors[:,1], alpha=0.1, color="#222")
    # Répulsion manuelle légère (comme process_svd)
    renderer = fig.canvas.get_renderer()
    n_iter = 500
    shift_frac = 0.002
    for _ in range(n_iter):
        bboxes = [txt.get_window_extent(renderer) for txt in texts]
        moved = False
        for i in range(len(texts)):
            for j in range(i+1, len(texts)):
                if bboxes[i].overlaps(bboxes[j]):
                    ci = bboxes[i].get_points().mean(axis=0)
                    cj = bboxes[j].get_points().mean(axis=0)
                    d = ci - cj
                    if np.allclose(d, 0):
                        d = np.random.randn(2)
                    d /= np.linalg.norm(d)
                    dx, dy = d * shift_frac
                    xi, yi = texts[i].get_position()
                    xj, yj = texts[j].get_position()
                    texts[i].set_position((xi + dx, yi + dy))
                    texts[j].set_position((xj - dx, yj - dy))
                    moved = True
        if not moved:
            break
    # Finitions : grille, légende, marges
    ax.grid(True, linestyle='--', alpha=0.3)
    handles = [
        Line2D([0],[0], marker='o', color='w',
               markerfacecolor=base_colors[k], markersize=10,
               label=f"Groupe {k+1}")
        for k in range(n_clusters)
    ]
    ax.legend(handles=handles, loc='best')
    xs = [t.get_position()[0] for t in texts]
    ys = [t.get_position()[1] for t in texts]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    pad_frac = 60 / n_words
    dx = (x1 - x0) * pad_frac
    dy = (y1 - y0) * pad_frac
    ax.set_xlim(x0 - dx, x1 + dx)
    ax.set_ylim(y0 - dy, y1 + dy)
    ax.set_aspect('equal', adjustable='datalim')
    ax.margins(2,2)
    plt.tight_layout()
    ax.set_title("Projection 2D des mots (cemantix_method, clustering)")
    plt.show()
    return strings, vectors, sizes



if __name__ == "__main__":
    # Pour test manuel :
    test_path = "C:/Users/angel/Desktop/analyse-texte/corpus_de_textes/speech.txt"
    cemantix_method(test_path)