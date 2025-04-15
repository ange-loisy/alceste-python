import pandas as pd
import numpy as np
import prince
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from adjustText import adjust_text
#from wordcloud import WordCloud
#from collections import Counter
import utils  # Assurez-vous que utils contient bien create_matrix et clean_corpus
import tkinter as tk
from tkinter import ttk
import requests
import json
import os

corpus_test = [
    "Les acteurs sociaux négocient le sens de l'intelligence artificielle dans la société, en tentant d'équilibrer les impératifs économiques, éthiques et culturels dans un contexte de transformation numérique accélérée.",
    "La réglementation de l'IA par la Commission Européenne constitue un enjeu stratégique majeur, car elle doit concilier innovation technologique, protection des données personnelles et respect des droits fondamentaux.",
    "Les entreprises technologiques investissent massivement dans l'innovation et le développement de solutions basées sur l'intelligence artificielle pour renforcer leur compétitivité sur un marché mondialisé, tout en adaptant leurs stratégies aux évolutions rapides du secteur.",
    "Le débat sur l'éthique de l'intelligence artificielle reste complexe et multidimensionnel, mêlant des enjeux de responsabilité, de transparence et de contrôle social, et alimentant des discussions passionnées tant dans le monde académique que dans la sphère publique.",
    "Les politiques publiques façonnent progressivement les stratégies des organisations dans le domaine de l'intelligence artificielle, en cherchant à instaurer des cadres légaux et normatifs qui encouragent l'innovation tout en préservant les valeurs démocratiques.",
    "Les chercheurs en intelligence artificielle explorent de nouvelles méthodes pour optimiser les algorithmes d'apprentissage automatique, en intégrant des approches innovantes telles que l'apprentissage profond et les réseaux de neurones, pour résoudre des problèmes complexes.",
    "Les universités et centres de recherche collaborent étroitement avec l'industrie afin de promouvoir des projets de recherche qui allient avancées technologiques et considérations éthiques, favorisant ainsi un développement responsable de l'IA.",
    "Dans ce contexte, des conférences internationales et des ateliers spécialisés se multiplient, offrant une plateforme de dialogue entre chercheurs, décideurs politiques et acteurs économiques, et encourageant l'échange de bonnes pratiques.",
    "Les enjeux de l’intelligence artificielle dans la médecine sont considérables : de l’aide au diagnostic à la robotique chirurgicale, les algorithmes permettent d’améliorer les soins et d’accélérer la recherche en biotechnologie.",
    "Les véhicules autonomes représentent une autre application majeure de l’IA, nécessitant une réglementation adaptée et une validation rigoureuse des systèmes pour assurer la sécurité des usagers.",
    "Les assistants vocaux et les modèles de langage évoluent rapidement, posant des questions sur la manipulation de l’information, la désinformation et la protection de la vie privée.",
    "L'impact de l'intelligence artificielle sur le marché du travail suscite des inquiétudes et des débats : automatisation des tâches, suppression d'emplois, mais aussi création de nouvelles compétences et opportunités professionnelles.",
    "Les gouvernements investissent dans des initiatives de formation pour préparer les citoyens aux métiers de demain, intégrant des cursus spécialisés en science des données et en intelligence artificielle.",
    "L’intelligence artificielle générative, comme les modèles capables de créer du texte, des images ou de la musique, bouleverse le monde créatif et questionne la notion d’originalité et de droit d’auteur.",
    "Des réglementations émergent à travers le monde pour encadrer l’IA, avec des approches variées : l’Europe mise sur la régulation stricte, tandis que d’autres pays privilégient une innovation plus libre.",
    "L’utilisation de l’intelligence artificielle dans la finance transforme la gestion des risques, l’automatisation du trading et l’évaluation du crédit, entraînant des répercussions sur les marchés mondiaux.",
    "L'IA est également au cœur des stratégies militaires, avec le développement de drones autonomes, de systèmes de cybersécurité intelligents et d’outils de surveillance avancés.",
    "L'enseignement et la pédagogie évoluent grâce à l’IA : tutoriels intelligents, personnalisation des parcours d’apprentissage et analyse des performances des élèves sont en pleine expansion.",
    "L’objectif de l’ADS est d’étudier la proximité et les relations entre les éléments d’un ensemble, sous forme d’arbres maximum : réduire le nombre de liens pour obtenir un graphe connexe et sans cycle, en se référant aux travaux de Flament & Rouquette (2003) et Degenne & Vergès (1973), ce qui permet d'identifier les structures sous-jacentes dans les réseaux sociaux et technologiques.",
    "Parallèlement, des initiatives citoyennes et des ONG militent pour une utilisation éthique et transparente de l'intelligence artificielle, appelant à une participation accrue des citoyens dans la définition des politiques technologiques et à un contrôle renforcé des grandes entreprises du secteur.",
    "Les médias jouent un rôle clé dans la perception de l'intelligence artificielle par le grand public, entre fascination pour ses avancées et inquiétudes face à ses dérives potentielles.",
    "La question des biais algorithmiques reste un défi majeur : les modèles d’IA, entraînés sur des données biaisées, peuvent perpétuer des discriminations et amplifier des inégalités sociales.",
    "Des efforts sont entrepris pour rendre les modèles plus transparents et explicables, en développant des techniques d'explicabilité de l'IA afin d'améliorer leur interprétabilité et leur acceptabilité.",
    "L’IA quantique, encore à ses débuts, pourrait révolutionner le domaine en résolvant des problèmes actuellement inaccessibles aux ordinateurs classiques.",
    "Enfin, l’intelligence artificielle et la créativité humaine s’entrelacent dans des collaborations inédites, où des artistes explorent de nouvelles formes d’expression à l’aide d’algorithmes génératifs."
]

def extraire_chats_depuis_fichier(chemin_fichier):
    """
    Lit un fichier .weechatlog et extrait uniquement les messages du chat.
    Retourne une seule string concaténée avec tous les messages de ce fichier.
    """
    messages = []

    with open(chemin_fichier, "r", encoding="utf-8", errors="ignore") as f:
        for ligne in f:
            # On ignore les lignes vides ou très courtes
            if len(ligne.strip()) < 10:
                continue

            # On suppose que le message commence après le 2e espace (timestamp + pseudo)
            try:
                parts = ligne.strip().split()
                # On supprime date, heure, pseudo => on garde le reste
                message = ' '.join(parts[3:])
                if message:
                    messages.append(message)
            except Exception:
                continue

    return ' '.join(messages)  # texte complet du fichier

def extraire_corpus_depuis_dossier(dossier_logs):
    """
    Parcourt tous les fichiers .weechatlog dans un dossier et génère un corpus :
    une liste de strings, un par streamer/fichier.
    """
    corpus = []

    for nom_fichier in sorted(os.listdir(dossier_logs)):
        if nom_fichier.endswith(".weechatlog"):
            chemin_complet = os.path.join(dossier_logs, nom_fichier)
            texte = extraire_chats_depuis_fichier(chemin_complet)
            if texte:
                corpus.append(texte)

    return corpus

corpus_zevent = extraire_corpus_depuis_dossier("C:/Users/angel/Desktop/analyse-texte/Corpus de texte/zevent")

# Aperçu
#print(f"{len(corpus_zevent)} fichiers traités.")
#print(corpus_zevent[0][:300])


#fonction pour prétraiter le dataset IA
def get_corpus_from_AI():
    # Télécharger le fichier JSON depuis l'URL
    url = "https://mapaie.telecom-paris.fr/mapaie-dataset.json"
    response = requests.get(url)
    json_data = response.json()
    corpus = []

    for item in json_data:
        if isinstance(item, dict) and 'words' in item and isinstance(item['words'], list):
            texte = ' '.join(item['words'])  # assemble les mots avec des espaces
            corpus.append(texte)

    return corpus


corpus_IA = get_corpus_from_AI()


"""
# Affiche les 5 premières phrases
for phrase in corpus[:5]:
    print(phrase)"""



def process_svg(corpus):
    # 1) Transformer le corpus en matrice de cooccurrence
    M = utils.create_matrix([utils.preprocess_text(doc) for doc in corpus])
    M = M.fillna(0).replace([np.inf, -np.inf], 0)
    M_filtered = M.loc[M.sum(axis=1) > 0, M.sum(axis=0) > 0]

    # Normalisation sur les colonnes
    col_sums = M_filtered.sum(axis=0)
    M_normalized = M_filtered.div(col_sums, axis=1)
    M_normalized = M_normalized.astype(float)

    # 2) Décomposition en Valeurs Singulières (SVD)
    U, S, Vt = np.linalg.svd(M_normalized, full_matrices=True)

    # 3) Sélection des 2 premiers axes pour les mots (ligne de Vt)
    P_mots = Vt[:2, :]  # On prend les 2 premiers vecteurs propres des mots


    xy_random = P_mots.T
    from sklearn.preprocessing import StandardScaler

    # Normalisation des coordonnées
    scaler = StandardScaler()
    col_coords = scaler.fit_transform(xy_random)  # xy_coords = matrice des coordonnées x,y
    #print(xy_random,"fin xy")
    #print(col_coords)
    # Convertit col_coords to DataFrame
    col_coords_df = pd.DataFrame(col_coords, index=M_filtered.columns, columns=['Axe 1', 'Axe 2'])
    col_coords_df['Word'] = col_coords_df.index


    # 5) Fréquence des mots (pour la taille)
    word_frequencies = M_normalized.sum(axis=0)
    word_frequencies = word_frequencies / word_frequencies.max() * 10  # Échelle de taille

    # 6) Clustering pour les couleurs
    n_clusters = 4  # Nombre de groupes de mots
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans.fit(col_coords)
    labels = kmeans.labels_
    #print(labels)
    # 5) Création du nuage de mots spatial
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = [plt.cm.Paired(i / n_clusters) for i in labels]

    for _, row in col_coords_df.iterrows():
        ax.text(
            row['Axe 1'], row['Axe 2'], row['Word'],
            fontsize=word_frequencies[row['Word']] / 2,  # Ajuste le /10 si besoin
            color=colors[labels[list(col_coords_df.index).index(row['Word'])]],
            ha='center'
        )

    # 8) Affichage

    # Forcer un ratio identique sur les axes
    ax.set_aspect('equal', adjustable='datalim')

    # Calculer l'enveloppe min/max
    x_min, x_max = col_coords_df['Axe 1'].min(), col_coords_df['Axe 1'].max()
    y_min, y_max = col_coords_df['Axe 2'].min(), col_coords_df['Axe 2'].max()

    # Définition des axes et traçage du graph
    x_range = max(abs(x_min), abs(x_max))
    y_range = max(abs(y_min), abs(y_max))
    ax.set_xlim(-x_range, x_range)
    ax.set_ylim(-y_range, y_range)

    ax.axhline(0, color='gray', linewidth=1)
    ax.axvline(0, color='gray', linewidth=1)

    ax.set_xlabel("Axe 1")
    ax.set_ylabel("Axe 2")
    ax.set_title("Nuage de mots positionné selon l'AFC (centré)")
    plt.show()

def process_svg_v2(corpus):
    data,y = utils.create_matrix([utils.preprocess_text(doc) for doc in corpus])

    F, G, col_sums,x = utils.calc_afc(data)

    top_n = 50
    top_indices = col_sums.nlargest(top_n).index
    top_G = G[:len(top_indices), :2]  

    x_coords, y_coords = top_G[:, 0], top_G[:, 1]
    labels = top_indices

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(x_coords, y_coords, alpha=0)

    texts = [ax.text(x, y, label, fontsize=12) for x, y, label in zip(x_coords, y_coords, labels)]

    adjust_text(texts, arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))

    ax.set_xlabel("Facteur 1")
    ax.set_ylabel("Facteur 2")
    ax.set_title("Représentation des mots selon l'AFC")

    plt.show()

def run_selected_function(selection, corpus):
    if selection == "process_svg":
        process_svg(corpus)
    elif selection == "process_svg_v2":
        process_svg_v2(corpus)

def create_interface(corpus_test, corpus_IA, corpus_zevent):
    root = tk.Tk()
    root.title("SVG Processing Interface")

    # Dropdown for function selection
    tk.Label(root, text="Choose a processing function:").pack(pady=10)
    selected_function = tk.StringVar(value="process_svg")
    dropdown_function = ttk.Combobox(root, textvariable=selected_function, state="readonly")
    dropdown_function['values'] = ("process_svg", "process_svg_v2")
    dropdown_function.pack(pady=10)

    # Dropdown for corpus selection
    tk.Label(root, text="Choose a corpus:").pack(pady=10)
    selected_corpus = tk.StringVar(value="corpus_test")
    dropdown_corpus = ttk.Combobox(root, textvariable=selected_corpus, state="readonly")
    dropdown_corpus['values'] = ("corpus_test", "corpus_IA", "corpus_zevent")
    dropdown_corpus.pack(pady=10)

    # Button to execute the selected function with the selected corpus
    def on_next():
        if selected_corpus.get() == "corpus_test":
            corpus = corpus_test
        elif selected_corpus.get() == "corpus_IA":
            corpus = corpus_IA
        else:
            corpus = corpus_zevent
        run_selected_function(selected_function.get(), corpus)

    tk.Button(root, text="Next", command=on_next).pack(pady=20)

    root.mainloop()

# Launch the interface
if __name__ == "__main__":
    print("aaaah")
    create_interface(corpus_test, corpus_IA, corpus_zevent)
    print("bbb")