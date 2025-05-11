import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import utils2
import tkinter as tk
from tkinter import ttk
import os

# Sample test corpus for quick testing
# Sample test corpus for quick testing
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
    "L'impact de l'intelligence artificielle sur le marché fez fje zjlvnklzrvnklnv klezn klvnekz,fmlenqfvkzeklvnzkrvnkmzenvkmzenvkdu travail suscite des inquiétudes et des débats : automatisation des tâches, suppression d'emplois, mais aussi création de nouvelles compétences et opportunités professionnelles.",
    "Les gouvernements investissent dans des initiatives de formation pour préparer les citoyens aux métiers de demain, intégrant des cursus spécialisés en science des données et en intelligence artificielle.",
    "L’intelligence artificielle générative, comme les modèles capables de créer du texte, des images ou de la musique, bouleverse le monde créatif et questionne la notion d’originalité et de droit d’auteur.",
    "Des réglementations émergent à travers le monde pour encadrer l’IA, avec des approches variées : l’Europe mise sur la régulation stricte, tandis que d’autres pays privilégient une innovation plus libre.",
    "L’utilisation de l’intelligence artificielle dans la finance transforme la gestion des risques, l’automatisation du trading et l’évaluation du crédit, entraînant des répercussions sur les marchés mondiaux.",
    "L'IA est également au cœur des stratégies militaires, avec le développement de drones autonomes, de systèmes de cybersécurité intelligents et d’outils de surveillance avancés.",
    "L'enseignement et la pédagogie évoluent grâce à l’IA : tutoriels intelligents, personnalisation des parcours d’apprentissage et analyse des performances des élèves sont en pleine expansion.",
    "L’objectif de l’ADS est d’étudier la proximité et les relations entre les éléments d’un ensemble, sous forme d’arbres maximum : réduire le nombre de liens pour obtenir un graphe connexe et sans cycle, en se référant aux travaux de Flament & Rouquette (2003) et Degenne & Vergès (1973), ce qui permet d'identifier les structures sous-jacentes dans les réseaux sociaux et technologiques.",
    "Parallèlement, des initiatives citoyennes et des ONfnkezv jlrnzkldvne,almzfnG militent pour une utilisation éthique et transparente de l'intelligence artificielle, appelant à une participation accrue des citoyens dans la définition des politiques technologiques et à un contrôle renforcé des grandes entreprises du secteur.",
    "Les médias jouent un rôle clé dans la perception de l'intelligence artificielle par le grand public, entre fascination pour ses avancées et inquiétudes face à ses dérives potentielles.",
    "La question des biais algorithmiques reste un défi majeur : les modèles d’IA, entraînés sur des données biaisées, peuvent perpétuer des discriminations et amplifier des inégalités sociales.",
    "Des efforts sont entrepris pour rendre les modèles plus transparents et explicables, en développant des techniques d'explicabilité de l'IA afin d'améliorer leur interprétabilité et leur acceptabilité.",
    "L’IA quantique, encore à ses débuts, pourrait révolutionner le domaine en résolvant des problèmes actuellement inaccessibles aux ordinateurs classiques.",
    "Enfin, l’intelligence artificielle et lznklfencjzsvjozejs^pdvjkôzrjsdovjoceajzqsofjkpêjovnrzpdnsonezongvopbrzopdsjpgjeap^fa créativité humaine s’entrelacent dans des collaborations inédites, où des artistes explorent de nouvelles formes d’expression à l’aide d’algorithmes génératifs."
]


def run_selected_function(selection, corpus, max_words):
    if selection == "process_svd":
        utils2.process_svd(corpus, max_words)
    elif selection == "process_svd_v2":
        utils2.process_svd_v2(corpus, max_words)
    elif selection == "process_svd_v3":
        utils2.process_svd_v3(corpus, max_words)

def create_interface(corpus_test):
    root = tk.Tk()
    root.title("SVD Processing Interface")

    # Dropdown for function selection
    tk.Label(root, text="Choose a processing function:").pack(pady=10)
    selected_function = tk.StringVar(value="process_svd")
    dropdown_function = ttk.Combobox(root, textvariable=selected_function, state="readonly")
    dropdown_function['values'] = ("process_svd", "process_svd_v2", "process_svd_v3")
    dropdown_function.pack(pady=10)

    # Dropdown for corpus selection
    tk.Label(root, text="Choose a corpus:").pack(pady=10)
    selected_corpus = tk.StringVar(value="corpus_test")
    dropdown_corpus = ttk.Combobox(root, textvariable=selected_corpus, state="readonly")
    dropdown_corpus['values'] = ("corpus_test", "corpus_IA", "corpus_zevent", "corpus_lit")
    dropdown_corpus.pack(pady=10)
    
    # Input field for max_words parameter
    tk.Label(root, text="Maximum number of words:").pack(pady=10)
    max_words_var = tk.IntVar(value=1000)  # Default value of 1000
    max_words_entry = ttk.Entry(root, textvariable=max_words_var)
    max_words_entry.pack(pady=10)

    # Button to execute the selected function with the selected corpus
    def on_next():
        corpus_name = selected_corpus.get()
        max_words = max_words_var.get()
        corpus = None
        print(f"Selected corpus: {corpus_name}. Loading...")
        print(f"Maximum words: {max_words}")

        # Load the selected corpus on demand
        if corpus_name == "corpus_test":
            corpus = corpus_test
            print("Test corpus loaded.")
        elif corpus_name == "corpus_IA":
            corpus = utils2.get_corpus_from_AI()
            print("AI corpus loaded.")
        elif corpus_name == "corpus_zevent":
            corpus = utils2.extraire_corpus_depuis_dossier("../Corpus de texte/zevent/corpus_chat_twitch/")
            print("ZEvent corpus loaded.")
        elif corpus_name == "corpus_lit":
            corpus_data, _ = utils2.clean_corpus("../corpus_litterature/")
            corpus = corpus_data
            print("Literature corpus loaded.")
        else:
            print(f"Unknown corpus selection: {corpus_name}")
            return # Or handle error appropriately

        if corpus is not None:
            print(f"Running {selected_function.get()} on {corpus_name} with max_words={max_words}...")
            run_selected_function(selected_function.get(), corpus, max_words)
            print("Processing finished.")
        else:
            print("Corpus could not be loaded or selected.")

    tk.Button(root, text="Next", command=on_next).pack(pady=20)

    root.mainloop()

# Launch the interface
if __name__ == "__main__":
    print("Starting GUI...")
    create_interface(corpus_test)
    print("GUI closed.")