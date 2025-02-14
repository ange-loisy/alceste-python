import spacy

nlp = spacy.load("fr_core_news_sm")

def preprocess_text(text):
    doc = nlp(text.lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]
    print(tokens)
    return " ".join(tokens)

corpus = [
    "Les acteurs sociaux négocient le sens de l'intelligence artificielle dans la société.",
    "La réglementation de l'IA par la Commission Européenne est un enjeu majeur.",
    "Les entreprises technologiques investissent massivement dans l'innovation.",
    "Le débat sur l'éthique de l'intelligence artificielle est complexe et multidimensionnel.",
    "Les politiques publiques influencent les stratégies des organisations dans le domaine de l'IA.",
    "Le caca est cuit.",
    "L’objectif de l’ADS est d’étudier la proximité et les relations entre les éléments d’un ensemble, sous"
    "forme d’arbres maximum : le nombre de liens entre deux items évoluant « comme le carré du nombre"
    "de sommets » (Flament & Rouquette, 2003 : 88) [2], l’ADS cherche à réduire le nombre de ces liens"
    "pour aboutir à « un graphe connexe et sans cycle » (Degenne & Vergès, 1973 : 473) [3]. L’arbre"
    "maximum est donc l’arbre créé par les arêtes les plus fortes du graphique des relations totales. C’est"
    "l’arbre le plus simple que l’on peut obtenir, mais c’est aussi le plus lourd (en termes d’information)."
]

corpus_clean = [preprocess_text(doc) for doc in corpus]