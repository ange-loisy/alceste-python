import utils
import argparse

def main(args):
    folder_path = args.folder
    if folder_path == "AI":
        corpus = utils.get_corpus_from_AI()
    else:
        corpus, _ = utils.clean_corpus(folder_path)
    data_matrix, vectorizer = utils.create_matrix(corpus)
    F, G, word_weights, contrib_words = utils.calc_afc(data_matrix)
    words = vectorizer.get_feature_names_out()

    num_clusters = args.num_clusters
    word_clusters = utils.perform_clustering(G, num_clusters)
    cluster_colors = utils.get_cluster_colors(num_clusters)

    utils.plot_afc(G, words, word_weights, word_clusters, cluster_colors)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=str, default="../corpus_litterature")
    parser.add_argument("--num_clusters", type=int, default=4)
    args = parser.parse_args()

    main(args)
    

