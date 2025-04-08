import utils
import argparse

def main(args):
    folder_path = "../corpus_litterature"
    corpus = utils.clean_corpus(folder_path)
    data = utils.create_matrix(corpus)
    
    F, G, col_sums = utils.calc_afc(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", "-i", 
        default="../corpus_litterature", 
    )
    args = parser.parse_args()

    main(args)
    

