import utils
import argparse

def main(args):
    utils.create_matrix(utils.clean_corpus(args.input))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", "-i", 
        default="../corpus_litterature", 
    )
    args = parser.parse_args()

    main(args)
    

