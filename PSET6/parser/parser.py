import nltk
import sys

TERMINALS = """
    Adj -> "country" | "dreadful" | "enigmatical" | "little" | "moist" | "red"
    Adv -> "down" | "here" | "never"
    Conj -> "and" | "until"
    Det -> "a" | "an" | "his" | "my" | "the"
    N -> "armchair" | "companion" | "day" | "door" | "hand" | "he" | "himself"
    N -> "holmes" | "home" | "i" | "mess" | "paint" | "palm" | "pipe" | "she"
    N -> "smile" | "thursday" | "walk" | "we" | "word"
    P -> "at" | "before" | "in" | "of" | "on" | "to"
    V -> "arrived" | "came" | "chuckled" | "had" | "lit" | "said" | "sat"
    V -> "smiled" | "tell" | "were"
"""

NONTERMINALS = """
    S -> NP VP | S Conj S
    NP -> N | Det N | Adj N | Det Adj N | NP PP | N PP
    VP -> V | V NP | V PP | V NP PP | VP Conj VP | Adv VP | VP Adv
    PP -> P NP
"""

grammar = nltk.CFG.fromstring(NONTERMINALS + TERMINALS)
parser = nltk.ChartParser(grammar)


def main():

    # If filename specified, read sentence from file
    if len(sys.argv) == 2:
        with open(sys.argv[1]) as f:
            s = f.read()

    # Otherwise, get sentence as input
    else:
        s = input("Sentence: ")

    # Convert input into list of words
    s = preprocess(s)

    # Attempt to parse sentence
    try:
        trees = list(parser.parse(s))
    except ValueError as e:
        print(e)
        return
    if not trees:
        print("Could not parse sentence.")
        return

    # Print each tree with noun phrase chunks
    for tree in trees:
        tree.pretty_print()

        print("Noun Phrase Chunks")
        for np in np_chunk(tree):
            print(" ".join(np.flatten()))


def preprocess(sentence):
    words = nltk.word_tokenize(sentence)
    words = [word.lower() for word in words]
    words = [word for word in words if any(char.isalpha() for char in word)]
    return words


def np_chunk(tree):
    chunks = []
    for subtree in tree.subtrees(filter=lambda t: t.label() == 'NP'):
        if not any(
            other.label() == 'NP'
            for other in subtree.subtrees(lambda t: t != subtree)
        ):
            chunks.append(subtree)
    return chunks


if __name__ == "__main__":
    main()
