"""Cuts a list of IDs into (window, next ID) pairs."""

from characters import ID

WINDOW = 32

def make_examples(ids, size=WINDOW):
    """Return one (window, next ID) pair for each ID."""
    # takes `\n`, returns its value `0`, repeats the one-item list
    # as many times as the window size (32 by default), and joins two
    # `ids` lists into one; the mixing units have exactly 512 weights each,
    # for 32 characters x 16 coordinates; a shorter window would leave
    # weights with nothing to multiply, and the arithmetic would
    # fail; without the filler, I'd also have no examples for
    # predicting the first 32 characters of my log
    padded = [ID["\n"]] * size + ids
    # makes an empty list; each turn of the loop adds one pair with
    # `append`, and the function returns the full list
    examples = []
    # gives 0, 1, 2, and so forth, one number per ID,
    # so there's one example per character
    for i in range(len(ids)):
        # a slice: the items from position `i`
        # up to, but not including, `i + size`
        window = padded[i : i + size]
        # the very next item, the answer to predict
        target = padded[i + size]
        # a tuple, a small fixed group of values
        # kept together
        examples.append((window, target))
    return examples