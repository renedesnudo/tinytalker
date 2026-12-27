"""Predicts the next character by counting what followed the last one."""

import math

from characters import CHARS
from examples import make_examples

def count_pairs(ids):
    """Return a grid where counts[a][b] is how often b came right after a."""
    # `counts` is a 96 x 96 grid of zeros (effectively a tally sheet),
    # stored as a list of 96 rows each of 96 counts; the row is the 
    # previous character and the column is the next one;
    # `_` is the usual name for a loop value that's not used (we only
    # need the loop to run 96 times)
    counts = [[0] * len(CHARS) for _ in CHARS]
    for window, target in make_examples(ids, size=1):
        # picks a row, then a column, and tallies one real occurrence
        counts[window[0]][target] += 1
    return counts

def to_probabilities(row):
    """Turn one row of counts into probabilities that add up to 1."""
    # adds up the real tallies and accounts for the extra 1 given to
    # each cell, so the results still add up to 1
    total = sum(row) + len(row)
    # each cell's share, after adding a pretend 1 so that
    # nothing is ever rated impossible
    return [(count + 1) / total for count in row]

def average_error(counts, ids):
    """Return the average error when counts predict each ID in ids."""
    errors = []
    for window, target in make_examples(ids, size=1):
        # picks the previous character's row and turns it into probabilities
        probabilities = to_probabilities(counts[window[0]])
        # the probability given to the right answer and turns it into
        # and error: the bigger the probability, the smaller the error
        errors.append(-math.log(probabilities[target]))
    return sum(errors) / len(errors)