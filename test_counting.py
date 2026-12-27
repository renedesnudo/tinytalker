import math

from characters import ID, encode
from counting import count_pairs, to_probabilities, average_error

counts = count_pairs(encode("hello there"))

# checks the number of times a given character
# appears immediately after its paired character
assert counts[ID["h"]][ID["e"]] == 2
assert counts[ID["e"]][ID["l"]] == 1
assert counts[ID["e"]][ID["r"]] == 1
assert counts[ID["e"]][ID["h"]] == 0
assert counts[ID["\n"]][ID["h"]] == 1
# checks the sum of all tallies in the grid
assert sum(sum(row) for row in counts) == 11

# checks the adjusted probabilities for a synthetic row
assert to_probabilities([3, 1, 0]) == [4 / 7, 2 / 7, 1 / 7]
assert to_probabilities([0, 0, 0, 0]) == [0.25, 0.25, 0.25, 0.25]

# checks the adjusted probabilities for "e" and "z"
# coming after "h"
after_h = to_probabilities(counts[ID["h"]])
assert after_h[ID["e"]] == 3 / 98
assert after_h[ID["z"]] == 1 / 98
# checks that the total is very close to 1
assert abs(sum(after_h) - 1) < 0.000001

# with no tallies, every character is equally likely, so the
# error is that of blind guessing: `math.log(96)`, about 4.56 
nothing = count_pairs([])
assert abs(average_error(nothing, encode("hello")) - math.log(96)) < 0.000001

# worked out by hand: "h" after newline is 2/97, "e" after "h" is 3/98;
# `expected` is the average of their two errors
expected = (-math.log(2 / 97) - math.log(3 / 98)) / 2
assert abs(average_error(counts, encode("he")) - expected) < 0.000001

print("counting: ok")