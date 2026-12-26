from characters import decode, encode
from examples import make_examples

pairs = make_examples(encode("hello"), size=4)

# `pairs` is a list, with each item in it being a tuple;
# each tuple holds a list (the window) and a number (the
# target); containers can hold other containers; usually,
# a list is for any number of similar things and a tuple
# is for a fixed group whose positions have different meanings
assert pairs == [
    ([0, 0, 0, 0], 73),
    ([0, 0, 0, 73], 70),
    ([0, 0, 73, 70], 77),
    ([0, 73, 70, 77], 77),
    ([73, 70, 77, 77], 80),
]
# `[0][0]` takes the first pair, then the first thing in it,
# the window; this line checks the default size
assert len(make_examples(encode("hello"))[0][0]) == 32
# empty text gives no examples and no error
assert make_examples([]) == []

for window, target in pairs:
    # `repr` shows text as Python would write it;
    # `decode([target])` needs the brackets because `decode` expects
    # a list, and `target` is a single ID
    print(repr(decode(window)), "->", repr(decode([target])))
print("examples: ok")