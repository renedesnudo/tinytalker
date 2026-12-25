# runs characters.py once from top to bottom, then makes
# these names usable in this file
from characters import CHARS, ID, clean, encode, decode

# checks that CHARS contains 96 characters
# (32 to 126 inclusive, which is 95 characters, plus `\n`)
assert len(CHARS) == 96

# checks that position zero in CHARS is `\n`
assert CHARS[0] == "\n"

# checks that position 73 in CHARS is `h`
assert CHARS[73] == "h"

# checks that `"h"` returns `73`.
assert ID["h"] == 73

# checks that `ID` contains 96 entries (each entry paired 
# with its ID) to catch duplicates (since a dictionary can't
# hold the same key twice)
assert len(ID) == 96

# this loop tests all 96 characters: it converts
# each to its ID, converts that back, and checks
# that I get the same character
for c in CHARS:
    assert CHARS[ID[c]] == c

# checks that ordinary text comes through unchanged
assert clean("hello there") == "hello there"

# checks that `é` is converted to `e`
assert clean("caf\u00e9") == "cafe"

# checks that left and right curly double quotes and
# right curly single quotes are converted to straight quotes
assert clean("\u201cdon\u2019t\u201d") == '"don\'t"'

# checks that an emoji is removed
assert clean("yes \U0001f600") == "yes "

# checks that single left and right curly quotes are
# converted to single straight quotes 
assert clean("\u2018hi\u2019") == "'hi'"

# checks that en dashes are converted to hyphens
assert clean("x\u2013y") == "x-y"

# checks that em dashes are converted to hyphens
assert clean("yes\u2014no") == "yes-no"

# checks that tab is converted to space
assert clean("a\tb") == "a b"

# checks that newline survives cleaning
assert clean("a\nb") == "a\nb"

# checks that empty text stays empty
assert clean("") == ""

# checks the character IDs
assert encode("hello") == [73, 70, 77, 77, 80]

# checks the encode-decode run;
# operations run from the inside out: encode, then decode
assert decode(encode("hello there")) == "hello there"

# checks that the encode cleaning works
# in the encode-decode run
assert decode(encode("caf\u00e9")) == "cafe"

# prints only if the preceding assertions are true
print("characters: ok")

