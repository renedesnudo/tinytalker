"""Turns text into character IDs and back."""

import unicodedata

# `chr(n)` gives the character for a standard code number.
# `range(32, 127)` counts from 32 (space) to 126 (~).
# It stops **before** 127, which gives 95 numbers 
# (plus `\n` at the front makes 96).
# All capitals is a convention meaning "this never changes."
# Python doesn't enforce it
CHARS = "\n" + "".join(chr(n) for n in range(32, 127))

# `{ ... : ... }` makes a dictionary, which stores pairs.
# The part before the colon is the *key* (what I look up),
# and the part after the colon is the *value* (what I get back).
# `enumerate(CHARS)` walks through the string and hands you each
# position together with its character.
# `for i, c in` gives those two things temporary names:
# `i` for the position and `c` for the character.
# `c: i` stores them the other way around, with the
# character as the key and its position as the value.
ID = {c: i for i, c in enumerate(CHARS)}

REPLACE = {
    "\u2018": "'",   # left curly single quote
    "\u2019": "'",   # right curly single quote / apostrophe
    "\u201c": '"',   # left curly double quote
    "\u201d": '"',   # right curly double quote
    "\u2013": "-",   # en dash
    "\u2014": "-",   # em dash
    "\t": " ",       # tab 
}

# `text` is the parameter, whereas what I enter
# in the call is the argument
def clean(text):
    """Return text using only the characters in CHARS."""
    # hands each pair, named `old` and `new`
    for old, new in REPLACE.items():
        # stores the result back in `text` (strings can't
        # be changed in place, so `replace` returns a new one)
        text = text.replace(old, new)
    # `normalize` splits `é` into `e` plus a separate accent mark
    # (NFKD is the name of the splitting rule)
    text = unicodedata.normalize("NFKD", text)
    # `if c in ID` keeps only characters that are keys in my
    # dictionary and drops the rest
    return "".join(c for c in text if c in ID)

def encode(text):
    """Turn text into a list of IDs."""
    return [ID[c] for c in clean(text)]

def decode(ids):
    """Turn a list of IDs back into text."""
    return "".join(CHARS[i] for i in ids)