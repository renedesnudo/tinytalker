"""The network: lookup, mixing, and scoring."""
# the whole path for one window: 32 characters → 
# 512 numbers → 256 detector readings → 96 scores
import torch
# `nn` is "neural networks", a part of PyTorch and a
# collection of ready-made blocks to build a model
# (with each block being a grid of weights plus the 
# arithmetic that goes with it)
import torch.nn as nn

from characters import CHARS
from examples import WINDOW

COORDS = 16
UNITS = 256

# `class` is a blueprint that defines a kind of object that holds data together 
# with the functions that use it; for this, it's the grids plus the arithmetic
class Model(nn.Module):
    """Turns windows of character IDs into scores for the next character."""

    # sets up the object that is built using `Model`;
    # in this case, the object is `self`
    def __init__(self):
        # runs PyTorch's own setup first
        super().__init__()
        # 'Embedding' is the lookup grid filled with random numbers;
        # a character's embedding is its row in the grid; "weights" 
        # describes the embeddings as numbers training adjusts and 
        # "coordinates" describes the embeddings as locations; 
        # `self.lookup = ...` attaches the grid to the object 
        self.lookup = nn.Embedding(len(CHARS), COORDS)
        # 256 dtectors, each with 512 weights and 1 offset
        self.mixing = nn.Linear(WINDOW * COORDS, UNITS)
        # 96 scorers, one per character, each with 256 weights and 1 offset
        self.scoring = nn.Linear(UNITS, len(CHARS))

    # the path from input to output
    def forward(self, windows):
        # swap each ID for its row of 16 numbers
        coords = self.lookup(windows)
        # lay each window's 32 rows end to end: 512 numbers
        flat = coords.flatten(1)
        # 256 detector readings, squashed to between -1 and 1
        mixed = torch.tanh(self.mixing(flat))
        # 96 scores, one per possible next character
        return self.scoring(mixed)