"""Adjusts the model's parameters to lower its error."""
# guess, meaure the error, move every number slightly to shrink it, repeat

import torch
import torch.nn.functional as F

from examples import make_examples

# nudges per call to `train`
STEPS = 50
# examples used for each nudge
BATCH = 64

# a tensor is PyTorch's version of a list or grid of numbers,
# stored so arithmetic on it is fast
def to_tensors(ids):
    """Return the windows and targets for ids as two tensors."""
    examples = make_examples(ids)
    # the loops written on one line and within the brackets 
    # is a comprehension; in this case, the two comprehensions
    # mean "go through the pairs and collect each window and target" 
    windows = torch.tensor([window for window, target in examples])
    targets = torch.tensor([target for window, target in examples])
    return windows, targets

def train_step(model, optimizer, windows, targets):
    """Nudge every parameter once; return the error from before the nudge."""
    # predict: 96 scores per window
    scores = model(windows)
    # measure: turn the scores into probabilities, then the average error
    error = F.cross_entropy(scores, targets)
    # clear the slopes left over from the previous nudge
    optimizer.zero_grad()
    # work backward to find every parameter's slope
    error.backward()
    # move every parameter a little in the direction that lowers the error
    optimizer.step()
    # `item()` turns a one-number tensor into an ordinary number
    return error.item()

def train(model, optimizer, ids, steps=STEPS):
    """Nudge the model repeatedly on random samples; return the last error."""
    windows, targets = to_tensors(ids)
    for _ in range(steps):
        # 64 random row numbers; the same ones pick windows and targets
        picks = torch.randint(len(windows), (BATCH,))
        error = train_step(model, optimizer, windows[picks], targets[picks])
    return error