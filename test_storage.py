import tempfile
from pathlib import Path

import torch

from characters import encode
from model import Model
from storage import add_message, load_log, load_model, save_model
from train import to_tensors, train_step

# uses a temporary folder, so the test never touches my real log
with tempfile.TemporaryDirectory() as name:
    folder = Path(name) / "data"
    # no log yet: empty text, and no error
    assert load_log(folder) == ""
    # messages are added in order, one per line
    add_message("hello there", folder)
    add_message("how are you?", folder)
    assert load_log(folder) == "hello there\nhow are you?\n"

# a fresh model with random weights, and an optimizer to go with it
def new_model():
    model = Model()
    return model, torch.optim.AdamW(model.parameters(), lr=0.001)

windows, targets = to_tensors(encode("hello"))

with tempfile.TemporaryDirectory() as name:
    folder = Path(name) / "data"
    old, old_optimizer = new_model()
    new, new_optimizer = new_model()
    # nothing saved yet
    assert load_model(new, new_optimizer, folder) is False

    # two separate models give different scores
    train_step(old, old_optimizer, windows, targets)
    assert not torch.equal(old(windows), new(windows))

    # after saving one and loading it into the other, they match exactly
    save_model(old, old_optimizer, folder)
    assert load_model(new, new_optimizer, folder) is True
    assert torch.equal(old(windows), new(windows))
    
    # they still match after another nudge, so the optimizer was restored too
    train_step(old, old_optimizer, windows, targets)
    train_step(new, new_optimizer, windows, targets)
    assert torch.equal(old(windows), new(windows))

print("storage: ok")