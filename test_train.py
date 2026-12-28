import torch

from characters import encode
from model import Model
from train import to_tensors, train_step, train

windows, targets = to_tensors(encode("hello"))

# five windows with their right answers: h, e, l, l, o;
# the first window is all filler and the fifth ends in "hell"
assert windows.shape == (5, 32)
assert targets.tolist() == [73, 70, 77, 77, 80]
assert windows[0].tolist() == [0] * 32
assert windows[4][-4:].tolist() == [73, 70, 77, 77]

model = Model()
# lr is the learning rate: how big each nudge is
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

# one nudge changes the parameters
before = model.scoring.bias.tolist()
first = train_step(model, optimizer, windows, targets)
assert model.scoring.bias.tolist() != before

# fifty more bring the error far down
for _ in range(50):
    last = train_step(model, optimizer, windows, targets)
print("first error:", first, "last error:", last)
assert last < first / 10

# repeated nudges on a longer text bring the error far down
model = Model()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
ids = encode("the cat sat on the mat\nthe dog sat on the log\n")
early = train(model, optimizer, ids, steps=1)
late = train(model, optimizer, ids, steps=200)
print("early error:", early, "late error:", late)
assert late < early / 10

print("train: ok")