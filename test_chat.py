import torch

from characters import encode
from chat import MAX_REPLY, reply, surprise
from model import Model
from train import train

# untrained: gibberish, but within the length limit and on one line
model = Model()
gibberish = reply(model, "knock knock\n")
print("untrained:", gibberish)
assert len(gibberish) <= MAX_REPLY
assert "\n" not in gibberish

# trained on one exchange: it gives back the second line
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
train(model, optimizer, encode("knock knock\nwho is there?\n"), steps=1500)
answer = reply(model, "knock knock\n")
print("trained:", answer)
assert answer == "who is there?"

# low error on a line it has memorized, higher on one it hasn't seen
assert surprise(model, "knock knock\n", "who is there?\n") < 0.1
assert surprise(model, "knock knock\n", "purple zebra\n") > 1

print("chat: ok")