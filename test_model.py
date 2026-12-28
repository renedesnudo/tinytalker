import torch

from characters import encode
from examples import make_examples
from model import Model

model = Model()
examples = make_examples(encode("hello"))
# turns a Python list into a tensor, PyTorch's grid of numbers stored side by side
windows = torch.tensor([window for window, target in examples])
output = model(windows)

# the lookup grid and the input have the expected size
assert model.lookup.weight.shape == (96, 16)
assert windows.shape == (5, 32)

# lookup: the last 16 numbers of the fifth window are the row for "l"
flat = model.lookup(windows).flatten(1)
assert flat.shape == (5, 512)
assert torch.equal(flat[4][-16:], model.lookup.weight[77])

# mixing: sizes are right, and every reading is between -1 and 1
assert model.mixing.weight.shape == (256, 512)
assert model.mixing.bias.shape == (256,)
mixed = torch.tanh(model.mixing(flat))
assert mixed.shape == (5, 256)
assert mixed.abs().max() <= 1

# redoes one detector by hand and compares it with the model's answer
total = (flat[4] * model.mixing.weight[0]).sum() + model.mixing.bias[0]
assert torch.allclose(mixed[4][0], torch.tanh(total), atol=0.00001)

# scoring: 96 scores per window, and `forward` runs the stages in order
assert output.shape == (5, 96)
assert torch.equal(output, model.scoring(mixed))

# the total number of adjustable numbers in the model
assert sum(p.numel() for p in model.parameters()) == 157536

# softmax turns scores into probabilities; each window's add up to 1
probabilities = torch.softmax(output, dim=1)
assert torch.allclose(probabilities.sum(dim=1), torch.ones(5))

print("model: ok")