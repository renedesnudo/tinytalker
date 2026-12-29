"""Chat with the model: it trains on each message, then replies."""

import torch
import torch.nn.functional as F

from characters import ID, clean, decode, encode
from examples import WINDOW
from model import Model
from storage import add_message, load_log, load_model, save_model
from train import to_tensors, train

# longest reply allowed, in characters
MAX_REPLY = 120

def reply(model, text):
    """Return what the model writes after text, stopping at a newline."""
    # filler first, so there are always at least 32 characters
    ids = [ID["\n"]] * WINDOW + encode(text)
    answer = []
    for _ in range(MAX_REPLY):
        # the most recent 32 characters, as a batch of one window
        window = torch.tensor([ids[-WINDOW:]])
        # not training, so don't record the arithmetic
        with torch.no_grad():
            scores = model(window)
        probabilities = torch.softmax(scores[0], dim=0)
        # pick one ID by chance, weighted by the probabilities
        pick = torch.multinomial(probabilities, 1).item()
        if pick == ID["\n"]:
            break
        ids.append(pick)
        answer.append(pick)
    return decode(answer)

def surprise(model, log, line):
    """Return the model's average error on a new line it hasn't trained on."""
    new = encode(line)
    # the end of the log gives the new line its context
    windows, targets = to_tensors(encode(log)[-WINDOW:] + new)
    with torch.no_grad():
        scores = model(windows[-len(new):])
    return F.cross_entropy(scores, targets[-len(new):]).item()

def main():
    """Run the chat until /quit."""
    model = Model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    load_model(model, optimizer)
    log = load_log()
    print(f"{len(log)} characters in the log. Type /quit to stop.")

    while True:
        message = clean(input("you> ")).strip()
        if message == "/quit":
            break
        if not message:
            continue
        line = message + "\n"
        # measure first, then save, train and reply
        error = surprise(model, log, line)
        add_message(message)
        log += line
        train(model, optimizer, encode(log))
        save_model(model, optimizer)
        print("bot>", reply(model, log))
        print(f"     [surprise {error:.2f} | {len(log)} characters]")

# start the chat only when this file is run, not when a test imports it
if __name__ == "__main__":
    main()