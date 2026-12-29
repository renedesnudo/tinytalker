"""Saves and loads the message log and the trained model."""
import csv
from pathlib import Path

import torch

# the folder this script is in; with paths, `/` means
# 'create a path as "<NAME>" inside the parent'
DATA = Path(__file__).parent / "data"

def add_message(message, folder=DATA):
    """Add one message to the end of the log."""
    # makes the folder if needed; no error if it already exists
    folder.mkdir(exist_ok=True)
    # `a` means append, adding messages to the end of the log;
    # `with` runs a cleanup step and closes the file when its indented block ends
    with open(folder / "log.txt", "a", encoding="utf-8") as file:
        file.write(message + "\n")

def load_log(folder=DATA):
    """Return the whole log as text, or empty text if there isn't one."""
    path = folder / "log.txt"
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")

def save_model(model, optimizer, folder=DATA):
    """Save the model's parameters and the optimizer's notes."""
    folder.mkdir(exist_ok=True)
    # `state_dict()` gives every grid by name; the optimizer's notes
    # are saved too, so training resumes exactly where it stopped; 
    # the optimizer's notes are the running averages that AdamW keeps for each
    # of the 157,536 paremeters, plus a count of nudges so far
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
    torch.save(state, folder / "weights.pt")

def load_model(model, optimizer, folder=DATA):
    """Fill model and optimizer from the saved file; return False if none."""
    path = folder / "weights.pt"
    if not path.exists():
        return False
    # security: accept only plain data, never code hidden in the file
    state = torch.load(path, weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    return True

def load_passage(folder=DATA):
    """Return the test passage, or empty text if there isn't one."""
    path = folder / "test_passage.txt"
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")

def add_journal_row(row, folder=DATA):
    """Add one row to the journal; a new file gets column names first."""
    folder.mkdir(exist_ok=True)
    path = folder / "journal.csv"
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as file:
        # 'row' is a dictionary: column name -> value
        writer = csv.DictWriter(file, fieldnames=row.keys())
        if is_new:
            writer.writeheader()
        writer.writerow(row)