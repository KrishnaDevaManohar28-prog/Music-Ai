import os
import pickle
import numpy as np


def load_data(data_file="models/notes.pkl"):
    """Load preprocessed note data from disk."""
    if not os.path.exists(data_file):
        raise FileNotFoundError(
            f"'{data_file}' not found. Please run 1_preprocess.py first."
        )
    with open(data_file, "rb") as f:
        return pickle.load(f)


def list_midi_files(data_dir="data"):
    """Return all MIDI file paths in a directory."""
    if not os.path.isdir(data_dir):
        return []
    return [
        os.path.join(data_dir, f)
        for f in sorted(os.listdir(data_dir))
        if f.lower().endswith((".mid", ".midi"))
    ]


def print_dataset_stats(data):
    """Print a summary of the preprocessed dataset."""
    print("=" * 40)
    print("Dataset Statistics")
    print("=" * 40)
    print(f"  Vocabulary size    : {data['vocab_size']}")
    print(f"  Sequence length    : {data['sequence_length']}")
    print(f"  Training sequences : {len(data['inputs'])}")
    top_notes = sorted(
        data["note_to_int"].keys(),
        key=lambda n: list(data["inputs"].flatten()).count(data["note_to_int"][n]),
        reverse=True,
    )[:10]
    print(f"  Top 10 notes/chords: {top_notes}")
    print("=" * 40)
