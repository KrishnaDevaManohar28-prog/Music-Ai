import os
import pickle
import numpy as np
from music21 import converter, instrument, note, chord, stream
from tqdm import tqdm


DATA_DIR = "data"
OUTPUT_FILE = "models/notes.pkl"
SEQUENCE_LENGTH = 100


def get_notes_from_midi(filepath):
    """
    Parse a single MIDI file and return a list of note/chord strings.
    Notes become their pitch string (e.g. "C4", "E5").
    Chords become dot-separated pitch strings (e.g. "C4.E4.G4").
    """
    notes = []
    try:
        midi = converter.parse(filepath)
        # Try to separate by instrument parts
        parts = instrument.partitionByInstrument(midi)
        if parts:
            elements = parts.parts[0].recurse()
        else:
            elements = midi.flat.notes

        for element in elements:
            if isinstance(element, note.Note):
                notes.append(str(element.pitch))
            elif isinstance(element, chord.Chord):
                # Store chord as sorted pitches joined by dots
                chord_str = ".".join(str(n) for n in sorted(element.normalOrder))
                notes.append(chord_str)
    except Exception as e:
        print(f"  [Warning] Could not parse {filepath}: {e}")
    return notes


def preprocess():
    """Main preprocessing pipeline."""
    os.makedirs("models", exist_ok=True)

    # Collect all MIDI files
    midi_files = [
        os.path.join(DATA_DIR, f)
        for f in os.listdir(DATA_DIR)
        if f.lower().endswith((".mid", ".midi", ".xml", ".mxl", ".krn"))
    ]

    if not midi_files:
        print(f"[Error] No MIDI files found in '{DATA_DIR}/'.")
        print("Please add .mid or .midi files and run again.")
        return

    print(f"Found {len(midi_files)} MIDI file(s). Parsing...")

    all_notes = []
    for filepath in tqdm(midi_files, desc="Parsing MIDI"):
        notes = get_notes_from_midi(filepath)
        all_notes.extend(notes)
        print(f"  {os.path.basename(filepath)}: {len(notes)} notes")

    if not all_notes:
        print("[Error] No notes extracted. Check your MIDI files.")
        return

    # Build vocabulary
    unique_notes = sorted(set(all_notes))
    vocab_size = len(unique_notes)
    print(f"\nTotal notes extracted : {len(all_notes)}")
    print(f"Unique notes/chords   : {vocab_size}")

    # Map notes to integers
    note_to_int = {n: i for i, n in enumerate(unique_notes)}
    int_to_note = {i: n for n, i in note_to_int.items()}

    # Build input/output sequences
    inputs, outputs = [], []
    int_notes = [note_to_int[n] for n in all_notes]

    for i in range(len(int_notes) - SEQUENCE_LENGTH):
        inputs.append(int_notes[i: i + SEQUENCE_LENGTH])
        outputs.append(int_notes[i + SEQUENCE_LENGTH])

    inputs = np.array(inputs)
    outputs = np.array(outputs)
    print(f"Training sequences    : {len(inputs)}")

    # Save everything
    data = {
        "inputs": inputs,
        "outputs": outputs,
        "note_to_int": note_to_int,
        "int_to_note": int_to_note,
        "vocab_size": vocab_size,
        "sequence_length": SEQUENCE_LENGTH,
    }
    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(data, f)

    print(f"\n✅ Preprocessing complete! Data saved to '{OUTPUT_FILE}'")
    print("Next step: run  python 2_train.py")


if __name__ == "__main__":
    preprocess()
