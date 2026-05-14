import os
import pickle
import random
import argparse
import numpy as np
import tensorflow as tf
from music21 import instrument, note, chord, stream


DATA_FILE  = "models/notes.pkl"
MODEL_PATH = "models/music_lstm.keras"
OUTPUT_DIR = "output"


def sample_with_temperature(probabilities, temperature=1.0):
    """
    Sample an index from a probability array with temperature scaling.
    temperature < 1 → more conservative (repetitive)
    temperature > 1 → more creative (unpredictable)
    """
    probabilities = np.array(probabilities, dtype=np.float64)
    probabilities = np.log(probabilities + 1e-8) / temperature
    probabilities = np.exp(probabilities)
    probabilities /= probabilities.sum()
    return np.random.choice(len(probabilities), p=probabilities)


def generate_notes(model, seed_sequence, int_to_note, vocab_size,
                   num_notes=200, temperature=1.0):
    """Generate a list of note/chord strings from a seed sequence."""
    generated = []
    current_seq = list(seed_sequence)

    for _ in range(num_notes):
        x = np.array([current_seq])           # shape: (1, seq_len)
        prediction = model.predict(x, verbose=0)[0]
        next_index = sample_with_temperature(prediction, temperature)
        next_note  = int_to_note[next_index]
        generated.append(next_note)
        current_seq.append(next_index)
        current_seq.pop(0)                    # slide window forward

    return generated


def notes_to_midi(generated_notes, output_path, tempo_bpm=120):
    """
    Convert a list of note/chord strings back into a MIDI file.
    Each element is either:
      - a pitch string like "C4" or "E5"  → single Note
      - dot-separated integers like "0.4.7" → Chord
    """
    offset = 0
    output_notes = []
    step = 60 / tempo_bpm  # quarter-note duration in seconds

    for element in generated_notes:
        if "." in element:
            # Chord: dot-separated note indices (normal order)
            pitches = [int(p) for p in element.split(".")]
            notes_in_chord = [note.Note(p) for p in pitches]
            new_chord = chord.Chord(notes_in_chord)
            new_chord.offset = offset
            new_chord.storedInstrument = instrument.Piano()
            output_notes.append(new_chord)
        else:
            # Single note
            new_note = note.Note(element)
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)

        offset += step

    midi_stream = stream.Stream(output_notes)
    midi_stream.write("midi", fp=output_path)


def generate(num_notes=200, temperature=1.0):
    """Main generation pipeline."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load data
    if not os.path.exists(DATA_FILE):
        print(f"[Error] '{DATA_FILE}' not found. Run 1_preprocess.py first.")
        return
    with open(DATA_FILE, "rb") as f:
        data = pickle.load(f)

    inputs          = data["inputs"]
    int_to_note     = data["int_to_note"]
    vocab_size      = data["vocab_size"]
    sequence_length = data["sequence_length"]

    # Load model
    if not os.path.exists(MODEL_PATH):
        print(f"[Error] '{MODEL_PATH}' not found. Run 2_train.py first.")
        return
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded.")

    # Pick a random seed sequence from training data
    seed_idx = random.randint(0, len(inputs) - 1)
    seed_sequence = list(inputs[seed_idx])
    print(f"Seed sequence index : {seed_idx}")
    print(f"Generating {num_notes} notes at temperature={temperature}...")

    # Generate notes
    generated = generate_notes(
        model, seed_sequence, int_to_note, vocab_size,
        num_notes=num_notes, temperature=temperature,
    )

    # Save to MIDI
    output_filename = f"generated_t{temperature:.1f}_{num_notes}notes.mid"
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    notes_to_midi(generated, output_path)

    print(f"\n✅ Generated MIDI saved to '{output_path}'")
    print("Open it with any MIDI player (e.g. VLC, GarageBand, MuseScore).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate music with trained LSTM")
    parser.add_argument("--notes",       type=int,   default=200,
                        help="Number of notes to generate (default: 200)")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature: <1 conservative, >1 creative")
    args = parser.parse_args()
    generate(num_notes=args.notes, temperature=args.temperature)
# something like this:
stream.write('midi', fp=output_file)