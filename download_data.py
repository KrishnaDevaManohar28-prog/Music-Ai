from music21 import corpus
import shutil, os

os.makedirs("data", exist_ok=True)

composers = ['bach', 'mozart', 'beethoven']

total = 0
for composer in composers:
    pieces = corpus.getComposer(composer)
    for path in pieces:
        filename = f"{composer}_{os.path.basename(str(path))}"
        shutil.copy(str(path), f"data/{filename}")
        total += 1
    print(f"  {composer}: {len(pieces)} files copied")

print(f"\nTotal files in data/: {total}")
print("Next step: run  python 1_preprocess.py")