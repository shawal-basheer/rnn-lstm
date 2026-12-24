import json

import numpy as np
from tensorflow.keras.models import load_model

from predictor import split_words, top_predictions, words_to_ids

model = load_model("model.keras")
data = np.load("data.npz")
with open("vocab.json", encoding="utf-8") as f:
    vocab = json.load(f)
word_index = vocab["word_index"]
num_words = vocab["num_words"]

id_to_word = {i: w for w, i in word_index.items()}

loss, accuracy, top5 = model.evaluate(data["X_test"], data["y_test"], batch_size=1024, verbose=0)
print(f"Test sequences: {len(data['X_test']):,}")
print(f"Loss:           {loss:.3f}")
print(f"Top-1 accuracy: {accuracy * 100:.1f}%")
print(f"Top-5 accuracy: {top5 * 100:.1f}%")

examples = [
    "polisen söker efter en man",
    "det är en stor fråga för",
    "regeringen har beslutat att",
    "priset på bostäder i stockholm",
    "enligt en ny undersökning från",
]

for text in examples:
    words = split_words(text)[-5:]
    ids, unknown = words_to_ids(words, word_index, num_words)
    probs = model.predict(np.array([ids]), verbose=0)[0]
    guesses = ", ".join(p["word"] for p in top_predictions(probs, id_to_word))
    print(f"\n{' '.join(words)} ...")
    print(f"  {guesses}")
