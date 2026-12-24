import json

import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer

VOCAB = 20000
WINDOW = 5

with open("corpus.txt", encoding="utf-8") as f:
    sentences = f.read().splitlines()
print(f"{len(sentences):,} sentences")

tokenizer = Tokenizer(num_words=VOCAB, oov_token="<OOV>")
tokenizer.fit_on_texts(sentences)
oov = tokenizer.word_index["<OOV>"]
print(f"{len(tokenizer.word_index):,} unique words, keeping the top {VOCAB:,}")

X = []
y = []
for seq in tokenizer.texts_to_sequences(sentences):
    for i in range(len(seq) - WINDOW):
        # no point teaching the model to predict "unknown word"
        if seq[i + WINDOW] != oov:
            X.append(seq[i:i + WINDOW])
            y.append(seq[i + WINDOW])

X = np.array(X, dtype=np.int32)
y = np.array(y, dtype=np.int32)
print(f"{len(X):,} sequences")

rng = np.random.default_rng(42)
order = rng.permutation(len(X))
X, y = X[order], y[order]

# 1% each for validation and test is still over 100k sequences
n = len(X) // 100
np.savez(
    "data.npz",
    X_test=X[:n], y_test=y[:n],
    X_val=X[n:2 * n], y_val=y[n:2 * n],
    X_train=X[2 * n:], y_train=y[2 * n:],
)

# only the words the model knows, so the file stays small
word_index = {w: i for w, i in tokenizer.word_index.items() if i < VOCAB}
with open("vocab.json", "w", encoding="utf-8") as f:
    json.dump({"num_words": VOCAB, "word_index": word_index}, f, ensure_ascii=False)

print("Saved data.npz and vocab.json")
