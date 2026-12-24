import re

import numpy as np


def split_words(text):
    text = text.lower()
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^a-zåäöé0-9]+", " ", text)
    return text.split()


def words_to_ids(words, word_index, num_words):
    oov_id = word_index["<OOV>"]
    ids = []
    unknown = []

    for word in words:
        word_id = word_index.get(word)
        # words outside the top num_words were never seen in training
        if word_id is None or word_id >= num_words:
            ids.append(oov_id)
            unknown.append(word)
        else:
            ids.append(word_id)

    return ids, unknown


def top_predictions(probs, id_to_word, n=5, prefix=""):
    results = []

    for word_id in np.argsort(probs)[::-1]:
        word = id_to_word.get(int(word_id))
        if word is None or word == "<OOV>" or not word.startswith(prefix):
            continue

        results.append({"word": word, "prob": float(probs[word_id]) * 100})
        if len(results) == n:
            break

    return results
