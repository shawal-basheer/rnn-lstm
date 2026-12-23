# predictor.py - Input and output logic for the demo app
#
# Plain functions only. There is no Flask or TensorFlow in this file,
# so the tests can run without the web server or the trained model.

import numpy as np


def words_to_ids(words, word_index, num_words, oov_token="<OOV>"):
    """
    Turn typed words into token IDs.

    words      : list of strings
    word_index : dict from the tokenizer, word -> ID
    num_words  : the tokenizer's vocabulary cap
    oov_token  : the entry that stands for "unknown word"

    Returns two lists: (ids, unknown_words)
    """
    # Step 2 encoded every unknown word with this ID during training,
    # so the model should see the same ID here.
    oov_id = word_index[oov_token]

    ids = []
    unknown_words = []

    for word in words:
        word_id = word_index.get(word.lower())

        # word_index holds every word in the corpus, also the rare ones.
        # Only IDs below num_words were used in training, so a higher
        # ID counts as unknown too.
        if word_id is None or word_id >= num_words:
            ids.append(oov_id)
            unknown_words.append(word)
        else:
            ids.append(word_id)

    return ids, unknown_words


def top_predictions(probs, id_to_word, top_n=5):
    """
    Pick the most likely next words from the model output.

    probs      : one probability per word ID
    id_to_word : dict, ID -> word
    top_n      : how many predictions to return

    Returns a list of {"word": ..., "prob": ...}, highest first.
    prob is a percentage.
    """
    # argsort gives the IDs from lowest to highest probability,
    # and [::-1] reverses that to highest first.
    ranked_ids = np.argsort(probs)[::-1]

    predictions = []
    for word_id in ranked_ids:
        # ID 0 is reserved for padding, it is never a real word
        if word_id == 0:
            continue

        word = id_to_word.get(int(word_id), "<OOV>")
        prob = float(probs[word_id]) * 100
        predictions.append({"word": word, "prob": prob})

        if len(predictions) == top_n:
            break

    return predictions
