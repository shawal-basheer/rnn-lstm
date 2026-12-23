# test_predictor.py - Tests for predictor.py
# Run from the project folder with: python -m pytest tests
#
# These use a small fake vocabulary, so tokenizer.pkl and the
# trained model are not needed.

import pytest

from predictor import top_predictions, words_to_ids

# Same layout as the real tokenizer: <OOV> is ID 1, and there is no ID 0
WORD_INDEX = {
    "<OOV>": 1,
    "jag": 2,
    "tycker": 3,
    "om": 4,
    "te": 5,
    "och": 6,
    "mastodont": 7,
}
ID_TO_WORD = {word_id: word for word, word_id in WORD_INDEX.items()}

# With a cap of 7, the IDs 1 to 6 are allowed. "mastodont" (ID 7) is in
# the dictionary but over the cap, like a rare word in the real corpus.
NUM_WORDS = 7


def test_known_words_become_their_ids():
    words = ["jag", "tycker", "om", "te", "och"]
    ids, unknown = words_to_ids(words, WORD_INDEX, NUM_WORDS)
    assert ids == [2, 3, 4, 5, 6]
    assert unknown == []


def test_uppercase_words_are_found():
    ids, unknown = words_to_ids(["JAG", "Tycker"], WORD_INDEX, NUM_WORDS)
    assert ids == [2, 3]
    assert unknown == []


def test_unknown_word_gets_oov_id_and_is_reported():
    ids, unknown = words_to_ids(["jag", "Blorp", "te"], WORD_INDEX, NUM_WORDS)
    assert ids == [2, 1, 5]
    assert unknown == ["Blorp"]


def test_word_over_the_vocabulary_cap_is_unknown():
    ids, unknown = words_to_ids(["och", "mastodont"], WORD_INDEX, NUM_WORDS)
    assert ids == [6, 1]
    assert unknown == ["mastodont"]


def test_top_5_are_sorted_highest_first():
    # Position in the list = word ID
    probs = [0.0, 0.05, 0.30, 0.10, 0.25, 0.20, 0.08, 0.02]
    result = top_predictions(probs, ID_TO_WORD)
    assert [p["word"] for p in result] == ["jag", "om", "te", "tycker", "och"]


def test_id_0_is_skipped_even_when_it_is_highest():
    probs = [0.90, 0.01, 0.04, 0.02, 0.01, 0.01, 0.005, 0.005]
    result = top_predictions(probs, ID_TO_WORD)
    assert len(result) == 5
    assert result[0]["word"] == "jag"
    assert 90 not in [round(p["prob"]) for p in result]


def test_probability_is_a_percentage():
    probs = [0.0, 0.0, 0.25, 0.75]
    result = top_predictions(probs, ID_TO_WORD, top_n=1)
    assert result[0]["word"] == "tycker"
    assert result[0]["prob"] == pytest.approx(75.0)
