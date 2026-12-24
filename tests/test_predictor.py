import pytest

from predictor import split_words, top_predictions, words_to_ids

WORD_INDEX = {"<OOV>": 1, "jag": 2, "tycker": 3, "om": 4, "te": 5, "och": 6, "kaffe": 7}
ID_TO_WORD = {i: w for w, i in WORD_INDEX.items()}
NUM_WORDS = 7  # so "kaffe" (id 7) counts as a rare word


def test_split_words():
    assert split_words("Jag heter Ali. Hon, (från) Umeå!") == [
        "jag", "heter", "ali", "hon", "från", "umeå"
    ]


def test_split_words_removes_links():
    assert split_words("läs mer på https://dn.se/nyheter idag") == ["läs", "mer", "på", "idag"]


def test_known_words():
    ids, unknown = words_to_ids(["jag", "tycker", "om", "te", "och"], WORD_INDEX, NUM_WORDS)
    assert ids == [2, 3, 4, 5, 6]
    assert unknown == []


def test_unknown_word():
    ids, unknown = words_to_ids(["jag", "blorp", "te"], WORD_INDEX, NUM_WORDS)
    assert ids == [2, 1, 5]
    assert unknown == ["blorp"]


def test_rare_word_is_unknown():
    ids, unknown = words_to_ids(["och", "kaffe"], WORD_INDEX, NUM_WORDS)
    assert ids == [6, 1]
    assert unknown == ["kaffe"]


def test_top_predictions_order():
    probs = [0.0, 0.05, 0.30, 0.10, 0.25, 0.20, 0.08, 0.02]
    words = [p["word"] for p in top_predictions(probs, ID_TO_WORD)]
    assert words == ["jag", "om", "te", "tycker", "och"]


def test_skips_padding_and_oov():
    probs = [0.5, 0.3, 0.06, 0.05, 0.04, 0.03, 0.015, 0.005]
    words = [p["word"] for p in top_predictions(probs, ID_TO_WORD)]
    assert words == ["jag", "tycker", "om", "te", "och"]


def test_prefix_filters_words():
    probs = [0.0, 0.05, 0.30, 0.10, 0.25, 0.20, 0.08, 0.02]
    words = [p["word"] for p in top_predictions(probs, ID_TO_WORD, prefix="t")]
    assert words == ["te", "tycker"]


def test_prob_is_percent():
    result = top_predictions([0.0, 0.0, 0.25, 0.75], ID_TO_WORD, n=1)
    assert result[0]["word"] == "tycker"
    assert result[0]["prob"] == pytest.approx(75.0)
