import json
import os

import numpy as np
from flask import Flask, jsonify, render_template, request

from predictor import split_words, top_predictions, words_to_ids

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from tensorflow.keras.models import load_model  # noqa: E402

model = load_model("model.keras")
with open("vocab.json", encoding="utf-8") as f:
    vocab = json.load(f)
word_index = vocab["word_index"]
num_words = vocab["num_words"]
id_to_word = {i: w for w, i in word_index.items()}

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("text"), str):
        return jsonify({"error": 'Send JSON like {"text": "..."}'}), 400

    text = data["text"]
    words = split_words(text)

    # if the text doesn't end with a space the last word is still being typed
    prefix = ""
    if words and text[-1:].isalnum():
        prefix = words.pop()

    if not words and not prefix:
        return jsonify({"words": [], "prefix": "", "unknown": [], "predictions": []})

    words = words[-5:]
    ids, unknown = words_to_ids(words, word_index, num_words)
    # fewer than 5 words: fill the start with padding
    ids = [0] * (5 - len(ids)) + ids
    probs = model.predict(np.array([ids]), verbose=0)[0]

    return jsonify({
        "words": words,
        "prefix": prefix,
        "unknown": unknown,
        "predictions": top_predictions(probs, id_to_word, prefix=prefix),
    })


if __name__ == "__main__":
    print("Open http://localhost:5000")
    app.run(port=5000)
