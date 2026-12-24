# Swedish next-word prediction with an LSTM

An LSTM that reads five Swedish words and guesses the next one. It is trained on sentences from Swedish news sites, and there is a small web app where the suggestions update as you type.

## Files

| File | What it does |
| --- | --- |
| `clean.py` | Reads the corpus, cleans each sentence and writes `corpus.txt` |
| `prepare.py` | Builds the vocabulary (`vocab.json`) and the 5 word to 1 word training examples |
| `train.py` | Builds and trains the model |
| `evaluate.py` | Accuracy on the test set and a few example predictions |
| `app.py` | Flask web app with live predictions |
| `predictor.py` | Shared helpers for splitting text, word IDs and top predictions |
| `tests/` | Tests for `predictor.py` |

## Data

Web News 2013 (Webbnyheter 2013) from Språkbanken: about 1.3 million sentences and 22.6 million tokens from Swedish newspaper websites. The sentences are shuffled, so each sentence is used on its own.

Download `webbnyheter2013.xml.bz2` (652 MB) from https://sprakbanken.se/en/resources/webbnyheter2013 and put it in the project folder.

Språkbanken (2024). Web News 2013 (updated: 2024-01-05). [Data set]. Enriched and distributed by Språkbanken. https://doi.org/10.23695/hq4f-1386. Licensed under CC BY 4.0.

## How it works

Each sentence is lowercased and everything except letters and digits is removed. A window of six words slides over it, the first five are the input and the sixth is the target.

```
polisen söker efter en man som

X = [polisen, söker, efter, en, man]   y = som
```

The vocabulary is the 20,000 most common words. Rarer words become `<OOV>`, and examples where the target is `<OOV>` are skipped because predicting "some unknown word" is not useful.

The model is an embedding layer (128), one LSTM layer (256 units), dropout and a softmax over the vocabulary. Targets are kept as integer IDs and the loss is `sparse_categorical_crossentropy`, so there is no need for huge one-hot vectors. 98% of the examples are used for training, 1% for validation and 1% for testing.

## Results

Trained for 10 epochs on about 10.5 million five-word windows from 1.1 million sentences, on a laptop CPU (about an hour per epoch).

On the 105,490 held-out test windows:

| Metric | Value |
| --- | --- |
| Loss | 4.911 |
| Top-1 accuracy | 20.2% |
| Top-5 accuracy | 39.2% |

Some examples from evaluate.py:

| Text | Top 5 next words |
| --- | --- |
| polisen söker efter en man | som, i, och, med, på |
| regeringen har beslutat att | inte, ta, få, lägga, inleda |
| enligt en ny undersökning från | som, den, och, en, är |

Validation accuracy was still going up slightly at the last epoch, so more epochs or a bigger model would probably help a bit.

## Trying the demo

You don't need to train anything to try it. The trained model is attached to the v1.0 release. This was tested with Python 3.12.

```
git clone https://github.com/shawal-basheer/rnn-lstm.git
cd rnn-lstm
pip install -r requirements.txt
```

Download `model.keras` and `vocab.json` from https://github.com/shawal-basheer/rnn-lstm/releases/tag/v1.0 and put them in the `rnn-lstm` folder. Then run

```
python app.py
```

and open http://localhost:5000. Suggestions update as you type, and while you are in the middle of a word they only show words starting with those letters. Click a suggestion or press Enter to add the top one. If there are fewer than five words, the missing ones at the start are filled with padding (ID 0).

## Training it yourself

Download the data as described above, then

```
python clean.py
python prepare.py
python train.py
python evaluate.py
```

`prepare.py` writes `vocab.json` and `train.py` writes `model.keras`, so the app uses your own model after that. Training took about 10 hours on a laptop CPU.

Run the tests with `python -m pytest tests`.
