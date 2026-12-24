import pickle

import numpy as np
from tensorflow.keras import Input, Sequential
from tensorflow.keras.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import LSTM, Dense, Dropout, Embedding
from tensorflow.keras.metrics import SparseTopKCategoricalAccuracy

data = np.load("data.npz")
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

vocab = tokenizer.num_words
print(f"Training on {len(data['X_train']):,} sequences")

model = Sequential([
    Input(shape=(5,)),
    Embedding(vocab, 128),
    LSTM(256),
    Dropout(0.3),
    Dense(vocab, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy", SparseTopKCategoricalAccuracy(k=5, name="top5")],
)
model.summary()

callbacks = [
    EarlyStopping(patience=2, restore_best_weights=True),
    ModelCheckpoint("model.keras", save_best_only=True),
    CSVLogger("history.csv"),
]

model.fit(
    data["X_train"], data["y_train"],
    validation_data=(data["X_val"], data["y_val"]),
    batch_size=1024,
    epochs=10,
    callbacks=callbacks,
)
