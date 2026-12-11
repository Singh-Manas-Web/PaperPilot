"""
Recurrent paper-category classifiers (Days 5-7 of the roadmap).

word IDs -> Embedding(vocab, 64, mask_zero) -> SimpleRNN / LSTM / GRU (64)
            or Bidirectional(LSTM(64)) -> Dropout(0.3) -> Dense(4, softmax)

Commands (run from the project folder):
    python -m classic_nlp.rnn train                          # SimpleRNN, up to 200 words
    python -m classic_nlp.rnn train --maxlen 50              # SimpleRNN, first 50 words
    python -m classic_nlp.rnn train --cell lstm              # LSTM, up to 200 words
    python -m classic_nlp.rnn train --cell gru               # GRU, up to 200 words
    python -m classic_nlp.rnn train --cell bilstm            # BiLSTM, up to 200 words
    python -m classic_nlp.rnn predict --cell lstm "We propose a lattice-based scheme..."
"""
import argparse
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # hide TensorFlow's info messages

from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from classic_nlp import results
from classic_nlp.dataset import LABELS, load_splits
from classic_nlp.evaluate import report
from classic_nlp.sequences import MAXLEN, build_vocab, encode, load_vocab, save_vocab

ROOT = Path(__file__).resolve().parents[1]
VOCAB_FILE = ROOT / "models" / "rnn_vocab.json"
CELLS = ["simple", "lstm", "gru", "bilstm"]
NAMES = {"simple": "Embedding + SimpleRNN (64 units)",
         "lstm": "Embedding + LSTM (64 units)",
         "gru": "Embedding + GRU (64 units)",
         "bilstm": "Embedding + BiLSTM (2 x 64 units)"}
DAY = {"simple": 5, "lstm": 6, "gru": 6, "bilstm": 7}     # roadmap day, for results.md


def model_file(cell):
    """models/rnn.keras for the SimpleRNN (as on Day 5), models/rnn_<cell>.keras otherwise."""
    return ROOT / "models" / ("rnn.keras" if cell == "simple" else f"rnn_{cell}.keras")


def build_model(vocab_size, embed_dim=64, units=64, dropout=0.3, n_classes=len(LABELS),
                learning_rate=1e-3, maxlen=MAXLEN, cell="simple"):
    """Embedding learned from scratch, read word by word by the chosen recurrent layer."""
    import keras
    from keras import layers

    recurrent = {"simple": layers.SimpleRNN, "lstm": layers.LSTM, "gru": layers.GRU,
                 "bilstm": layers.LSTM}[cell]
    reader = recurrent(units)                                      # tanh inside (default)
    if cell == "bilstm":
        # a second LSTM reads right -> left; outputs [forward ; backward] = 2 * units numbers
        reader = layers.Bidirectional(reader)
    model = keras.Sequential([
        keras.Input(shape=(maxlen,), dtype="int32"),
        layers.Embedding(vocab_size, embed_dim, mask_zero=True),   # ID 0 = padding, skipped
        reader,
        layers.Dropout(dropout),
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def train(epochs=30, batch_size=32, patience=3, seed=42, maxlen=MAXLEN, cell="simple"):
    import keras
    from keras.callbacks import EarlyStopping

    keras.utils.set_random_seed(seed)
    train_df, test_df = load_splits()                   # the SAME split as Days 3-5
    # the same stratified validation carve-out as the ANN (Day 4)
    fit_df, val_df = train_test_split(train_df, test_size=0.15, stratify=train_df["label"],
                                      random_state=seed)
    print(f"Fit: {len(fit_df)}   Validation: {len(val_df)}   Test: {len(test_df)} papers")

    vocab = build_vocab(fit_df["clean_text"])           # vocabulary from fit papers only
    X_fit = encode(fit_df["clean_text"], vocab, maxlen)
    X_val = encode(val_df["clean_text"], vocab, maxlen)
    X_test = encode(test_df["clean_text"], vocab, maxlen)
    y_fit = fit_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()
    print(f"Cell: {cell}   Vocabulary: {len(vocab) + 2} IDs   Sequences: {X_fit.shape}")

    model = build_model(vocab_size=len(vocab) + 2, maxlen=maxlen, cell=cell)
    model.summary()

    weights = compute_class_weight("balanced", classes=np.arange(len(LABELS)), y=y_fit)
    early_stop = EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    history = model.fit(X_fit, y_fit, validation_data=(X_val, y_val), epochs=epochs,
                        batch_size=batch_size, class_weight=dict(enumerate(weights)),
                        callbacks=[early_stop], verbose=2)
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    print(f"\nBest epoch: {best_epoch} "
          f"(val_loss {min(history.history['val_loss']):.3f}); weights restored from it\n")

    # The test set is used exactly once, here
    pred = model.predict(X_test, verbose=0).argmax(axis=1)
    acc, f1 = report(y_test, pred)
    name = NAMES[cell] if maxlen == MAXLEN else f"{NAMES[cell][:-1]}, first {maxlen} words)"
    results.record(name, acc, f1, notes=f"Day {DAY[cell]}; best epoch {best_epoch}")
    print(f"\nTest accuracy {acc:.3f}   Test macro-F1 {f1:.3f}")

    model_file(cell).parent.mkdir(parents=True, exist_ok=True)
    model.save(model_file(cell))
    save_vocab(vocab, VOCAB_FILE)
    print(f"\nSaved {model_file(cell).relative_to(ROOT)} and {VOCAB_FILE.relative_to(ROOT)}; "
          "scores written to results.md")


def predict_proba(texts, cell="simple", model=None, vocab=None):
    """Category probabilities (n_texts, 4) for already-cleaned texts.
    Pass an already-loaded model and vocab to avoid reloading them (the Streamlit app does)."""
    import keras

    model = model or keras.models.load_model(model_file(cell))
    vocab = vocab or load_vocab(VOCAB_FILE)
    maxlen = model.input_shape[1]                       # the length it was trained with
    return model.predict(encode(texts, vocab, maxlen), verbose=0)


def predict_labels(texts, cell="simple"):
    """Category IDs for already-cleaned texts (used by classic_nlp.evaluate)."""
    return predict_proba(texts, cell).argmax(axis=1)


def predict(text, cell="simple"):
    from classic_nlp.preprocess import preprocess      # loads NLTK only when needed

    probs = predict_proba([" ".join(preprocess(text))], cell)[0]
    for k in np.argsort(probs)[::-1]:
        print(f"  {LABELS[k]}  {probs[k]:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Recurrent category classifiers")
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="train a recurrent model and evaluate it on the test set")
    t.add_argument("--cell", choices=CELLS, default="simple")
    t.add_argument("--maxlen", type=int, default=MAXLEN,
                   help="words per abstract to read (default: %(default)s)")
    p = sub.add_parser("predict", help="predict the category of an abstract")
    p.add_argument("--cell", choices=CELLS, default="simple")
    p.add_argument("text")
    args = parser.parse_args()
    if args.command == "train":
        train(maxlen=args.maxlen, cell=args.cell)
    else:
        predict(args.text, cell=args.cell)


if __name__ == "__main__":
    main()