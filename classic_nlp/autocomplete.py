"""
Search autocomplete: an LSTM next-word model trained on paper TITLES (Day 6 of the roadmap).

word IDs of the last <= 12 title words -> Embedding(64) -> LSTM(128) -> Dense(vocab, softmax)

Commands (run from the project folder):
    python -m classic_nlp.autocomplete train
    python -m classic_nlp.autocomplete suggest "graph neural"
"""
import argparse
import json
import os
import re

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # hide TensorFlow's info messages

from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from classic_nlp.dataset import load_splits
from classic_nlp.sequences import OOV, PAD, build_vocab, load_vocab, save_vocab

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILE = ROOT / "models" / "autocomplete.keras"
VOCAB_FILE = ROOT / "models" / "autocomplete_vocab.json"
SCORES_FILE = ROOT / "results" / "autocomplete.json"
MAX_CONTEXT = 12             # look at most at the last 12 words typed


def tokenize(title):
    """Lowercase words and numbers; keeps 'llm-based', '3d', "model's" as single tokens."""
    return re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", title.lower())


def make_pairs(titles, vocab, max_context=MAX_CONTEXT):
    """Every prefix of every title -> (context IDs padded in front, next-word ID).
    Unknown words stay in the context as OOV, but are never used as targets."""
    contexts, targets = [], []
    for title in titles:
        ids = [vocab.get(word, OOV) for word in tokenize(title)]
        for k in range(1, len(ids)):
            if ids[k] != OOV:
                contexts.append(ids[max(0, k - max_context):k])
                targets.append(ids[k])
    X = np.full((len(contexts), max_context), PAD, dtype="int32")
    for row, ctx in enumerate(contexts):
        X[row, -len(ctx):] = ctx
    return X, np.array(targets, dtype="int32")


def build_model(vocab_size, embed_dim=64, units=128, dropout=0.2, maxlen=MAX_CONTEXT):
    import keras
    from keras import layers

    model = keras.Sequential([
        keras.Input(shape=(maxlen,), dtype="int32"),
        layers.Embedding(vocab_size, embed_dim, mask_zero=True),
        layers.LSTM(units),
        layers.Dropout(dropout),
        layers.Dense(vocab_size, activation="softmax"),   # one probability per word
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy",
                           keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5")])
    return model


def train(epochs=50, batch_size=64, patience=3, seed=42):
    import keras
    from keras.callbacks import EarlyStopping

    keras.utils.set_random_seed(seed)
    train_df, test_df = load_splits()                   # test TITLES are never trained on
    fit_titles, val_titles = train_test_split(train_df["title"].tolist(), test_size=0.1,
                                              random_state=seed)
    vocab = build_vocab([" ".join(tokenize(t)) for t in fit_titles])   # fit titles only
    X_fit, y_fit = make_pairs(fit_titles, vocab)
    X_val, y_val = make_pairs(val_titles, vocab)
    X_test, y_test = make_pairs(test_df["title"], vocab)
    print(f"Titles: {len(fit_titles)} fit / {len(val_titles)} val / {len(test_df)} test   "
          f"Vocabulary: {len(vocab) + 2} IDs   Pairs: {len(y_fit)} / {len(y_val)} / "
          f"{len(y_test)}")

    model = build_model(len(vocab) + 2)
    model.summary()
    early_stop = EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    history = model.fit(X_fit, y_fit, validation_data=(X_val, y_val), epochs=epochs,
                        batch_size=batch_size, callbacks=[early_stop], verbose=2)
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1

    loss, top1, top5 = model.evaluate(X_test, y_test, verbose=0)    # held-out titles, once
    scores = {"vocabulary": len(vocab) + 2, "test_pairs": int(len(y_test)),
              "test_loss": round(loss, 4), "perplexity": round(float(np.exp(loss)), 1),
              "top1_accuracy": round(top1, 4), "top5_accuracy": round(top5, 4),
              "uniform_perplexity": len(vocab) + 2, "best_epoch": best_epoch}
    SCORES_FILE.parent.mkdir(parents=True, exist_ok=True)
    SCORES_FILE.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(f"\nBest epoch {best_epoch}.  Test: perplexity {scores['perplexity']} "
          f"(uniform guessing: {len(vocab) + 2}),  top-1 {top1:.3f},  top-5 {top5:.3f}")

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_FILE)
    save_vocab(vocab, VOCAB_FILE)
    print(f"Saved {MODEL_FILE.relative_to(ROOT)}, {VOCAB_FILE.relative_to(ROOT)} and "
          f"{SCORES_FILE.relative_to(ROOT)}")


def suggest(text, k=5, model=None, vocab=None):
    """Top-k next words for what the user has typed so far, as (word, probability)."""
    import keras

    model = model or keras.models.load_model(MODEL_FILE)
    vocab = vocab or load_vocab(VOCAB_FILE)
    ids = [vocab.get(word, OOV) for word in tokenize(text)][-MAX_CONTEXT:]
    if not ids:
        return []
    x = np.full((1, MAX_CONTEXT), PAD, dtype="int32")
    x[0, -len(ids):] = ids
    probs = model.predict(x, verbose=0)[0]
    probs[[PAD, OOV]] = 0                               # never suggest padding / unknown
    probs = probs / probs.sum()
    id_to_word = {i: w for w, i in vocab.items()}
    return [(id_to_word[int(i)], float(probs[i])) for i in np.argsort(probs)[::-1][:k]]


def main():
    parser = argparse.ArgumentParser(description="Title autocomplete (LSTM next-word model)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", help="train on training-set titles, test on test-set titles")
    s = sub.add_parser("suggest", help="suggest the next word for a partial title")
    s.add_argument("text")
    s.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    if args.command == "train":
        train()
    else:
        for word, p in suggest(args.text, args.k):
            print(f"  {args.text} {word}   ({p:.1%})")


if __name__ == "__main__":
    main()