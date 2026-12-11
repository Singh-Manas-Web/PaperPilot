"""
PaperPilot v0.1: the classic-NLP page (Day 7 of the roadmap). No LLMs yet.

Three tabs, each using a model trained in Week 1:
    Classify      TF-IDF + Logistic Regression (Day 3) or the BiLSTM (Day 7)
    Autocomplete  LSTM next-word model trained on paper titles (Day 6)
    Search        TF-IDF keyword search over the abstracts (Day 2)

Run from the project folder, with the virtual environment active:
    streamlit run app/1_Classic_NLP.py
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # hide TensorFlow's info messages
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                         # lets this file import classic_nlp

import joblib
import pandas as pd
import streamlit as st

from classic_nlp import autocomplete, results, rnn
from classic_nlp.baseline import MODEL_FILE as LR_FILE
from classic_nlp.dataset import LABELS
from classic_nlp.search import MODEL_FILE as SEARCH_FILE
from classic_nlp.search import TfidfSearch
from classic_nlp.sequences import load_vocab

TOPICS = {"cs.CL": "Computation and Language (NLP)", "cs.CR": "Cryptography and Security",
          "cs.CV": "Computer Vision", "cs.LG": "Machine Learning"}
CLASSIFIERS = {"TF-IDF + Logistic Regression (Day 3)": "lr",
               "Embedding + BiLSTM (Day 7)": "bilstm"}
EXAMPLE_ABSTRACT = (
    "We propose a lattice-based public-key encryption scheme that remains secure against "
    "quantum adversaries. Our construction relies on the hardness of the learning with "
    "errors problem and reduces key sizes by 30% compared with previous schemes.")


# ---------- Loading: each model is loaded once, then reused on every rerun ----------
def available(path, command):
    """True if a saved model exists; otherwise show how to create it."""
    if Path(path).exists():
        return True
    st.warning(f"`{Path(path).relative_to(ROOT)}` not found. Create it first with:\n\n"
               f"`{command}`")
    return False


@st.cache_resource(show_spinner="Loading the logistic-regression model...")
def load_lr():
    return joblib.load(LR_FILE)


@st.cache_resource(show_spinner="Loading the BiLSTM...")
def load_bilstm():
    import keras
    return keras.models.load_model(rnn.model_file("bilstm")), load_vocab(rnn.VOCAB_FILE)


@st.cache_resource(show_spinner="Loading the autocomplete model...")
def load_autocomplete():
    import keras
    return (keras.models.load_model(autocomplete.MODEL_FILE),
            load_vocab(autocomplete.VOCAB_FILE))


@st.cache_resource(show_spinner="Loading the search index...")
def load_search():
    return TfidfSearch.load()


@st.cache_resource(show_spinner="Loading NLTK...")
def load_preprocess():
    from classic_nlp.preprocess import preprocess     # imports NLTK, so only once
    return preprocess


# ---------- Page ----------
st.set_page_config(page_title="PaperPilot · Classic NLP", page_icon="📄", layout="wide")
st.title("📄 PaperPilot · Classic NLP")
st.caption("v0.1 · about 1,850 arXiv abstracts in 4 categories · "
           "no LLMs: TF-IDF, logistic regression, LSTMs")

classify_tab, complete_tab, search_tab = st.tabs(
    ["🏷️ Classify an abstract", "⌨️ Autocomplete a title", "🔎 Keyword search"])

# ---------- Tab 1: classify ----------
with classify_tab:
    choice = st.selectbox("Model", list(CLASSIFIERS))
    kind = CLASSIFIERS[choice]
    text = st.text_area("Paste an abstract", EXAMPLE_ABSTRACT, height=160)
    files = {"lr": (LR_FILE, "python -m classic_nlp.baseline train"),
             "bilstm": (rnn.model_file("bilstm"), "python -m classic_nlp.rnn train --cell bilstm")}
    if st.button("Classify", type="primary") and available(*files[kind]):
        clean = " ".join(load_preprocess()(text))      # the same cleaning as training
        if not clean:
            st.warning("Nothing left after cleaning: please enter more text.")
        else:
            if kind == "lr":
                probs = load_lr().predict_proba([clean])[0]
            else:
                model, vocab = load_bilstm()
                probs = rnn.predict_proba([clean], model=model, vocab=vocab)[0]
            best = int(probs.argmax())
            st.success(f"**{LABELS[best]}** · {TOPICS[LABELS[best]]} ({probs[best]:.0%})")
            chart = pd.DataFrame({"probability": probs}, index=LABELS)
            st.bar_chart(chart, horizontal=True)
            with st.expander("Cleaned text the model saw"):
                st.write(clean)

    with st.expander("How good are these models? (test set, 370 papers)"):
        rows = sorted(results.load(), key=lambda r: r["macro_f1"], reverse=True)
        if rows:
            table = pd.DataFrame(rows)[["model", "accuracy", "macro_f1", "notes"]]
            st.dataframe(table, hide_index=True)
        st.caption("Many papers are cross-listed in two categories, so about 80% may be "
                   "close to the best any model can do with these labels.")

# ---------- Tab 2: autocomplete ----------
with complete_tab:
    if available(autocomplete.MODEL_FILE, "python -m classic_nlp.autocomplete train"):
        model, vocab = load_autocomplete()
        typed = st.text_input("Start typing a paper title", "large language")
        suggestions = autocomplete.suggest(typed, k=5, model=model, vocab=vocab)
        if not suggestions:
            st.info("Type at least one word.")
        else:
            st.markdown("**Next-word suggestions**")
            for word, p in suggestions:
                st.markdown(f"- {typed.strip()} **{word}** ({p:.0%})")
            n_more = st.slider("Complete with this many words (most likely word each time)",
                               1, 8, 3)
            completed = typed.strip()
            for _ in range(n_more):
                completed += " " + autocomplete.suggest(completed, k=1, model=model,
                                                        vocab=vocab)[0][0]
            st.markdown(f"**Greedy completion:** {completed}")
        st.caption("Trained on the training-set titles only; on held-out titles the right "
                   "word is in the top 5 about a quarter of the time.")

# ---------- Tab 3: keyword search ----------
with search_tab:
    if available(SEARCH_FILE, "python -m classic_nlp.search build"):
        engine = load_search()
        query = st.text_input("Search the abstracts", "lattice based encryption")
        top_k = st.slider("Number of results", 1, 10, 5)
        if query.strip():
            hits = engine.search(query, top_k)
            if hits.empty:
                st.info("No matching papers: none of the query words are in the vocabulary.")
            for rank, hit in enumerate(hits.itertuples(), start=1):
                row = engine.papers.index[engine.papers["arxiv_id"] == hit.arxiv_id][0]
                keywords = ", ".join(term for term, _ in engine.top_keywords(row, n=6))
                st.markdown(f"**{rank}. [{hit.title}](https://arxiv.org/abs/{hit.arxiv_id})**  \n"
                            f"`{hit.category}` · score {hit.score:.3f} · keywords: {keywords}")
        st.caption("Ranks papers by cosine similarity of TF-IDF vectors: exact words only, "
                   "so 'cipher' won't find 'encryption'.")