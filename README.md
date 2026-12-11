# PaperPilot

An AI research assistant that reads research papers, answers questions about them with citations, searches arXiv, keeps a reading list and writes literature reviews.

Built step by step over 28 days while learning NLP and Generative AI, from classic NLP (Week 1) through RAG, agents and MCP (Week 4).

## Status

| Version | Milestone | Status |
|---|---|---|
| v0.1 | Classic NLP: preprocessing, TF-IDF search, ANN/RNN/LSTM classifiers, Streamlit app | ✅ Released (`v0.1`) |
| v0.2 | Chat with your papers (RAG with LangChain) | Planned |
| v0.3 | Agents, tools and deployment | Planned |
| v1.0 | Multi-agent system, knowledge graph, MCP server | Planned |

## The v0.1 app

![PaperPilot v0.1: classifying an abstract](docs/app_v0.1.png)

`streamlit run app/1_Classic_NLP.py` opens a page with three tabs, all running on models trained from scratch on the abstracts (no LLMs yet):

| Tab | Model |
|---|---|
| Classify an abstract | TF-IDF + logistic regression, or the bidirectional LSTM; shows the probability of each category |
| Autocomplete a title | LSTM next-word model trained on paper titles: top-5 next words plus a greedy completion |
| Keyword search | TF-IDF cosine-similarity search, with links to arXiv and each paper's top keywords |

## Results (test set: the same 370 papers for every model)

| Model | Test macro-F1 |
|---|---|
| TF-IDF + Logistic Regression | **0.794** |
| TF-IDF + ANN (Dense 128) | 0.790 |
| Embedding + BiLSTM (2 × 64 units) | 0.757 |
| TF-IDF + Naive Bayes | 0.750 |
| Embedding + LSTM (64 units) | 0.646 |
| Embedding + GRU (64 units) | 0.496 |
| Embedding + SimpleRNN (first 50 words) | 0.467 |
| Embedding + SimpleRNN (200 words) | 0.256 |
| Majority class | 0.106 |

Full table with accuracy, cross-validation scores and dates: [results.md](results.md). Title autocomplete on held-out titles: top-5 accuracy 24.6%, perplexity 323 (guessing: 1,404).

**Takeaways:** a linear model on TF-IDF features is still the best classifier for ~1,500 short documents. Among the sequence models, gates (LSTM) and reading in both directions (BiLSTM) each fixed a real failure, but embeddings learned from scratch on this little data can't beat TF-IDF. Pretrained models (Week 2) are the next step.

## Dataset

About 2,000 recent arXiv abstracts, 500 from each of four categories:

| Category | Topic |
|---|---|
| cs.CR | Cryptography and Security |
| cs.LG | Machine Learning |
| cs.CV | Computer Vision |
| cs.CL | Computation and Language (NLP) |

Downloaded with the free [arXiv API](https://info.arxiv.org/help/api/index.html). The data folder is not committed; re-create it with the script below.

## Setup

```bash
git clone https://github.com/Singh-Manas-Web/PaperPilot.git
cd PaperPilot
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python scripts/download_arxiv.py                       # -> data/raw/arxiv_abstracts.csv (~1 min)
python -m classic_nlp.preprocess                       # -> data/processed/abstracts_clean.csv
python -m classic_nlp.search build                     # TF-IDF index + data/processed/keywords.csv
python -m classic_nlp.search query "lattice encryption"
python -m classic_nlp.search keywords 0                # top keywords of one paper
python -m classic_nlp.embeddings train                 # Word2Vec (Skip-gram) on the abstracts
python -m classic_nlp.embeddings similar encryption    # nearest words
python -m classic_nlp.baseline train                   # category classifiers -> results.md
python -m classic_nlp.baseline predict "your abstract text"
python -m classic_nlp.ann train                        # neural network (Keras) -> results.md
python -m classic_nlp.ann predict "your abstract text"
python -m classic_nlp.rnn train --maxlen 50            # SimpleRNN on the first 50 words
python -m classic_nlp.rnn predict "your abstract text"
python -m classic_nlp.evaluate rnn                     # report for any saved model: lr | ann | rnn
python -m classic_nlp.rnn train --cell lstm            # LSTM (or --cell gru) on all 200 words
python -m classic_nlp.evaluate lstm
python -m classic_nlp.autocomplete train               # title autocomplete (LSTM next-word model)
python -m classic_nlp.autocomplete suggest "large language"
python -m classic_nlp.rnn train --cell bilstm          # bidirectional LSTM (best sequence model)
python -m classic_nlp.evaluate bilstm
streamlit run app/1_Classic_NLP.py                     # the v0.1 web app
pytest -v                                              # run the tests
```

## Text preprocessing pipeline

`classic_nlp/preprocess.py` cleans each abstract:

1. Lowercase
2. Remove LaTeX math (`$...$`), URLs and non-letter characters; expand "n't" to "not"
3. Tokenize with NLTK `word_tokenize`
4. POS-tag, then lemmatize with WordNet using the tag (or stem with Snowball/Porter via `--method`)
5. Remove English stopwords plus research boilerplate words ("paper", "propose", "method"), but **keep negations** ("not", "no")

## Keyword search (TF-IDF)

`classic_nlp/search.py` turns every cleaned abstract into a TF-IDF vector (unigrams + bigrams, `sublinear_tf`, terms in 2+ papers and under 80% of papers). A query is cleaned with the same pipeline, vectorized, and papers are ranked by cosine similarity. The same TF-IDF weights give each paper's top 10 keywords.

## Similar terms (Word2Vec)

`classic_nlp/embeddings.py` trains a Skip-gram Word2Vec model (100 dimensions, window 5) on the cleaned abstracts with Gensim, so you can look up words used in similar contexts, e.g. `similar encryption`.

## Category classification

Predicts a paper's arXiv category (cs.CL / cs.CR / cs.CV / cs.LG) from its cleaned abstract.

- `classic_nlp/dataset.py` creates **one stratified 80/20 train/test split** (seed 42), saved to `data/processed/split.csv`, so every model in this project is evaluated on the same papers.
- `classic_nlp/baseline.py` compares a majority-class dummy, TF-IDF + Naive Bayes and TF-IDF + Logistic Regression (`class_weight="balanced"`), using 5-fold cross-validation on the training set and macro-F1 on the test set.
- `classic_nlp/ann.py` trains a neural network with Keras: TF-IDF → Dense(128, ReLU) → Dropout(0.5) → Dense(4, softmax), with early stopping on a stratified validation set carved from the training papers. It reached 100% training accuracy but tied logistic regression on the test set (macro-F1 0.790 vs 0.794), making the same cs.CL/cs.LG mistakes. The limit is the bag-of-words features and the cross-listed labels, not model size.
- `classic_nlp/sequences.py` turns cleaned abstracts into fixed-length integer sequences: a vocabulary built from training papers only (words seen at least twice; 0 = padding, 1 = unknown word), padded at the front to 200 words.
- `classic_nlp/rnn.py` trains Embedding(64) → SimpleRNN(64) → Dense(4, softmax). Reading up to 200 words, it scored at chance (macro-F1 0.256): gradients vanished before reaching the topic words at the start of each abstract, so it memorised the training set instead. Reading only the first 50 words (`--maxlen 50`) raised macro-F1 to 0.467, which supports that explanation, but it still trails logistic regression (0.794), because 1,258 papers are too few to learn word embeddings from scratch.
- With `--cell lstm` or `--cell gru`, the same pipeline uses an LSTM or a GRU. Reading all 200 words, the GRU reached macro-F1 0.496 and the LSTM 0.562 (Day 6), against 0.256 for the SimpleRNN: the gated cell state carries the topic words from the start of each abstract to the output, which confirms the vanishing-gradient explanation. Retrained on Day 7 with a newer TensorFlow, the LSTM scored 0.646.
- With `--cell bilstm`, a second LSTM reads each abstract right to left and the two final states are concatenated (128 numbers). In the same environment as that LSTM rerun, this raised macro-F1 from 0.646 to **0.757**: reading backwards, the topic words at the start of the abstract are the last thing the model sees. It still trails logistic regression (0.794), because the embeddings are learned from only 1,258 papers; its remaining errors are the same cs.CL ↔ cs.LG confusions.
- `classic_nlp/evaluate.py` prints the same per-category report and confusion matrix for any saved model (`lr`, `ann`, `rnn`, `lstm`, `gru`, `bilstm`), so every model is judged by identical code.
- `classic_nlp/results.py` records every model's scores in `results/metrics.json` and renders **[results.md](results.md)**.

## Title autocomplete (LSTM language model)

`classic_nlp/autocomplete.py` trains an LSTM next-word model on the titles of the training papers (Embedding 64 → LSTM 128 → softmax over 1,404 words) and suggests the 5 most likely next words. Titles are split like the papers, so the 370 test titles are never seen in training. On them it reaches a perplexity of 323 (uniform guessing: 1,404), top-1 accuracy 10.6% and top-5 accuracy 24.6% (`results/autocomplete.json`). Frequent phrases work well ("large language" → "models", 81%); words rare in the training titles fall back to generic suggestions. Greedy completion can repeat words ("large language models models for"), a known weakness of always taking the most likely word.


## Project structure

```
paperpilot/
├── app/               # Streamlit app (1_Classic_NLP.py)
├── classic_nlp/       # Week 1: preprocessing, TF-IDF search, Word2Vec, classifiers
├── docs/              # screenshots
├── scripts/           # data download
├── tests/             # pytest tests
├── pytest.ini
├── data/              # gitignored: raw and processed data
├── models/            # gitignored: saved TF-IDF, Word2Vec and classifier models
├── requirements.txt
├── results/           # metrics.json (classifier scores) + autocomplete.json
├── results.md         # results table
└── PROGRESS.md        # daily log
```
