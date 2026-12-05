import pytest

from classic_nlp.autocomplete import make_pairs, tokenize
from classic_nlp.sequences import OOV, PAD

VOCAB = {"graph": 2, "neural": 3, "network": 4}


def test_tokenize_keeps_hyphenated_words_and_numbers():
    assert tokenize("LLM-Based 3D Segmentation: A Survey") == \
        ["llm-based", "3d", "segmentation", "a", "survey"]


def test_make_pairs_pads_in_front_and_skips_unknown_targets():
    X, y = make_pairs(["Graph Neural Network", "Graph Zebra Network"], VOCAB, max_context=3)
    assert X.tolist() == [[PAD, PAD, 2], [PAD, 2, 3], [PAD, 2, OOV]]
    assert y.tolist() == [3, 4, 4]          # "zebra" is unknown: kept as context, never a target


def test_make_pairs_keeps_only_the_last_words():
    X, y = make_pairs(["graph neural network"], VOCAB, max_context=1)
    assert X.tolist() == [[2], [3]]          # only the word just before the target
    assert y.tolist() == [3, 4]


def test_model_parameter_count():
    pytest.importorskip("keras")
    from classic_nlp.autocomplete import build_model
    model = build_model(vocab_size=50, embed_dim=8, units=4, maxlen=5)
    # Embedding 50*8 = 400, LSTM 4*4*(4+8+1) = 208, Dense 4*50+50 = 250
    assert model.count_params() == 858