"""Neural-model plumbing tests with tiny randomly initialised models (no downloads).

Skipped when torch / transformers / sentence-transformers are not installed
(the CI job does not install requirements/neural.in).
"""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from searchguard.evaluation.metrics import LABELS  # noqa: E402

WORDS = ("red blue green shoe shirt phone case cable charger lamp desk chair bag bottle cup "
         "usb wireless leather cotton steel kids men women large small pack").split()


@pytest.fixture(scope="module")
def tiny_distilbert(tmp_path_factory):
    from transformers import BertTokenizerFast, DistilBertConfig, DistilBertForMaskedLM

    d = tmp_path_factory.mktemp("tiny_distilbert")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS
    (d / "vocab.txt").write_text("\n".join(vocab))
    # from_pretrained(dir) works across transformers versions; in v5 the constructor's
    # vocab_file argument is silently ignored (it became `vocab`), leaving every word [UNK].
    tok = BertTokenizerFast.from_pretrained(str(d))
    assert tok.convert_ids_to_tokens(tok("red shoe")["input_ids"]) == ["[CLS]", "red", "shoe", "[SEP]"]
    tok.save_pretrained(d)
    torch.manual_seed(0)
    DistilBertForMaskedLM(DistilBertConfig(vocab_size=len(vocab), dim=32, n_layers=1, n_heads=2,
                                           hidden_dim=64, max_position_embeddings=64)).save_pretrained(d)
    return str(d)


def toy_pairs(n=48, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        lab = LABELS[i % 4]
        q = " ".join(rng.choice(WORDS, 2))
        # label is a deterministic function of the text, so the model can learn it
        p = {"E": q, "S": q.split()[0] + " shirt", "C": "cable charger", "I": "lamp desk"}[lab]
        rows.append({"query_id": i // 4, "query": q, "product_text": p, "esci_label": lab})
    return pd.DataFrame(rows)


def test_collate_has_no_token_type_ids(tiny_distilbert):
    from transformers import AutoTokenizer

    from searchguard.models.cross_encoder import make_collate
    tok = AutoTokenizer.from_pretrained(tiny_distilbert)
    batch = make_collate(tok, ["red shoe"], ["red shoe leather"], None, 16)([0])
    assert "token_type_ids" not in batch
    assert batch["input_ids"][0, 0].item() == tok.cls_token_id


def test_cross_encoder_learns_toy_task(tiny_distilbert, tmp_path):
    """The full training loop must be able to fit an easy, learnable task."""
    from searchguard.models import cross_encoder as ce
    df = toy_pairs()
    cfg = {"model_name": tiny_distilbert, "max_length": 16, "epochs": 40, "learning_rate": 3e-3,
           "weight_decay": 0.0, "warmup_ratio": 0.0, "train_batch_size": 16, "eval_batch_size": 64,
           "class_weighting": "balanced", "fp16": "auto"}
    log = ce.train(df, df, cfg, seed=0, device=torch.device("cpu"), save_dir=tmp_path / "m", log=lambda *a: None)
    assert log["history"][-1]["train_loss"] < 0.5 * log["history"][0]["train_loss"]
    # A constant prediction scores macro F1 0.10 here; > 0.6 shows the loop learns the pairing,
    # without demanding near-perfect fit from a 1-layer, 32-dim model in 40 epochs.
    assert log["best_dev_macro_f1"] > 0.6
    model, tok = ce.load(tmp_path / "m", torch.device("cpu"))  # label order is asserted on load
    probs = ce.predict_proba(model, tok, df["query"].tolist(), df["product_text"].tolist(), 16, 64, torch.device("cpu"))
    assert probs.shape == (len(df), 4) and np.allclose(probs.sum(1), 1, atol=1e-5)


def test_bi_encoder_classifier_column_order():
    from searchguard.models.bi_encoder import BiEncoderClassifier, pair_features
    rng = np.random.default_rng(0)
    q, p = rng.normal(size=(80, 8)), rng.normal(size=(80, 8))
    y = np.array(LABELS * 20)
    # make class identity visible in the features
    for i, l in enumerate(LABELS):
        q[y == l, i] += 5
    clf = BiEncoderClassifier(C=1.0).fit(q, p, y)
    probs = clf.predict_proba(q, p)
    assert pair_features(q, p).shape == (80, 32)
    assert (np.array(LABELS)[probs.argmax(1)] == y).mean() > 0.95
