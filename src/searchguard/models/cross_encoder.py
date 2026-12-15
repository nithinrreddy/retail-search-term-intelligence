"""DistilBERT cross-encoder: reads query and product text together, predicts E/S/C/I.

Input: "[CLS] query [SEP] product_text [SEP]", built by the tokenizer from a text
pair. DistilBERT has no token_type_ids (segments are separated only by [SEP]), so
none are passed. Truncation is "only_second": the query is never cut, the product
text is.

Training: AdamW, linear warm-up then decay, class-weighted cross-entropy
(rare classes matter for macro F1), mixed precision on CUDA. After every epoch
the model is evaluated on dev; the epoch with the best dev macro F1 is kept.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from searchguard.evaluation.metrics import LABELS, classification_metrics

LABEL_TO_ID = {l: i for i, l in enumerate(LABELS)}


class PairDataset(Dataset):
    def __init__(self, queries, products, labels=None):
        self.q, self.p = list(queries), list(products)
        self.y = None if labels is None else [LABEL_TO_ID[l] for l in labels]

    def __len__(self):
        return len(self.q)

    def __getitem__(self, i):
        return i


def make_collate(tokenizer, queries, products, labels, max_length):
    def collate(idx):
        enc = tokenizer([queries[i] for i in idx], [products[i] for i in idx], truncation="only_second",
                        max_length=max_length, padding=True, return_tensors="pt")
        enc.pop("token_type_ids", None)  # DistilBERT does not use them
        if labels is not None:
            enc["labels"] = torch.tensor([labels[i] for i in idx])
        return enc
    return collate


def class_weights(y_ids, n_classes=len(LABELS)) -> torch.Tensor:
    counts = np.bincount(y_ids, minlength=n_classes).astype(float)
    w = len(y_ids) / (n_classes * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def predict_proba(model, tokenizer, queries, products, max_length, batch_size, device) -> np.ndarray:
    model.eval()
    ds = PairDataset(queries, products)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    collate_fn=make_collate(tokenizer, ds.q, ds.p, None, max_length))
    out = []
    use_amp = device.type == "cuda"
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(**batch).logits
        out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.vstack(out)


def train(train_df, dev_df, cfg: dict, seed: int, device: torch.device, save_dir, log=print) -> dict:
    """Fine-tune; keep the best epoch by dev macro F1; save it to save_dir. Returns a training log."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    np.random.seed(seed)
    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name"], num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id=LABEL_TO_ID).to(device)

    ds = PairDataset(train_df["query"], train_df["product_text"], train_df["esci_label"])
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(ds, batch_size=cfg["train_batch_size"], shuffle=True, generator=g,
                    collate_fn=make_collate(tok, ds.q, ds.p, ds.y, cfg["max_length"]))
    weights = class_weights(np.array(ds.y)) if cfg["class_weighting"] == "balanced" else None
    loss_fn = torch.nn.CrossEntropyLoss(weight=None if weights is None else weights.to(device))

    no_decay = ("bias", "LayerNorm.weight")
    params = [{"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)], "weight_decay": cfg["weight_decay"]},
              {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=cfg["learning_rate"])
    total = len(dl) * cfg["epochs"]
    sched = get_linear_schedule_with_warmup(opt, math.ceil(cfg["warmup_ratio"] * total), total)
    use_amp = device.type == "cuda" and cfg.get("fp16", "auto") in ("auto", True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best = [], {"macro_f1": -1.0, "epoch": None}
    t_start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, running = time.time(), 0.0
        for step, batch in enumerate(dl, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), labels)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
            if step % 200 == 0:
                log(f"  epoch {epoch} step {step}/{len(dl)} loss {running / step:.4f}")
        probs = predict_proba(model, tok, dev_df["query"].tolist(), dev_df["product_text"].tolist(),
                              cfg["max_length"], cfg["eval_batch_size"], device)
        f1 = classification_metrics(dev_df["esci_label"].values, np.array(LABELS)[probs.argmax(1)])["macro_f1"]
        history.append({"epoch": epoch, "train_loss": round(running / len(dl), 4), "dev_macro_f1": round(f1, 4),
                        "epoch_seconds": round(time.time() - t0, 1)})
        log(f"epoch {epoch}: train loss {running / len(dl):.4f}, dev macro F1 {f1:.4f}")
        if f1 > best["macro_f1"]:
            best = {"macro_f1": f1, "epoch": epoch}
            model.save_pretrained(save_dir)
            tok.save_pretrained(save_dir)
    return {"history": history, "best_epoch": best["epoch"], "best_dev_macro_f1": round(best["macro_f1"], 4),
            "train_seconds": round(time.time() - t_start, 1), "train_pairs": len(ds),
            "steps_per_epoch": len(dl), "mixed_precision": use_amp,
            "class_weights": None if weights is None else [round(float(w), 4) for w in weights]}


def load(save_dir, device):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(save_dir)
    model = AutoModelForSequenceClassification.from_pretrained(save_dir).to(device)
    assert [model.config.id2label[i] for i in range(len(LABELS))] == LABELS, "label order changed"
    return model, tok
