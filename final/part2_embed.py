"""Pretrained biomedical sentence embeddings of each trial (HINT-style criteria encoding).

Criteria are split into Inclusion / Exclusion sections and then into bullet items. Every distinct item is
embedded once with PubMedBERT (NeuML/pubmedbert-base-embeddings, a sentence-transformers model trained on
PubMed), and items are mean-pooled per section. Disease and drug name lists get one embedding each.
Output: data/embeddings/<name>.npy, rows in the order of midterm_model.load_frame (train, val, test).

Run from final/:  ../.venv/bin/python part2_embed.py     (GPU: about 10 minutes on a GTX 1650)
"""
import os
import re
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

import midterm_model as mm

MODEL = "NeuML/pubmedbert-base-embeddings"
OUT = "../data/embeddings"
EXCLUSION = re.compile(r"exclusion criteria\s*:?", re.I)
INCLUSION = re.compile(r"inclusion criteria\s*:?", re.I)
ITEM_SPLIT = re.compile(r"\n\s*(?:[-*•]|\d+[.)])\s+")


def items(text):
    text = INCLUSION.sub(" ", text)
    out = []
    for piece in ITEM_SPLIT.split("\n" + text):
        piece = re.sub(r"\s+", " ", piece).strip()
        if len(piece) > 3:
            out.append(piece)
    return out


def split_criteria(text):
    if not isinstance(text, str):
        return [], []
    parts = EXCLUSION.split(text, maxsplit=1)
    return items(parts[0]), items(parts[1]) if len(parts) > 1 else []


def embed_unique(model, texts, batch_size=128):
    uniq = sorted(set(texts), key=len)  # length-sorted batches pad less
    vecs = model.encode(uniq, batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=True,
                        show_progress_bar=True)
    return {t: v for t, v in zip(uniq, vecs)}


def pool(lists, lookup, dim):
    out = np.zeros((len(lists), dim), dtype=np.float32)
    for i, lst in enumerate(lists):
        if lst:
            out[i] = np.mean([lookup[t] for t in lst], axis=0)
    return out


def main():
    frame = mm.load_frame("../data/part1")
    incl, excl = zip(*(split_criteria(t) for t in frame["criteria"]))
    diseases = [" ; ".join(mm.flatten_list_text(v)) for v in frame["diseases_cleaned"]]
    drugs = [" ; ".join(mm.flatten_list_text(v)) for v in frame["drugs"]]
    n_items = sum(map(len, incl)) + sum(map(len, excl))
    uniq = set(t for lst in incl + excl for t in lst)
    print(f"{len(frame)} trials, {n_items} criterion items, {len(uniq)} distinct", flush=True)

    model = SentenceTransformer(MODEL, device="cuda" if torch.cuda.is_available() else "cpu")
    model.max_seq_length = 128
    if torch.cuda.is_available():
        model.half()
    dim = model.get_sentence_embedding_dimension()
    t = time.time()
    lookup = embed_unique(model, [x for lst in incl + excl for x in lst] + [d for d in diseases + drugs if d])
    print(f"embedded in {time.time() - t:.0f}s", flush=True)

    os.makedirs(OUT, exist_ok=True)
    arrays = {"inclusion": pool(incl, lookup, dim), "exclusion": pool(excl, lookup, dim),
              "diseases": pool([[d] if d else [] for d in diseases], lookup, dim),
              "drugs": pool([[d] if d else [] for d in drugs], lookup, dim)}
    for name, a in arrays.items():
        np.save(f"{OUT}/{name}.npy", a)
    np.save(f"{OUT}/ids.npy", frame["ID"].values.astype(str))
    print("saved", {k: v.shape for k, v in arrays.items()})


if __name__ == "__main__":
    main()
