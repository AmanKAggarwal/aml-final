"""Part 2: the Midterm TF-IDF blend plus HINT-inspired feature blocks.

Blocks added on top of the Midterm text (each its own TF-IDF matrix with its own weight):
  * icd_prefix  -- every ICD-10 code expanded into its ancestors (E11.65 -> E, E11, E11.6, E11.65),
                   so rare codes share evidence with related diseases (a bag-of-words stand-in for HINT's GRAM).
  * targets     -- genes the trial's drugs act on (drug_targets)
  * actions     -- how the drugs act on them (drug_actions: inhibitor, agonist, ...)
  * pathways    -- Reactome pathways of the targets (drug_pathways)
  * drug_names  -- normalized matched drug names (matched_drugs)
The four drug blocks stand in for HINT's drug-knowledge (ADMET) modules. A has-drug-info flag tells the
models which rows have them (46% of trials).

Usage:
    from part2_features import load_frame, predict
    frame = load_frame("../data/part1")
    p = predict(frame, blocks={"text": 1, "icd_prefix": 0.5}, fit="train", predict="val")
"""
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import midterm_model as mm

DRUG_BLOCKS = {"targets": "drug_targets", "actions": "drug_actions", "pathways": "drug_pathways",
               "drug_names": "matched_drugs"}
MIDTERM = {"text": 1.0}


def icd_prefix_tokens(value):
    """E11.65 -> icdp_E icdp_E11 icdp_E11.6 icdp_E11.65 (each ancestor once per trial)."""
    out = []
    for code in mm.flatten_list_text(value):
        code = code.strip().upper()
        if not code:
            continue
        stem, _, tail = code.partition(".")
        ancestors = [stem[:1], stem] + [f"{stem}.{tail[:k]}" for k in range(1, len(tail) + 1)]
        out += [f"icdp_{a}" for a in ancestors]
    return " ".join(dict.fromkeys(out))


def list_tokens(value, prefix):
    if not isinstance(value, str) or not value.strip():
        return ""
    items = {p.strip().lower().replace(" ", "_") for p in value.split(";") if p.strip()}
    return " ".join(f"{prefix}_{i}" for i in sorted(items))


def load_frame(data_dir):
    frame = mm.load_frame(data_dir)
    frame["block_text"] = frame["trial_text"]
    frame["block_icd_prefix"] = [icd_prefix_tokens(v) for v in frame["icdcodes"]]
    for name, column in DRUG_BLOCKS.items():
        frame[f"block_{name}"] = [list_tokens(v, name) for v in frame[column]]
    has_drug = (frame["block_targets"] != "").astype(float).values[:, None]
    frame.attrs["has_drug"] = has_drug
    frame.attrs["boost_features"] = np.hstack([frame.attrs["boost_features"], has_drug])
    return frame


def _vectorizer(name):
    if name == "text":  # the Midterm vectorizer: word 1-2 grams
        return mm._tfidf()
    return TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True, token_pattern=r"\S+", lowercase=False)


def block_matrices(frame, blocks, fit_rows, eval_rows):
    """Fit one TF-IDF per block on fit_rows; return weighted, stacked sparse matrices."""
    fit_parts, eval_parts = [], []
    for name, weight in blocks.items():
        text = frame[f"block_{name}"].values
        vec = _vectorizer(name)
        fit_parts.append(vec.fit_transform(text[fit_rows]) * weight)
        eval_parts.append(vec.transform(text[eval_rows]) * weight)
    return hstack(fit_parts).tocsr(), hstack(eval_parts).tocsr()


def regression(frame, blocks, fit_rows, eval_rows, C=2.0):
    X_fit, X_eval = block_matrices(frame, blocks, fit_rows, eval_rows)
    extra = np.hstack([frame.attrs["category_onehot"], frame.attrs["has_drug"]])
    if set(blocks) == {"text"}:  # exact Midterm regression: no has-drug flag
        extra = frame.attrs["category_onehot"]
    X_fit = hstack([X_fit, csr_matrix(extra[fit_rows])]).tocsr()
    X_eval = hstack([X_eval, csr_matrix(extra[eval_rows])]).tocsr()
    y = frame["label"].values
    return LogisticRegression(C=C, max_iter=5000).fit(X_fit, y[fit_rows]).predict_proba(X_eval)[:, 1]


def boosting(frame, blocks, fit_rows, eval_rows, seed=0, n_components=100):
    X_fit, X_eval = block_matrices(frame, blocks, fit_rows, eval_rows)
    feats = frame.attrs["boost_features"]
    if set(blocks) == {"text"}:
        feats = feats[:, :-1]  # exact Midterm features: drop the has-drug flag
    svd = TruncatedSVD(n_components, random_state=seed)
    Z_fit = np.hstack([svd.fit_transform(X_fit), feats[fit_rows]])
    Z_eval = np.hstack([svd.transform(X_eval), feats[eval_rows]])
    model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=40,
                                           max_features=0.5, random_state=seed)
    return model.fit(Z_fit, frame["label"].values[fit_rows]).predict_proba(Z_eval)[:, 1]


def predict(frame, blocks=MIDTERM, fit="train", predict="val", n_seeds=5, C=2.0, lr_weight=0.7,
            fit_rows=None, eval_rows=None):
    """Midterm blend (0.7 regression + 0.3 boosting, in logit space) on the chosen blocks.
    Pass fit_rows/eval_rows (integer row indices) to override the split names."""
    fit_rows = mm._rows(frame, fit) if fit_rows is None else fit_rows
    eval_rows = mm._rows(frame, predict) if eval_rows is None else eval_rows
    lr = regression(frame, blocks, fit_rows, eval_rows, C=C)
    hgb = np.mean([boosting(frame, blocks, fit_rows, eval_rows, seed=s) for s in range(n_seeds)], axis=0)
    return {"blend": mm.logit_average(lr, hgb, lr_weight), "regression": lr, "boosting": hgb}
