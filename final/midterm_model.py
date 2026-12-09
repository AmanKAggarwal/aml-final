"""Our Midterm Part 2 model, copied from midterm/midterm_final.ipynb (sections 2.1-2.6).

Final model = logit average of
  * TF-IDF logistic regression (word 1-2 grams, C=2) + one-hot (phase, phase detail) categories, weight 0.7
  * HistGradientBoosting on 100 SVD components of the TF-IDF matrix + 6 count features + phase flags,
    averaged over 5 seeds, weight 0.3

Usage:
    from midterm_model import load_frame, predict_midterm
    frame = load_frame("../data")
    val_prob = predict_midterm(frame, fit="train", predict="val")
"""
import ast
import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit, logit
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

PHASES = ["I", "II", "III"]

STOP_WORDS = (set(ENGLISH_STOP_WORDS) - {"no", "not", "none", "never", "against", "without", "less", "below"}) | {"inclusion", "exclusion", "criteria"}
UNIT_PATTERN = r"(?:hours?|days?|weeks?|months?|years?|mg|kg|ml|mm|cm|g|l|mmhg|iu|u|mcg|ug)"
LABEL_WORD_PATTERN = r"(?:grade|stage|level|class|type|ecog|status|score|phase)"
BULLET = re.compile(r"^\s*[\-\]*•\d\.\)]+\s+", re.M)


def flatten_list_text(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, (list, tuple)):
        return [piece for item in value for piece in flatten_list_text(item)]
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return [text]
    return flatten_list_text(parsed) if isinstance(parsed, (list, tuple)) else [text]


def word_tokens(text):
    if not isinstance(text, str):
        return []
    text = BULLET.sub(" ", text.lower())
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(rf"\b(\d+)\s*({UNIT_PATTERN})\b", lambda m: f"{m[1]}_{m[2].rstrip('s')}", text)
    text = re.sub(rf"\b({LABEL_WORD_PATTERN})\s+(\d+|[ivx]+)\b", r"\1_\2", text)
    return ["[num]" if w.isdigit() else w for w in text.split() if w not in STOP_WORDS]


def icd_code_tokens(value):
    return [f"icd_{re.sub(r'[^a-z0-9]', '_', code.lower().strip())}" for code in flatten_list_text(value) if code.strip()]


def load_frame(data_dir):
    """Stack train, val and test; add the text and count features the model needs."""
    parts = {name: pd.read_csv(f"{data_dir}/outcome_{name}.csv") for name in ["train", "val", "test"]}
    frame = pd.concat([d.assign(split=name) for name, d in parts.items()], ignore_index=True)
    frame["combined"] = frame["phase_detail"].str.contains("/").astype(int)

    tokens = zip((word_tokens(t) for t in frame["criteria"]),
                 (word_tokens(" ".join(flatten_list_text(v))) for v in frame["diseases_cleaned"]),
                 (word_tokens(" ".join(flatten_list_text(v))) for v in frame["drugs"]),
                 (icd_code_tokens(v) for v in frame["icdcodes"]))
    frame["trial_text"] = [" ".join(c + d + g + i) for c, d, g, i in tokens]

    criteria = frame["criteria"].fillna("")
    drugs_lower = frame["drugs"].fillna("").str.lower()
    basic = np.column_stack([
        np.log1p(criteria.str.len()), np.log1p(criteria.str.count("\n")),
        [len(flatten_list_text(x)) for x in frame["drugs"]], [len(flatten_list_text(x)) for x in frame["diseases_cleaned"]],
        drugs_lower.str.contains("placebo").astype(int), frame["matched_drugs"].notna().astype(int)])
    phase_flags = np.column_stack([(frame["phase"] == p).values for p in PHASES]).astype(float)
    frame.attrs["boost_features"] = np.hstack([basic, phase_flags, frame[["combined"]].values]).astype(float)

    categories = sorted((parts["train"]["phase"] + " | " + parts["train"]["phase_detail"]).unique())
    pair = (frame["phase"] + " | " + frame["phase_detail"]).values
    frame.attrs["category_onehot"] = np.column_stack([pair == c for c in categories]).astype(float) * 10.0
    return frame


def _rows(frame, splits):
    splits = [splits] if isinstance(splits, str) else list(splits)
    return np.flatnonzero(frame["split"].isin(splits).values)


def _tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"\S+", lowercase=False)


def tfidf_regression(frame, fit_rows, eval_rows, C=2.0):
    text, onehot, y = frame["trial_text"].values, frame.attrs["category_onehot"], frame["label"].values
    vec = _tfidf()
    X_fit = hstack([vec.fit_transform(text[fit_rows]), csr_matrix(onehot[fit_rows])]).tocsr()
    X_eval = hstack([vec.transform(text[eval_rows]), csr_matrix(onehot[eval_rows])]).tocsr()
    return LogisticRegression(C=C, max_iter=5000).fit(X_fit, y[fit_rows]).predict_proba(X_eval)[:, 1]


def boosting(frame, fit_rows, eval_rows, seed=0):
    text, feats, y = frame["trial_text"].values, frame.attrs["boost_features"], frame["label"].values
    vec, svd = _tfidf(), TruncatedSVD(100, random_state=seed)
    X_fit = np.hstack([svd.fit_transform(vec.fit_transform(text[fit_rows])), feats[fit_rows]])
    X_eval = np.hstack([svd.transform(vec.transform(text[eval_rows])), feats[eval_rows]])
    model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=40,
                                           max_features=0.5, random_state=seed)
    return model.fit(X_fit, y[fit_rows]).predict_proba(X_eval)[:, 1]


def logit_average(first, second, first_weight=0.7):
    clip = lambda p: np.clip(p, 1e-6, 1 - 1e-6)
    return expit(first_weight * logit(clip(first)) + (1 - first_weight) * logit(clip(second)))


def predict_midterm(frame, fit="train", predict="val", n_seeds=5):
    """Fit the final Midterm blend on the `fit` split(s) and return probabilities for the `predict` split."""
    fit_rows, eval_rows = _rows(frame, fit), _rows(frame, predict)
    regression = tfidf_regression(frame, fit_rows, eval_rows)
    boosted = np.mean([boosting(frame, fit_rows, eval_rows, seed=s) for s in range(n_seeds)], axis=0)
    return logit_average(regression, boosted, 0.7)
