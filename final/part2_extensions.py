"""Reproducible extensions to the submitted Part 2 blend."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit, logit
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

import midterm_model as mm
import part2_features as pf
from part2_final import (
    FINAL_DIR, SELECTED_MODEL, aligned_embeddings, candidates, components, data_directory,
    kaggle_submission,
)
from part2_sweep import schemes

FIXED_FOLLOW_UP = "C4 + normalized linear"
UNCALIBRATED_SUBMISSION = "part2_c4_embedding_uncalibrated.csv"


def lexical_documents(frame):
    exclusion = frame["criteria"].fillna("").str.split(
        r"(?i)exclusion criteria\s*:?", n=1, regex=True
    )
    return {
        "inclusion": exclusion.str[0].map(lambda value: " ".join(mm.word_tokens(value))),
        "exclusion": exclusion.str[1].fillna("").map(lambda value: " ".join(mm.word_tokens(value))),
        "diseases": frame["diseases_cleaned"].map(
            lambda value: " ".join(mm.word_tokens(" ".join(mm.flatten_list_text(value))))
        ),
        "drugs": frame["drugs"].map(
            lambda value: " ".join(mm.word_tokens(" ".join(mm.flatten_list_text(value))))
        ),
    }


def text_block(documents, fit, evaluate, vectorizer, weight):
    return (
        vectorizer.fit_transform(documents.iloc[fit]) * weight,
        vectorizer.transform(documents.iloc[evaluate]) * weight,
    )


def predict_lr(blocks, labels, strength):
    training, evaluation = zip(*blocks)
    model = LogisticRegression(C=strength, max_iter=5000)
    model.fit(hstack(training, format="csr"), labels)
    return model.predict_proba(hstack(evaluation, format="csr"))[:, 1]


def lexical_variants(frame, fit, evaluate, documents):
    y = frame["label"].to_numpy()[fit]
    main_text = text_block(frame["trial_text"], fit, evaluate, mm._tfidf(), 1)
    phase = frame.attrs["category_onehot"]
    base = [main_text, (csr_matrix(phase[fit]), csr_matrix(phase[evaluate]))]
    extra = [
        text_block(text, fit, evaluate, mm._tfidf(), weight)
        for text, weight in zip(documents.values(), (0.5, 0.5, 0.35, 0.35), strict=True)
    ]
    lex = {
        "original C2": predict_lr(base, y, 2),
        "original C4": predict_lr(base, y, 4),
        "original C8": predict_lr(base, y, 8),
        "separate fields": predict_lr(base + extra, y, 2),
    }
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=30000,
        sublinear_tf=True, dtype=np.float32,
    )
    char = text_block(frame["trial_text"], fit, evaluate, vectorizer, 0.5)
    lex["characters"] = predict_lr(base + [char], y, 2)
    lex["separate fields + characters"] = predict_lr(base + extra + [char], y, 2)
    return lex


def probability_logit(probabilities):
    return logit(np.clip(probabilities, 1e-6, 1 - 1e-6))


def embedding_variants(frame, fit, evaluate, embeddings):
    y = frame["label"].to_numpy()[fit]
    phase = frame.attrs["category_onehot"] / 5.0
    training, evaluation = embeddings[fit], embeddings[evaluate]
    representations = {"normalized linear": (training, evaluation)}
    for gamma in (1, 3):
        kernel = Nystroem(kernel="rbf", gamma=gamma, n_components=768, random_state=0, n_jobs=1)
        representations[f"RBF gamma {gamma}"] = (
            kernel.fit_transform(training), kernel.transform(evaluation)
        )
    probabilities = {}
    for name, (train, val) in representations.items():
        for strength in (2, 10):
            model = LogisticRegression(C=strength, max_iter=2000)
            model.fit(np.hstack([train, phase[fit]]), y)
            probabilities[f"{name} C{strength}"] = model.predict_proba(
                np.hstack([val, phase[evaluate]])
            )[:, 1]
    return probabilities


def phase_variants(frame, fit, evaluate):
    y = frame["label"].to_numpy()[fit]
    phase = frame.attrs["category_onehot"]
    phase_names = frame["phase"].to_numpy()
    text_fit, text_eval = text_block(frame["trial_text"], fit, evaluate, mm._tfidf(), 1)
    base = [(text_fit, text_eval), (csr_matrix(phase[fit]), csr_matrix(phase[evaluate]))]
    interactions = [
        (text_fit.multiply((phase_names[fit] == name)[:, None]),
         text_eval.multiply((phase_names[evaluate] == name)[:, None]))
        for name in mm.PHASES
    ]
    predictions = {}
    for strength in (2, 4):
        predictions[f"original C{strength}"] = predict_lr(base, y, strength)
        for weight in (0.25, 0.5):
            extra = [(train * weight, val * weight) for train, val in interactions]
            predictions[f"phase text x{weight:g}, C{strength}"] = predict_lr(base + extra, y, strength)
    return predictions


def tree_variants(frame, fit, evaluate, embeddings):
    from catboost import CatBoostClassifier

    text_fit, text_eval = text_block(frame["trial_text"], fit, evaluate, mm._tfidf(), 1)
    svd = TruncatedSVD(100, random_state=0)
    svd_fit, svd_eval = svd.fit_transform(text_fit), svd.transform(text_eval)
    counts = frame.attrs["boost_features"][:, :-1]
    train_parts = [svd_fit, counts[fit]]
    eval_parts = [svd_eval, counts[evaluate]]
    for field in np.split(embeddings, 4, axis=1):
        pca = PCA(24, random_state=0)
        train_parts.append(pca.fit_transform(field[fit]))
        eval_parts.append(pca.transform(field[evaluate]))
    y = frame["label"].to_numpy()[fit]
    probabilities = {}
    for depth in (4, 6):
        for name, size in (("text", 2), ("fieldwise PCA", len(train_parts))):
            model = CatBoostClassifier(
                depth=depth, iterations=500, learning_rate=0.04, l2_leaf_reg=5,
                verbose=False, allow_writing_files=False, thread_count=3, random_seed=0,
            )
            model.fit(np.hstack(train_parts[:size]), y)
            probabilities[f"{name} depth {depth}"] = model.predict_proba(
                np.hstack(eval_parts[:size])
            )[:, 1]
    return probabilities


def blended_predictions(frame, fit, evaluate, reference, experiment, features):
    predictions = {"B": reference[SELECTED_MODEL].to_numpy()}
    reference_logit = probability_logit(predictions["B"])
    if experiment == "trees":
        for name, probability in tree_variants(frame, fit, evaluate, features).items():
            predictions[name] = probability
            predictions[f"B + {name}"] = expit(0.8 * reference_logit + 0.2 * probability_logit(probability))
        return predictions
    if experiment == "lexical":
        candidates = lexical_variants(frame, fit, evaluate, features)
        original = candidates.pop("original C2")
        weight = 0.56
    elif experiment == "phase":
        candidates = phase_variants(frame, fit, evaluate)
        original = candidates.pop("original C2")
        weight = 0.56
    else:
        candidates = embedding_variants(frame, fit, evaluate, features)
        original = reference["MLP alone"]
        weight = 0.2
    original_logit = probability_logit(original)
    for variant, probability in candidates.items():
        for fraction in (0.5, 1.0):
            update = weight * fraction * (probability_logit(probability) - original_logit)
            predictions[f"{variant} ({fraction:g})"] = expit(reference_logit + update)
    return predictions


def normalized_fields(embeddings):
    return np.hstack([normalize(part) for part in np.split(embeddings, 4, axis=1)]) / 2


def shortlist(frame, fit, evaluate, embeddings):
    component_predictions = components(frame, embeddings, fit, evaluate)
    reference = candidates(component_predictions)[SELECTED_MODEL]
    ref_logit = probability_logit(reference)
    y = frame["label"].to_numpy()[fit]
    phase = frame.attrs["category_onehot"]
    text = text_block(frame["trial_text"], fit, evaluate, mm._tfidf(), 1)
    lexical = [text, (csr_matrix(phase[fit]), csr_matrix(phase[evaluate]))]
    original_lexical = probability_logit(component_predictions["lr"])
    emb_fit = np.hstack([normalized_fields(embeddings[fit]), phase[fit] / 5.0])
    emb_evaluate = np.hstack([normalized_fields(embeddings[evaluate]), phase[evaluate] / 5.0])
    model = LogisticRegression(C=10, max_iter=2000).fit(emb_fit, y)
    embed_delta = 0.1 * (
        probability_logit(model.predict_proba(emb_evaluate)[:, 1])
        - probability_logit(component_predictions["mlp"])
    )
    probabilities = {"B": reference, "normalized linear C10 (0.5)": expit(ref_logit + embed_delta)}
    for strength in (4, 8):
        lex_delta = 0.56 * (probability_logit(predict_lr(lexical, y, strength)) - original_lexical)
        probabilities[f"original C{strength} (1)"] = expit(ref_logit + lex_delta)
        probabilities[f"C{strength} + normalized linear"] = expit(ref_logit + lex_delta + embed_delta)
    return probabilities


def earlier_schemes(frame):
    train = frame["split"].eq("train")
    year = frame["start_year"]
    return {
        f"{first}-{last}": (
            np.flatnonzero(train & year.lt(first)),
            np.flatnonzero(train & year.between(first, last)),
        )
        for first, last in ((2008, 2009), (2010, 2010))
    }


STACK_COLUMNS = ["original C4 (1)", "original C8 (1)", "normalized linear C10 (0.5)"]


def design_deltas(predictions):
    base_logit = probability_logit(predictions["B"])
    deltas = np.column_stack([
        probability_logit(predictions[name]) - base_logit for name in STACK_COLUMNS
    ])
    return base_logit, deltas


def fit_stack(output_dir):
    holdouts = [pd.read_csv(output_dir / f"backtest_{scheme}.csv") for scheme in ("2008-2009", "2010-2010")]
    historical = pd.concat(holdouts, ignore_index=True)
    base_logit, deltas = design_deltas(historical)
    labels = historical["label"].to_numpy()

    def objective(weights):
        logits = base_logit + deltas @ weights
        loss = np.mean(np.logaddexp(0, logits) - labels * logits)
        return loss + 0.0005 * (weights @ weights)

    result = minimize(
        objective, np.zeros(len(STACK_COLUMNS)), method="SLSQP", bounds=[(0, 1)] * len(STACK_COLUMNS),
        constraints=[{"type": "ineq", "fun": lambda weights: 1 - weights[:2].sum()}],
        options={"ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def calibration_control(output_dir):
    historical = pd.concat([
        pd.read_csv(output_dir / f"backtest_{scheme}.csv") for scheme in ("2008-2009", "2010-2010")
    ], ignore_index=True)
    logits = probability_logit(historical["B"])
    y = historical["label"].to_numpy()
    calibration = {}
    for name, bounds in (("Scale only", [(0.25, 3), (0, 0)]),
                         ("Scale and intercept", [(0.25, 3), (-2, 2)])):
        def loss(params):
            adjusted = logits * params[0] + params[1]
            return np.mean(np.logaddexp(0, adjusted) - y * adjusted)

        fit = minimize(loss, [1, 0], bounds=bounds)
        if not fit.success:
            raise RuntimeError(fit.message)
        calibration[name] = fit.x

    rows = []
    for scheme in ("official", "forward"):
        predictions = pd.read_csv(output_dir / f"stacking_{scheme}.csv")
        logits = probability_logit(predictions["B"])
        y = predictions["label"]
        for name in ("B", "C4 + normalized linear", *calibration):
            scale, intercept = calibration.get(name, (np.nan, np.nan))
            proba = expit(scale * logits + intercept) if name in calibration else predictions[name]
            rows.append({"scheme": scheme, "candidate": name, "scale": scale, "intercept": intercept,
                         "log_loss": log_loss(y, proba), "roc_auc": roc_auc_score(y, proba)})
    scores = pd.DataFrame(rows)
    scores.to_csv(output_dir / "calibration_control_scores.csv", index=False)
    print(scores.round(5).to_string(index=False))


def calibration_replay(output_dir, export=False):
    early = pd.read_csv(output_dir / "backtest_2008-2009.csv")
    later = pd.read_csv(output_dir / "backtest_2010-2010.csv")
    models = ("B", FIXED_FOLLOW_UP)
    rows = []
    for scheme in ("2010-2010", "official", "forward"):
        if scheme == "2010-2010":
            fit, evaluate = early, later
        else:
            fit = pd.concat([early, later], ignore_index=True)
            evaluate = pd.read_csv(output_dir / f"stacking_{scheme}.csv")
        for name in models:
            train_logits = probability_logit(fit[name])
            y = fit["label"].to_numpy()

            def loss(params):
                adjusted = train_logits * params[0] + params[1]
                return np.mean(np.logaddexp(0, adjusted) - y * adjusted)

            calibration = minimize(loss, [1, 0], bounds=[(0.25, 3), (-2, 2)])
            if not calibration.success:
                raise RuntimeError(calibration.message)
            slope, intercept = calibration.x
            original = evaluate[name]
            calibrated = expit(slope * probability_logit(original) + intercept)
            evaluate[f"{name} calibrated"] = calibrated
            rows.append({"scheme": scheme, "model": name, "slope": slope, "intercept": intercept,
                         "original_loss": log_loss(evaluate["label"], original),
                         "calibrated_loss": log_loss(evaluate["label"], calibrated)})
        evaluate.to_csv(output_dir / f"replay_{scheme}.csv", index=False)
    scores = pd.DataFrame(rows)
    scores.to_csv(output_dir / "calibration_replay_scores.csv", index=False)
    print(scores.round(5).to_string(index=False))
    if export:
        source = pd.read_csv(output_dir / UNCALIBRATED_SUBMISSION)
        row = scores[(scores["scheme"] == "forward") & (scores["model"] == FIXED_FOLLOW_UP)].iloc[0]
        source["label"] = expit(row.slope * probability_logit(source["label"]) + row.intercept)
        template = pd.read_csv(data_directory() / "sample_submission.csv")
        submission = kaggle_submission(source, template, candidate="label")
        submission.to_csv(output_dir / "part2_c4_embedding_calibrated.csv", index=False)
        print(f"Exported {len(submission):,} calibrated probabilities")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--experiment", choices=("lexical", "kernel", "trees", "backtest", "phase", "stacking", "calibration", "replay"), default="lexical")
    parser.add_argument("--export-candidate", help="Refit a named stacking candidate on train and val")
    parser.add_argument("--export-calibrated", action="store_true",
                        help="Calibrate the previously refit C4 plus embedding candidate")
    args = parser.parse_args()
    if args.export_calibrated and args.experiment != "replay":
        parser.error("--export-calibrated requires --experiment replay")
    if args.export_candidate and args.experiment != "stacking":
        parser.error("--export-candidate requires --experiment stacking")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.experiment == "calibration":
        calibration_control(args.output_dir)
        return
    if args.experiment == "replay":
        calibration_replay(args.output_dir, export=args.export_calibrated)
        return
    data_dir = data_directory()
    frame = pf.load_frame(data_dir)
    if args.experiment == "phase":
        features = None
    elif args.experiment == "lexical":
        features = lexical_documents(frame)
    else:
        features = aligned_embeddings(frame)
        if args.experiment not in ("backtest", "stacking"):
            features = normalized_fields(features)
    splits = earlier_schemes(frame) if args.experiment == "backtest" else schemes(frame)
    if args.experiment == "stacking":
        weights = fit_stack(args.output_dir)
        pd.Series(weights, index=STACK_COLUMNS, name="weight").to_csv(args.output_dir / "stack_weights.csv")
        print("Learned weights:", dict(zip(STACK_COLUMNS, weights, strict=True)), flush=True)
    if args.export_candidate:
        split = frame["split"]
        splits = {"test": (np.flatnonzero(split.isin(["train", "val"])), np.flatnonzero(split.eq("test")))}
    rows = []
    with threadpool_limits(limits=3):
        for scheme, (fit, evaluate) in splits.items():
            ids = frame["ID"].iloc[evaluate].to_numpy()
            y = frame["label"].iloc[evaluate].to_numpy()
            train_trials = set(frame["trial_id"].iloc[fit])
            assert train_trials.isdisjoint(frame["trial_id"].iloc[evaluate])
            if args.experiment in ("backtest", "stacking"):
                predictions = shortlist(frame, fit, evaluate, features)
                if args.experiment == "stacking":
                    base_logit, deltas = design_deltas(predictions)
                    predictions["older-holdout stack"] = expit(base_logit + deltas @ weights)
            else:
                reference = pd.read_csv(FINAL_DIR / "results" / f"final_preds_{scheme}.csv")
                reference = reference.set_index("ID").loc[ids]
                np.testing.assert_array_equal(y, reference["label"])
                predictions = blended_predictions(frame, fit, evaluate, reference, args.experiment, features)
            if scheme == "test":
                template = pd.read_csv(data_dir / "sample_submission.csv")
                prediction_frame = pd.DataFrame({"ID": ids, **predictions})
                submission = kaggle_submission(prediction_frame, template, args.export_candidate)
                filename = (UNCALIBRATED_SUBMISSION if args.export_candidate == FIXED_FOLLOW_UP
                            else "part2_experimental_candidate.csv")
                submission.to_csv(args.output_dir / filename, index=False)
                print(f"Exported {len(submission):,} probabilities for {args.export_candidate!r}")
                return
            for name, probability in predictions.items():
                rows.append({"scheme": scheme, "candidate": name, "log_loss": log_loss(y, probability),
                             "roc_auc": roc_auc_score(y, probability)})
            pd.DataFrame({"ID": ids, "label": y, **predictions}).to_csv(
                args.output_dir / f"{args.experiment}_{scheme}.csv", index=False
            )
            print(f"Completed {scheme}", flush=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(args.output_dir / f"{args.experiment}_scores.csv", index=False)
    print(scores.pivot(index="candidate", columns="scheme", values=["log_loss", "roc_auc"]).round(5))


if __name__ == "__main__":
    main()
