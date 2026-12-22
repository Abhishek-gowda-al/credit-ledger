"""Reproduce the model, operating threshold, and evaluation report."""
import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix,
    precision_recall_curve, roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from features import MODEL, ROOT, contributions, encode


def best_cutoff(actual, scores):
    precision, recall, cutoffs = precision_recall_curve(actual, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(cutoffs[np.argmax(f1[:-1])])


def operating_point(actual, scores, threshold):
    matrix = confusion_matrix(actual, scores >= threshold, labels=[0, 1])
    _, fp, fn, tp = matrix.ravel().tolist()
    return {
        "threshold": threshold,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "confusion_matrix": matrix.tolist(),
    }


def evaluate(actual, scores, threshold):
    return {
        **operating_point(actual, scores, threshold),
        "roc_auc": float(roc_auc_score(actual, scores)),
        "average_precision": float(average_precision_score(actual, scores)),
        "brier_score": float(brier_score_loss(actual, scores)),
    }


def paired_interval(actual, boosted, baseline):
    # Reuse each bootstrap draw for both models to preserve paired outcomes.
    rng = np.random.default_rng(42)
    gains = []
    for _ in range(2000):
        rows = rng.integers(len(actual), size=len(actual))
        target = actual[rows]
        positives = target.sum()
        scores = []
        for prediction in (boosted[rows], baseline[rows]):
            hits = np.count_nonzero(prediction & target)
            scores.append(2 * hits / max(positives + prediction.sum(), 1))
        gains.append(scores[0] - scores[1])
    return np.quantile(gains, [0.025, 0.975]).tolist()


def main():
    raw = pd.read_csv(ROOT / "credit_risk_dataset.csv")
    df = raw.drop_duplicates().query(
        "18 <= person_age <= 100 and person_income > 0 and loan_amnt > 0"
    )
    length = df.person_emp_length
    df = df[length.isna() | (length.between(0, 60) & (length <= df.person_age))]
    X, y = encode(df.drop(columns="loan_status")), df.loan_status
    train, rest = train_test_split(X.index, test_size=0.30, stratify=y, random_state=42)
    val, test = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=42)
    booster = xgb.train(
        dict(objective="binary:logistic", max_depth=4, eta=0.08, seed=42,
             tree_method="hist", nthread=2),
        xgb.DMatrix(X.loc[train], label=y.loc[train]), num_boost_round=240)
    validation_scores = booster.predict(xgb.DMatrix(X.loc[val]))
    baseline = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    baseline.fit(X.loc[train], y.loc[train])
    baseline_validation = baseline.predict_proba(X.loc[val])[:, 1]
    threshold = best_cutoff(y.loc[val], validation_scores)
    baseline_threshold = best_cutoff(y.loc[val], baseline_validation)

    test_matrix = xgb.DMatrix(X.loc[test])
    scores = booster.predict(test_matrix)
    baseline_scores = baseline.predict_proba(X.loc[test])[:, 1]
    actual = y.loc[test].to_numpy()
    effects, _ = contributions(booster, test_matrix)
    report = {
        "raw_rows": len(raw),
        "cleaned_rows": len(df),
        "train": len(train),
        "validation": len(val),
        "test": len(test),
        "default_rate": float(actual.mean()),
        **evaluate(actual, scores, threshold),
        "logistic_regression": evaluate(actual, baseline_scores, baseline_threshold),
        "threshold_comparison": [
            operating_point(actual, scores, cutoff)
            for cutoff in (0.20, threshold, 0.50)
        ],
        "paired_f1_gain_95pct": paired_interval(
            actual, scores >= threshold, baseline_scores >= baseline_threshold
        ),
        "mean_absolute_shap": effects.abs().mean().sort_values(ascending=False).to_dict(),
    }
    MODEL.mkdir(exist_ok=True)
    booster.save_model(MODEL / "booster.json")
    (MODEL / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
