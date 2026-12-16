"""Reproduce the model, operating threshold, and evaluation report."""
import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from features import MODEL, ROOT, contributions, encode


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
    p, r, cutoffs = precision_recall_curve(y.loc[val], validation_scores)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    threshold = float(cutoffs[np.argmax(f1)])
    test_matrix = xgb.DMatrix(X.loc[test])
    scores = booster.predict(test_matrix)
    labels = scores >= threshold
    actual = y.loc[test]
    effects, _ = contributions(booster, test_matrix)
    report = dict(raw_rows=len(raw), cleaned_rows=len(df), train=len(train),
                  validation=len(val), test=len(test), threshold=threshold,
                  default_rate=float(actual.mean()), roc_auc=float(roc_auc_score(actual, scores)),
                  average_precision=float(average_precision_score(actual, scores)),
                  precision=float(precision_score(actual, labels)), recall=float(recall_score(actual, labels)),
                  f1=float(f1_score(actual, labels)), confusion_matrix=confusion_matrix(actual, labels).tolist(),
                  mean_absolute_shap=effects.abs().mean().sort_values(ascending=False).to_dict())
    MODEL.mkdir(exist_ok=True)
    booster.save_model(MODEL / "booster.json")
    (MODEL / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
