from pathlib import Path

import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model"
CATEGORIES = {
    "person_home_ownership": ["RENT", "OWN", "MORTGAGE", "OTHER"],
    "loan_intent": ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"],
    "loan_grade": list("ABCDEFG"),
    "cb_person_default_on_file": ["Y", "N"],
}


def encode(frame):
    frame = frame.copy()
    for name, choices in CATEGORIES.items():
        if not frame[name].isin(choices).all():
            raise ValueError(f"Unsupported category in {name}")
        frame[name] = pd.Categorical(frame[name], categories=choices)
    return pd.get_dummies(frame, columns=list(CATEGORIES), dtype=float).sort_index(axis=1)


def contributions(booster, matrix):
    values = booster.predict(matrix, pred_contribs=True)
    encoded = pd.DataFrame(values[:, :-1], columns=matrix.feature_names)
    for field in CATEGORIES:
        columns = [col for col in encoded if col.startswith(field + "_")]
        encoded[field] = encoded[columns].sum(axis=1)
        encoded.drop(columns=columns, inplace=True)
    return encoded, values[:, -1]
