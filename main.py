import json
from typing import Literal

import pandas as pd
import xgboost as xgb
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator

from features import MODEL, ROOT, contributions, encode

app = FastAPI(title="Credit Ledger", version="1.0")
booster = xgb.Booster(params={"nthread": 2})
booster.load_model(MODEL / "booster.json")
threshold = json.loads((MODEL / "evaluation.json").read_text())["threshold"]


class LoanApplication(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    person_age: int = Field(ge=18, le=100)
    person_income: float = Field(gt=0)
    person_home_ownership: Literal["RENT", "OWN", "OTHER", "MORTGAGE"]
    person_emp_length: float = Field(ge=0, le=60)
    loan_intent: Literal["PERSONAL", "EDUCATION", "VENTURE", "MEDICAL", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_amnt: float = Field(gt=0)
    loan_int_rate: float = Field(ge=0, le=40)
    loan_percent_income: float = Field(ge=0, le=1)
    cb_person_default_on_file: Literal["Y", "N"]
    cb_person_cred_hist_length: int = Field(ge=0, le=60)

    @model_validator(mode="after")
    def check_lengths(self):
        if max(self.person_emp_length, self.cb_person_cred_hist_length) > self.person_age:
            raise ValueError("Employment and credit history cannot exceed applicant age.")
        return self


@app.post("/predict")
def predict(data: LoanApplication):
    matrix = xgb.DMatrix(encode(pd.DataFrame([data.model_dump()])), nthread=1)
    score = float(booster.predict(matrix)[0])
    effects, base = contributions(booster, matrix)
    decision = int(score >= threshold)
    return {"default_probability": score, "default_prediction": decision,
            "threshold": threshold, "Result": "High Risk" if decision else "Low Risk",
            "base_log_odds": float(base[0]), "shap_log_odds": effects.iloc[0].to_dict()}


app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")
