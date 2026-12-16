"""Check a running Credit Ledger server using only the Python standard library."""
import json
import math
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8000"


def score(application):
    request = Request(BASE + "/predict", data=json.dumps(application).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=15) as response:
        return json.load(response)


def main():
    for path in ["/", "/style.css", "/script.js", "/docs", "/openapi.json"]:
        with urlopen(BASE + path, timeout=120 if path == "/" else 15) as response:
            assert response.status == 200
    sample = json.loads(Path(__file__).with_name("example.json").read_text())
    higher = dict(sample, person_income=24000, loan_amnt=14400,
                  loan_percent_income=0.60, loan_grade="F", loan_int_rate=21)
    for application, expected in [(sample, 0), (higher, 1)]:
        result = score(application)
        probability = result["default_probability"]
        assert result["default_prediction"] == int(probability >= result["threshold"]) == expected
        assert set(result["shap_log_odds"]) == set(application)
        margin = result["base_log_odds"] + sum(result["shap_log_odds"].values())
        assert math.isclose(probability, 1 / (1 + math.exp(-margin)), abs_tol=1e-5)
        print(f'{result["Result"]} at {probability:.2%}. SHAP reconstruction passed.')
    try:
        score(dict(sample, person_income=-1))
    except HTTPError as error:
        assert error.code == 422
    else:
        raise AssertionError("Invalid income was accepted")
    print("Web assets, API documentation and input validation passed.")


if __name__ == "__main__":
    main()
