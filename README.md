# Credit Ledger

Estimate default risk for a sample loan and see which three application fields most influenced the prediction. The web form and FastAPI endpoint use the same trained XGBoost model. Try the prefilled application with **Assess risk** to see a **Low Risk** label and **2.6%** estimated default probability (2.63% to two decimals).

[Open the live demo](https://credit-ledger-vl88.onrender.com/) · [Explore the prediction API](https://credit-ledger-vl88.onrender.com/docs)

The demo runs on Render's free plan. The first visit after inactivity can take longer while the server starts.

## Model comparison

On the same 4,862 held-out applications, **XGBoost detected 61 more defaults and raised 342 fewer false alarms** than logistic regression. The test set contained 1,063 defaults (21.9%). Each model used its own cutoff chosen on validation data to maximize F1.

| Model | Cutoff | ROC-AUC | Average precision | Precision | Recall | F1 | Brier score ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 34.62% | 0.8613 | 0.7042 | 65.1% | 67.6% | 0.6633 | 0.1063 |
| **XGBoost** | **42.23%** | **0.9408** | **0.8926** | **94.7%** | **73.4%** | **0.8267** | **0.0560** |

The **0.1634 F1 gain** had a 95% paired bootstrap interval of **0.1450 to 0.1829**. Each of 2,000 draws resampled the same test rows for both models, with the fitted models and cutoffs fixed. This interval captures test-sample variability on one split. The Brier score measures mean squared probability error, where lower is better.

## How the cutoff changes errors

| XGBoost cutoff | Defaults detected | Missed defaults | False alarms | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20% | 857 | 206 | 306 | 73.7% | 80.6% | 0.7700 |
| **42.23% (deployed)** | **780** | **283** | **44** | **94.7%** | **73.4%** | **0.8267** |
| 50% | 763 | 300 | 20 | 97.4% | 71.8% | 0.8267 |

At 42.23% and 50%, F1 rounds to the same value. The deployed cutoff catches **17 additional defaults** at the cost of **24 additional false alarms**. Lowering it further to 20% catches another 77 defaults and adds 262 false alarms. The two fixed cutoffs illustrate sensitivity. Only validation data determined the deployed cutoff.

F1 balances precision and recall when error costs are unknown. Real lending decisions would require explicit costs, calibration checks and subgroup analysis. The demo uses benchmark data and is intended for sample applications. [Full metrics and confusion matrices](model/evaluation.json)

## Run the app locally

Install 64-bit Python 3.12 and Git. The reference environment uses Python 3.12.10. The repository includes the trained model and its classification threshold, so you can start the app immediately after installing its runtime dependencies.

```sh
git clone https://github.com/Abhishek-gowda-al/credit-ledger.git
cd credit-ledger
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app
```

**macOS or Linux**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn main:app
```

Open [the local form](http://127.0.0.1:8000/) or [the local API docs](http://127.0.0.1:8000/docs). In the docs, expand **POST /predict**, select **Try it out**, paste the contents of [example.json](example.json), then select **Execute**.

## Verify a running deployment

In a second terminal in the project directory, use Python 3.12 to run the checks below. The verification script uses only the Python standard library. On Windows, you can use `py -3.12` in place of `python`.

```sh
python verify.py http://127.0.0.1:8000
python verify.py https://credit-ledger-vl88.onrender.com
```

The checks load the UI, CSS, JavaScript and API docs, submit two applications, and verify that a negative income returns HTTP 422. They also confirm that the baseline plus all eleven TreeSHAP contributions reconstructs each prediction after converting log-odds to probability.

| Sample application | Expected score | Label |
| --- | ---: | --- |
| Included example | 2.63% | Low Risk |
| Same example with income 24,000, principal 14,400, ratio 0.60, grade F and interest 21% | 98.70% | High Risk |

## Reproduce the model and evaluation

1. Download and extract the public [Credit Risk Dataset archive](https://www.kaggle.com/api/v1/datasets/download/laotse/credit-risk-dataset). Put `credit_risk_dataset.csv` alongside `train.py`. The reference CSV has 32,581 rows and SHA-256 `ce3c6d2167717bf1627d1c0c81cbccd28323cd4aa7b96d542599366d5ff6aac8` before any line-ending conversion. [Dataset description](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)
2. Use the project environment created above. On Windows run the commands below. On macOS or Linux, substitute `.venv/bin/python` for `.\.venv\Scripts\python.exe`.
3. The script fits both models and regenerates the XGBoost model and evaluation report in `model/`. Compare `logistic_regression`, `threshold_comparison` and `paired_f1_gain_95pct` in the report with the tables above. Confusion matrices use rows for actual classes and columns for predicted classes, ordered 0 then 1. Restart Uvicorn to serve the regenerated model and rerun the verification script.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv\Scripts\python.exe train.py
```

Cleaning removes duplicate records and invalid ages, employment lengths, incomes and loan amounts. Both models use the same 11 inputs and one-hot encoding. Logistic regression uses median imputation with missingness indicators and standardization fitted on the training split. XGBoost handles missing values directly and uses 240 boosting rounds. Two stratified splits with seed 42 allocate 22,686 records to training, 4,861 to threshold selection and 4,862 to testing. The cutoff of 0.42229551 maximizes validation F1.

## Deploy your own copy

Create a Render Blueprint from your copy of this repository. The included [Render configuration](render.yaml) selects a free Python web service, installs `requirements.txt` and runs `uvicorn main:app --host 0.0.0.0 --port $PORT`. When the service is live, run `python verify.py https://YOUR-SERVICE.onrender.com` with the address assigned by Render.
