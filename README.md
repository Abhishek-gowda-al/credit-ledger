# Credit Ledger

Estimate default risk for a sample loan and see which three application fields most influenced the prediction. The web form and FastAPI endpoint use the same trained XGBoost model. Try the prefilled application with **Assess risk** to see a **Low Risk** label and **2.6%** estimated default probability (2.63% to two decimals).

[Open the live demo](https://credit-ledger-vl88.onrender.com/) · [Explore the prediction API](https://credit-ledger-vl88.onrender.com/docs)

The demo runs on Render's free plan. The first visit after inactivity can take longer while the server starts.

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
3. The script regenerates the two files in `model/`. Restart Uvicorn to serve the regenerated model and rerun the verification script.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv\Scripts\python.exe train.py
```

Cleaning removes duplicate records and invalid ages, employment lengths, incomes and loan amounts. XGBoost handles missing numeric values. Training uses 240 boosting rounds. Two stratified splits with seed 42 allocate 22,686 records to training, 4,861 to threshold selection and 4,862 to testing. The cutoff of 0.42229551 maximizes validation F1.

| Held-out metric | Result |
| --- | ---: |
| ROC-AUC | 0.9408 |
| Average precision | 0.8926 |
| Precision | 0.9466 |
| Recall | 0.7338 |
| F1 | 0.8267 |

The model flagged 780 of 1,063 defaults and produced 44 false positives. These results measure performance on one random split of the benchmark dataset. Calibration on real applicants and fairness across groups have not been evaluated. Use sample applications for the demo. [Full evaluation results](model/evaluation.json)

## Deploy your own copy

Create a Render Blueprint from your copy of this repository. The included [Render configuration](render.yaml) selects a free Python web service, installs `requirements.txt` and runs `uvicorn main:app --host 0.0.0.0 --port $PORT`. When the service is live, run `python verify.py https://YOUR-SERVICE.onrender.com` with the address assigned by Render.
