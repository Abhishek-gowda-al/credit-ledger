# Credit Ledger

Explore a sample loan application in the browser to see its estimated default probability and the three strongest SHAP contributions. This portfolio demo combines FastAPI, XGBoost and a pre-trained model.

## Run locally

Use Python 3.12. Create and activate a virtual environment, then run:

```sh
python -m pip install -r requirements.txt
python -m uvicorn main:app
```

Open http://127.0.0.1:8000 and select **Assess risk**. The prefilled application returns **Low Risk** at **2.63%**. Interactive API documentation is available at `/docs`.

## Model

On 4,862 held-out loan records, the model achieved 0.941 ROC-AUC and 0.827 F1. A separate validation split determined the decision threshold. The evaluation file includes full-precision metrics and global feature rankings. Local SHAP contributions are returned in log-odds. The model is a benchmark demonstration for sample applications.

Training data source: [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset).

## Deploy

Create a Render Blueprint from this repository. The included configuration defines a free Python web service and starts Uvicorn on the port assigned by Render.
