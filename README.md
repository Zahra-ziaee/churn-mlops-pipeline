# Telecom Customer Churn | MLOps-Style ML Pipeline

An end-to-end **machine learning portfolio project** for estimating telecom customer churn risk: data preparation, leakage-aware feature selection, stratified cross-validation, a saved model, a validated prediction API, and an interactive user interface.


**Tech stack:** Python · pandas · scikit-learn · FastAPI · Pydantic · Streamlit · pytest · Joblib · Docker · GitHub Actions · Render


> **Scope:** This is a deployed MLOps-style portfolio prototype,
> not a fully validated production system. Automated tests run
> through GitHub Actions CI, and the containerized FastAPI service
> is deployed on Render. Prospective validation, production
> monitoring, and model drift detection remain future work.


## Live API Demo

The Customer Churn Prediction API is deployed on
Render using Docker and FastAPI.

- **Live API:** https://zahra-churn-api.onrender.com
- **Swagger UI:** https://zahra-churn-api.onrender.com/docs
- **Health Check:** https://zahra-churn-api.onrender.com/health

### Deployment Validation

The deployed API was successfully tested with a
sample customer through the POST /predict endpoint.

- HTTP Status: 200 OK
- Churn Probability: 14.70%
- Decision Threshold: 0.30
- Prediction: 0
- Risk Label: Low Risk

The online prediction matched the local Docker
prediction exactly for the tested input.

**Note:** The API runs on Render's free tier.
The first request after inactivity may take longer
because the service can spin down.


## Highlights

- **25 input features** in the current Gradient Boosting model and API, reduced from an earlier 32-feature configuration.
- Imputation, scaling, and one-hot encoding inside a scikit-learn `Pipeline`.
- Feature-group ablation evaluated with **training-only stratified 3-fold cross-validation**.
- An illustrative **0.30 decision threshold** explored using training-only out-of-fold predictions.
- Fixed-threshold comparison on the existing test split, reporting accuracy, precision, recall, F1, ROC-AUC, average precision, and confusion-matrix counts.
- FastAPI `POST /predict` with Pydantic input validation; a Streamlit interface calling the same Python prediction function directly.
- **12 automated tests passed locally** at the latest reported run.

## Architecture

```text
            Maven Analytics telecom churn CSV
                         |
               Target and data cleaning
                         |
              Stratified train/test split
                         |
          Training-only feature-group CV
          and out-of-fold threshold analysis
                         |
         scikit-learn preprocessing Pipeline
               + Gradient Boosting
                         |
            25-feature Joblib artifact
                         |
                   src/predict.py
             (score + threshold 0.30)
                    /           \
                   /             \
        FastAPI POST /predict   Streamlit form
          (HTTP service)      (direct Python call)
```

The training and inference pathways share the saved preprocessing/model pipeline. Streamlit does **not** make an HTTP request to FastAPI.

## Repository Layout

```text
churn-mlops-pipeline/
├── api/
│   └── main.py                         # FastAPI endpoints and 25-field schema
├── app/
│   └── streamlit_app.py                # Customer input form and risk display
├── data/
│   ├── raw/                            # Local dataset; not committed
│   └── processed/                      # Generated data; not committed
├── models/
│   ├── churn_model.joblib              # Historical model artifact
│   └── churn_model_25features.joblib   # Current inference artifact
├── results/
│   ├── metrics.csv                     # Historical 32-feature metrics
│   ├── metrics_25features.csv          # 25-feature metrics at threshold 0.50
│   └── threshold_comparison_25features.csv
├── screenshots/
│   ├── fastapi_swagger_docs.png
│   ├── streamlit_churn_input_form.png
│   ├── streamlit_customer_fields.png
│   └── streamlit_churn_prediction_result.png
├── src/
│   ├── __init__.py
│   ├── config.py                        # Paths, model settings and threshold
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   ├── evaluation.py
│   ├── threshold_report.py             # Reproducible two-threshold report
│   └── utils.py
├── tests/
│   ├── test_api.py
│   ├── test_prediction.py
│   ├── test_threshold.py
│   └── test_threshold_report.py
├── check_financial_features.py        # Training-only financial ablation
├── check_geography_cv.py              # Training-only feature-group CV
├── check_threshold_cv.py              # Training-only OOF threshold analysis
├── train_reduced_model.py             # Train the 25-feature model artifact
├── main.py                             # General training entry point
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset and Target

The project uses the **Maven Analytics Telecom Customer Churn** dataset. The original local dataset has **7,043 records** and is expected at:

```text
data/raw/telecom_customer_churn.csv
```

The raw dataset is excluded from Git. Obtain it from the dataset provider before reproducing model training, feature-ablation studies, or test-set evaluation; check the provider's distribution terms.

The `Customer Status` field is converted to a binary target:

| Original status | Target `Churn` |
|---|---:|
| `Churned` | 1 |
| `Stayed` | 0 |
| `Joined` | 0 |

**Target-definition caveat:** This is a classification of recorded customer status, **not** a prospectively validated prediction of future churn within a specified horizon. A time-indexed dataset with observation and prediction windows would be required for a stronger forecasting claim.

## Preprocessing and Feature Selection

The data preparation code creates the target, applies domain-specific fills for selected service fields, and removes known identifiers or outcome-revealing fields. Within the model pipeline:

- Numeric features: median imputation and `StandardScaler`.
- Categorical features: most-frequent imputation and `OneHotEncoder(handle_unknown="ignore")`.

Because fitted preprocessing is inside the pipeline, statistics and encodings are fitted on the training portion of each training/CV run, not on its validation fold or held-out test data.

The project excludes `Customer ID`, `Churn Category`, `Churn Reason`, `Latitude`, `Longitude`, and the original `Customer Status` input. The reduced model also excludes seven candidates:

```text
City
Zip Code
Total Revenue
Total Charges
Total Refunds
Total Extra Data Charges
Total Long Distance Charges
```

The feature-ablation scripts retain these seven candidates initially, then compare feature groups using **training-only CV**. ZIP codes are treated as categories in those experiments rather than continuous quantities.

The cumulative financial features can be redundant: in this dataset, `Total Revenue` is calculated from several charge and refund fields. Redundancy alone is **not proof of leakage**. The intended production availability of every retained feature still needs temporal verification.

### Input Schema: 25 Required API Fields

The API uses the following snake_case field names; Streamlit exposes corresponding form controls:

| Customer profile | Services | Billing and contract |
|---|---|---|
| `gender` | `offer` | `contract` |
| `age` | `phone_service` | `paperless_billing` |
| `married` | `avg_monthly_long_distance_charges` | `payment_method` |
| `number_of_dependents` | `multiple_lines` | `monthly_charge` |
| `number_of_referrals` | `internet_service` | |
| `tenure_in_months` | `internet_type` | |
| | `avg_monthly_gb_download` | |
| | `online_security` | |
| | `online_backup` | |
| | `device_protection_plan` | |
| | `premium_tech_support` | |
| | `streaming_tv` | |
| | `streaming_movies` | |
| | `streaming_music` | |
| | `unlimited_data` | |

All 25 fields are required for `POST /predict`. Unexpected extra fields, unknown categorical values, non-finite numbers, and inconsistent phone/internet service inputs are rejected by the Pydantic schema. Use the exact category labels from Swagger, including `No Phone Service` and `No Internet Service`, and enter zero usage or related charges when the service is absent.

## Model and Evaluation

**Algorithm:** `GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42)` inside a scikit-learn preprocessing pipeline.

**Split:** Stratified 80% training / 20% test (`random_state=42`), resulting in **5,634 training** and **1,409 test** samples. The current inference artifact is:

```text
models/churn_model_25features.joblib
```

### Historical Test-Split Metrics at Threshold 0.50

| Metric | Historical: 32 features | Current: 25 features |
|---|---:|---:|
| Accuracy | 0.8460 | 0.8446 |
| Precision | 0.7357 | 0.7259 |
| Recall | 0.6551 | 0.6658 |
| F1-score | 0.6931 | 0.6946 |
| ROC-AUC | 0.9115 | 0.9058 |

For the 25-feature model at threshold 0.50, the confusion matrix is:

```text
                 Predicted 0  Predicted 1
Actual 0             941           94
Actual 1             125          249
```

The 25-feature model is simpler and has slightly higher recall and F1, but slightly lower accuracy, precision, and ROC-AUC than the historical 32-feature comparison. **It is not proven to be statistically superior.**

> **Evaluation independence:** This test split was consulted during historical exploratory work. Treat these as descriptive results on an existing, previously consulted split—not as an untouched final generalization estimate.

### Training-Only Feature-Group Ablation

Four configurations were compared with **stratified 3-fold CV on the 5,634 training samples**. Each fold fits a fresh preprocessing/model pipeline. The results below come from the corrected `check_geography_cv.py` experiment:

| Configuration | Features | Mean ROC-AUC | Mean Recall | Mean F1 |
|---|---:|---:|---:|---:|
| All features | 32 | 0.9078 | 0.6495 | 0.7001 |
| Without geography | 30 | 0.9088 | 0.6649 | 0.7020 |
| Without financial group | 27 | 0.9080 | 0.6528 | 0.7009 |
| **Without both groups** | **25** | **0.9092** | **0.6689** | **0.7050** |

The 25-feature configuration has the highest observed mean across these four configurations. Improvements are small, and this result does **not** establish statistical significance or eliminate earlier exploratory test-set exposure.

Reproduce the training-only comparisons after providing the raw dataset:

```cmd
.venv\Scripts\python.exe check_financial_features.py
.venv\Scripts\python.exe check_geography_cv.py
```

### Decision Threshold Selection: 0.30

The inference threshold is configured in `src/config.py`:

```python
DECISION_THRESHOLD = 0.30
```

The saved model generates a churn score using `predict_proba`; the threshold produces the binary prediction and the `High Risk` / `Low Risk` label. The thresholds were compared using **out-of-fold predictions generated from training data**, with stratified 3-fold CV in `check_threshold_cv.py`.

The previously recorded training-OOF comparison is:

| Threshold | Precision | Recall | F1 | Flagged training customers |
|---|---:|---:|---:|---:|
| 0.20 | 0.5697 | 0.8856 | 0.6934 | 2,324 |
| **0.30** | **0.6350** | **0.8214** | **0.7162** | **1,934** |
| 0.40 | 0.6904 | 0.7398 | 0.7142 | 1,602 |
| 0.50 | 0.7452 | 0.6689 | 0.7050 | 1,342 |
| 0.60 | 0.7959 | 0.5712 | 0.6651 | 1,073 |
| 0.70 | 0.8484 | 0.4341 | 0.5743 | 765 |

Among those **six candidate thresholds**, 0.30 had the highest observed OOF F1. The repository previously documented an **illustrative** cost expression:

```text
Illustrative cost = (1 × flagged customers) + (3 × missed churners)
```

These weights are **not empirically validated business costs**. The current `check_threshold_cv.py` prints precision, recall, F1, and confusion counts; it does not calculate or optimize that cost function. A deployed threshold would need real intervention costs, customer value, treatment effectiveness, contact capacity, and score calibration.

Run the training-only threshold comparison:

```cmd
.venv\Scripts\python.exe check_threshold_cv.py
```

### Threshold Comparison on the Existing Test Split

The saved **25-feature** model was evaluated on the same **1,409** test samples at two fixed decision thresholds. Results from `src/threshold_report.py`:

| Metric | Threshold 0.50 | Threshold 0.30 |
|---|---:|---:|
| Accuracy | 0.8446 | 0.8176 |
| Precision | 0.7259 | 0.6191 |
| Recall | 0.6658 | 0.8128 |
| F1-score | 0.6946 | 0.7029 |
| True Positives (TP) | 249 | 304 |
| False Positives (FP) | 94 | 187 |
| False Negatives (FN) | 125 | 70 |
| True Negatives (TN) | 941 | 848 |

- **ROC-AUC:** 0.905788 (threshold-independent ranking metric).
- **Average Precision (AP):** 0.777534 (summary of the precision-recall curve; not a business operating-point metric).

Lowering the threshold from 0.50 to 0.30 identifies **55 additional actual churners** and reduces missed churners from **125 to 70**, at the cost of **93 extra false-positive alerts**. Flagged customers increase from **343 to 491**. Whether this trade-off is worthwhile depends on business costs and intervention effectiveness.

To regenerate the report without retraining or overwriting historical metrics:

```cmd
.venv\Scripts\python.exe -m src.threshold_report
```

Saved output:

```text
results/threshold_comparison_25features.csv
```

**Important limitation:** These fixed-threshold results describe the **existing, previously consulted test split**. They do not constitute fresh independent evaluation, prove that 0.30 is optimal for production, or establish that churn probabilities are calibrated.

## Run Locally (Windows CMD)

### 1. Clone and install

```cmd
git clone https://github.com/Zahra-ziaee/churn-mlops-pipeline.git
cd churn-mlops-pipeline
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Use a compatible Python 3.12 environment. The repository records `scikit-learn==1.8.0`, which matters for loading the saved Joblib artifact. Only load model files from trusted sources. GitHub Actions performs a clean-environment dependency check and test run. The Docker API deployment was exercised on Render.

### 2. Reproduce the reduced model (dataset required)

Place `telecom_customer_churn.csv` under `data/raw/` and run:

```cmd
.venv\Scripts\python.exe train_reduced_model.py
```

This trains using the training portion and writes `models/churn_model_25features.joblib`. **Caution:** Re-training replaces that model artifact. The general `main.py` entry point writes current model metrics to `results/metrics_25features.csv`, preserving historical 32-feature metrics in `results/metrics.csv`. Review changes before committing a retrained artifact or report.

If the committed model artifact is already available, the API and Streamlit app can perform inference without the raw dataset.

### 3. Run FastAPI

```cmd
.venv\Scripts\python.exe -m uvicorn api.main:app --reload
```

- Root: `http://127.0.0.1:8000/`
- Health: `http://127.0.0.1:8000/health`
- Swagger documentation: `http://127.0.0.1:8000/docs`

### 4. Run Streamlit

In another terminal:

```cmd
.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

The app normally runs at `http://localhost:8501`. It calls `src.predict.predict_churn` directly rather than communicating with the HTTP API.

### 5. Run tests

```cmd
.venv\Scripts\python.exe -m pytest -q
```

**Latest reported local run: 12 passed.** The existing suite covers prediction behavior, API validation and threshold boundary cases, as well as report correctness and preservation of historical metrics. This does not substitute for clean-environment, Docker, or deployed integration tests.

## API Usage

### `POST /predict`

Supply all 25 fields as JSON. Example request for an **illustrative customer**:

```json
{
  "gender": "Female",
  "age": 45,
  "married": "No",
  "number_of_dependents": 0,
  "number_of_referrals": 0,
  "tenure_in_months": 3,
  "offer": "No Offer",
  "phone_service": "Yes",
  "avg_monthly_long_distance_charges": 10.0,
  "multiple_lines": "No",
  "internet_service": "Yes",
  "internet_type": "Fiber Optic",
  "avg_monthly_gb_download": 25.0,
  "online_security": "No",
  "online_backup": "No",
  "device_protection_plan": "No",
  "premium_tech_support": "No",
  "streaming_tv": "Yes",
  "streaming_movies": "No",
  "streaming_music": "No",
  "unlimited_data": "Yes",
  "contract": "Month-to-Month",
  "paperless_billing": "Yes",
  "payment_method": "Credit Card",
  "monthly_charge": 95.0
}
```

Example **response shape** (numbers are illustrative, not computed for the request above):

```json
{
  "churn_probability": 0.4485,
  "churn_probability_percent": 44.85,
  "prediction": 1,
  "risk_label": "High Risk"
}
```

- `prediction = 1` for `churn_probability >= 0.30`.
- `churn_probability_percent` is a numeric value, not a percent-formatted string.
- Missing or extra request fields, and invalid field values, are rejected with HTTP `422`.
- `GET /health` checks that the model can be loaded with the expected feature count and class labels; it returns HTTP 503 when unavailable. This is not comprehensive production monitoring.

## Docker

The repository includes a `Dockerfile` configured to install dependencies and launch `uvicorn api.main:app` on port 8000:

```cmd
docker build -t churn-mlops-pipeline .
docker run -p 8000:8000 churn-mlops-pipeline
```

**Verification status:** Docker and the 25-feature API were exercised locally and on Render as recorded above. This is a portfolio deployment, not a production-readiness guarantee.

## Screenshots

### Streamlit — Customer Input Form

![Customer Input Form](screenshots/streamlit_churn_input_form.png)

### Streamlit — Customer Feature Fields

![Customer Feature Fields](screenshots/streamlit_customer_fields.png)

### Streamlit — Prediction Result

![Churn Prediction Result](screenshots/streamlit_churn_prediction_result.png)

### FastAPI — Swagger Documentation

![FastAPI Swagger Documentation](screenshots/fastapi_swagger_docs.png)

## Limitations and Next Steps

- **Target and temporal validity:** Define a future churn prediction horizon and confirm features are known when predictions would be made.
- **Independent evaluation:** Obtain a fresh time-separated or external test set; consider nested evaluation when comparing models and thresholds.
- **Probability calibration:** Evaluate calibration curves and Brier score before treating outputs as reliable individual probabilities.
- **Business decisioning:** Replace illustrative threshold costs with observed intervention outcomes, retention costs, customer value, and capacity limits.
- **Engineering:** Extend existing CI and basic readiness checks with model/data versioning, privacy-aware prediction logging, and drift monitoring.
- **Deployment:** Extend deployed integration tests and refresh screenshots that no longer match the current app.

## Project Status

**Implemented and locally exercised:** 25-feature model, FastAPI inference, Streamlit prediction interface, training-only feature ablation, threshold comparison, preserved report output, and a 12-test local pytest suite.

**Not established:** An untouched final test for the full selection workflow, prospectively validated churn prediction, calibrated probabilities, or production-grade MLOps monitoring. Docker deployment and GitHub Actions CI are implemented, as described above.

## Author
**Zahra Ziaee**
M.Sc. Computer Science (Data Mining) · Machine Learning · Customer Analytics · Practical MLOps
