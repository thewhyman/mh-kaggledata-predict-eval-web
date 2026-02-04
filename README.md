# Mental Health Treatment Prediction

An end-to-end ML system that ingests the [OSMI Mental Health in Tech 2016](https://www.kaggle.com/datasets/osmi/mental-health-in-tech-2016) survey, cleans and engineers features through a reproducible data pipeline, trains and selects the best binary classifier, and ships the model as a production-ready FastAPI service with a built-in single-page frontend.

> **Quick start** — if you just want to run it:
> ```bash
> pip install -r requirements.txt
> python -m src.train                                          # ~15 s
> uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload     # open localhost:8000
> ```

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture & Design Decisions](#2-architecture--design-decisions)
3. [Repository Layout](#3-repository-layout)
4. [Data Pipeline](#4-data-pipeline)
5. [Model Training & Evaluation](#5-model-training--evaluation)
6. [Serving Layer](#6-serving-layer)
7. [Frontend](#7-frontend)
8. [Technology Stack & Rationale](#8-technology-stack--rationale)
9. [Technology Alternatives Considered](#9-technology-alternatives-considered)
10. [Running the Project](#10-running-the-project)
11. [Testing](#11-testing)
12. [Extending the Project](#12-extending-the-project)
13. [Dataset & License](#13-dataset--license)

---

## 1. Project Overview

| Dimension | Detail |
|---|---|
| **Dataset** | OSMI Mental Health in Tech 2016 — 1,433 survey responses, 63 raw features |
| **Target** | Binary: whether the respondent has sought mental-health treatment |
| **Best model** | Logistic Regression — Accuracy **85.0 %**, F1 **0.869** |
| **Serving** | Single FastAPI process: REST API + single-page app on the same origin |
| **Dependencies** | 8 pip packages, zero system-level installs |

The project is deliberately scoped to demonstrate the full lifecycle — raw CSV to live prediction endpoint — in a single, self-contained repository. Every choice made along the way (and why) is documented below.

---

## 2. Architecture & Design Decisions

```
┌────────────────────────────────────────────────────────┐
│                     Browser                            │
│   GET /          →  single-page form                   │
│   POST /predict  →  JSON prediction                    │
└───────────────────────┬────────────────────────────────┘
                        │  HTTP
┌───────────────────────▼────────────────────────────────┐
│              FastAPI  (src/app.py)                      │
│   ● serves index.html at /                             │
│   ● /health   liveness probe                           │
│   ● /predict  loads sklearn Pipeline, returns JSON     │
└───────────────────────┬────────────────────────────────┘
                        │  joblib.load()
┌───────────────────────▼────────────────────────────────┐
│          model/model_pipeline.joblib                   │
│   ColumnTransformer  ──►  LogisticRegression           │
│   (imputation + encoding baked in)                     │
└────────────────────────────────────────────────────────┘
```

### Key architectural principles

| Principle | How it is applied here |
|---|---|
| **Pipeline as the deployment artifact** | The entire preprocessing graph (imputation, encoding, scaling) and the classifier are serialised together via `joblib`. The serving layer calls `pipeline.predict_proba(df)` — no separate preprocessing code runs at inference time. |
| **Offline vs online split** | One-time dataset fixes (drop columns, clip outliers, consolidate rare geographies) run once during training. Runtime-safe transforms (impute, encode, scale) live inside the sklearn `Pipeline` and execute automatically at both train and predict time. |
| **Single-origin serving** | The frontend and the API run on the same FastAPI process. This eliminates CORS configuration, simplifies deployment, and reduces operational surface area. |
| **Graceful degradation at inference** | Every field in the prediction request is optional. `handle_unknown="ignore"` on the encoder and `SimpleImputer` inside the Pipeline mean the model never crashes on missing or unseen values — it degrades gracefully to dataset-average behaviour. |
| **Explicitness over magic** | Column lists, drop lists, and normalisation maps live in a single `config.py`. Nothing is inferred at runtime. A new developer can audit every modelling decision in one file. |

---

## 3. Repository Layout

```
mh-model-kaggel-data/
│
├── data/                          # raw CSV (git-ignored; see §10 for download)
│   └── mental_health_2016.csv
│
├── src/
│   ├── __init__.py
│   ├── config.py                  # paths, column lists, normalisation maps
│   ├── data_loader.py             # CSV → short column names (all 63 mapped)
│   ├── cleaning.py                # six deterministic cleaning steps
│   ├── train.py                   # Pipeline assembly, 3-model race, save
│   └── app.py                     # FastAPI: serve frontend + /health + /predict
│
├── frontend/
│   └── index.html                 # zero-dependency single-page app
│
├── tests/
│   ├── __init__.py
│   ├── test_cleaning.py           # 13 unit tests (gender, age, geography, …)
│   └── test_app.py                # 7 integration tests (endpoints + validation)
│
├── model/                         # trained artifacts (git-ignored; created by train)
│   ├── model_pipeline.joblib
│   └── feature_columns.joblib
│
├── requirements.txt
├── .gitignore
└── README.md                      # this file
```

---

## 4. Data Pipeline

### 4.1 Raw-to-clean column mapping (`data_loader.py`)

The Kaggle CSV uses full survey questions as column headers (e.g. *"Have you ever sought treatment for a mental health issue from a mental health professional?"*). `data_loader.py` contains a single, hardcoded dictionary that maps every one of the 63 headers to a short snake_case name. This is the only place raw column names appear in the codebase.

### 4.2 Cleaning steps (`cleaning.py`)

Each step is an isolated, unit-tested function. They execute in order:

| # | Function | What it does | Why |
|---|---|---|---|
| 1 | `drop_low_info_columns` | Removes 17 columns: 11 previous-employer detail columns, 5 free-text columns, 1 column with >50 % nulls. A dynamic safety net also drops any *other* column that exceeds 50 % missing. | Free-text requires NLP; previous-employer details are conditionally answered and mostly empty. Keeping them would add noise on a 1 433-row dataset. |
| 2 | `standardise_gender` | Maps ~15 freeform strings (`"Woman"`, `"MALE"`, `"non binary"`, …) to four canonical buckets: `Male`, `Female`, `Non-Binary`, `Other`. | Survey freeform fields produce dozens of spellings. The model needs a consistent vocabulary. |
| 3 | `clip_age` | Coerces to numeric; sets values outside [18, 90] to `NaN`. | The raw data contains entries like 0, 150, and 999 — clearly invalid. `NaN` lets the Pipeline's median imputer handle them cleanly rather than skewing the scaler. |
| 4 | `consolidate_geography` | Countries with fewer than 5 respondents → `"Other"`; US states with fewer than 3 → `"Other"`. | Rare geographies would each become a near-zero column after encoding, adding noise and no signal. |
| 5 | `consolidate_company_size` | Maps all size strings to five canonical buckets (`1-25`, `26-100`, `101-500`, `500+`, `Unknown`). | Inconsistent labelling in the raw data (e.g. `"more than 1000"` vs `"1000+"`). |
| 6 | `binarise_target` | Converts the target column to `1` / `0`. Handles both pre-encoded numeric and Yes/No string formats. | The model needs an integer target; this also makes the pipeline portable across CSV variants. |

### 4.3 sklearn Pipeline (`train.py`)

After offline cleaning, the remaining transforms are bundled into a `ColumnTransformer` with three parallel branches:

```
ColumnTransformer
├── num        → SimpleImputer(median)  → StandardScaler          # age
├── cat_low    → SimpleImputer(mode)    → OneHotEncoder            # 30 binary/few-category cols
└── cat_high   → SimpleImputer("Other") → OrdinalEncoder           # country, state, position
```

`remainder="drop"` ensures any unexpected column at inference time is silently ignored rather than crashing the request.

---

## 5. Model Training & Evaluation

### 5.1 Candidate models

Three classifiers were trained with identical preprocessing. Class imbalance (58 % treatment-yes vs 42 % no) is handled via `class_weight="balanced"` where the algorithm supports it, and via an equivalent `sample_weight` array for Gradient Boosting.

| Model | Accuracy | Precision | Recall | **F1** | Notes |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.850** | 0.89 | 0.85 | **0.869** | ✓ Selected |
| Random Forest | 0.840 | 0.87 | 0.86 | 0.862 | |
| Gradient Boosting | 0.819 | 0.86 | 0.82 | 0.842 | |

### 5.2 Why Logistic Regression won

On this dataset size (1 433 rows, ~36 features after cleaning) Logistic Regression generalises better than the tree ensembles. The feature set after one-hot encoding is relatively sparse and largely binary, which is the regime where linear models are competitive or superior. The tree models overfit slightly on the training set, resulting in a small but consistent test-set gap. Logistic Regression's interpretability is also a practical advantage — coefficients map directly to feature importance.

### 5.3 Selection criterion

**F1 on the positive class** (treatment = 1). In a mental-health context, missing someone who needs help (false negative) is more costly than a false alarm, so a metric that balances precision and recall is more appropriate than raw accuracy.

### 5.4 Saved artefacts

| File | Contents |
|---|---|
| `model/model_pipeline.joblib` | The full `Pipeline` object (preprocessor + classifier). Load and call `.predict_proba()` — done. |
| `model/feature_columns.joblib` | Ordered list of column names the Pipeline expects. Used by `app.py` to `reindex` incoming DataFrames so column order is always correct. |

---

## 6. Serving Layer

`src/app.py` is the single production entry-point.

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Serves `frontend/index.html` |
| `/health` | GET | Liveness probe → `{"status": "ok"}` |
| `/predict` | POST | Runs the Pipeline, returns prediction |

### Request / Response contract

```jsonc
// POST /predict  —  all fields optional
{
  "age": 35,                          // int  18-90
  "gender": "Female",                 // str
  "mh_family_history": "Yes",         // str
  "mh_past": "Yes",                   // str
  "mh_current": "Yes",               // str
  "mh_diagnosed": "Yes",             // str
  // … any subset of the 36 feature fields
}

// Response — always this shape
{
  "treatment_needed": true,
  "probability": 0.9738               // float  0.0 – 1.0
}
```

Pydantic validates every incoming request (type, range). Unknown fields are silently ignored. Missing fields are imputed by the Pipeline — the endpoint never returns a 500 for incomplete input.

---

## 7. Frontend

`frontend/index.html` is a **zero-dependency** single-page application (no npm, no bundler, no framework). It is served directly by FastAPI at `/`.

| Feature | Implementation |
|---|---|
| Live API health indicator | Polls `/health` every 5 s; green/red dot + disabled button when offline |
| Conditional US-state selects | Appear only when the selected country is United States |
| Form validation | Client-side age range check before the network request; server-side Pydantic validation as a second layer |
| Result visualisation | Colour-coded verdict, animated probability bar (green → amber → red), large percentage readout |
| Disclaimer | Permanently visible below every result — this is a research prototype, not a clinical tool |

All API calls use relative URLs (`fetch("/predict", …)`), so the page works on any hostname or port without configuration.

---

## 8. Technology Stack & Rationale

| Layer | Technology | Version | Why this choice |
|---|---|---|---|
| Data manipulation | **pandas** | ≥ 2.0 | De-facto standard for tabular data in Python. Readable, well-documented, compatible with every sklearn transformer. |
| ML pipeline & models | **scikit-learn** | ≥ 1.3 | `Pipeline` + `ColumnTransformer` give a single serialisable object that encapsulates preprocessing and the model. No other library offers this out of the box at this maturity. |
| Serialisation | **joblib** | ≥ 1.3 | The recommended serialiser for sklearn objects. Handles NumPy arrays and large sparse matrices efficiently. |
| API framework | **FastAPI** | ≥ 0.104 | Async-capable, automatic OpenAPI docs, native Pydantic v2 request validation, `StaticFiles` mount for serving the frontend — all in one package. |
| ASGI server | **uvicorn** | ≥ 0.24 | The standard production ASGI server for FastAPI. `[standard]` extras add `uvloop` and `websockets` at no extra cost. |
| Request validation | **Pydantic** | ≥ 2.0 | Ships with FastAPI. Declarative field definitions with type coercion, range constraints, and clear 422 error payloads. |
| Testing | **pytest** | ≥ 7.4 | Industry standard. `httpx` (a pytest-compatible HTTP client) powers the `TestClient` that hits the FastAPI app in-process — no server process needed for tests. |
| Frontend | **Vanilla HTML / CSS / JS** | — | Zero build step, zero runtime dependencies, instant load. The form is ~400 lines of markup + ~120 lines of JS. Deploying it is a single `cp`. |

---

## 9. Technology Alternatives Considered

The table below documents every major fork-in-the-road and why the path taken was chosen. These are the kinds of trade-offs a Director of Engineering evaluates before approving a tech stack.

### 9.1 ML framework

| Alternative | Trade-off |
|---|---|
| **TensorFlow / Keras** | Excellent for deep learning but adds ~500 MB of dependencies, a GPU requirement for training speed, and a steeper learning curve for a tabular classification task. For 1 433 rows and 36 features, a neural network would almost certainly overfit without extensive regularisation tuning. |
| **XGBoost / LightGBM** | Strong performers on tabular data and would likely match or beat Gradient Boosting here. They were not included because the goal was to demonstrate the full pipeline pattern, not to squeeze the last basis point of F1. Adding one is a two-line change in `train.py`'s `CANDIDATES` dict — see §12. |
| **PyTorch** | Same argument as TensorFlow. Overkill for this problem size and adds significant operational complexity (GPU provisioning, mixed-precision training, custom DataLoaders). |

### 9.2 API framework

| Alternative | Trade-off |
|---|---|
| **Flask** | Synchronous by default, no built-in request validation, no automatic OpenAPI schema. Would require `marshmallow` or `cerberus` for validation and a separate Swagger extension for docs — three packages to do what FastAPI does in one. |
| **Django REST Framework** | Designed for database-backed CRUD APIs. Its ORM, middleware stack, and migration system are unnecessary here and would make the codebase significantly harder to follow for a single-endpoint ML service. |
| **Starlette (raw)** | FastAPI *is* Starlette under the hood. Using Starlette directly would mean hand-writing every validation and schema layer that FastAPI provides for free. |

### 9.3 Serving / deployment

| Alternative | Trade-off |
|---|---|
| **Separate frontend server (nginx / Caddy)** | Standard in production microservice architectures. Adds an extra process, a reverse-proxy config file, and a CORS policy to maintain. For a prototype and interview showcase, the single-process FastAPI approach is simpler to deploy, easier to reason about, and just as correct. The separation can be re-introduced in minutes if the project scales. |
| **Docker / Kubernetes** | Valuable at scale, but adds a `Dockerfile`, a `docker-compose.yml`, and a layer of indirection that makes local development slower and the repo harder to grok in a code review. The current approach (`pip install` + one `uvicorn` command) is intentionally friction-free. |
| **Serverless (AWS Lambda / Cloud Run)** | Cold-start latency is a concern for a 50 MB sklearn Pipeline. A warm instance behind a simple process manager (e.g. Gunicorn with multiple workers) is more predictable for ML workloads. |

### 9.4 Model serialisation

| Alternative | Trade-off |
|---|---|
| **pickle (raw)** | `joblib` is a thin wrapper around pickle that is optimised for large NumPy arrays. Using raw pickle would work but is slower for the array-heavy internals of sklearn models and is the format sklearn's own docs discourage in favour of joblib. |
| **ONNX / TensorFlow SavedModel** | Useful when you need to run inference in a different language (Java, C++) or on a GPU-accelerated serving cluster. Not needed here; the Python process that trains the model is the same one that serves it. |
| **MLflow / DVC model registry** | Valuable for experiment tracking across dozens of runs. For a single training script with three candidates, the overhead of standing up a tracking server is not justified. The artefacts are reproducible from the single `python -m src.train` command. |

### 9.5 Class-imbalance handling

| Alternative | Trade-off |
|---|---|
| **SMOTE (Synthetic Minority Over-sampling)** | Generates synthetic minority-class samples by interpolating in feature space. On 1 433 rows with 36+ features the synthetic samples are unlikely to represent realistic survey respondents and risk introducing noise. `class_weight="balanced"` achieves the same mathematical effect (upweighting the minority class in the loss) without fabricating data. |
| **Under-sampling** | Discards majority-class samples, shrinking an already small dataset. Not appropriate here. |

### 9.6 Frontend

| Alternative | Trade-off |
|---|---|
| **React / Vue / Angular** | All excellent for complex SPAs. This form has no client-side routing, no shared state between components, and no real-time data stream. Introducing a framework would add `node_modules`, a build step, and a separate dev server — none of which are justified by the UI complexity. |
| **Jupyter Notebook (Gradio / Streamlit)** | `Streamlit` in particular can spin up a prediction UI in ~20 lines. The trade-off is that it runs its own server process, has a fixed layout engine that is hard to customise, and is not easily deployable as a traditional web app behind a reverse proxy. A vanilla HTML page is more portable and more representative of production frontend work. |

---

## 10. Running the Project

### 10.1 Prerequisites

* Python 3.10 or later
* `pip`

### 10.2 Step-by-step

```bash
# 1.  Clone the repository
git clone <repo-url>
cd mh-model-kaggel-data

# 2.  Install dependencies  (~30 s)
pip install -r requirements.txt

# 3.  Obtain the dataset
#     Download from: https://www.kaggle.com/datasets/osmi/mental-health-in-tech-2016
#     Place the CSV at:  data/mental_health_2016.csv

# 4.  Train the model  (~15 s, prints metrics to stdout)
python -m src.train

# 5.  Start the server
uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload

# 6.  Open the app
#     → http://localhost:8000
```

### 10.3 Curl examples

```bash
# Health check
curl http://localhost:8000/health

# Prediction — high-risk profile
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":35,"gender":"Female","mh_family_history":"Yes","mh_past":"Yes","mh_current":"Yes","mh_diagnosed":"Yes"}'

# Prediction — low-risk profile
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":28,"gender":"Male","mh_family_history":"No","mh_past":"No","mh_current":"No","mh_diagnosed":"No"}'

# Prediction — empty body (all fields imputed from dataset averages)
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{}'
```

---

## 11. Testing

```bash
pytest tests/ -v
```

### Test inventory

| File | Tests | What is covered |
|---|---|---|
| `test_cleaning.py` | 13 | Gender normalisation edge-cases, age clipping, company-size mapping, target binarisation, column dropping, geography consolidation, target-leakage guard |
| `test_app.py` | 7 | Health endpoint, full-payload prediction, minimal-payload prediction, empty-payload prediction (imputation path), invalid-age 422, response-shape contract |

All tests run in-process via FastAPI's `TestClient` — no running server required.

---

## 12. Extending the Project

| What | How |
|---|---|
| **Add a new model** | Add an entry to the `CANDIDATES` dict in `train.py`. Set `"use_sample_weight": True` if the algorithm does not accept `class_weight`. |
| **Add XGBoost / LightGBM** | `pip install xgboost` or `lightgbm`, add to `CANDIDATES`. The Pipeline wrapper and evaluation loop handle the rest automatically. |
| **Tune hyperparameters** | Wrap the training loop in `sklearn.model_selection.GridSearchCV` or `RandomizedSearchCV`. The Pipeline object is already grid-search-compatible. |
| **Add feature importance** | After training, call `pipeline.named_steps["classifier"].coef_` (Logistic Regression) or `.feature_importances_` (tree models) and map back to the `OneHotEncoder` category names via `get_feature_names_out()`. |
| **Containerise** | Add a `Dockerfile` that copies `src/`, `frontend/`, `model/`, and `requirements.txt`, runs `pip install`, and starts `uvicorn`. The `model/` directory must be populated before building (or mounted at runtime). |
| **Separate frontend from API** | Serve `frontend/` via nginx or a CDN. Change `API_BASE` in `index.html` to the API's public URL. Re-add `CORSMiddleware` to `app.py` with the frontend's origin. |
| **Swap the frontend framework** | Replace `frontend/index.html` with a React or Vue build output. The API contract (`POST /predict`) does not change. |
| **Add request logging / metrics** | Add a Starlette middleware that logs every `/predict` call (latency, input hash, prediction) to a structured JSON log. Pipe to any log aggregator. |

---

## 13. Dataset & License

| Item | Detail |
|---|---|
| Source | [Open Sourcing Mental Illness (OSMI)](https://www.osmi.io/) |
| Kaggle page | [osmi / mental-health-in-tech-2016](https://www.kaggle.com/datasets/osmi/mental-health-in-tech-2016) |
| License | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| Rows | 1,433 |
| Raw columns | 63 |
| Features used | 36 (after dropping free-text and high-missing columns) |

**Disclaimer:** This project is a research and portfolio demonstration. The prediction model is not a clinical assessment tool and must not be used as a substitute for professional medical advice. If you or someone you know is struggling with mental health, please reach out to a qualified healthcare provider or a support helpline.
