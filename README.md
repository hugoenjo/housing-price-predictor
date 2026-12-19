# Housing Price Predictor

[![Tests](https://github.com/hugoenjo/housing-price-predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/hugoenjo/housing-price-predictor/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.13-blue)

A small, reproducible machine-learning project for regression on the **California Housing** dataset. The project focuses on understanding the mathematics and implementation of regression models rather than treating a library estimator as a black box.

> **En resumen:** regresión lineal y Ridge implementadas a mano en NumPy (descenso de gradiente, regularización L2 y escalador propio) y comparadas con regresión polinómica y un Random Forest. El mejor modelo logra **R² = 0,80** en el conjunto de test, que solo se usa una vez al final, sin fuga de datos entre entrenamiento, validación y test. El modelo se sirve con una **API REST en FastAPI**. **47 tests** en GitHub Actions.

## Results

All candidates are trained on the same split (13,209 train / 3,303 validation / 4,128 test observations) and the best one is chosen **only on validation MSE**. The test set is used once, at the end.

| Model | Validation MSE |
|---|---|
| **Random Forest** (scikit-learn) | **0.2773** |
| Linear regression (NumPy, from scratch) | 0.4690 |
| Ridge, alpha = 0.001 (NumPy, from scratch) | 0.4692 |
| Polynomial regression, degree 2 | 0.5786 |

**Selected model on the held-out test set:** R² = **0.80** · MAE = **0.336** (≈ $33,500) · MSE = 0.263

Target values are in units of $100,000. The error grows for expensive houses (MAE ≈ $76,000 above $400k), partly because the dataset caps prices at about $500,000.

| Residual analysis | Feature importance |
|---|---|
| ![Residual analysis](results/figures/residual_analysis.png) | ![Feature importance](results/figures/feature_importance.png) |

*Numbers produced by `python -m housing_predictor.compare_models` with `random_state=42`.*

## What is implemented

- A multiple linear regression model implemented with NumPy.
- Batch gradient descent with a recorded loss history.
- Ridge regression with L2 regularization.
- A custom standard scaler.
- Feature engineering for rooms per occupant and bedroom-to-room ratio.
- Train, validation, and test splitting.
- Polynomial (degree 2) feature expansion.
- Model selection across linear, Ridge, polynomial and Random Forest candidates using validation MSE.
- Random Forest hyperparameter tuning with randomized search and 5-fold cross-validation.
- Evaluation with MSE, MAE, and R².
- Residual calculations and diagnostic plots.
- Error analysis by price range and by geographic region.
- A **REST API with FastAPI** that serves the trained model, with input validation.
- An interactive command-line predictor.
- 47 unit tests (models, preprocessing, features, metrics, diagnostics, API), run automatically with GitHub Actions.

The California Housing data loader uses scikit-learn's dataset-fetching utility. The linear/Ridge regression and scaling implementations are custom NumPy code; the Random Forest uses scikit-learn as a strong baseline to compare against.

## Project structure

```text
housing-price-predictor/
├── src/
│   └── housing_predictor/
│       ├── data.py
│       ├── features.py
│       ├── preprocessing.py
│       ├── model.py
│       ├── polynomial.py
│       ├── train.py
│       ├── compare_models.py
│       ├── cross_validation.py
│       ├── tune_random_forest.py
│       ├── evaluate.py
│       ├── diagnostics.py
│       ├── save_model.py
│       ├── predict.py
│       └── api.py
├── tests/
│   ├── test_model.py
│   ├── test_api.py
│   └── ...
├── models/          # trained Random Forest (Git LFS)
├── results/
│   └── figures/
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.13 (the version used for development and CI).
- [Git LFS](https://git-lfs.com/) to download the trained model (`git lfs pull`).
- Internet access the first time the California Housing dataset is downloaded.

## Installation

```bash
git clone https://github.com/hugoenjo/housing-price-predictor.git
cd housing-price-predictor
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the model comparison

The comparison script creates a training/validation split, selects the best candidate using validation MSE, and evaluates the selected model once on the held-out test set.

**Windows PowerShell**
```powershell
$env:PYTHONPATH = "src"
python -m housing_predictor.compare_models
```

**macOS / Linux**
```bash
PYTHONPATH=src python -m housing_predictor.compare_models
```

The script also reports metrics for capped and uncapped target values and saves residual diagnostics under `results/figures/`.

## Use the trained model

The trained Random Forest is stored in `models/` with Git LFS. To retrain and save it yourself:

```bash
PYTHONPATH=src python -m housing_predictor.tune_random_forest
```

**REST API** (interactive docs at http://127.0.0.1:8000/docs):

```bash
PYTHONPATH=src uvicorn housing_predictor.api:app --reload
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"MedInc": 5, "HouseAge": 20, "AveRooms": 6, "AveBedrms": 1, "Population": 800, "AveOccup": 3, "Latitude": 34, "Longitude": -118}'
```

**Command-line app:**

```bash
PYTHONPATH=src python -m housing_predictor.predict
```

(On Windows PowerShell, set `$env:PYTHONPATH = "src"` first and drop the `PYTHONPATH=src` prefix.)

## Run the tests

**Windows PowerShell**
```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

**macOS / Linux**
```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Methodology

1. Load the California Housing dataset.
2. Create additional features.
3. Split the data into a development set and a held-out test set.
4. Split the development data into training and validation subsets.
5. Fit the scaler on training data only, then transform validation and test data with the same statistics.
6. Train linear, Ridge, polynomial and Random Forest candidates.
7. Select the candidate with the lowest validation MSE.
8. Evaluate the selected candidate on the test set and inspect residuals.

Keeping the test set out of model selection helps reduce optimistic evaluation bias.

## Core equations

For a feature matrix $X$, weights $w$, and bias $b$, linear regression predicts:

```text
y_hat = Xw + b
```

The mean squared error is:

```text
MSE = (1 / n) * sum((y - y_hat)^2)
```

Ridge regression adds an L2 penalty on the weights:

```text
Ridge loss = MSE + alpha * sum(w^2)
```

The bias is not regularized in this implementation.

## Qué aprendí

Que lo más fácil de hacer mal no es el modelo sino el proceso: ajustar el escalador solo con los datos de entrenamiento y no mirar el conjunto de test hasta el final. También que mi regresión lineal hecha a mano funcionaba, pero tenía un límite claro: el Random Forest reduce mucho el error, y el análisis de residuos muestra que el modelo falla bastante más en las casas caras, en parte porque el dataset corta los precios en unos 500.000 $. Y que servir un modelo con una API obliga a validar las entradas y a escribir tests que en un notebook nunca harían falta.

## Current development notes

- The comparison workflow includes feature engineering; the simpler `train.py` workflow currently trains on the original feature set. These are separate entry points and should not be treated as identical experiments.
- The metrics in [Results](#results) come from a single fixed split (`random_state=42`); other seeds will give slightly different numbers.
- This project is educational and is not intended for real-estate valuation or financial decisions.

## Learning goals

- Derive and implement gradients for regression.
- Understand optimization and L2 regularization.
- Avoid data leakage during preprocessing and model selection.
- Build a testable, modular ML workflow.
- Interpret metrics and residual diagnostics.

## Author

**Hugo Enjo** · [GitHub profile](https://github.com/hugoenjo)
