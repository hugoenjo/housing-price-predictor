# Housing Price Predictor

A small, reproducible machine-learning project for regression on the **California Housing** dataset. The project focuses on understanding the mathematics and implementation of regression models rather than treating a library estimator as a black box.

## What is implemented

- A multiple linear regression model implemented with NumPy.
- Batch gradient descent with a recorded loss history.
- Ridge regression with L2 regularization.
- A custom standard scaler.
- Feature engineering for rooms per occupant and bedroom-to-room ratio.
- Train, validation, and test splitting.
- Model selection across several Ridge regularization strengths using validation MSE.
- Evaluation with MSE, MAE, and R².
- Residual calculations and diagnostic plots.
- Unit tests for model training, predictions, regularization, and preprocessing.

The California Housing data loader uses scikit-learn's dataset-fetching utility. The regression and scaling implementations in this project are custom NumPy code.

## Project structure

```text
housing-price-predictor/
├── src/
│   └── housing_predictor/
│       ├── data.py
│       ├── features.py
│       ├── preprocessing.py
│       ├── model.py
│       ├── train.py
│       ├── compare_models.py
│       ├── evaluate.py
│       └── diagnostics.py
├── tests/
│   ├── test_model.py
│   ├── test_preprocessing.py
│   └── ...
├── results/
│   └── figures/
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10 or newer.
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
6. Train linear and Ridge regression candidates.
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

## Current development notes

- The comparison workflow includes feature engineering; the simpler `train.py` workflow currently trains on the original feature set. These are separate entry points and should not be treated as identical experiments.
- Reported metrics should be generated locally and committed only with the command, environment, and split configuration needed to reproduce them.
- This project is educational and is not intended for real-estate valuation or financial decisions.

## Learning goals

- Derive and implement gradients for regression.
- Understand optimization and L2 regularization.
- Avoid data leakage during preprocessing and model selection.
- Build a testable, modular ML workflow.
- Interpret metrics and residual diagnostics.

## Author

Hugo Enjo
