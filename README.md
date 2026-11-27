# Housing Price Predictor

A machine learning project focused on predicting house prices using regression algorithms, built with Python.

## Project Overview

The goal of this project is to develop a complete and reproducible machine learning workflow for house price prediction.

The project covers the process from data preparation and feature engineering to model training, evaluation and comparison.

A central learning objective is to implement core machine learning algorithms from scratch with NumPy and compare their results with established implementations from Scikit-learn.

## Planned Features

- Data loading and preprocessing
- Exploratory data analysis
- Feature engineering
- Multiple linear regression implemented from scratch
- Ridge regression and L2 regularization
- Gradient descent optimization
- Cross-validation and hyperparameter selection
- Model evaluation using MAE, MSE and RMSE
- Comparison with Scikit-learn
- Automated tests
- Result visualizations

## Technology Stack

- **Python** — main programming language
- **NumPy** — numerical computing and model implementation
- **Pandas** — data manipulation and analysis
- **Scikit-learn** — model comparison and validation
- **Matplotlib** — data visualization

## Project Structure

```text
housing-price-predictor/
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   └── housing_predictor/
│       ├── __init__.py
│       ├── data.py
│       ├── model.py
│       ├── train.py
│       └── evaluate.py
├── tests/
├── notebooks/
├── results/
│   └── figures/
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/hugoenjo/housing-price-predictor.git
cd housing-price-predictor
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows (Command Prompt):

```cmd
.venv\Scripts\activate.bat
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Project Status

**Currently in development.**

The initial repository and development environment have been set up. Data preparation, model implementation, training and evaluation will be developed and tested incrementally.

## Learning Objectives

This project is also an opportunity to develop practical skills in:

- Mathematical foundations of machine learning
- Numerical optimization
- Software engineering and modular code
- Testing and reproducibility
- Version control with Git and GitHub
