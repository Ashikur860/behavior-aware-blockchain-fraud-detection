# Behavior-Aware Temporal Sequence Modeling with Adaptive Ensemble Learning for Blockchain Fraud Detection

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)]()
[![Machine Learning](https://img.shields.io/badge/Machine-Learning-green.svg)]()
[![Blockchain](https://img.shields.io/badge/Blockchain-Fraud%20Detection-orange.svg)]()
[![License](https://img.shields.io/badge/License-MIT-red.svg)]()

## Overview

This project implements a behavior-aware fraud detection pipeline for blockchain transaction data using the Elliptic Bitcoin Dataset. The framework combines:

- handcrafted behavioral features,
- temporal sequence statistics,
- classical machine learning models,
- deep learning architectures such as LSTM, GRU, and Transformer,
- adaptive ensemble learning with threshold optimization.

The goal is to detect fraudulent Bitcoin transactions under severe class imbalance while improving precision and robustness.

## Objectives

- Detect fraudulent Bitcoin transactions.
- Capture wallet-level behavioral patterns.
- Model temporal transaction sequences.
- Compare classical and deep learning approaches.
- Improve classification performance through adaptive ensemble learning.
- Optimize the decision threshold using Youden's J statistic.

## Dataset

This repository uses the Elliptic Bitcoin Dataset, which contains:

- 203,769 transactions
- 2,131 wallets
- 59 fraud wallets
- a binary classification problem with legitimate and fraudulent labels

The expected data files are stored in the project root:

- elliptic_txs_features.csv
- elliptic_txs_classes.csv
- elliptic_txs_edgelist.csv

## Proposed Framework

The pipeline follows this flow:

1. Load blockchain transaction data.
2. Extract behavioral features from wallet histories.
3. Build temporal sequence representations.
4. Train traditional classifiers and deep learning models.
5. Combine predictions through adaptive ensemble learning.
6. Select an optimal classification threshold.
7. Evaluate performance using precision, recall, F1-score, ROC-AUC, PR-AUC, and MCC.

## Behavioral and Temporal Features

### Behavioral Features

The framework extracts six behavior-aware features:

- Transaction frequency
- Average transaction value
- Burst activity
- Average time gap
- Transaction entropy
- Unique counterparty ratio

### Temporal Features

Transaction histories are summarized using:

- Mean
- Standard deviation
- Maximum
- Minimum

## Models Included

### Traditional Machine Learning

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- CatBoost

### Deep Learning

- LSTM
- GRU
- Transformer Encoder

## Adaptive Ensemble Learning

The adaptive ensemble dynamically combines model predictions using validation-based weights. This strategy improves robustness and reduces false positives compared with single-model baselines.

## Threshold Optimization

Instead of using the default threshold of 0.5, the project evaluates multiple thresholds and selects the one that maximizes F1-score on a validation set.

## Reported Experimental Findings

The reported results show that:

- behavioral features significantly improve fraud detection performance,
- CatBoost achieved the strongest individual classification performance,
- adaptive ensemble learning improved precision and robustness,
- deep learning models were less effective under the severe class imbalance present in the data.

### Example Reported Metrics

| Metric | Score |
|---|---:|
| Accuracy | 98.44% |
| Precision | 0.7500 |
| Recall | 0.6667 |
| F1-score | 0.7059 |
| ROC-AUC | 0.9393 |
| PR-AUC | 0.6368 |
| MCC | 0.6992 |

## Project Files

The repository contains the following main scripts:

- main.py - dataset loading and quick verification
- full_pipeline.py - main classical-model training pipeline with CatBoost and threshold optimization
- deep_sequence_pipeline.py - deep learning sequence modeling pipeline
- deep_sequence_pipeline_fixed.py - fixed PyTorch-based implementation with LSTM/GRU/Transformer
- generate_figures.py - figure generation for classical models
- generate_deep_figures.py - figure generation for deep learning models
- methodology_figure.py - visualization of the methodology

## Environment Setup

This project is intended for Python 3.10 or newer.

Install the required dependencies:

```bash
pip install numpy pandas scikit-learn xgboost lightgbm catboost torch matplotlib seaborn scipy
```

## Running the Project

### 1. Verify the dataset files

Run:

```bash
python main.py
```

This script checks that the dataset files can be loaded correctly.

### 2. Train the main pipeline

```bash
python full_pipeline.py
```

This trains the behavior-aware classical machine learning pipeline and evaluates the CatBoost model with threshold optimization.

### 3. Run deep learning experiments

```bash
python deep_sequence_pipeline.py
```

or

```bash
python deep_sequence_pipeline_fixed.py
```

### 4. Generate figures

```bash
python generate_figures.py
python generate_deep_figures.py
```

## Notes

- The feature files are large, so the scripts cache intermediate representations when possible.
- The dataset is highly imbalanced, so evaluation should focus on precision, recall, F1-score, PR-AUC, and MCC in addition to accuracy.
- Some training steps may take several minutes depending on hardware.

## Citation

If you use this work in your research, please cite it as:

```bibtex
@article{rahaman2026,
  title={Behavior-Aware Temporal Sequence Modeling with Adaptive Ensemble Learning for Blockchain Fraud Detection},
  author={Md. Ashikur Rahaman},
  year={2026}
}
```

## License

This project is released under the MIT License.

## Author

Md. Ashikur Rahaman

Computer Science & Engineering  
Daffodil International University
