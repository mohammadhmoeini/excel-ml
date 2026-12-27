# Excel Machine Learning: Compare Models on Any Excel File

A Python tool that trains and compares up to 10 machine learning models on
your Excel or CSV data. It works for regression and classification, and saves
graphs and an Excel report. Made for small chemistry and lab datasets.

Made by [Mohammad Hassan Moeini](https://mohammadhmoeini.github.io), a
chemistry master's student at Shahid Beheshti University who is learning
machine learning.

![Model comparison](example_results/regression/1_model_comparison.png)

## Quick start

```
pip install -r requirements.txt
python make_example.py
python excel_ml.py example_wine.xlsx --target alcohol
```

## Your own data

Use one row per sample and one column per measurement, with names in the first row.

```
python excel_ml.py my_data.xlsx --target yield
```

| Option | What it does |
|---|---|
| `--target` | Column to predict (default: the last one) |
| `--task` | `regression` or `classification`. By default, numbers mean regression and text means classification |
| `--group` | Column that marks related rows, such as photo or batch |
| `--drop` | Columns to ignore, such as sample ID |
| `--sheet` | Excel sheet name (default: the first one) |
| `--predict` | A second file with new samples to predict |
| `--out` | Output folder (default: `results`) |

**Replicates:** if several rows come from the same sample, use `--group`. Otherwise
the model is tested on samples it has almost seen before, and the scores look too
good.

## What you get

- `1_model_comparison.png`: scores of all models
- `2_predicted_vs_true.png` or `2_confusion_matrix.png`: how the best model did on
  test rows
- `3_important_columns.png`: which columns matter most
- `4_correlation.png`: how the number columns are related
- `report.xlsx`: all the scores and predictions

## Models

Linear or logistic regression, ridge, lasso, k-nearest neighbours, support vector
machine, decision tree, random forest, extra trees, gradient boosting and a neural
network. Ridge and lasso are for regression only. All are compared with a baseline
that makes a simple guess.

## How it works

1. About 20% of the rows are kept aside.
2. All models are compared on the other rows with cross-validation (up to 5 folds).
3. The best model is tested once on the rows kept aside.

Missing values, text columns and dates are handled automatically.

## Example results

The example is the public [UCI Wine dataset](https://archive.ics.uci.edu/dataset/109/wine):
178 real chemical analyses of wines from three grape cultivars.

| Task | Best model | Score on test rows |
|---|---|---|
| Which cultivar is it? | Extra trees | Accuracy 1.00 (36 rows) |
| How much alcohol? | Lasso | R2 0.63, RMSE 0.50 |

The cultivar data is known to be easy, so a perfect score on 36 rows is not special.
For alcohol, the top models are very close, so the order could change with other data.

## Limits

- It needs at least 20 rows, and more is much better.
- Models mostly use default settings, without fine tuning.
- An important column is not always the cause of a result.

Code written with help from an AI assistant (Claude).
