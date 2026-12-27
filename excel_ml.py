"""Train and compare many machine learning models on one Excel or CSV file.

Examples:
    python excel_ml.py data.xlsx --target yield
    python excel_ml.py data.xlsx --target metal --group photo --drop sample_id
    python excel_ml.py data.xlsx --target yield --predict new_samples.xlsx
"""
import argparse
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import ensemble, linear_model, metrics, neighbors, svm, tree
from sklearn.base import clone
from sklearn.compose import (ColumnTransformer, TransformedTargetRegressor,
                             make_column_selector)
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, KFold,
                                     StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0
BLUE, GREY = "#1f5fa8", "#a8adb3"
BASELINE = "Baseline (simple guess)"


def read_table(path, sheet=0):
    if Path(path).suffix.lower() == ".csv":
        table = pd.read_csv(path)
    else:
        table = pd.read_excel(path, sheet_name=sheet)
    table.columns = table.columns.astype(str).str.strip()
    return table.dropna(how="all").reset_index(drop=True)


def dates_to_numbers(X):
    """Models need numbers, so turn each date into days since 1970."""
    X = X.copy()
    for col in X.select_dtypes(["datetime", "datetimetz"]):
        dates = pd.to_datetime(X[col], utc=True)
        X[col] = (dates - pd.Timestamp("1970-01-01", tz="UTC")).dt.days
    for col in X.select_dtypes("bool"):
        X[col] = X[col].astype(int)
    return X


def get_models(task):
    if task == "regression":
        def scaled(model):  # these models work better with a scaled target
            return TransformedTargetRegressor(model, transformer=StandardScaler())
        return {
            BASELINE: DummyRegressor(),
            "Linear regression": linear_model.LinearRegression(),
            "Ridge": linear_model.RidgeCV(np.logspace(-3, 3, 13)),
            "Lasso": linear_model.LassoCV(random_state=SEED),
            "K-nearest neighbours": neighbors.KNeighborsRegressor(),
            "Support vector machine": scaled(svm.SVR()),
            "Decision tree": tree.DecisionTreeRegressor(random_state=SEED),
            "Random forest": ensemble.RandomForestRegressor(random_state=SEED),
            "Extra trees": ensemble.ExtraTreesRegressor(random_state=SEED),
            "Gradient boosting": ensemble.GradientBoostingRegressor(random_state=SEED),
            "Neural network": scaled(MLPRegressor(max_iter=2000, random_state=SEED)),
        }
    return {
        BASELINE: DummyClassifier(),
        "Logistic regression": linear_model.LogisticRegression(max_iter=2000),
        "K-nearest neighbours": neighbors.KNeighborsClassifier(),
        "Support vector machine": svm.SVC(),
        "Decision tree": tree.DecisionTreeClassifier(random_state=SEED),
        "Random forest": ensemble.RandomForestClassifier(random_state=SEED),
        "Extra trees": ensemble.ExtraTreesClassifier(random_state=SEED),
        "Gradient boosting": ensemble.GradientBoostingClassifier(random_state=SEED),
        "Neural network": MLPClassifier(max_iter=2000, random_state=SEED),
    }


def build(model):
    """Fill gaps, scale numbers and encode text, then fit the model.

    Keeping this in one pipeline means the test data is never used in training.
    """
    numbers = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    text = make_pipeline(SimpleImputer(strategy="most_frequent"),
                         OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    prepare = ColumnTransformer([
        ("numbers", numbers, make_column_selector(dtype_include="number")),
        ("text", text, make_column_selector(dtype_exclude="number"))])
    return make_pipeline(prepare, clone(model))


def score(task, true, pred):
    if task == "regression":
        return {"RMSE": metrics.root_mean_squared_error(true, pred),
                "MAE": metrics.mean_absolute_error(true, pred),
                "R2": metrics.r2_score(true, pred)}
    return {"F1": metrics.f1_score(true, pred, average="macro"),
            "Accuracy": metrics.accuracy_score(true, pred)}


def split(X, y, groups, task):
    """Keep about 20% of the rows aside for one final test."""
    if groups is not None:
        splitter = GroupShuffleSplit(1, test_size=0.2, random_state=SEED)
        return next(splitter.split(X, y, groups))
    return train_test_split(np.arange(len(y)), test_size=0.2, random_state=SEED,
                            stratify=y if task == "classification" else None)


def compare(models, X, y, groups, task):
    """Cross-validate every model on the training rows, best first."""
    if groups is not None:
        cv = GroupKFold(min(5, groups.nunique()))
    elif task == "classification":
        cv = StratifiedKFold(min(5, y.value_counts().min()), shuffle=True,
                             random_state=SEED)
    else:
        cv = KFold(5, shuffle=True, random_state=SEED)
    if task == "regression":
        scoring = {"RMSE": "neg_root_mean_squared_error",
                   "MAE": "neg_mean_absolute_error", "R2": "r2"}
    else:
        scoring = {"F1": "f1_macro", "Accuracy": "accuracy"}
    rows = []
    for name, model in models.items():
        print(f"  training {name} ...", flush=True)
        result = cross_validate(build(model), X, y, groups=groups, cv=cv,
                                scoring=scoring, error_score="raise")
        row = {"Model": name}
        for metric, code in scoring.items():
            values = result[f"test_{metric}"] * (-1 if code.startswith("neg") else 1)
            row[metric], row[f"{metric} spread"] = values.mean(), values.std()
        rows.append(row)
    main = next(iter(scoring))
    return pd.DataFrame(rows).sort_values(
        main, ascending=task == "regression", ignore_index=True)


def save(fig, folder, name):
    fig.savefig(folder / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(table, best, task, folder):
    chosen = ["RMSE", "R2"] if task == "regression" else ["F1", "Accuracy"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.4 * len(table) + 1.4), sharey=True)
    for ax, metric in zip(axes, chosen):
        colours = [BLUE if m == best else GREY for m in table["Model"]]
        ax.barh(table["Model"], table[metric], xerr=table[f"{metric} spread"],
                color=colours, ecolor="#444444", capsize=2)
        better = "lower" if metric == "RMSE" else "higher"
        ax.set_title(f"{metric} ({better} is better)", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        if metric == "R2":
            ax.set_xlim(max(-1, min(0, table[metric].min() - 0.1)), 1)
        else:
            ax.set_xlim(left=0)
    axes[0].invert_yaxis()
    fig.suptitle("Cross-validation scores (lines show the spread between folds)",
                 fontsize=10, color="#555555")
    fig.tight_layout()
    save(fig, folder, "1_model_comparison.png")


def plot_test(true, pred, best, task, target, folder):
    if task == "classification":
        labels = sorted(set(true) | set(pred))
        size = max(4.5, 0.6 * len(labels) + 2)
        fig, ax = plt.subplots(figsize=(size, size))
        metrics.ConfusionMatrixDisplay.from_predictions(
            true, pred, labels=labels, ax=ax, cmap="Blues", colorbar=False,
            xticks_rotation=45 if len(labels) > 4 else 0)
        ax.set_title(f"Test rows: {best}", fontsize=11)
        return save(fig, folder, "2_confusion_matrix.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    ends = [min(true.min(), pred.min()), max(true.max(), pred.max())]
    axes[0].plot(ends, ends, color=GREY, lw=1)
    axes[0].scatter(true, pred, s=24, alpha=0.7, color=BLUE)
    axes[0].set(xlabel=f"True {target}", ylabel=f"Predicted {target}",
                title=f"Test rows: {best}")
    axes[1].axhline(0, color=GREY, lw=1)
    axes[1].scatter(pred, true - pred, s=24, alpha=0.7, color=BLUE)
    axes[1].set(xlabel=f"Predicted {target}", ylabel="Error (true - predicted)",
                title="Errors")
    fig.tight_layout()
    save(fig, folder, "2_predicted_vs_true.png")


def plot_importance(model, X, y, task, folder):
    """Shuffle one column at a time and see how much worse the model gets."""
    scoring = "neg_root_mean_squared_error" if task == "regression" else "f1_macro"
    result = permutation_importance(model, X, y, scoring=scoring, n_repeats=20,
                                    random_state=SEED)
    table = pd.DataFrame({"Column": X.columns, "Importance": result.importances_mean,
                          "Spread": result.importances_std})
    table = table.sort_values("Importance", ascending=False, ignore_index=True)
    top = table.head(15)
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(top) + 1.4))
    ax.barh(top["Column"], top["Importance"], xerr=top["Spread"], color=BLUE,
            ecolor="#444444", capsize=2)
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Increase in RMSE when shuffled" if task == "regression"
                  else "Drop in F1 when shuffled")
    ax.set_title("Which columns matter most", fontsize=11)
    save(fig, folder, "3_important_columns.png")
    return table


def plot_correlation(data, folder):
    numbers = data.select_dtypes("number")
    if not 2 <= numbers.shape[1] <= 30:
        return
    corr = numbers.corr()
    size = 0.45 * len(corr) + 2.5
    fig, ax = plt.subplots(figsize=(size, size))
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.columns)
    fig.colorbar(image, shrink=0.7, label="Correlation")
    save(fig, folder, "4_correlation.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", help="Excel (.xlsx) or CSV file, one row per sample")
    parser.add_argument("--target", help="column to predict (default: last column)")
    parser.add_argument("--task", choices=["regression", "classification"],
                        help="default: numbers = regression, text = classification")
    parser.add_argument("--group", help="column that marks related rows (photo, "
                        "batch, ...), kept together when testing")
    parser.add_argument("--drop", nargs="*", default=[], help="columns to ignore")
    parser.add_argument("--sheet", default=0, help="Excel sheet name (default: first)")
    parser.add_argument("--predict", help="file with new rows to predict")
    parser.add_argument("--out", default="results", help="output folder")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    # 1. Read the data
    data = read_table(args.file, args.sheet)
    target = args.target or data.columns[-1]
    for col in [target, *args.drop, *([args.group] if args.group else [])]:
        if col not in data.columns:
            sys.exit(f"Column '{col}' not found. Columns: {', '.join(data.columns)}")
    data = data.dropna(subset=[target, *([args.group] if args.group else [])])
    data = data.reset_index(drop=True)
    y = data[target]
    groups = data[args.group] if args.group else None
    X = data.drop(columns=[target, *args.drop, *([args.group] if args.group else [])])
    X = dates_to_numbers(X)
    useless = [c for c in X if X[c].nunique() <= 1 or (
        not pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique() > 0.5 * len(X))]
    X = X.drop(columns=useless)
    if useless:
        print(f"Ignored (one value only, or mostly unique text): {', '.join(useless)}")
    task = args.task or ("regression" if pd.api.types.is_numeric_dtype(y)
                         and y.dtype != bool else "classification")
    if task == "classification":
        y = y.astype(str)
        if y.value_counts().min() < 3 or y.nunique() < 2:
            sys.exit("Classification needs 2+ classes with 3+ rows in each.")
    elif not pd.api.types.is_numeric_dtype(y):
        sys.exit(f"Regression needs numbers, but '{target}' contains text.")
    if len(y) < 20 or X.shape[1] == 0:
        sys.exit("Need at least 20 rows and one usable input column.")
    if groups is not None and groups.nunique() < 4:
        sys.exit("The group column needs at least 4 different groups.")
    print(f"{task.capitalize()}: predict '{target}' from {X.shape[1]} columns, "
          f"{len(y)} rows")
    if len(y) < 100:
        print("Note: fewer than 100 rows, so scores can change a lot by chance.")

    # 2. Compare models on the training rows only
    train, test = split(X, y, groups, task)
    models = get_models(task)
    table = compare(models, X.iloc[train], y.iloc[train],
                    groups.iloc[train] if groups is not None else None, task)
    best = table["Model"][0]

    # 3. Test the winner once on the rows kept aside
    model = build(models[best]).fit(X.iloc[train], y.iloc[train])
    true, pred = y.iloc[test].to_numpy(), model.predict(X.iloc[test])
    final = score(task, true, pred)

    # 4. Save graphs and an Excel report
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    plot_comparison(table, best, task, folder)
    plot_test(true, pred, best, task, target, folder)
    importance = plot_importance(model, X.iloc[test], y.iloc[test], task, folder)
    plot_correlation(X.assign(**{target: y}), folder)
    with pd.ExcelWriter(folder / "report.xlsx") as writer:
        table.round(4).to_excel(writer, sheet_name="Model comparison", index=False)
        pd.DataFrame([{"Best model": best, "Test rows": len(test), **final}]).round(
            4).to_excel(writer, sheet_name="Final test", index=False)
        pd.DataFrame({"Data row": test + 1, "True": true, "Predicted": pred}
                     ).to_excel(writer, sheet_name="Test predictions", index=False)
        importance.round(4).to_excel(writer, sheet_name="Important columns", index=False)

    print("\n" + table.round(3).to_string(index=False))
    print(f"\nBest model: {best}")
    print("Final test: " + ", ".join(f"{k} = {v:.3f}" for k, v in final.items()))
    if best == BASELINE:
        print("Warning: no model beat a simple guess. These columns may not "
              "predict the target.")

    # 5. Predict new rows, using all the data for training
    if args.predict:
        new = read_table(args.predict)
        missing = [c for c in X if c not in new]
        if missing:
            sys.exit(f"New file is missing columns: {', '.join(missing)}")
        model = build(models[best]).fit(X, y)
        new[f"Predicted {target}"] = model.predict(dates_to_numbers(new)[X.columns])
        new.to_excel(folder / "new_predictions.xlsx", index=False)
    print(f"Saved graphs and report in '{folder}'")


if __name__ == "__main__":
    main()
