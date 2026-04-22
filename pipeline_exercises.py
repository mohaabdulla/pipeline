from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import make_column_transformer
from sklearn.datasets import load_iris
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


BREAST_CANCER_COLUMNS = [
    "age",
    "menopause",
    "tumor-size",
    "inv-nodes",
    "node-caps",
    "deg-malig",
    "breast",
    "breast-quad",
    "irradiat",
    "Class",
]

ORDINAL_COLUMNS = ["menopause", "age", "tumor-size", "inv-nodes", "deg-malig"]
OHE_COLUMNS = ["node-caps", "breast", "breast-quad", "irradiat"]
ORDINAL_CATEGORIES = [
    ["lt40", "premeno", "ge40"],
    ["10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89", "90-99"],
    ["0-4", "5-9", "10-14", "15-19", "20-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59"],
    ["0-2", "3-5", "6-8", "9-11", "12-14", "15-17", "18-20", "21-23", "24-26", "27-29", "30-32", "33-35", "36-39"],
    ["1", "2", "3"],
]


def make_ohe(**kwargs: object) -> OneHotEncoder:
    params = inspect.signature(OneHotEncoder).parameters
    if "sparse_output" in params:
        return OneHotEncoder(sparse_output=False, **kwargs)
    return OneHotEncoder(sparse=False, **kwargs)


def print_section(title: str) -> None:
    print(f"\n{'=' * 12} {title} {'=' * 12}")


def exercise_0() -> None:
    print_section("Exercise 0")
    print("Create the environment with:")
    print("  python3 -m venv ex00")
    print("  source ex00/bin/activate")
    print("  python -m pip install --upgrade pip")
    print("  python -m pip install -r requirements.txt")
    print("\nDetected versions:")
    print(f"  numpy: {np.__version__}")
    print(f"  pandas: {pd.__version__}")
    print(f"  scikit-learn: {sklearn.__version__}")


def exercise_1() -> None:
    print_section("Exercise 1")
    train_data = np.array(
        [
            [7, 6, 5],
            [4, np.nan, 5],
            [1, 20, 8],
        ],
        dtype=float,
    )
    test_data = np.array(
        [
            [np.nan, 1, 2],
            [7, np.nan, 9],
            [np.nan, 2, 4],
        ],
        dtype=float,
    )

    imputer = SimpleImputer(strategy="mean")
    imputer.fit(train_data)

    print("statistics_:", imputer.statistics_)
    print("np.nanmean(train_data, axis=0):", np.nanmean(train_data, axis=0))
    print("\nTransformed train_data:")
    print(imputer.transform(train_data))
    print("\nTransformed test_data:")
    print(imputer.transform(test_data))


def exercise_2() -> None:
    print_section("Exercise 2")
    X_train = np.array(
        [
            [1.0, -1.0, 2.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, -1.0],
        ]
    )
    X_test = np.array(
        [
            [2.0, -1.0, 1.0],
            [3.0, 3.0, -1.0],
            [1.0, 1.0, 1.0],
        ]
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    print("X_train scaled:")
    print(X_train_scaled)
    print("\nTrain mean on axis=0:", X_train.mean(axis=0))
    print("Train std on axis=0:", X_train.std(axis=0))
    print("\nX_test scaled with train statistics:")
    print(scaler.transform(X_test))


def exercise_3() -> None:
    print_section("Exercise 3")
    X_train = [["Python"], ["Java"], ["Java"], ["C++"]]
    X_test = [["Python"], ["Java"], ["C"], ["C++"]]

    encoder = make_ohe(handle_unknown="ignore")
    train_encoded = encoder.fit_transform(X_train)
    test_encoded = encoder.transform(X_test)
    train_columns = [(category,) for category in encoder.categories_[0]]

    print("X_train one-hot encoded:")
    print(pd.DataFrame(train_encoded, columns=train_columns))
    print("\nX_test one-hot encoded:")
    print(pd.DataFrame(test_encoded, columns=train_columns))


def exercise_4() -> None:
    print_section("Exercise 4")
    X_train = [["good"], ["bad"], ["neutral"]]
    X_test = [["good"], ["good"], ["bad"]]

    encoder = OrdinalEncoder(categories=[["bad", "neutral", "good"]])
    train_encoded = encoder.fit_transform(X_train)
    test_encoded = encoder.transform(X_test)

    print("categories_:", encoder.categories_)
    print("\nX_train ordinal encoded:")
    print(train_encoded)
    print("\nX_test ordinal encoded:")
    print(test_encoded)


def load_breast_cancer_data() -> pd.DataFrame:
    data_path = Path(__file__).with_name("breast-cancer.csv")
    df = pd.read_csv(data_path, header=None, names=BREAST_CANCER_COLUMNS, na_values="?")
    for column in df.columns:
        if df[column].dtype == object:
            df[column] = df[column].str.strip("'")
    return df


def exercise_5() -> None:
    print_section("Exercise 5")
    df = load_breast_cancer_data()
    df = df.dropna().reset_index(drop=True)

    X = df.drop(columns="Class")
    y = df["Class"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=43,
    )

    print("Unique values per feature in X_train:")
    print(X_train.nunique())
    print("\nOrdinal variables:", ORDINAL_COLUMNS)
    print("Nominal variables:", OHE_COLUMNS)
    print("Target: Class")

    ohe = make_ohe(handle_unknown="ignore")
    ohe.fit(X_train[OHE_COLUMNS])
    ohe_test = ohe.transform(X_test[OHE_COLUMNS])

    print("\nOne hot encoder on:", OHE_COLUMNS)
    print("ohe.transform(X_test[ohe_cols])[:10]")
    print(ohe_test[:10])
    print("\nohe.get_feature_names_out(ohe_cols)")
    print(ohe.get_feature_names_out(OHE_COLUMNS))

    ordinal_encoder = OrdinalEncoder(categories=ORDINAL_CATEGORIES)
    ordinal_encoder.fit(X_train[ORDINAL_COLUMNS])
    ordinal_test = ordinal_encoder.transform(X_test[ORDINAL_COLUMNS])

    print("\nOrdinal encoder on:", ORDINAL_COLUMNS)
    print("oe.transform(X_test[ordinal_cols])[:10]")
    print(ordinal_test[:10])

    column_transformer = make_column_transformer(
        (make_ohe(handle_unknown="ignore"), OHE_COLUMNS),
        (OrdinalEncoder(categories=ORDINAL_CATEGORIES), ORDINAL_COLUMNS),
        remainder="drop",
        verbose_feature_names_out=False,
    )
    column_transformer.fit(X_train)
    combined_test = column_transformer.transform(X_test)

    print("\nCombined ColumnTransformer output shape on X_test:")
    print(combined_test.shape)
    print("\nFirst 10 rows of the combined transform:")
    print(combined_test[:10])

    _ = y_train, y_test


def exercise_6() -> None:
    print_section("Exercise 6")
    iris = load_iris()
    X, y = iris["data"].copy(), iris["target"]

    X[[1, 20, 50, 100, 135], 0] = np.nan
    X[[2, 5, 88, 135], 1] = np.nan
    X[[4, 15], 2] = np.nan
    X[[40, 135], 3] = np.nan

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.33,
        random_state=43,
    )

    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    score = pipeline.score(X_test, y_test)

    print("Predictions:")
    print(predictions)
    print("\nTest score:")
    print(score)


EXERCISES = {
    "0": exercise_0,
    "1": exercise_1,
    "2": exercise_2,
    "3": exercise_3,
    "4": exercise_4,
    "5": exercise_5,
    "6": exercise_6,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Solutions for scikit-learn preprocessing exercises.")
    parser.add_argument(
        "--exercise",
        default="all",
        choices=["all", *EXERCISES.keys()],
        help="Run one exercise or all exercises.",
    )
    args = parser.parse_args()

    if args.exercise == "all":
        for exercise in EXERCISES.values():
            exercise()
        return

    EXERCISES[args.exercise]()


if __name__ == "__main__":
    main()
