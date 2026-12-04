from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


TARGET = "posted_rate"
ID_COLUMN = "load_id"
CATEGORICAL_FEATURES = ["pickup", "delivery", "equipment"]

RAW_NUMERIC_FEATURES = [
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "distance", "weight", "market_index", "quote_signal",
    "month", "day_of_week", "day_of_month", "day_of_year",
]

ENGINEERED_NUMERIC_FEATURES = [
    "distance_per_weight",
    "route_distance_lat",
    "route_distance_lon",
]


import numpy as np
import pandas as pd

CRITICAL_COLUMNS = ["pickup", "delivery", "equipment", "distance", "weight"]
OPTIONAL_COLUMNS = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "market_index",
    "quote_signal",
]


import numpy as np
import pandas as pd

BASE_COLUMNS = ["pickup", "delivery", "equipment", "distance", "weight"]
OPTIONAL_COLUMNS = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "market_index",
    "quote_signal",
]


def add_features(frame: pd.DataFrame, dataset_name: str = "dataset") -> pd.DataFrame:
    result = frame.copy()

    # 1. Verify required base columns exist and aren't completely empty
    missing_cols = [col for col in BASE_COLUMNS if col not in result.columns]
    if missing_cols:
        raise KeyError(f"{dataset_name} is missing required columns: {missing_cols}")

    nan_summary = result[BASE_COLUMNS].isna().sum()
    nan_summary = nan_summary[nan_summary > 0]
    if not nan_summary.empty:
        print(f"[NaN Audit - {dataset_name}] Missing values to be imputed: {nan_summary.to_dict()}")

    # 2. Parse date and fail only if dates are completely invalid/missing
    date = pd.to_datetime(result.pop("date"), errors="coerce")
    if date.isna().any():
        raise ValueError(f"{dataset_name} has {int(date.isna().sum())} invalid or NaN dates.")

    # 3. Ensure optional columns exist (fills missing columns in December inputs with NaN)
    for column in OPTIONAL_COLUMNS:
        if column not in result:
            result[column] = np.nan

    # 4. Add missingness flags so the model knows when optional signals were absent
    result["has_coordinates"] = (
        result[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]]
        .notna()
        .all(axis=1)
        .astype(int)
    )
    result["has_market_index"] = result["market_index"].notna().astype(int)
    result["has_quote_signal"] = result["quote_signal"].notna().astype(int)

    # 5. Date and route engineered features
    result["month"] = date.dt.month
    result["day_of_week"] = date.dt.dayofweek
    result["day_of_month"] = date.dt.day
    result["day_of_year"] = date.dt.dayofyear
    result["distance_per_weight"] = result["distance"] / result["weight"].replace(0, np.nan)
    result["route_distance_lat"] = result["delivery_lat"] - result["pickup_lat"]
    result["route_distance_lon"] = result["delivery_lon"] - result["pickup_lon"]

    return result



def make_pipeline() -> Pipeline:
    numeric_columns = RAW_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES
    numeric = Pipeline(steps=[("impute", SimpleImputer(strategy="median"))])
    categorical = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", numeric, numeric_columns),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )
    model = HistGradientBoostingRegressor(
    loss="absolute_error",        # Optimizes MAE directly (robust to freight rate spikes)
    learning_rate=0.05,           # Slightly slower learning rate for smoother convergence
    max_iter=200,                # High ceiling; early_stopping finds the exact optimal round
    max_leaf_nodes=30,            # Captures complex lane + equipment + seasonality interactions
    min_samples_leaf=30,          # Prevents overfitting on rare lanes or noisy days
    l2_regularization=6.0,        # Stronger shrinkage for noisy market signals
    #categorical_features="from_dtype",  # Native categorical splits (no one-hot encoding needed)
    early_stopping=True,
    #n_iter_no_change=30,
    #validation_fraction=0.15,     # Note: uses a random internal split unless disabled (see below)
    random_state=42,
            )
    return Pipeline(steps=[("preprocess", preprocess), ("model", model)])

from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

def metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    y_true = actual.to_numpy()
    return {
        "MAE": round(float(mean_absolute_error(y_true, predicted)), 2),
        "MAPE (%)": round(float(mean_absolute_percentage_error(y_true, predicted)) * 100, 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, predicted))), 2),
    }
    


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the freight-rate model and create submission files.")
    parser.add_argument("--train", default="train-test.csv")
    parser.add_argument("--validation", default="validation.csv")
    parser.add_argument("--template", default="validation-predictions-template.csv")
    parser.add_argument("--december", default="december-chart-inputs.csv")
    parser.add_argument("--output", default="validation_predictions.csv")
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    validation = pd.read_csv(args.validation)
    train["date"] = pd.to_datetime(train["date"], errors="coerce")
    validation["date"] = pd.to_datetime(validation["date"], errors="coerce")
    train_features = add_features(train.drop(columns=[TARGET, ID_COLUMN]), dataset_name="train")
    # Categorical columns (strings, objects, and pandas categories)
    cat_cols = train_features.select_dtypes(include=['object', 'category', 'string']).columns.tolist()

# Numerical columns (integers and floats)
    num_cols = train_features.select_dtypes(include=['number']).columns.tolist()

    print(f"Categorical columns ({len(cat_cols)}):", cat_cols)
    print(f"Numerical columns ({len(num_cols)}):", num_cols)
 
    validation_features = add_features(validation.drop(columns=[ID_COLUMN]), dataset_name="validation")

    train_features = add_features(train.drop(columns=[TARGET, ID_COLUMN]))
    validation_features = add_features(validation.drop(columns=[ID_COLUMN]))

    holdout_mask = train["date"] >= pd.Timestamp("2025-10-01")

    model = make_pipeline()
    model.fit(train_features.loc[~holdout_mask], train.loc[~holdout_mask, TARGET])
    holdout_prediction = model.predict(train_features.loc[holdout_mask])
    print("October holdout metrics:", metrics(train.loc[holdout_mask, TARGET], holdout_prediction)) # type: ignore

    model.fit(train_features, train[TARGET])
    validation_prediction = np.maximum(model.predict(validation_features), 0.01)

    template = pd.read_csv(args.template)
    if len(template) != len(validation) or not template[ID_COLUMN].equals(validation[ID_COLUMN]):
        raise ValueError("The prediction template IDs do not match validation.csv in order.")
    output = template.copy()
    output["predicted_rate"] = validation_prediction
    output.to_csv(args.output, index=False)

    december = pd.read_csv(args.december)
    december_features = add_features(december.drop(columns=["predicted_rate"]))
    december["predicted_rate"] = np.maximum(model.predict(december_features), 0.01)
    december.to_csv(args.december, index=False)
    print(f"Saved {len(output):,} validation predictions to {Path(args.output)}")
    print(f"Saved {len(december):,} December predictions to {Path(args.december)}")


if __name__ == "__main__":
    main()