import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_PATH = Path("data/raw/products_raw.json")
CLEAN_CSV_PATH = Path("data/processed/products_clean.csv")
PREPROCESSOR_PATH = Path("data/processed/preprocessor.joblib")


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "id" in df.columns:
        df = df.drop_duplicates(subset=["id"], keep="first")

    numeric_cols = ["price", "discountPercentage", "rating", "stock"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "category" in df.columns:
        df["category"] = df["category"].fillna("unknown").astype(str).str.strip()
    else:
        df["category"] = "unknown"

    if "brand" in df.columns:
        df["brand"] = df["brand"].fillna("Unknown").astype(str).str.strip()
    else:
        df["brand"] = "Unknown"

    df = df.dropna(subset=["price", "discountPercentage"]).copy()
    df = df[(df["price"] > 0) & (df["discountPercentage"] >= 0) & (df["discountPercentage"] <= 100)]
    if "stock" in df.columns:
        df = df[df["stock"] >= 0]

    # Engineered retail pricing & discount features
    df["discount_amount"] = np.round(df["price"] * (df["discountPercentage"] / 100.0), 2)
    df["effective_price"] = np.round(df["price"] - df["discount_amount"], 2)

    cat_means = df.groupby("category")["price"].transform("mean").replace(0, np.nan)
    df["category_mean_price"] = np.round(cat_means, 2)
    df["price_vs_category_ratio"] = np.round((df["price"] / cat_means).fillna(1.0), 4)

    df["stock_value"] = np.round(df["effective_price"] * df["stock"].fillna(0), 2)
    df["high_discount_flag"] = (df["discountPercentage"] >= 15.0).astype(int)

    return df.reset_index(drop=True)


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
    )


def run_preprocessing(raw_path: Path = RAW_PATH) -> pd.DataFrame:
    with raw_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    raw_df = pd.DataFrame(payload.get("products", payload))

    clean_df = clean_and_engineer(raw_df)
    CLEAN_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(CLEAN_CSV_PATH, index=False)

    num_cols = ["price", "rating", "stock", "category_mean_price", "price_vs_category_ratio", "stock_value"]
    cat_cols = ["category", "brand"]
    preprocessor = build_preprocessor(num_cols, cat_cols)
    preprocessor.fit(clean_df[num_cols + cat_cols])
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    print(f"[INFO] Saved cleaned dataset ({len(clean_df)} rows, {clean_df.shape[1]} cols) -> {CLEAN_CSV_PATH}")
    print(f"[INFO] Saved fitted preprocessor -> {PREPROCESSOR_PATH}")
    print(f"[INFO] High-discount (>=15%) count: {clean_df['high_discount_flag'].sum()} / {len(clean_df)}")
    return clean_df


if __name__ == "__main__":
    run_preprocessing()
