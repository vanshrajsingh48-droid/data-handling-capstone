import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

RAW_PATH = Path("data/raw/products_raw.json")
CLEAN_CSV_PATH = Path("data/processed/products_clean.csv")
SCALER_PATH = Path("data/processed/scaler.joblib")


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Remove duplicate product IDs if any
    if "id" in df.columns:
        df = df.drop_duplicates(subset=["id"])

    # Convert key columns to numbers
    for col in ["price", "discountPercentage", "rating", "stock"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill missing text columns
    df["category"] = df["category"].fillna("unknown").astype(str).str.strip() if "category" in df.columns else "unknown"
    df["brand"] = df["brand"].fillna("Unknown").astype(str).str.strip() if "brand" in df.columns else "Unknown"

    # Keep only valid rows
    df = df.dropna(subset=["price", "discountPercentage"])
    df = df[(df["price"] > 0) & (df["discountPercentage"] >= 0) & (df["discountPercentage"] <= 100)]
    if "stock" in df.columns:
        df = df[df["stock"] >= 0]

    # Simple calculated columns for retail analysis
    df["discount_amount"] = (df["price"] * df["discountPercentage"] / 100.0).round(2)
    df["effective_price"] = (df["price"] - df["discount_amount"]).round(2)

    category_avg = df.groupby("category")["price"].transform("mean")
    df["category_avg_price"] = category_avg.round(2)
    df["price_vs_category_ratio"] = (df["price"] / category_avg.replace(0, pd.NA)).fillna(1.0).round(4)

    df["stock_value"] = (df["effective_price"] * df["stock"].fillna(0)).round(2)
    df["high_discount_flag"] = (df["discountPercentage"] >= 15.0).astype(int)

    return df.reset_index(drop=True)


def run_preprocessing(raw_path: Path = RAW_PATH) -> pd.DataFrame:
    with raw_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    products = payload.get("products", payload)
    raw_df = pd.DataFrame(products)
    clean_df = clean_and_engineer(raw_df)

    # Fill any remaining missing numeric values and save a basic scaler
    num_cols = ["price", "rating", "stock", "category_avg_price", "price_vs_category_ratio", "stock_value"]
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    scaled_values = scaler.fit_transform(imputer.fit_transform(clean_df[num_cols]))
    for i, col in enumerate(num_cols):
        clean_df[f"{col}_scaled"] = scaled_values[:, i].round(4)

    CLEAN_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(CLEAN_CSV_PATH, index=False)
    joblib.dump({"imputer": imputer, "scaler": scaler, "num_cols": num_cols}, SCALER_PATH)

    print(f"[INFO] Saved cleaned dataset ({len(clean_df)} rows, {clean_df.shape[1]} cols) -> {CLEAN_CSV_PATH}")
    print(f"[INFO] Saved scaler -> {SCALER_PATH}")
    print(f"[INFO] High-discount (>=15%) count: {clean_df['high_discount_flag'].sum()} / {len(clean_df)}")
    return clean_df


if __name__ == "__main__":
    run_preprocessing()
