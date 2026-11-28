import json
from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/products_raw.json")
REQUIRED_COLUMNS = ["id", "title", "category", "price", "discountPercentage", "rating", "stock"]


def load_raw_dataframe(raw_path: Path = RAW_PATH) -> pd.DataFrame:
    with raw_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    products = payload.get("products", payload)
    return pd.DataFrame(products)


def validate_products(df: pd.DataFrame) -> dict:
    report = {
        "row_count": int(len(df)),
        "missing_columns": [col for col in REQUIRED_COLUMNS if col not in df.columns],
        "duplicate_ids": int(df["id"].duplicated().sum()) if "id" in df.columns else -1,
        "null_counts": {col: int(df[col].isna().sum()) for col in REQUIRED_COLUMNS if col in df.columns},
        "invalid_price_count": int((df["price"] <= 0).sum()) if "price" in df.columns else -1,
        "invalid_discount_count": int(
            ((df["discountPercentage"] < 0) | (df["discountPercentage"] > 100)).sum()
        )
        if "discountPercentage" in df.columns
        else -1,
        "negative_stock_count": int((df["stock"] < 0).sum()) if "stock" in df.columns else -1,
    }
    return report


if __name__ == "__main__":
    df_raw = load_raw_dataframe()
    summary = validate_products(df_raw)
    print("[VALIDATION SUMMARY]")
    for k, v in summary.items():
        print(f"  {k}: {v}")
