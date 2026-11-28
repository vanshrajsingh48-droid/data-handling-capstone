from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

CLEAN_CSV_PATH = Path("data/processed/products_clean.csv")
METRICS_CSV_PATH = Path("outputs/experiments.csv")
OUT_DIR = Path("outputs")


def generate_charts(clean_csv: Path = CLEAN_CSV_PATH, metrics_csv: Path = METRICS_CSV_PATH) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(clean_csv)

    # 1. Price distribution
    plt.figure(figsize=(8, 4.5))
    plt.hist(df["price"], bins=20, edgecolor="black")
    plt.title("Product Price Distribution")
    plt.xlabel("Price ($)")
    plt.ylabel("Number of Products")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "price_distribution.png", dpi=150)
    plt.close()

    # 2. Discount percentage distribution
    plt.figure(figsize=(8, 4.5))
    plt.hist(df["discountPercentage"], bins=15, edgecolor="black")
    plt.axvline(15.0, linestyle="--", linewidth=1.5, label="High-Discount Threshold (15%)")
    plt.title("Discount Percentage Distribution")
    plt.xlabel("Discount Percentage (%)")
    plt.ylabel("Number of Products")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "discount_vs_flag.png", dpi=150)
    plt.close()

    # 3. Top 8 categories by average price
    top_cats = (
        df.groupby("category")["price"]
        .mean()
        .sort_values(ascending=False)
        .head(8)
        .sort_values(ascending=True)
    )
    plt.figure(figsize=(8, 4.5))
    plt.barh(top_cats.index, top_cats.values)
    plt.title("Top 8 Categories by Average Price")
    plt.xlabel("Average Price ($)")
    plt.ylabel("Category")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "top_categories_price.png", dpi=150)
    plt.close()

    # 4. Model experiment comparison (Accuracy & F1)
    if metrics_csv.exists():
        metrics_df = pd.read_csv(metrics_csv)
        x = range(len(metrics_df))
        width = 0.35

        plt.figure(figsize=(8.5, 4.5))
        plt.bar([i - width / 2 for i in x], metrics_df["accuracy"], width=width, label="Accuracy")
        plt.bar([i + width / 2 for i in x], metrics_df["f1"], width=width, label="F1 Score")
        plt.xticks(list(x), metrics_df["experiment"], rotation=12, ha="right")
        plt.ylim(0, 1.0)
        plt.title("Model Experiment Comparison")
        plt.ylabel("Score")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT_DIR / "experiment_comparison.png", dpi=150)
        plt.close()

    print(f"[INFO] Charts saved in {OUT_DIR.resolve()}")


if __name__ == "__main__":
    generate_charts()
