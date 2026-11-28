from pathlib import Path
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

CLEAN_CSV_PATH = Path("data/processed/products_clean.csv")
METRICS_CSV_PATH = Path("outputs/experiments.csv")
OUT_DIR = Path("outputs")
PDF_OUT_PATH = OUT_DIR / "capstone_report.pdf"


def build_pdf_report() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CLEAN_CSV_PATH)
    metrics_df = pd.read_csv(METRICS_CSV_PATH) if METRICS_CSV_PATH.exists() else pd.DataFrame()

    total_products = len(df)
    avg_price = df["price"].mean()
    avg_discount = df["discountPercentage"].mean()
    high_disc_count = int(df["high_discount_flag"].sum())
    num_categories = df["category"].nunique()

    with PdfPages(PDF_OUT_PATH) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.08, 0.92, "Retail Product Pricing & Discount Analytics", fontsize=18, fontweight="bold")
        fig.text(0.08, 0.89, "1st-Year BCA Capstone Project | Data Source: dummyjson.com", fontsize=11)

        summary_lines = [
            f"- Total Valid Products Analyzed: {total_products}",
            f"- Unique Product Categories: {num_categories}",
            f"- Average Listed Price: ${avg_price:.2f}",
            f"- Average Discount Percentage: {avg_discount:.2f}%",
            f"- High-Discount Products (>= 15%): {high_disc_count} ({high_disc_count / total_products * 100:.1f}%)",
            "- Pipeline Steps: Fetch -> Validate -> Clean & Engineer Features -> Train/Evaluate -> Visualize",
        ]
        y_pos = 0.82
        for line in summary_lines:
            fig.text(0.08, y_pos, line, fontsize=10.5)
            y_pos -= 0.035

        if not metrics_df.empty:
            fig.text(0.08, 0.56, "Model Experiment Results (Target: high_discount_flag >= 15%)", fontsize=12, fontweight="bold")
            ax_tbl = fig.add_axes([0.08, 0.34, 0.84, 0.18])
            ax_tbl.axis("off")
            tbl = ax_tbl.table(
                cellText=metrics_df.values,
                colLabels=metrics_df.columns,
                loc="center",
                cellLoc="center",
            )
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(9)
            tbl.scale(1, 1.4)

        fig.text(
            0.08,
            0.12,
            "Conclusion: Engineered pricing and category features improve classification over the basic numeric baseline,\n"
            "while keeping all data cleaning, feature creation, and evaluation modular and easy to trace.",
            fontsize=10,
        )
        pdf.savefig(fig)
        plt.close(fig)

        chart_files = [
            ("Price Distribution", OUT_DIR / "price_distribution.png"),
            ("Discount Distribution", OUT_DIR / "discount_vs_flag.png"),
            ("Top Categories by Avg Price", OUT_DIR / "top_categories_price.png"),
            ("Model Comparison", OUT_DIR / "experiment_comparison.png"),
        ]
        fig2, axes = plt.subplots(2, 2, figsize=(8.27, 11.69))
        fig2.suptitle("Exploratory & Model Charts", fontsize=15, fontweight="bold", y=0.96)
        for ax, (title, img_path) in zip(axes.flat, chart_files):
            ax.axis("off")
            if img_path.exists():
                img = plt.imread(img_path)
                ax.imshow(img)
                ax.set_title(title, fontsize=10)
        plt.tight_layout(rect=[0.03, 0.03, 0.97, 0.93])
        pdf.savefig(fig2)
        plt.close(fig2)

    print(f"[INFO] Generated PDF report -> {PDF_OUT_PATH.resolve()}")


if __name__ == "__main__":
    build_pdf_report()
