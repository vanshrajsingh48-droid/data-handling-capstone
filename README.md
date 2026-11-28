# Retail Product Pricing & Discount Analytics (1st-Year BCA Capstone)

A modular Python data-handling and analytics project using product catalog data from `dummyjson.com` (`194` records).

## Project Structure

- `data/raw/products_raw.json`: Raw API snapshot saved for reproducibility.
- `data/processed/products_clean.csv`: Cleaned dataset with engineered pricing and discount features.
- `data/processed/scaler.joblib` & `data/processed/model_pipeline.joblib`: Saved preprocessing and classification artifacts.
- `src/fetch_data.py`: Fetches product data from DummyJSON API with local fallback.
- `src/validate.py`: Checks schema, duplicates, nulls, and valid ranges for price, discount, and stock.
- `src/preprocess.py`: Cleans data, engineers retail features (`discount_amount`, `effective_price`, `category_avg_price`, `price_vs_category_ratio`, `stock_value`, `high_discount_flag`), and scales numeric features.
- `src/train_eval.py`: Splits data (`80/20` stratified) and compares Logistic Regression and Decision Tree models on Accuracy, Precision, Recall, and F1.
- `src/visualize.py`: Generates charts in `outputs/`.
- `src/make_report.py`: Builds `outputs/capstone_report.pdf` from project outputs and charts.
- `outputs/experiments.csv` & `outputs/*.png`: Experiment metrics table and generated charts.

## How to Run

python3 src/fetch_data.py
python3 src/validate.py
python3 src/preprocess.py
python3 src/train_eval.py
python3 src/visualize.py
python3 src/make_report.py
