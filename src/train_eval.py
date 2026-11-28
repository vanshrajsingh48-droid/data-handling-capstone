from pathlib import Path
import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

CLEAN_CSV_PATH = Path("data/processed/products_clean.csv")
METRICS_CSV_PATH = Path("outputs/experiments.csv")
MODEL_OUT_PATH = Path("data/processed/model_pipeline.joblib")


def build_features(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str]):
    num_imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_num = scaler.fit_transform(num_imputer.fit_transform(df[num_cols]))

    if cat_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        X_cat = encoder.fit_transform(cat_imputer.fit_transform(df[cat_cols]))
        X = pd.concat(
            [
                pd.DataFrame(X_num, columns=num_cols),
                pd.DataFrame(X_cat, columns=encoder.get_feature_names_out(cat_cols)),
            ],
            axis=1,
        )
        artifacts = {"num_imputer": num_imputer, "scaler": scaler, "cat_imputer": cat_imputer, "encoder": encoder}
    else:
        X = pd.DataFrame(X_num, columns=num_cols)
        artifacts = {"num_imputer": num_imputer, "scaler": scaler}

    return X, artifacts


def run_experiments(clean_csv: Path = CLEAN_CSV_PATH) -> pd.DataFrame:
    df = pd.read_csv(clean_csv)
    y = df["high_discount_flag"].astype(int)

    experiments = [
        (
            "Exp1_Baseline_LogReg",
            ["price", "rating", "stock"],
            [],
            LogisticRegression(max_iter=1000, random_state=42),
        ),
        (
            "Exp2_Engineered_LogReg",
            ["price", "rating", "stock", "category_avg_price", "price_vs_category_ratio", "stock_value"],
            ["category"],
            LogisticRegression(max_iter=1000, random_state=42),
        ),
        (
            "Exp3_Engineered_DecisionTree",
            ["price", "rating", "stock", "category_avg_price", "price_vs_category_ratio", "stock_value"],
            ["category"],
            DecisionTreeClassifier(max_depth=4, random_state=42),
        ),
    ]

    results = []
    best_f1 = -1.0
    best_bundle = None
    best_name = ""

    for name, num_cols, cat_cols, model in experiments:
        X, artifacts = build_features(df, num_cols, cat_cols)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = round(float(accuracy_score(y_test, preds)), 4)
        prec = round(float(precision_score(y_test, preds, zero_division=0)), 4)
        rec = round(float(recall_score(y_test, preds, zero_division=0)), 4)
        f1 = round(float(f1_score(y_test, preds, zero_division=0)), 4)

        results.append(
            {
                "experiment": name,
                "num_input_cols": len(num_cols) + len(cat_cols),
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1,
            }
        )

        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_bundle = {
                "model_name": name,
                "num_cols": num_cols,
                "cat_cols": cat_cols,
                "artifacts": artifacts,
                "model": model,
            }

    results_df = pd.DataFrame(results)
    METRICS_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(METRICS_CSV_PATH, index=False)

    if best_bundle is not None:
        joblib.dump(best_bundle, MODEL_OUT_PATH)

    print("[EXPERIMENT RESULTS]")
    print(results_df.to_string(index=False))
    print(f"[INFO] Saved metrics -> {METRICS_CSV_PATH}")
    print(f"[INFO] Exported best model ({best_name}) -> {MODEL_OUT_PATH}")
    return results_df


if __name__ == "__main__":
    run_experiments()
