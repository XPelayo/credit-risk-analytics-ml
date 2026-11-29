from pathlib import Path
import joblib
import pandas as pd
from xgboost import XGBClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from app.features import (
    NUM_FEATURES,
    CAT_FEATURES,
    ALL_FEATURES,
    load_home_credit_csv,
    build_features_from_raw_df,
)

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
DATA_PATH = ROOT_DIR / "data" / "application_train.csv"
ARTIFACT_PATH = APP_DIR / "artifacts" / "xgb_credit_risk.joblib"


def main():
    print(f"Cargando dataset desde: {DATA_PATH}")
    df_raw = load_home_credit_csv(DATA_PATH)
    df = build_features_from_raw_df(df_raw)

    X = df[ALL_FEATURES]
    y = df["TARGET"].astype(int)

    scale_pos_weight = float((y == 0).sum() / (y == 1).sum())
    print(f"Filas: {len(df):,} | Defaults: {y.sum():,} ({y.mean()*100:.2f}%) | scale_pos_weight: {scale_pos_weight:.2f}")

    preprocessor_xgb = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUM_FEATURES),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                CAT_FEATURES,
            ),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor_xgb),
            (
                "model",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="auc",
                    max_depth=4,
                    learning_rate=0.1,
                    n_estimators=50,
                    min_child_weight=10,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=2.0,
                    scale_pos_weight=scale_pos_weight,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipeline.fit(X, y)

    categories = {
        col: sorted(df[col].fillna("Missing").astype(str).unique().tolist())
        for col in CAT_FEATURES
    }

    defaults = {
        "AMT_INCOME_TOTAL": round(float(df["AMT_INCOME_TOTAL"].median()), 0),
        "AMT_CREDIT": round(float(df["AMT_CREDIT"].median()), 0),
        "AMT_ANNUITY": round(float(df["AMT_ANNUITY"].median()), 0),
        "AMT_GOODS_PRICE": round(float(df["AMT_GOODS_PRICE"].median()), 0),
        "EXT_SOURCE_1": round(float(df["EXT_SOURCE_1"].median()), 2),
        "EXT_SOURCE_2": round(float(df["EXT_SOURCE_2"].median()), 2),
        "EXT_SOURCE_3": round(float(df["EXT_SOURCE_3"].median()), 2),
        "AGE_YEARS": round(float(df["AGE_YEARS"].median()), 1),
        "YEARS_EMPLOYED": round(float(df["YEARS_EMPLOYED"].median()), 1),
        "YEARS_ID_PUBLISH": round(float(df["YEARS_ID_PUBLISH"].median()), 1),
        "YEARS_LAST_PHONE_CHANGE": round(float(df["YEARS_LAST_PHONE_CHANGE"].median()), 1),
        "AMT_REQ_CREDIT_BUREAU_YEAR": int(round(float(df["AMT_REQ_CREDIT_BUREAU_YEAR"].median()))),
        "AMT_REQ_CREDIT_BUREAU_MON": int(round(float(df["AMT_REQ_CREDIT_BUREAU_MON"].median()))),
        "REGION_RATING_CLIENT_W_CITY": int(df["REGION_RATING_CLIENT_W_CITY"].median()),
        "CNT_CHILDREN": int(df["CNT_CHILDREN"].median()),
    }

    # Medianas reales de cartera para la tabla comparativa (Pagadores vs Impagos)
    bench_cols = [
        "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
        "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO",
        "CREDIT_TERM_RATIO", "GOODS_CREDIT_RATIO",
        "AGE_YEARS", "YEARS_EMPLOYED", "AMT_REQ_CREDIT_BUREAU_YEAR",
    ]
    benchmarks = {
        "paid": {c: float(df.loc[y == 0, c].median()) for c in bench_cols},
        "default": {c: float(df.loc[y == 1, c].median()) for c in bench_cols},
    }

    payload = {
        "pipeline": pipeline,
        "default_threshold": 0.37,
        "categories": categories,
        "defaults": defaults,
        "benchmarks": benchmarks,
        "n_train_rows": int(len(df)),
        "default_rate": float(y.mean()),
    }

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, ARTIFACT_PATH, compress=3)
    print(f"Modelo guardado correctamente en: {ARTIFACT_PATH} ({ARTIFACT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
