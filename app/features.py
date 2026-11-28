import io
import numpy as np
import pandas as pd

NUM_FEATURES = [
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    "AGE_YEARS", "YEARS_EMPLOYED", "DAYS_EMPLOYED_ANOM",
    "YEARS_ID_PUBLISH", "YEARS_LAST_PHONE_CHANGE",
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
    "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO",
    "CREDIT_TERM_RATIO", "GOODS_CREDIT_RATIO",
    "AMT_REQ_CREDIT_BUREAU_YEAR", "AMT_REQ_CREDIT_BUREAU_MON",
    "REGION_RATING_CLIENT_W_CITY", "REG_REGION_NOT_LIVE_REGION",
    "CNT_CHILDREN",
]

CAT_FEATURES = [
    "NAME_CONTRACT_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_INCOME_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
]

ALL_FEATURES = NUM_FEATURES + CAT_FEATURES

# Etiquetas legibles en español para el gráfico SHAP
FEATURE_LABELS = {
    "EXT_SOURCE_1": "Score Externo 1",
    "EXT_SOURCE_2": "Score Externo 2",
    "EXT_SOURCE_3": "Score Externo 3",
    "AGE_YEARS": "Edad (años)",
    "YEARS_EMPLOYED": "Antigüedad laboral (años)",
    "DAYS_EMPLOYED_ANOM": "Sin empleo activo / Pensionista",
    "YEARS_ID_PUBLISH": "Años desde emisión DNI",
    "YEARS_LAST_PHONE_CHANGE": "Años desde cambio teléfono",
    "AMT_INCOME_TOTAL": "Ingresos anuales",
    "AMT_CREDIT": "Importe del crédito",
    "AMT_ANNUITY": "Cuota anual",
    "CREDIT_INCOME_RATIO": "Ratio Crédito / Ingresos",
    "ANNUITY_INCOME_RATIO": "Tasa de esfuerzo (Cuota / Ingresos)",
    "CREDIT_TERM_RATIO": "Carga anual (Cuota / Crédito)",
    "GOODS_CREDIT_RATIO": "Cobertura del bien (Bien / Crédito)",
    "AMT_REQ_CREDIT_BUREAU_YEAR": "Consultas buró (último año)",
    "AMT_REQ_CREDIT_BUREAU_MON": "Consultas buró (último mes)",
    "REGION_RATING_CLIENT_W_CITY": "Rating de zona (1 mejor - 3 peor)",
    "REG_REGION_NOT_LIVE_REGION": "Región registro != residencia",
    "CNT_CHILDREN": "Número de hijos",
    "NAME_CONTRACT_TYPE": "Tipo de contrato",
    "NAME_EDUCATION_TYPE": "Nivel educativo",
    "NAME_INCOME_TYPE": "Tipo de ingresos",
    "NAME_FAMILY_STATUS": "Estado civil",
    "NAME_HOUSING_TYPE": "Tipo de vivienda",
    "OCCUPATION_TYPE": "Ocupación",
}


def load_home_credit_csv(filepath) -> pd.DataFrame:
    """Carga robusta de application_train.csv (corrige filas mal entrecomilladas si existen)."""
    df_raw = pd.read_csv(filepath, low_memory=False)
    if "TARGET" in df_raw.columns and df_raw["TARGET"].isna().sum() > 0:
        with open(filepath, "r", encoding="utf-8") as f:
            lines = f.readlines()
        cleaned = [lines[0]]
        for line in lines[1:]:
            s = line.strip()
            if s.startswith('"') and s.endswith('"'):
                s = s[1:-1].replace('""', '"')
            cleaned.append(s + "\n")
        return pd.read_csv(io.StringIO("".join(cleaned)), low_memory=False)
    return df_raw


def build_features_from_raw_df(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica la limpieza del EDA y crea las 9 variables derivadas sin fragmentar el DataFrame."""
    days_emp_clean = df["DAYS_EMPLOYED"].replace(365243, np.nan)

    new_features = pd.DataFrame(
        {
            "AGE_YEARS": -df["DAYS_BIRTH"] / 365.25,
            "DAYS_EMPLOYED_ANOM": (df["DAYS_EMPLOYED"] == 365243).astype(int),
            "YEARS_EMPLOYED": -days_emp_clean / 365.25,
            "YEARS_ID_PUBLISH": -df["DAYS_ID_PUBLISH"] / 365.25,
            "YEARS_LAST_PHONE_CHANGE": -df["DAYS_LAST_PHONE_CHANGE"] / 365.25,
            "CREDIT_INCOME_RATIO": df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"].replace(0, np.nan),
            "ANNUITY_INCOME_RATIO": df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"].replace(0, np.nan),
            "CREDIT_TERM_RATIO": df["AMT_ANNUITY"] / df["AMT_CREDIT"].replace(0, np.nan),
            "GOODS_CREDIT_RATIO": df["AMT_GOODS_PRICE"] / df["AMT_CREDIT"].replace(0, np.nan),
        },
        index=df.index,
    )

    return pd.concat(
        [df.drop(columns=new_features.columns, errors="ignore"), new_features],
        axis=1,
    )


def build_single_applicant_df(form_data: dict) -> pd.DataFrame:
    """Convierte las entradas del formulario Dash en el DataFrame exacto de 26 variables."""
    def to_float(val):
        if val is None or val == "":
            return np.nan
        return float(val)

    income = to_float(form_data.get("AMT_INCOME_TOTAL"))
    credit = to_float(form_data.get("AMT_CREDIT"))
    annuity = to_float(form_data.get("AMT_ANNUITY"))
    goods = to_float(form_data.get("AMT_GOODS_PRICE"))

    is_anom = int(form_data.get("DAYS_EMPLOYED_ANOM", 0) or 0)
    years_emp = np.nan if is_anom == 1 else to_float(form_data.get("YEARS_EMPLOYED"))

    row = {
        "EXT_SOURCE_1": to_float(form_data.get("EXT_SOURCE_1")),
        "EXT_SOURCE_2": to_float(form_data.get("EXT_SOURCE_2")),
        "EXT_SOURCE_3": to_float(form_data.get("EXT_SOURCE_3")),
        "AGE_YEARS": to_float(form_data.get("AGE_YEARS")),
        "YEARS_EMPLOYED": years_emp,
        "DAYS_EMPLOYED_ANOM": is_anom,
        "YEARS_ID_PUBLISH": to_float(form_data.get("YEARS_ID_PUBLISH")),
        "YEARS_LAST_PHONE_CHANGE": to_float(form_data.get("YEARS_LAST_PHONE_CHANGE")),
        "AMT_INCOME_TOTAL": income,
        "AMT_CREDIT": credit,
        "AMT_ANNUITY": annuity,
        "CREDIT_INCOME_RATIO": credit / income if (pd.notna(credit) and pd.notna(income) and income > 0) else np.nan,
        "ANNUITY_INCOME_RATIO": annuity / income if (pd.notna(annuity) and pd.notna(income) and income > 0) else np.nan,
        "CREDIT_TERM_RATIO": annuity / credit if (pd.notna(annuity) and pd.notna(credit) and credit > 0) else np.nan,
        "GOODS_CREDIT_RATIO": goods / credit if (pd.notna(goods) and pd.notna(credit) and credit > 0) else np.nan,
        "AMT_REQ_CREDIT_BUREAU_YEAR": to_float(form_data.get("AMT_REQ_CREDIT_BUREAU_YEAR")),
        "AMT_REQ_CREDIT_BUREAU_MON": to_float(form_data.get("AMT_REQ_CREDIT_BUREAU_MON")),
        "REGION_RATING_CLIENT_W_CITY": to_float(form_data.get("REGION_RATING_CLIENT_W_CITY")),
        "REG_REGION_NOT_LIVE_REGION": int(form_data.get("REG_REGION_NOT_LIVE_REGION", 0) or 0),
        "CNT_CHILDREN": to_float(form_data.get("CNT_CHILDREN")),
        "NAME_CONTRACT_TYPE": form_data.get("NAME_CONTRACT_TYPE") or "Missing",
        "NAME_EDUCATION_TYPE": form_data.get("NAME_EDUCATION_TYPE") or "Missing",
        "NAME_INCOME_TYPE": form_data.get("NAME_INCOME_TYPE") or "Missing",
        "NAME_FAMILY_STATUS": form_data.get("NAME_FAMILY_STATUS") or "Missing",
        "NAME_HOUSING_TYPE": form_data.get("NAME_HOUSING_TYPE") or "Missing",
        "OCCUPATION_TYPE": form_data.get("OCCUPATION_TYPE") or "Missing",
    }

    return pd.DataFrame([row], columns=ALL_FEATURES)
