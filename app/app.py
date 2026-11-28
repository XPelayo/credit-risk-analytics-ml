import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
import plotly.graph_objects as go
import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc

from app.features import (
    NUM_FEATURES,
    CAT_FEATURES,
    FEATURE_LABELS,
    build_single_applicant_df,
)

# ==============================================================================
# 1. CARGA DEL ARTEFACTO ENTRENADO Y DEL EXPLAINER SHAP UNA SOLA VEZ AL INICIO
# ==============================================================================
APP_DIR = Path(__file__).resolve().parent
ARTIFACT_PATH = APP_DIR / "artifacts" / "xgb_credit_risk.joblib"

if not ARTIFACT_PATH.exists():
    raise FileNotFoundError(
        f"No se encontró el modelo en {ARTIFACT_PATH}. "
        "Ejecuta primero: python -m app.train_model"
    )

ARTIFACT = joblib.load(ARTIFACT_PATH)
PIPELINE = ARTIFACT["pipeline"]
PREPROCESSOR = PIPELINE.named_steps["preprocessor"]
XGB_MODEL = PIPELINE.named_steps["model"]
CATEGORIES = ARTIFACT["categories"]
DEFAULTS = ARTIFACT["defaults"]
DEFAULT_THRESHOLD = ARTIFACT["default_threshold"]

ENCODED_NAMES = [n.split("__", 1)[1] for n in PREPROCESSOR.get_feature_names_out()]
EXPLAINER = shap.TreeExplainer(XGB_MODEL)


def map_to_original_feature(encoded_col: str) -> str:
    """Asocia cada columna One-Hot con su variable original para explicaciones SHAP limpias."""
    if encoded_col in NUM_FEATURES:
        return encoded_col
    for cat in CAT_FEATURES:
        if encoded_col.startswith(cat + "_"):
            return cat
    return encoded_col


ORIG_FEATURE_MAP = [map_to_original_feature(c) for c in ENCODED_NAMES]


def format_feature_value(feat: str, val) -> str:
    """Formatea el valor real del solicitante para mostrarlo en la etiqueta del Waterfall."""
    if pd.isna(val):
        return "Sin dato (NaN)"
    if feat in ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"):
        return f"{val:,.0f}"
    if feat in ("ANNUITY_INCOME_RATIO", "CREDIT_TERM_RATIO", "GOODS_CREDIT_RATIO"):
        return f"{val * 100:.1f}%"
    if feat == "CREDIT_INCOME_RATIO":
        return f"{val:.2f}x"
    if feat in ("DAYS_EMPLOYED_ANOM", "REG_REGION_NOT_LIVE_REGION"):
        return "Sí" if int(val) == 1 else "No"
    if isinstance(val, (float, np.floating)):
        return f"{val:.2f}"
    return str(val)


def build_shap_waterfall(applicant_df: pd.DataFrame, prob_default: float) -> go.Figure:
    """Calcula TreeSHAP, agrupa One-Hot por variable original y construye un Waterfall interactivo."""
    X_proc = PREPROCESSOR.transform(applicant_df)
    shap_raw = np.asarray(EXPLAINER.shap_values(X_proc)).reshape(-1)
    base_val = float(np.asarray(EXPLAINER.expected_value).reshape(-1)[0])

    # Suma exacta con signo por variable original (propiedad aditiva de SHAP)
    grouped = (
        pd.Series(shap_raw)
        .groupby(ORIG_FEATURE_MAP)
        .sum()
    )

    # Ordenar por impacto absoluto y mostrar Top 10 + resto agrupado para mantener legibilidad
    ordered = grouped.reindex(grouped.abs().sort_values(ascending=False).index)
    top_n = 10
    top_contrib = ordered.iloc[:top_n]
    others_sum = float(ordered.iloc[top_n:].sum())

    labels = ["Valor base (log-odds)"]
    measures = ["absolute"]
    values = [base_val]
    texts = [f"{base_val:+.2f}"]

    for feat, contrib in top_contrib.items():
        val_fmt = format_feature_value(feat, applicant_df[feat].iloc[0])
        nice_name = FEATURE_LABELS.get(feat, feat)
        labels.append(f"{nice_name}: {val_fmt}")
        measures.append("relative")
        values.append(float(contrib))
        texts.append(f"{contrib:+.3f}")

    if abs(others_sum) > 1e-4:
        labels.append(f"Resto de variables ({len(ordered) - top_n})")
        measures.append("relative")
        values.append(others_sum)
        texts.append(f"{others_sum:+.3f}")

    final_log_odds = base_val + float(grouped.sum())
    labels.append(f"Score final (PD = {prob_default * 100:.1f}%)")
    measures.append("total")
    values.append(0.0)
    texts.append(f"{final_log_odds:+.2f}")

    # Invertimos el orden para leer de arriba (base) hacia abajo (score final)
    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=measures[::-1],
            y=labels[::-1],
            x=values[::-1],
            text=texts[::-1],
            textposition="outside",
            connector={"line": {"color": "#CBD5E1", "width": 1}},
            increasing={"marker": {"color": "#D64550"}},  # Sube el riesgo de impago
            decreasing={"marker": {"color": "#2E86AB"}},  # Reduce el riesgo de impago
            totals={"marker": {"color": "#1E293B"}},
        )
    )

    fig.update_layout(
        title="Explicación Local SHAP (Impacto en log-odds de Default)",
        xaxis_title="Contribución en log-odds (Rojo = aumenta riesgo | Azul = reduce riesgo)",
        yaxis_title="",
        height=520,
        margin={"l": 260, "r": 55, "t": 55, "b": 50},
        template="plotly_white",
        showlegend=False,
    )
    fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="#64748B")
    return fig


# ==============================================================================
# 2. INICIALIZACIÓN DE DASH Y EXPOSICIÓN DE SERVER PARA GUNICORN (RENDER)
# ==============================================================================
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    title="Clasificador de Riesgo de Crédito Explicable",
)
server = app.server  # Objeto WSGI que necesita Render (gunicorn app.app:server)


def make_dropdown_options(col: str):
    return [{"label": v, "value": v} for v in CATEGORIES[col]]


# ==============================================================================
# 3. LAYOUT DE LA APLICACIÓN
# ==============================================================================
form_panel = dbc.Card(
    dbc.CardBody(
        [
            html.H5("1. Datos Financieros del Préstamo", className="text-primary mb-3"),
            dbc.Row(
                [
                    dbc.Col([dbc.Label("Ingresos anuales"), dbc.Input(id="in-income", type="number", value=DEFAULTS["AMT_INCOME_TOTAL"], min=1000, step=5000)], md=6),
                    dbc.Col([dbc.Label("Importe solicitado"), dbc.Input(id="in-credit", type="number", value=DEFAULTS["AMT_CREDIT"], min=1000, step=10000)], md=6),
                ],
                className="mb-2",
            ),
            dbc.Row(
                [
                    dbc.Col([dbc.Label("Cuota anual"), dbc.Input(id="in-annuity", type="number", value=DEFAULTS["AMT_ANNUITY"], min=500, step=1000)], md=6),
                    dbc.Col([dbc.Label("Precio del bien"), dbc.Input(id="in-goods", type="number", value=DEFAULTS["AMT_GOODS_PRICE"], min=1000, step=10000)], md=6),
                ],
                className="mb-3",
            ),
            dbc.Row(
                [
                    dbc.Col([dbc.Label("Tipo de contrato"), dcc.Dropdown(id="in-contract", options=make_dropdown_options("NAME_CONTRACT_TYPE"), value="Cash loans", clearable=False)], md=6),
                    dbc.Col([dbc.Label("Tipo de ingresos"), dcc.Dropdown(id="in-income-type", options=make_dropdown_options("NAME_INCOME_TYPE"), value="Working", clearable=False)], md=6),
                ],
                className="mb-3",
            ),
            html.Hr(),
            html.H5("2. Scores Externos y Buró (vacío = NaN nativo)", className="text-primary mb-2"),
            dbc.Row(
                [
                    dbc.Col([dbc.Label("EXT_SOURCE_1"), dbc.Input(id="in-ext1", type="number", value=DEFAULTS["EXT_SOURCE_1"], min=0, max=1, step=0.01, placeholder="Opcional")], md=4),
                    dbc.Col([dbc.Label("EXT_SOURCE_2"), dbc.Input(id="in-ext2", type="number", value=DEFAULTS["EXT_SOURCE_2"], min=0, max=1, step=0.01, placeholder="Opcional")], md=4),
                    dbc.Col([dbc.Label("EXT_SOURCE_3"), dbc.Input(id="in-ext3", type="number", value=DEFAULTS["EXT_SOURCE_3"], min=0, max=1, step=0.01, placeholder="Opcional")], md=4),
                ],
                className="mb-2",
            ),
            dbc.Row(
                [
                    dbc.Col([dbc.Label("Consultas buró (año)"), dbc.Input(id="in-req-year", type="number", value=DEFAULTS["AMT_REQ_CREDIT_BUREAU_YEAR"], min=0, max=25, step=1)], md=6),
                    dbc.Col([dbc.Label("Consultas buró (mes)"), dbc.Input(id="in-req-mon", type="number", value=DEFAULTS["AMT_REQ_CREDIT_BUREAU_MON"], min=0, max=15, step=1)], md=6),
                ],
                className="mb-3",
            ),
            html.Hr(),
            html.H5("3. Perfil Personal y Estabilidad", className="text-primary mb-2"),
            dbc.Row(
                [
                    dbc.Col([dbc.Label("Edad (años)"), dbc.Input(id="in-age", type="number", value=DEFAULTS["AGE_YEARS"], min=18, max=80, step=1)], md=4),
                    dbc.Col([dbc.Label("Antigüedad laboral"), dbc.Input(id="in-emp", type="number", value=DEFAULTS["YEARS_EMPLOYED"], min=0, max=50, step=0.5)], md=4),
                    dbc.Col([dbc.Label("Hijos"), dbc.Input(id="in-children", type="number", value=DEFAULTS["CNT_CHILDREN"], min=0, max=10, step=1)], md=4),
                ],
                className="mb-2",
            ),
            dbc.Row(
                [
                    dbc.Col([dbc.Label("Años emisión DNI"), dbc.Input(id="in-id-pub", type="number", value=DEFAULTS["YEARS_ID_PUBLISH"], min=0, max=25, step=0.5)], md=4),
                    dbc.Col([dbc.Label("Años cambio móvil"), dbc.Input(id="in-phone", type="number", value=DEFAULTS["YEARS_LAST_PHONE_CHANGE"], min=0, max=15, step=0.5)], md=4),
                    dbc.Col([dbc.Label("Rating zona (1-3)"), dbc.Input(id="in-region", type="number", value=DEFAULTS["REGION_RATING_CLIENT_W_CITY"], min=1, max=3, step=1)], md=4),
                ],
                className="mb-2",
            ),
            dbc.Row(
                [
                    dbc.Col(dbc.Checkbox(id="in-emp-anom", label="Pensionista / Sin empleo activo", value=False), md=6),
                    dbc.Col(dbc.Checkbox(id="in-reg-diff", label="Región registro != residencia", value=False), md=6),
                ],
                className="mb-3 mt-1",
            ),
            dbc.Row(
                [
                    dbc.Col([dbc.Label("Nivel educativo"), dcc.Dropdown(id="in-education", options=make_dropdown_options("NAME_EDUCATION_TYPE"), value="Secondary / secondary special", clearable=False)], md=6),
                    dbc.Col([dbc.Label("Estado civil"), dcc.Dropdown(id="in-family", options=make_dropdown_options("NAME_FAMILY_STATUS"), value="Married", clearable=False)], md=6),
                ],
                className="mb-2",
            ),
            dbc.Row(
                [
                    dbc.Col([dbc.Label("Tipo de vivienda"), dcc.Dropdown(id="in-housing", options=make_dropdown_options("NAME_HOUSING_TYPE"), value="House / apartment", clearable=False)], md=6),
                    dbc.Col([dbc.Label("Ocupación"), dcc.Dropdown(id="in-occupation", options=make_dropdown_options("OCCUPATION_TYPE"), value="Laborers", clearable=False)], md=6),
                ],
                className="mb-3",
            ),
            html.Hr(),
            dbc.Label("Umbral de decisión (Probabilidad máxima aceptada de Default)"),
            dcc.Slider(
                id="in-threshold",
                min=0.10,
                max=0.80,
                step=0.01,
                value=DEFAULT_THRESHOLD,
                marks={0.10: "10%", 0.37: "37% (Ópt.)", 0.50: "50%", 0.80: "80%"},
                tooltip={"placement": "bottom", "always_visible": True},
            ),
            dbc.Button(
                "Evaluar Solicitud",
                id="btn-predict",
                color="primary",
                className="w-100 mt-4 fw-bold",
                n_clicks=0,
            ),
        ]
    ),
    className="shadow-sm",
)

results_panel = html.Div(
    [
        dbc.Row(
            [
                dbc.Col(dbc.Card(dbc.CardBody([html.Small("Probabilidad de Default (PD)", className="text-muted"), html.H2(id="out-prob", className="mb-0 fw-bold")]), className="shadow-sm text-center"), md=4),
                dbc.Col(dbc.Card(dbc.CardBody([html.Small("Umbral aplicado", className="text-muted"), html.H2(id="out-threshold", className="mb-0 fw-bold")]), className="shadow-sm text-center"), md=4),
                dbc.Col(dbc.Card(dbc.CardBody([html.Small("Decisión sugerida", className="text-muted"), html.H2(id="out-decision", className="mb-0 fw-bold")]), className="shadow-sm text-center"), md=4),
            ],
            className="mb-3",
        ),
        dbc.Card(
            dbc.CardBody(
                [
                    html.H6("Ratios financieros calculados automáticamente", className="text-muted mb-2"),
                    html.Div(id="out-ratios"),
                ]
            ),
            className="shadow-sm mb-3",
        ),
        dbc.Card(
            dbc.CardBody(dcc.Graph(id="out-shap-graph", config={"displayModeBar": False})),
            className="shadow-sm",
        ),
    ]
)

app.layout = dbc.Container(
    [
        dbc.Row(
            dbc.Col(
                [
                    html.H2("Clasificador de Riesgo de Crédito Explicable (XGBoost + SHAP)", className="fw-bold mt-3 mb-1"),
                    html.P(
                        f"Modelo entrenado sobre {ARTIFACT['n_train_rows']:,} solicitudes "
                        f"(tasa base de impago: {ARTIFACT['default_rate']*100:.2f}%). "
                        "Introduce los datos del cliente y ajusta el umbral de riesgo.",
                        className="text-muted mb-3",
                    ),
                ]
            )
        ),
        dbc.Row(
            [
                dbc.Col(form_panel, lg=5, className="mb-4"),
                dbc.Col(results_panel, lg=7, className="mb-4"),
            ]
        ),
    ],
    fluid=True,
    className="px-4 pb-4",
)


# ==============================================================================
# 4. CALLBACK PRINCIPAL DE SCORING + EXPLICABILIDAD LOCAL
# ==============================================================================
@app.callback(
    Output("out-prob", "children"),
    Output("out-threshold", "children"),
    Output("out-decision", "children"),
    Output("out-decision", "className"),
    Output("out-ratios", "children"),
    Output("out-shap-graph", "figure"),
    Input("btn-predict", "n_clicks"),
    Input("in-threshold", "value"),
    State("in-income", "value"),
    State("in-credit", "value"),
    State("in-annuity", "value"),
    State("in-goods", "value"),
    State("in-contract", "value"),
    State("in-income-type", "value"),
    State("in-ext1", "value"),
    State("in-ext2", "value"),
    State("in-ext3", "value"),
    State("in-req-year", "value"),
    State("in-req-mon", "value"),
    State("in-age", "value"),
    State("in-emp", "value"),
    State("in-children", "value"),
    State("in-id-pub", "value"),
    State("in-phone", "value"),
    State("in-region", "value"),
    State("in-emp-anom", "value"),
    State("in-reg-diff", "value"),
    State("in-education", "value"),
    State("in-family", "value"),
    State("in-housing", "value"),
    State("in-occupation", "value"),
)
def evaluate_applicant(
    _n_clicks, threshold,
    income, credit, annuity, goods, contract, income_type,
    ext1, ext2, ext3, req_year, req_mon,
    age, emp, children, id_pub, phone, region, emp_anom, reg_diff,
    education, family, housing, occupation,
):
    form_data = {
        "AMT_INCOME_TOTAL": income,
        "AMT_CREDIT": credit,
        "AMT_ANNUITY": annuity,
        "AMT_GOODS_PRICE": goods,
        "NAME_CONTRACT_TYPE": contract,
        "NAME_INCOME_TYPE": income_type,
        "EXT_SOURCE_1": ext1,
        "EXT_SOURCE_2": ext2,
        "EXT_SOURCE_3": ext3,
        "AMT_REQ_CREDIT_BUREAU_YEAR": req_year,
        "AMT_REQ_CREDIT_BUREAU_MON": req_mon,
        "AGE_YEARS": age,
        "YEARS_EMPLOYED": emp,
        "CNT_CHILDREN": children,
        "YEARS_ID_PUBLISH": id_pub,
        "YEARS_LAST_PHONE_CHANGE": phone,
        "REGION_RATING_CLIENT_W_CITY": region,
        "DAYS_EMPLOYED_ANOM": 1 if emp_anom else 0,
        "REG_REGION_NOT_LIVE_REGION": 1 if reg_diff else 0,
        "NAME_EDUCATION_TYPE": education,
        "NAME_FAMILY_STATUS": family,
        "NAME_HOUSING_TYPE": housing,
        "OCCUPATION_TYPE": occupation,
    }

    applicant_df = build_single_applicant_df(form_data)
    prob_default = float(PIPELINE.predict_proba(applicant_df)[0, 1])

    is_rejected = prob_default >= threshold
    decision_text = "DENEGAR" if is_rejected else "APROBAR"
    decision_class = "mb-0 fw-bold text-danger" if is_rejected else "mb-0 fw-bold text-success"

    ratios_badges = dbc.Row(
        [
            dbc.Col(html.Div([html.Small("Crédito / Ingresos: ", className="text-muted"), html.Strong(format_feature_value("CREDIT_INCOME_RATIO", applicant_df["CREDIT_INCOME_RATIO"].iloc[0]))]), md=3),
            dbc.Col(html.Div([html.Small("Esfuerzo cuota: ", className="text-muted"), html.Strong(format_feature_value("ANNUITY_INCOME_RATIO", applicant_df["ANNUITY_INCOME_RATIO"].iloc[0]))]), md=3),
            dbc.Col(html.Div([html.Small("Carga anual: ", className="text-muted"), html.Strong(format_feature_value("CREDIT_TERM_RATIO", applicant_df["CREDIT_TERM_RATIO"].iloc[0]))]), md=3),
            dbc.Col(html.Div([html.Small("Cobertura bien: ", className="text-muted"), html.Strong(format_feature_value("GOODS_CREDIT_RATIO", applicant_df["GOODS_CREDIT_RATIO"].iloc[0]))]), md=3),
        ]
    )

    fig = build_shap_waterfall(applicant_df, prob_default)

    return (
        f"{prob_default * 100:.1f}%",
        f"{threshold * 100:.0f}%",
        decision_text,
        decision_class,
        ratios_badges,
        fig,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8050))
    app.run(host="0.0.0.0", port=port, debug=False)
