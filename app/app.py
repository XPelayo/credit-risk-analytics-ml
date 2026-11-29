import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
import plotly.graph_objects as go
import dash
from dash import dcc, html, Input, Output, State, no_update
import dash_bootstrap_components as dbc

from app.features import (
    NUM_FEATURES,
    CAT_FEATURES,
    FEATURE_LABELS,
    build_single_applicant_df,
)

# ==============================================================================
# 1. CARGA DEL ARTEFACTO ENTRENADO Y DEL EXPLAINER SHAP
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
    if encoded_col in NUM_FEATURES:
        return encoded_col
    for cat in CAT_FEATURES:
        if encoded_col.startswith(cat + "_"):
            return cat
    return encoded_col


ORIG_FEATURE_MAP = [map_to_original_feature(c) for c in ENCODED_NAMES]


def format_feature_value(feat: str, val) -> str:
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
    X_proc = PREPROCESSOR.transform(applicant_df)
    shap_raw = np.asarray(EXPLAINER.shap_values(X_proc)).reshape(-1)
    base_val = float(np.asarray(EXPLAINER.expected_value).reshape(-1)[0])

    grouped = pd.Series(shap_raw).groupby(ORIG_FEATURE_MAP).sum()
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

    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=measures[::-1],
            y=labels[::-1],
            x=values[::-1],
            text=texts[::-1],
            textposition="outside",
            connector={"line": {"color": "#CBD5E1", "width": 1}},
            increasing={"marker": {"color": "#DC2626"}},
            decreasing={"marker": {"color": "#2563EB"}},
            totals={"marker": {"color": "#0F172A"}},
        )
    )

    fig.update_layout(
        title="Explicación Local SHAP (Contribución de cada variable al riesgo)",
        xaxis_title="Impacto en log-odds (Rojo = aumenta riesgo | Azul = reduce riesgo)",
        yaxis_title="",
        height=520,
        margin={"l": 265, "r": 55, "t": 55, "b": 50},
        template="plotly_white",
        font={"family": "Inter, sans-serif", "color": "#0F172A"},
        showlegend=False,
    )
    fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="#64748B")
    return fig


# ==============================================================================
# 2. INICIALIZACIÓN DE DASH (CARGA AUTOMÁTICA DE app/assets/style.css)
# ==============================================================================
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    title="Clasificador de Riesgo de Crédito Explicable",
)
server = app.server


def make_dropdown_options(col: str):
    return [{"label": v, "value": v} for v in CATEGORIES[col]]


def step_header(number: str, title: str, subtitle: str):
    return html.Div(
        [
            html.Span(number, className="step-badge"),
            html.Div(
                [
                    html.H4(title, className="step-title"),
                    html.P(subtitle, className="step-desc"),
                ]
            ),
        ],
        className="step-header",
    )


# ==============================================================================
# 3. LAYOUT VERTICAL PASO A PASO -> BOTÓN -> RESULTADOS ABAJO
# ==============================================================================
app.layout = html.Div(
    className="page-wrapper",
    children=[
        # Cabecera principal estilo banner degradado
        html.Header(
            className="hero-header",
            children=[
                html.Span("CREDIT ANALYTICS · XAI", className="hero-kicker"),
                html.H1("CreditRisk", className="hero-title"),
                html.P(
                    "Evaluación inteligente y explicable del riesgo de impago en solicitudes de crédito.",
                    className="hero-subtitle",
                ),
                html.Div(
                    className="hero-pills",
                    children=[
                        html.Span("Modelo XGBoost", className="hero-pill"),
                        html.Span("Explicabilidad SHAP", className="hero-pill"),
                        html.Span("Decisión basada en coste", className="hero-pill"),
                    ],
                ),
            ],
        ),

        # Bloque blanco inferior: explicación del trabajo + 3 pilares visuales
        html.Section(
            className="intro-card",
            children=[
                html.Div(
                    className="intro-grid",
                    children=[
                        html.Div(
                            children=[
                                html.Span("EN QUÉ CONSISTE", className="intro-kicker"),
                                html.H2("Scoring crediticio transparente", className="intro-title"),
                                html.P(
                                    f"Este proyecto estima la probabilidad de impago (PD) de un cliente "
                                    f"combinando capacidad financiera, estabilidad laboral y scores externos "
                                    f"(entrenado sobre {ARTIFACT['n_train_rows']:,} solicitudes). Además de "
                                    f"recomendar si aprobar o denegar según el umbral de riesgo, desglosa "
                                    f"mediante SHAP qué variables justifican exactamente cada decisión.",
                                    className="intro-text",
                                ),
                            ]
                        ),
                        html.Div(
                            className="pillar-grid",
                            children=[
                                html.Div(
                                    className="pillar-card pillar-1",
                                    children=[
                                        html.Span("Motor predictivo", className="pillar-tag"),
                                        html.H3("XGBoost", className="pillar-label"),
                                    ],
                                ),
                                html.Div(
                                    className="pillar-card pillar-2",
                                    children=[
                                        html.Span("Política de riesgo", className="pillar-tag"),
                                        html.H3(f"Umbral {int(DEFAULT_THRESHOLD * 100)}%", className="pillar-label"),
                                    ],
                                ),
                                html.Div(
                                    className="pillar-card pillar-3",
                                    children=[
                                        html.Span("Caja blanca", className="pillar-tag"),
                                        html.H3("SHAP Local", className="pillar-label"),
                                    ],
                                ),
                            ],
                        ),
                    ],
                )
            ],
        ),
            ],
        ),

        # PASO 1: Datos financieros
        html.Section(
            className="step-card",
            children=[
                step_header(
                    "1",
                    "Datos Financieros del Préstamo",
                    "Los ratios de solvencia (esfuerzo de cuota, apalancamiento y cobertura) se calcularán automáticamente.",
                ),
                dbc.Row(
                    [
                        dbc.Col([dbc.Label("Ingresos anuales"), dbc.Input(id="in-income", type="number", value=DEFAULTS["AMT_INCOME_TOTAL"], min=1000, step="any")], md=6, className="mb-3"),
                        dbc.Col([dbc.Label("Importe del crédito solicitado"), dbc.Input(id="in-credit", type="number", value=DEFAULTS["AMT_CREDIT"], min=1000, step="any")], md=6, className="mb-3"),
                    ]
                ),
                dbc.Row(
                    [
                        dbc.Col([dbc.Label("Cuota anual estimada"), dbc.Input(id="in-annuity", type="number", value=DEFAULTS["AMT_ANNUITY"], min=500, step="any")], md=6, className="mb-3"),
                        dbc.Col([dbc.Label("Precio del bien financiado"), dbc.Input(id="in-goods", type="number", value=DEFAULTS["AMT_GOODS_PRICE"], min=1000, step="any")], md=6, className="mb-3"),
                    ]
                ),
                dbc.Row(
                    [
                        dbc.Col([dbc.Label("Tipo de contrato"), dcc.Dropdown(id="in-contract", options=make_dropdown_options("NAME_CONTRACT_TYPE"), value="Cash loans", clearable=False)], md=6, className="mb-2"),
                        dbc.Col([dbc.Label("Fuente principal de ingresos"), dcc.Dropdown(id="in-income-type", options=make_dropdown_options("NAME_INCOME_TYPE"), value="Working", clearable=False)], md=6, className="mb-2"),
                    ]
                ),
            ],
        ),

        # PASO 2: Scores externos y buró
        html.Section(
            className="step-card",
            children=[
                step_header(
                    "2",
                    "Scores Externos e Historial en Buró",
                    "Puedes dejar vacío cualquier score externo: XGBoost gestionará el valor ausente (NaN) de forma nativa.",
                ),
                dbc.Row(
                    [
                        dbc.Col([dbc.Label("Score Externo 1 (0 a 1)"), dbc.Input(id="in-ext1", type="number", value=DEFAULTS["EXT_SOURCE_1"], min=0, max=1, step=0.01, placeholder="Opcional (NaN)")], md=4, className="mb-3"),
                        dbc.Col([dbc.Label("Score Externo 2 (0 a 1)"), dbc.Input(id="in-ext2", type="number", value=DEFAULTS["EXT_SOURCE_2"], min=0, max=1, step=0.01, placeholder="Opcional (NaN)")], md=4, className="mb-3"),
                        dbc.Col([dbc.Label("Score Externo 3 (0 a 1)"), dbc.Input(id="in-ext3", type="number", value=DEFAULTS["EXT_SOURCE_3"], min=0, max=1, step=0.01, placeholder="Opcional (NaN)")], md=4, className="mb-3"),
                    ]
                ),
                dbc.Row(
                    [
                        dbc.Col([dbc.Label("Consultas al buró (último año)"), dbc.Input(id="in-req-year", type="number", value=DEFAULTS["AMT_REQ_CREDIT_BUREAU_YEAR"], min=0, max=25, step=1)], md=6, className="mb-2"),
                        dbc.Col([dbc.Label("Consultas al buró (último mes)"), dbc.Input(id="in-req-mon", type="number", value=DEFAULTS["AMT_REQ_CREDIT_BUREAU_MON"], min=0, max=15, step=1)], md=6, className="mb-2"),
                    ]
                ),
            ],
        ),

        # PASO 3: Perfil personal y estabilidad
        html.Section(
            className="step-card",
            children=[
                step_header(
                    "3",
                    "Perfil Personal y Estabilidad Laboral",
                    "Variables demográficas, educativas, de vivienda y estabilidad del solicitante.",
                ),
                dbc.Row(
                    [
                        dbc.Col([dbc.Label("Edad (años)"), dbc.Input(id="in-age", type="number", value=DEFAULTS["AGE_YEARS"], min=18, max=80, step=1)], md=4, className="mb-3"),
                        dbc.Col([dbc.Label("Antigüedad laboral (años)"), dbc.Input(id="in-emp", type="number", value=DEFAULTS["YEARS_EMPLOYED"], min=0, max=50, step=1)], md=4, className="mb-3"),
                        dbc.Col([dbc.Label("Número de hijos"), dbc.Input(id="in-children", type="number", value=DEFAULTS["CNT_CHILDREN"], min=0, max=10, step=1)], md=4, className="mb-3"),
                    ]
                ),
                dbc.Row(
                    [
                        dbc.Col([dbc.Label("Años desde la última emisión del DNI"), dbc.Input(id="in-id-pub", type="number", value=DEFAULTS["YEARS_ID_PUBLISH"], min=0, max=25, step=1)], md=4, className="mb-3"),
                        dbc.Col([dbc.Label("Años desde el último cambio de móvil"), dbc.Input(id="in-phone", type="number", value=DEFAULTS["YEARS_LAST_PHONE_CHANGE"], min=0, max=15, step=1)], md=4, className="mb-3"),
                        dbc.Col(
                            [
                                dbc.Label("Rating de zona (1 mejor - 3 peor)"),
                                dcc.Dropdown(
                                    id="in-region",
                                    options=[
                                        {"label": "1 - Zona de menor riesgo", "value": 1},
                                        {"label": "2 - Zona de riesgo medio", "value": 2},
                                        {"label": "3 - Zona de mayor riesgo", "value": 3},
                                    ],
                                    value=DEFAULTS["REGION_RATING_CLIENT_W_CITY"],
                                    clearable=False,
                                ),
                            ],
                            md=4,
                            className="mb-3",
                        ),
                    ]
                ),
                dbc.Row(
                    [
                        dbc.Col(dbc.Checkbox(id="in-emp-anom", label="Pensionista / Sin empleo activo (anula antigüedad)", value=False), md=6, className="mb-3"),
                        dbc.Col(dbc.Checkbox(id="in-reg-diff", label="La región de registro difiere de la residencia", value=False), md=6, className="mb-3"),
                    ]
                ),
                dbc.Row(
                    [
                        dbc.Col([dbc.Label("Nivel educativo"), dcc.Dropdown(id="in-education", options=make_dropdown_options("NAME_EDUCATION_TYPE"), value="Secondary / secondary special", clearable=False)], md=6, className="mb-3"),
                        dbc.Col([dbc.Label("Estado civil"), dcc.Dropdown(id="in-family", options=make_dropdown_options("NAME_FAMILY_STATUS"), value="Married", clearable=False)], md=6, className="mb-3"),
                    ]
                ),
                dbc.Row(
                    [
                        dbc.Col([dbc.Label("Tipo de vivienda"), dcc.Dropdown(id="in-housing", options=make_dropdown_options("NAME_HOUSING_TYPE"), value="House / apartment", clearable=False)], md=6, className="mb-2"),
                        dbc.Col([dbc.Label("Ocupación"), dcc.Dropdown(id="in-occupation", options=make_dropdown_options("OCCUPATION_TYPE"), value="Laborers", clearable=False)], md=6, className="mb-2"),
                    ]
                ),
            ],
        ),

        # PASO 4: Umbral de riesgo y botón de análisis
        html.Section(
            className="step-card",
            children=[
                step_header(
                    "4",
                    "Política de Riesgo y Evaluación",
                    "Ajusta la probabilidad máxima de impago aceptada por la entidad y lanza el análisis.",
                ),
                html.Div(
                    className="px-2 mb-4",
                    children=[
                        dbc.Label("Umbral de decisión (Probabilidad de Default)"),
                        dcc.Slider(
                            id="in-threshold",
                            min=0.10,
                            max=0.80,
                            step=0.01,
                            value=DEFAULT_THRESHOLD,
                            marks={0.10: "10%", 0.37: "37% (Ópt.)", 0.50: "50%", 0.80: "80%"},
                            tooltip={"placement": "bottom", "always_visible": True},
                        ),
                    ],
                ),
                dbc.Button(
                    "Analizar Solicitud",
                    id="btn-predict",
                    className="analyze-btn",
                    n_clicks=0,
                ),
            ],
        ),

        # BLOQUE DE RESULTADOS (oculto hasta pulsar el botón; aparece justo debajo)
        dcc.Loading(
            type="dot",
            color="#2563EB",
            children=html.Section(
                id="results-section",
                className="results-wrapper",
                style={"display": "none"},
                children=[
                    html.H3("Resultado del Análisis de Riesgo", className="results-divider-title"),
                    dbc.Row(
                        [
                            dbc.Col(
                                html.Div(
                                    [
                                        html.Div("Probabilidad de Default (PD)", className="kpi-label"),
                                        html.P(id="out-prob", className="kpi-value"),
                                    ],
                                    className="kpi-card",
                                ),
                                md=4,
                                className="mb-3",
                            ),
                            dbc.Col(
                                html.Div(
                                    [
                                        html.Div("Umbral Aplicado", className="kpi-label"),
                                        html.P(id="out-threshold", className="kpi-value"),
                                    ],
                                    className="kpi-card",
                                ),
                                md=4,
                                className="mb-3",
                            ),
                            dbc.Col(
                                html.Div(
                                    id="decision-card",
                                    className="kpi-card",
                                    children=[
                                        html.Div("Decisión Sugerida", className="kpi-label"),
                                        html.P(id="out-decision", className="kpi-value"),
                                    ],
                                ),
                                md=4,
                                className="mb-3",
                            ),
                        ]
                    ),
                    html.Div(
                        className="step-card",
                        children=[
                            html.H6("Ratios Financieros Calculados", className="step-title mb-3"),
                            html.Div(id="out-ratios"),
                        ],
                    ),
                    html.Div(
                        className="step-card",
                        children=[
                            dcc.Graph(
                                id="out-shap-graph",
                                figure=go.Figure(),
                                config={"displayModeBar": False},
                            )
                        ],
                    ),
                ],
            ),
        ),
    ],
)


# ==============================================================================
# 4. CALLBACK PRINCIPAL DE SCORING + EXPLICABILIDAD LOCAL
# ==============================================================================
@app.callback(
    Output("results-section", "style"),
    Output("out-prob", "children"),
    Output("out-threshold", "children"),
    Output("out-decision", "children"),
    Output("decision-card", "className"),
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
    n_clicks, threshold,
    income, credit, annuity, goods, contract, income_type,
    ext1, ext2, ext3, req_year, req_mon,
    age, emp, children, id_pub, phone, region, emp_anom, reg_diff,
    education, family, housing, occupation,
):
    # Mantiene los resultados ocultos hasta que el usuario pulse el botón por primera vez
    if not n_clicks:
        return ({"display": "none"}, no_update, no_update, no_update, no_update, no_update, no_update)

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
    decision_card_class = "kpi-card decision-reject" if is_rejected else "kpi-card decision-approve"

    ratios_grid = dbc.Row(
        [
            dbc.Col(
                html.Div(
                    [
                        html.Span("Crédito / Ingresos", className="ratio-pill-label"),
                        html.Span(format_feature_value("CREDIT_INCOME_RATIO", applicant_df["CREDIT_INCOME_RATIO"].iloc[0]), className="ratio-pill-value"),
                    ],
                    className="ratio-pill",
                ),
                xs=6,
                md=3,
                className="mb-2",
            ),
            dbc.Col(
                html.Div(
                    [
                        html.Span("Esfuerzo de cuota", className="ratio-pill-label"),
                        html.Span(format_feature_value("ANNUITY_INCOME_RATIO", applicant_df["ANNUITY_INCOME_RATIO"].iloc[0]), className="ratio-pill-value"),
                    ],
                    className="ratio-pill",
                ),
                xs=6,
                md=3,
                className="mb-2",
            ),
            dbc.Col(
                html.Div(
                    [
                        html.Span("Carga anual", className="ratio-pill-label"),
                        html.Span(format_feature_value("CREDIT_TERM_RATIO", applicant_df["CREDIT_TERM_RATIO"].iloc[0]), className="ratio-pill-value"),
                    ],
                    className="ratio-pill",
                ),
                xs=6,
                md=3,
                className="mb-2",
            ),
            dbc.Col(
                html.Div(
                    [
                        html.Span("Cobertura del bien", className="ratio-pill-label"),
                        html.Span(format_feature_value("GOODS_CREDIT_RATIO", applicant_df["GOODS_CREDIT_RATIO"].iloc[0]), className="ratio-pill-value"),
                    ],
                    className="ratio-pill",
                ),
                xs=6,
                md=3,
                className="mb-2",
            ),
        ]
    )

    fig = build_shap_waterfall(applicant_df, prob_default)

    return (
        {"display": "block"},
        f"{prob_default * 100:.1f}%",
        f"{threshold * 100:.0f}%",
        decision_text,
        decision_card_class,
        ratios_grid,
        fig,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8050))
    app.run(host="0.0.0.0", port=port, debug=False)
