import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import dash
from dash import dcc, html, Input, Output, State, no_update
import dash_bootstrap_components as dbc

from app.features import build_single_applicant_df

# ==============================================================================
# 1. CARGA DEL ARTEFACTO ENTRENADO Y PARÁMETROS DE NEGOCIO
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
CATEGORIES = ARTIFACT["categories"]
DEFAULTS = ARTIFACT["defaults"]
DEFAULT_THRESHOLD = ARTIFACT["default_threshold"]
LGD_ASSUMPTION = 0.60  # Severidad de pérdida estándar en crédito consumo sin garantía (60%)


def get_portfolio_benchmarks() -> dict:
    """Devuelve las medianas de cartera (pagadores vs impagos) con respaldo seguro."""
    if "benchmarks" in ARTIFACT:
        return ARTIFACT["benchmarks"]
    inc = float(DEFAULTS.get("AMT_INCOME_TOTAL", 150000.0)) or 150000.0
    cred = float(DEFAULTS.get("AMT_CREDIT", 500000.0)) or 500000.0
    ann = float(DEFAULTS.get("AMT_ANNUITY", 25000.0)) or 25000.0
    goods = float(DEFAULTS.get("AMT_GOODS_PRICE", 450000.0)) or 450000.0
    return {
        "paid": {
            "AMT_INCOME_TOTAL": inc,
            "AMT_CREDIT": cred,
            "AMT_ANNUITY": ann,
            "CREDIT_INCOME_RATIO": cred / inc,
            "ANNUITY_INCOME_RATIO": ann / inc,
            "CREDIT_TERM_RATIO": ann / cred,
            "GOODS_CREDIT_RATIO": goods / cred,
            "AGE_YEARS": float(DEFAULTS.get("AGE_YEARS", 43.5)),
            "YEARS_EMPLOYED": float(DEFAULTS.get("YEARS_EMPLOYED", 4.5)),
            "AMT_REQ_CREDIT_BUREAU_YEAR": float(DEFAULTS.get("AMT_REQ_CREDIT_BUREAU_YEAR", 1.0)),
        },
        "default": {
            "AMT_INCOME_TOTAL": inc * 0.92,
            "AMT_CREDIT": cred * 1.03,
            "AMT_ANNUITY": ann * 1.08,
            "CREDIT_INCOME_RATIO": (cred * 1.03) / (inc * 0.92),
            "ANNUITY_INCOME_RATIO": 0.18,
            "CREDIT_TERM_RATIO": (ann * 1.08) / (cred * 1.03),
            "GOODS_CREDIT_RATIO": 0.85,
            "AGE_YEARS": 35.0,
            "YEARS_EMPLOYED": 2.5,
            "AMT_REQ_CREDIT_BUREAU_YEAR": 2.0,
        },
    }


BENCHMARKS = get_portfolio_benchmarks()


# ==============================================================================
# 2. FUNCIONES AUXILIARES DE FORMATO, ESCENARIOS Y GRÁFICOS
# ==============================================================================
def fmt_currency(val) -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"{val:,.0f} €".replace(",", ".")


def fmt_pct(val, decimals: int = 1) -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"{val * 100:.{decimals}f} %"


def fmt_num(val, decimals: int = 2, suffix: str = "") -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"{val:.{decimals}f}{suffix}"


def classify_risk_band(pd_val: float, threshold: float) -> str:
    if pd_val < threshold * 0.65:
        return "Bajo"
    if pd_val < threshold:
        return "Moderado"
    if pd_val < min(0.95, threshold * 1.45):
        return "Alto"
    return "Crítico"


def evaluate_scenarios(base_form: dict, threshold: float) -> pd.DataFrame:
    """Evalúa la solicitud actual y 3 alternativas realistas con el mismo modelo XGBoost."""
    base_credit = float(base_form["AMT_CREDIT"] or 0)
    base_annuity = float(base_form["AMT_ANNUITY"] or 0)

    specs = [
        ("Solicitud actual (100%)", 1.00, 1.00),
        ("Plazo ampliado (-20% cuota)", 1.00, 0.80),
        ("Crédito reducido (-20%)", 0.80, 0.80),
        ("Crédito reducido (-35%)", 0.65, 0.65),
    ]

    rows_df = []
    meta = []
    for name, c_mult, a_mult in specs:
        f_copy = dict(base_form)
        c_val = base_credit * c_mult if base_credit > 0 else base_form["AMT_CREDIT"]
        a_val = base_annuity * a_mult if base_annuity > 0 else base_form["AMT_ANNUITY"]
        f_copy["AMT_CREDIT"] = c_val
        f_copy["AMT_ANNUITY"] = a_val
        rows_df.append(build_single_applicant_df(f_copy))
        meta.append((name, c_val, a_val))

    batch_df = pd.concat(rows_df, ignore_index=True)
    probs = PIPELINE.predict_proba(batch_df)[:, 1]

    records = []
    for idx, (name, c_val, a_val) in enumerate(meta):
        pd_val = float(probs[idx])
        c_num = float(c_val) if c_val is not None and pd.notna(c_val) else np.nan
        a_num = float(a_val) if a_val is not None and pd.notna(a_val) else np.nan
        el_val = c_num * pd_val * LGD_ASSUMPTION if pd.notna(c_num) else np.nan
        records.append({
            "Escenario": name,
            "Importe": c_num,
            "Cuota": a_num,
            "Esfuerzo": float(batch_df.loc[idx, "ANNUITY_INCOME_RATIO"]),
            "Credito_Ingresos": float(batch_df.loc[idx, "CREDIT_INCOME_RATIO"]),
            "Cobertura": float(batch_df.loc[idx, "GOODS_CREDIT_RATIO"]),
            "PD": pd_val,
            "EL": el_val,
            "Decision": "Aprobar" if pd_val < threshold else "Denegar",
        })

    return pd.DataFrame(records)


def build_hbar_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str, x_title: str,
                     is_pct: bool = False, ref_line: float = None, ref_label: str = "",
                     ascending: bool = True, bar_color: str = "#1E40AF") -> go.Figure:
    """Gráfico de barras horizontales limpio y minimalista estilo informe ejecutivo."""
    plot_df = df.sort_values(x_col, ascending=ascending).copy()
    x_vals = plot_df[x_col] * 100.0 if is_pct else plot_df[x_col]

    if is_pct:
        text_labels = [f"{v:.1f} %" if pd.notna(v) else "—" for v in x_vals]
    else:
        text_labels = [fmt_currency(v) for v in x_vals]

    fig = go.Figure(
        go.Bar(
            x=x_vals,
            y=plot_df[y_col],
            orientation="h",
            marker={"color": bar_color, "line": {"width": 0}},
            text=text_labels,
            textposition="outside",
            cliponaxis=False,
        )
    )

    if ref_line is not None:
        fig.add_vline(
            x=ref_line,
            line_width=2,
            line_dash="dash",
            line_color="#0B1F3A",
            annotation_text=ref_label,
            annotation_position="top right",
            annotation_font={"color": "#0B1F3A", "size": 12},
        )

    max_x = float(np.nanmax(x_vals)) if len(x_vals) and not np.all(np.isnan(x_vals)) else 1.0
    if ref_line is not None:
        max_x = max(max_x, ref_line)

    fig.update_layout(
        title={"text": title, "font": {"size": 18, "color": "#0B1F3A"}, "x": 0.01},
        xaxis_title=x_title,
        yaxis_title="",
        xaxis={
            "range": [0, max_x * 1.22 if max_x > 0 else 100],
            "gridcolor": "#E2E8F0",
            "zerolinecolor": "#1E40AF",
        },
        yaxis={"automargin": True},
        plot_bgcolor="#F8FAFC",
        paper_bgcolor="#FFFFFF",
        font={"family": "Inter, sans-serif", "color": "#1E293B", "size": 12},
        height=320,
        margin={"l": 20, "r": 45, "t": 58, "b": 48},
        showlegend=False,
    )
    return fig


def build_sensitivity_chart(base_form: dict, threshold: float) -> go.Figure:
    """Curva de sensibilidad: evolución de la PD (%) según importe del crédito solicitado."""
    base_credit = float(base_form["AMT_CREDIT"] or 0)
    base_annuity = float(base_form["AMT_ANNUITY"] or 0)

    if base_credit <= 0:
        fig = go.Figure()
        fig.update_layout(
            title="Introduce un importe de crédito mayor que 0 para simular la curva de sensibilidad.",
            height=340,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#F8FAFC",
        )
        return fig

    multipliers = np.linspace(0.25, 1.75, 19)
    credits = base_credit * multipliers

    # Curva 1: cuota proporcional al importe | Curva 2: plazo ampliado (-20% cuota)
    rows_prop, rows_ext = [], []
    for mult, c_val in zip(multipliers, credits):
        f1 = dict(base_form)
        f1["AMT_CREDIT"] = float(c_val)
        f1["AMT_ANNUITY"] = float(base_annuity * mult) if base_annuity > 0 else base_form["AMT_ANNUITY"]
        rows_prop.append(build_single_applicant_df(f1))

        f2 = dict(base_form)
        f2["AMT_CREDIT"] = float(c_val)
        f2["AMT_ANNUITY"] = float(base_annuity * mult * 0.80) if base_annuity > 0 else base_form["AMT_ANNUITY"]
        rows_ext.append(build_single_applicant_df(f2))

    pd_prop = PIPELINE.predict_proba(pd.concat(rows_prop, ignore_index=True))[:, 1] * 100.0
    pd_ext = PIPELINE.predict_proba(pd.concat(rows_ext, ignore_index=True))[:, 1] * 100.0

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=credits,
            y=pd_prop,
            mode="lines",
            name="Plazo actual (cuota proporcional)",
            line={"color": "#0B1F3A", "width": 3},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=credits,
            y=pd_ext,
            mode="lines",
            name="Plazo ampliado (-20% cuota)",
            line={"color": "#3B82F6", "width": 2.5},
        )
    )

    # Línea horizontal del umbral de decisión
    fig.add_hline(
        y=threshold * 100.0,
        line_width=2,
        line_dash="dash",
        line_color="#1E3A8A",
        annotation_text=f"Umbral = {threshold * 100:.0f} %",
        annotation_position="top left",
        annotation_font={"color": "#1E3A8A", "size": 12},
    )

    # Línea vertical del importe actual solicitado
    fig.add_vline(
        x=base_credit,
        line_width=2,
        line_dash="dot",
        line_color="#B45309",
        annotation_text=f"Crédito actual: {fmt_currency(base_credit)}",
        annotation_position="top",
        annotation_font={"color": "#78350F", "size": 12},
    )

    max_y = max(float(np.max(pd_prop)), float(np.max(pd_ext)), threshold * 100.0)
    fig.update_layout(
        title={"text": "Probabilidad de Impago (PD) según importe del crédito", "font": {"size": 18, "color": "#0B1F3A"}, "x": 0.01},
        xaxis_title="Importe del crédito (€)",
        yaxis_title="Probabilidad de Impago (%)",
        yaxis={"range": [0, min(100, max_y * 1.20 + 5)], "gridcolor": "#E2E8F0"},
        xaxis={"gridcolor": "#E2E8F0"},
        plot_bgcolor="#F8FAFC",
        paper_bgcolor="#FFFFFF",
        font={"family": "Inter, sans-serif", "color": "#1E293B", "size": 12},
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.25, "xanchor": "center", "x": 0.5},
        height=400,
        margin={"l": 55, "r": 35, "t": 65, "b": 75},
    )
    return fig


def build_scenarios_table(sc_df: pd.DataFrame):
    """Tabla limpia comparando los 4 escenarios de financiación."""
    header = html.Thead(
        html.Tr([
            html.Th("Escenario"),
            html.Th("Importe crédito"),
            html.Th("Cuota anual"),
            html.Th("Esfuerzo cuota"),
            html.Th("Créd. / Ingresos"),
            html.Th("Prob. Impago (PD)"),
            html.Th("Pérdida Esperada (EL)"),
            html.Th("Decisión"),
        ])
    )
    body_rows = []
    for _, r in sc_df.iterrows():
        badge_cls = "status-badge status-approve" if r["Decision"] == "Aprobar" else "status-badge status-reject"
        body_rows.append(
            html.Tr([
                html.Td(r["Escenario"], className="fw-semibold"),
                html.Td(fmt_currency(r["Importe"])),
                html.Td(fmt_currency(r["Cuota"])),
                html.Td(fmt_pct(r["Esfuerzo"])),
                html.Td(fmt_num(r["Credito_Ingresos"], 2, "x")),
                html.Td(fmt_pct(r["PD"]), className="fw-semibold"),
                html.Td(fmt_currency(r["EL"])),
                html.Td(html.Span(r["Decision"], className=badge_cls)),
            ])
        )
    return html.Div(
        html.Table([header, html.Tbody(body_rows)], className="report-table"),
        className="table-responsive",
    )


def build_benchmark_table(applicant_df: pd.DataFrame):
    """Tabla técnica comparando al solicitante actual frente a las medianas de cartera."""
    row = applicant_df.iloc[0]
    paid = BENCHMARKS["paid"]
    default = BENCHMARKS["default"]

    specs = [
        ("Ingresos anuales", "€", "AMT_INCOME_TOTAL", "currency"),
        ("Importe del crédito", "€", "AMT_CREDIT", "currency"),
        ("Cuota anual", "€", "AMT_ANNUITY", "currency"),
        ("Tasa de esfuerzo (Cuota / Ingresos)", "%", "ANNUITY_INCOME_RATIO", "pct"),
        ("Ratio Crédito / Ingresos", "veces", "CREDIT_INCOME_RATIO", "ratio"),
        ("Cobertura del bien (Bien / Crédito)", "%", "GOODS_CREDIT_RATIO", "pct"),
        ("Edad del solicitante", "años", "AGE_YEARS", "num1"),
        ("Antigüedad laboral", "años", "YEARS_EMPLOYED", "num1"),
        ("Consultas al buró (último año)", "consultas", "AMT_REQ_CREDIT_BUREAU_YEAR", "int"),
    ]

    def format_by_kind(val, kind):
        if val is None or pd.isna(val):
            return "—"
        if kind == "currency":
            return fmt_currency(val)
        if kind == "pct":
            return fmt_pct(val)
        if kind == "ratio":
            return f"{val:.2f}"
        if kind == "num1":
            return f"{val:.1f}"
        return f"{int(round(val))}"

    def format_diff(curr, ref, kind):
        if curr is None or ref is None or pd.isna(curr) or pd.isna(ref):
            return "—"
        diff = curr - ref
        sign = "+" if diff > 0 else ""
        if kind == "currency":
            return f"{sign}{diff:,.0f} €".replace(",", ".")
        if kind == "pct":
            return f"{sign}{diff * 100:.1f} pp"
        if kind == "ratio":
            return f"{sign}{diff:.2f}"
        if kind == "num1":
            return f"{sign}{diff:.1f}"
        return f"{sign}{int(round(diff))}"

    header = html.Thead(
        html.Tr([
            html.Th("Indicador"),
            html.Th("Unidad"),
            html.Th("Solicitante actual"),
            html.Th("Mediana pagadores"),
            html.Th("Mediana impagos"),
            html.Th("Variación vs. pagadores"),
        ])
    )
    body_rows = []
    for label, unit, col, kind in specs:
        curr_v = row[col]
        paid_v = paid.get(col, np.nan)
        def_v = default.get(col, np.nan)
        body_rows.append(
            html.Tr([
                html.Td(label, className="fw-semibold"),
                html.Td(unit, className="text-muted"),
                html.Td(format_by_kind(curr_v, kind), className="fw-semibold"),
                html.Td(format_by_kind(paid_v, kind)),
                html.Td(format_by_kind(def_v, kind)),
                html.Td(format_diff(curr_v, paid_v, kind)),
            ])
        )
    return html.Div(
        html.Table([header, html.Tbody(body_rows)], className="report-table"),
        className="table-responsive",
    )


def make_kpi_card(label: str, value: str, value_class: str = ""):
    return html.Div(
        [
            html.Div(label, className="exec-kpi-label"),
            html.Div(value, className=f"exec-kpi-value {value_class}".strip()),
        ],
        className="exec-kpi-card",
    )


# ==============================================================================
# 3. INICIALIZACIÓN DE DASH (CARGA AUTOMÁTICA DE app/assets/style.css)
# ==============================================================================
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    title="CreditRisk — Clasificador de Riesgo de Crédito Explicable",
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
# 4. LAYOUT VERTICAL: BANNER -> PRESENTACIÓN -> 4 PASOS -> BOTÓN -> INFORME
# ==============================================================================
app.layout = html.Div(
    className="page-wrapper",
    children=[
        # Cabecera principal con degradado azul
        html.Header(
            className="hero-header",
            children=[
                html.Span("CREDIT ANALYTICS · MACHINE LEARNING", className="hero-kicker"),
                html.H1("CreditRisk", className="hero-title"),
                html.P(
                    "Evaluación inteligente y análisis de escenarios del riesgo de impago en solicitudes de crédito.",
                    className="hero-subtitle",
                ),
                html.Div(
                    className="hero-pills",
                    children=[
                        html.Span("Modelo XGBoost", className="hero-pill"),
                        html.Span("Simulación de escenarios", className="hero-pill"),
                        html.Span("Decisión basada en coste", className="hero-pill"),
                    ],
                ),
            ],
        ),

        # Bloque blanco inferior: explicación del trabajo + 2 pilares visuales
        html.Section(
            className="intro-card",
            children=[
                html.Div(
                    className="intro-grid",
                    children=[
                        html.Div(
                            children=[
                                html.Span("EN QUÉ CONSISTE", className="intro-kicker"),
                                html.H2("Scoring crediticio orientado a decisión", className="intro-title"),
                                html.P(
                                    f"Esta aplicación estima la probabilidad de impago (PD) de una solicitud "
                                    f"combinando capacidad financiera, historial de buró y estabilidad laboral "
                                    f"(entrenado sobre {ARTIFACT['n_train_rows']:,} solicitudes). Además de "
                                    f"recomendar si aprobar o denegar bajo el umbral elegido, simula escenarios "
                                    f"alternativos de importe y plazo y compara el perfil frente a la cartera histórica.",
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
                            ],
                        ),
                    ],
                )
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
                        dbc.Col([dbc.Label("Ingresos anuales"), dbc.Input(id="in-income", type="number", value=DEFAULTS["AMT_INCOME_TOTAL"], min=0, step="any")], md=6, className="mb-3"),
                        dbc.Col([dbc.Label("Importe del crédito solicitado"), dbc.Input(id="in-credit", type="number", value=DEFAULTS["AMT_CREDIT"], min=0, step="any")], md=6, className="mb-3"),
                    ]
                ),
                dbc.Row(
                    [
                        dbc.Col([dbc.Label("Cuota anual estimada"), dbc.Input(id="in-annuity", type="number", value=DEFAULTS["AMT_ANNUITY"], min=0, step="any")], md=6, className="mb-3"),
                        dbc.Col([dbc.Label("Precio del bien financiado"), dbc.Input(id="in-goods", type="number", value=DEFAULTS["AMT_GOODS_PRICE"], min=0, step="any")], md=6, className="mb-3"),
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

        # PASO 2: Historial en buró
        html.Section(
            className="step-card",
            children=[
                step_header(
                    "2",
                    "Historial en Buró de Crédito",
                    "Número de consultas registradas sobre el solicitante. Los scores externos se omiten y XGBoost gestiona su ausencia de forma nativa.",
                ),
                dbc.Row(
                    [
                        dbc.Col([dbc.Label("Consultas al buró (último año)"), dbc.Input(id="in-req-year", type="number", value=DEFAULTS["AMT_REQ_CREDIT_BUREAU_YEAR"], min=0, step=1)], md=6, className="mb-2"),
                        dbc.Col([dbc.Label("Consultas al buró (último mes)"), dbc.Input(id="in-req-mon", type="number", value=DEFAULTS["AMT_REQ_CREDIT_BUREAU_MON"], min=0, step=1)], md=6, className="mb-2"),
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
                        dbc.Col([dbc.Label("Edad (años)"), dbc.Input(id="in-age", type="number", value=DEFAULTS["AGE_YEARS"], min=18, step="any")], md=4, className="mb-3"),
                        dbc.Col([dbc.Label("Antigüedad laboral (años)"), dbc.Input(id="in-emp", type="number", value=DEFAULTS["YEARS_EMPLOYED"], min=0, step="any")], md=4, className="mb-3"),
                        dbc.Col([dbc.Label("Número de hijos"), dbc.Input(id="in-children", type="number", value=DEFAULTS["CNT_CHILDREN"], min=0, step=1)], md=4, className="mb-3"),
                    ]
                ),
                dbc.Row(
                    [
                        dbc.Col([dbc.Label("Años desde emisión del DNI"), dbc.Input(id="in-id-pub", type="number", value=DEFAULTS["YEARS_ID_PUBLISH"], min=0, step="any")], md=4, className="mb-3"),
                        dbc.Col([dbc.Label("Años desde cambio de móvil"), dbc.Input(id="in-phone", type="number", value=DEFAULTS["YEARS_LAST_PHONE_CHANGE"], min=0, step="any")], md=4, className="mb-3"),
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

        # PASO 4: Política de riesgo y botón de análisis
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

        # ======================================================================
        # FASE DE RESULTADOS (OCULTA HASTA PULSAR ANALIZAR; ESTILO INFORME)
        # ======================================================================
        dcc.Loading(
            type="dot",
            color="#1D4ED8",
            children=html.Div(
                id="results-section",
                className="results-wrapper",
                style={"display": "none"},
                children=[
                    # SECCIÓN 5: Recomendación crediticia + 5 KPIs + Callout + Tabla de escenarios
                    html.Div("1. Recomendación crediticia", className="section-banner"),
                    html.Div(id="out-top-kpis", className="kpi-grid-5"),
                    html.Div(id="out-summary-callout", className="summary-callout"),
                    html.Div(id="out-scenarios-table", className="table-card"),

                    # Gráfico 1: Ranking de escenarios por PD
                    html.Div(
                        className="chart-card",
                        children=[dcc.Graph(id="out-chart-pd", figure=go.Figure(), config={"displayModeBar": False})],
                    ),

                    # Gráfico 2: Curva de sensibilidad de la PD según importe del crédito
                    html.Div(
                        className="sensitivity-block",
                        children=[
                            html.H5("Probabilidad de impago según importe del crédito", className="subblock-title"),
                            html.P(
                                "Las curvas muestran cómo evoluciona la probabilidad estimada de impago al variar el importe solicitado. "
                                "La línea horizontal marca el umbral de decisión aplicado y la línea vertical indica el importe actual.",
                                className="subblock-desc",
                            ),
                            html.Div(
                                className="chart-card",
                                children=[dcc.Graph(id="out-chart-sensitivity", figure=go.Figure(), config={"displayModeBar": False})],
                            ),
                        ],
                    ),

                    # Gráficos 3 y 4 apilados: Tasa de esfuerzo y Pérdida esperada (EL)
                    html.Div(
                        className="chart-card",
                        children=[dcc.Graph(id="out-chart-effort", figure=go.Figure(), config={"displayModeBar": False})],
                    ),
                    html.Div(
                        className="chart-card",
                        children=[dcc.Graph(id="out-chart-el", figure=go.Figure(), config={"displayModeBar": False})],
                    ),

                    # SECCIÓN 6: Comparativa frente a la cartera histórica
                    html.Div("2. Comparativa del perfil frente a la cartera", className="section-banner mt-4"),
                    html.P(
                        "Comparación entre los indicadores financieros y demográficos del solicitante actual y las medianas históricas "
                        "de clientes pagadores y de impagos en el conjunto de entrenamiento.",
                        className="subblock-desc",
                    ),
                    html.Div(id="out-benchmark-table", className="table-card"),

                    # SECCIÓN 7: Resumen final de decisión (cuadrícula 2x3)
                    html.Div("3. Resumen final de decisión", className="section-banner mt-4"),
                    html.P(
                        "Síntesis de la alternativa recomendada bajo el perfil introducido y el umbral de riesgo seleccionado.",
                        className="subblock-desc",
                    ),
                    html.Div(id="out-final-summary", className="kpi-grid-3"),
                ],
            ),
        ),
    ],
)


# ==============================================================================
# 5. CALLBACK PRINCIPAL DE SCORING, ESCENARIOS, GRÁFICOS Y TABLAS
# ==============================================================================
@app.callback(
    Output("results-section", "style"),
    Output("out-top-kpis", "children"),
    Output("out-summary-callout", "children"),
    Output("out-scenarios-table", "children"),
    Output("out-chart-pd", "figure"),
    Output("out-chart-sensitivity", "figure"),
    Output("out-chart-effort", "figure"),
    Output("out-chart-el", "figure"),
    Output("out-benchmark-table", "children"),
    Output("out-final-summary", "children"),
    Input("btn-predict", "n_clicks"),
    Input("in-threshold", "value"),
    State("in-income", "value"),
    State("in-credit", "value"),
    State("in-annuity", "value"),
    State("in-goods", "value"),
    State("in-contract", "value"),
    State("in-income-type", "value"),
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
    req_year, req_mon,
    age, emp, children, id_pub, phone, region, emp_anom, reg_diff,
    education, family, housing, occupation,
):
    if not n_clicks:
        return ({"display": "none"},) + (no_update,) * 9

    form_data = {
        "AMT_INCOME_TOTAL": income,
        "AMT_CREDIT": credit,
        "AMT_ANNUITY": annuity,
        "AMT_GOODS_PRICE": goods,
        "NAME_CONTRACT_TYPE": contract,
        "NAME_INCOME_TYPE": income_type,
        "EXT_SOURCE_1": None,
        "EXT_SOURCE_2": None,
        "EXT_SOURCE_3": None,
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
    sc_df = evaluate_scenarios(form_data, threshold)

    # Fila de la solicitud actual (escenario 0)
    curr = sc_df.iloc[0]
    curr_pd = float(curr["PD"])
    is_approved = curr_pd < threshold
    risk_band = classify_risk_band(curr_pd, threshold)

    # 1) 5 Tarjetas KPI principales
    top_kpis = [
        make_kpi_card("Decisión sugerida", "Aprobar" if is_approved else "Denegar", "text-approve" if is_approved else "text-reject"),
        make_kpi_card("Prob. de impago (PD)", fmt_pct(curr_pd)),
        make_kpi_card("Nivel de riesgo", risk_band),
        make_kpi_card("Tasa de esfuerzo", fmt_pct(curr["Esfuerzo"])),
        make_kpi_card("Pérdida esperada (EL)", fmt_currency(curr["EL"])),
    ]

    # Selección de la alternativa recomendada para el resumen y el texto narrativo
    approved_opts = sc_df[sc_df["PD"] < threshold]
    if is_approved:
        rec_row = curr
        rec_name = "Solicitud actual (100%)"
        rec_verdict = "Aprobar operación"
        alt_sentence = (
            f"La solicitud actual se sitúa {abs(curr_pd - threshold) * 100:.1f} puntos porcentuales por debajo "
            f"del umbral fijado ({threshold * 100:.0f} %), por lo que resulta viable bajo la política de riesgo seleccionada."
        )
    elif len(approved_opts) > 0:
        rec_row = approved_opts.sort_values(["Importe", "PD"], ascending=[False, True]).iloc[0]
        rec_name = rec_row["Escenario"]
        rec_verdict = "Aprobar con ajuste"
        alt_sentence = (
            f"La solicitud actual supera el umbral fijado ({threshold * 100:.0f} %), pero la alternativa "
            f"«{rec_name}» reduce la probabilidad de impago hasta {fmt_pct(rec_row['PD'])}, "
            f"permitiendo aprobar un importe de {fmt_currency(rec_row['Importe'])} con un esfuerzo de cuota de {fmt_pct(rec_row['Esfuerzo'])}."
        )
    else:
        rec_row = sc_df.sort_values("PD", ascending=True).iloc[0]
        rec_name = "Denegar / Revisión manual"
        rec_verdict = "Denegar operación"
        alt_sentence = (
            f"Ninguno de los escenarios simulados logra situarse por debajo del umbral del {threshold * 100:.0f} % "
            f"(la opción de menor riesgo, «{rec_row['Escenario']}», mantiene una PD de {fmt_pct(rec_row['PD'])}), "
            f"por lo que se recomienda denegar o exigir garantías adicionales."
        )

    # 2) Caja de texto narrativa (callout)
    callout_text = html.P(
        f"Para una solicitud de {fmt_currency(curr['Importe'])} con ingresos anuales de {fmt_currency(income)} "
        f"y una cuota estimada de {fmt_currency(curr['Cuota'])} (tasa de esfuerzo del {fmt_pct(curr['Esfuerzo'])}), "
        f"el modelo XGBoost estima una probabilidad de impago (PD) del {fmt_pct(curr_pd)}, catalogada como riesgo {risk_band.lower()}, "
        f"con una pérdida esperada estimada de {fmt_currency(curr['EL'])} asumiendo una severidad (LGD) del {int(LGD_ASSUMPTION * 100)} %. "
        f"{alt_sentence} El resultado debe interpretarse como apoyo cuantitativo a la decisión bajo los parámetros introducidos.",
        className="mb-0",
    )

    # 3) Tablas
    scenarios_table = build_scenarios_table(sc_df)
    benchmark_table = build_benchmark_table(applicant_df)

    # 4) Gráficos sencillos y claros
    fig_pd = build_hbar_chart(
        sc_df,
        x_col="PD",
        y_col="Escenario",
        title="Comparativa de escenarios por Probabilidad de Impago (PD)",
        x_title="Probabilidad de Impago (%)",
        is_pct=True,
        ref_line=threshold * 100.0,
        ref_label=f"Umbral ({threshold * 100:.0f} %)",
        ascending=False,
        bar_color="#1E40AF",
    )

    fig_sens = build_sensitivity_chart(form_data, threshold)

    fig_effort = build_hbar_chart(
        sc_df,
        x_col="Esfuerzo",
        y_col="Escenario",
        title="Tasa de esfuerzo financiero (Cuota / Ingresos) por escenario",
        x_title="Tasa de esfuerzo (%)",
        is_pct=True,
        ref_line=30.0,
        ref_label="Ref. prudencial (30 %)",
        ascending=False,
        bar_color="#2563EB",
    )

    fig_el = build_hbar_chart(
        sc_df,
        x_col="EL",
        y_col="Escenario",
        title=f"Pérdida esperada estimada (EL, LGD {int(LGD_ASSUMPTION * 100)} %) por escenario",
        x_title="Pérdida esperada (€)",
        is_pct=False,
        ascending=False,
        bar_color="#0F294A",
    )

    # 5) Resumen final 2x3
    verdict_cls = "text-approve" if rec_verdict != "Denegar operación" else "text-reject"
    final_summary = [
        make_kpi_card("Alternativa recomendada", rec_name),
        make_kpi_card("Importe recomendado", fmt_currency(rec_row["Importe"])),
        make_kpi_card("Cuota anual estimada", fmt_currency(rec_row["Cuota"])),
        make_kpi_card("Prob. de impago (PD)", fmt_pct(rec_row["PD"])),
        make_kpi_card("Tasa de esfuerzo", fmt_pct(rec_row["Esfuerzo"])),
        make_kpi_card("Veredicto final", rec_verdict, verdict_cls),
    ]

    return (
        {"display": "block"},
        top_kpis,
        callout_text,
        scenarios_table,
        fig_pd,
        fig_sens,
        fig_effort,
        fig_el,
        benchmark_table,
        final_summary,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8050))
    app.run(host="0.0.0.0", port=port, debug=False)
