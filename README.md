# Clasificador de Riesgo de Crédito

**Aplicación web interactiva para la evaluación del riesgo de impago, simulación de escenarios y apoyo a la decisión crediticia.**

**CreditRisk** es una herramienta desarrollada con Python, Dash, Plotly y XGBoost orientada al análisis de solicitudes de préstamo. A partir del perfil financiero, laboral, demográfico y de buró de crédito de un solicitante, estima su Probabilidad de Impago (*Probability of Default*, **PD**), recomienda la concesión o denegación según un umbral basado en coste asimétrico, simula condiciones alternativas de importe y plazo y contrasta el perfil frente a las medianas históricas de la cartera.


## Autor

Proyecto desarrollado por **Pelayo González** en el marco de la asignatura **Desarrollo de aplicaciones para la visualización de datos**.


---

## Aplicación desplegada

La aplicación puede utilizarse directamente en Render:

> **URL:** `https://credit-risk-analytics-ml.onrender.com`

---

## Funcionalidades principales

* **Evaluación guiada paso a paso:** formulario vertical organizado en bloques (datos financieros, historial de buró, perfil personal/estabilidad y política de riesgo) con cálculo automático de los ratios de solvencia.
* **Scoring crediticio con XGBoost:** estimación instantánea de la Probabilidad de Impago (PD) y clasificación en bandas de riesgo (*Bajo*, *Moderado*, *Alto* y *Crítico*).
* **Política de riesgo configurable:** deslizador interactivo para ajustar el umbral máximo de PD aceptado (`10%` a `80%`, con valor óptimo por defecto en `37%`), recalculando la recomendación al momento.
* **Simulación de alternativas de financiación:** evaluación simultánea de cuatro escenarios (solicitud actual, plazo ampliado con `-20%` de cuota y reducciones de importe del `-20%` y `-35%`) con su impacto en PD, esfuerzo financiero y Pérdida Esperada (*Expected Loss*).
* **Análisis de sensibilidad del importe:** curva interactiva que muestra cómo evoluciona la PD entre el `25%` y el `175%` del importe solicitado bajo plazo actual y plazo ampliado, señalando el umbral de corte y el importe actual.
* **Comparativa frente a la cartera histórica:** tabla de *benchmarking* que enfrenta nueve indicadores clave del solicitante frente a las medianas históricas de clientes pagadores e impagos.
* **Informe ejecutivo de decisión:** resumen narrativo dinámico, tarjetas KPI y síntesis final con la mejor alternativa viable para la operación.

---

## Modelado y selección del algoritmo

El flujo de ciencia de datos está documentado en `notebooks/` y parte del conjunto de datos **Home Credit Default Risk** (`application_train.csv`). Tras el análisis exploratorio y la limpieza de anomalías (como el valor centinela `365243` en `DAYS_EMPLOYED`), se construyó un conjunto de **26 variables** (20 numéricas y 6 categóricas), incorporando cuatro ratios financieros clave:

* `CREDIT_INCOME_RATIO` (apalancamiento: crédito sobre ingresos anuales)
* `ANNUITY_INCOME_RATIO` (tasa de esfuerzo: cuota anual sobre ingresos)
* `CREDIT_TERM_RATIO` (carga anual sobre el principal)
* `GOODS_CREDIT_RATIO` (cobertura del bien financiado respecto al crédito)

Se compararon tres familias de modelos bajo las mismas 26 variables y validación estratificada (`5-Fold Stratified CV` + validación robusta `RepeatedStratifiedKFold` de 50 particiones):

| Modelo | Hiperparámetros ganadores | 5-Fold CV ROC-AUC | 50 Splits ROC-AUC | 50 Splits PR-AUC | 50 Splits F1 | 50 Splits Recall (th=0,50) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Árbol de Decisión** | `gini`, `depth=2`, `leaf=30` | `0,7843` | `0,7079 ± 0,0771` | `0,1428` | `0,2578` | `62,87%` |
| **Random Forest** | `depth=5`, `leaf=5`, `sqrt`, `n=200` | `0,8165` | `0,7697 ± 0,0659` | `0,2741` | `0,2449` | `21,53%` |
| **XGBoost (ganador)** | `depth=4`, `lr=0,1`, `n=50`, `mcw=10` | **`0,8357`** | **`0,7610 ± 0,0608`** | **`0,2728`** | **`0,2938`** | **`39,33%`** |

### Por qué se seleccionó XGBoost

* **Mejor equilibrio y estabilidad:** lidera la validación interna (`0,8357`), empata con Random Forest en capacidad de ordenación sobre 50 particiones con menor desviación típica (`0,0608`), y lo supera claramente en F1-Score (`0,2938`) y Recall (`39,33%` frente a `21,53%` al corte estándar).
* **Tratamiento nativo de nulos:** el `ColumnTransformer` mantiene las variables numéricas sin imputar (`passthrough`) y aplica *One-Hot Encoding* únicamente a las 6 categóricas. En el análisis SHAP de los notebooks se confirmó que XGBoost aprende de forma nativa que la ausencia de historial externo añade señal de riesgo, evitando los artefactos de la imputación por mediana.
* **Despliegue ligero:** la interpretabilidad SHAP se utilizó durante la fase de validación y selección en `notebooks/`, mientras que la aplicación web prioriza gráficos ejecutivos de escenarios y sensibilidad para ofrecer una lectura directa a negocio y reducir el consumo de memoria en Render.

---

## Lógica de decisión y evaluación financiera

### Optimización del umbral por coste asimétrico

En riesgo de crédito, conceder un préstamo que acaba en impago (Falso Negativo) tiene un impacto económico muy superior al coste de oportunidad de rechazar a un cliente solvente (Falso Positivo). Utilizando predicciones *Out-of-Fold* sobre el conjunto de entrenamiento y una función de coste asimétrico **5:1** ($\text{Coste} = 5 \cdot \text{FN} + 1 \cdot \text{FP}$), se obtuvo un **umbral óptimo por defecto de `0,37`**:

* En OOF de entrenamiento reduce el coste financiero relativo un **18,45%** frente al umbral estándar de `0,50`.
* En la validación robusta de 50 particiones eleva el *Recall* medio del **39,3%** al **51,1%** (+11,8 puntos porcentuales) manteniendo el F1-Score estable (`0,294`).

### Métricas y escenarios de la aplicación

Para la solicitud actual y las tres alternativas simuladas se calculan:

* **Probabilidad de Impago (PD):** estimación probabilística directa del pipeline `XGBClassifier`.
* **Tasa de esfuerzo:** relación entre cuota anual e ingresos anuales (con línea de referencia prudencial en el `30%`).
* **Pérdida Esperada (*Expected Loss*, EL):** estimada como $\text{EL} = \text{Importe} \times \text{PD} \times \text{LGD}$, asumiendo una severidad estándar de crédito al consumo sin garantía ($\text{LGD} = 60\%$).

---

## Consideraciones metodológicas

* **Apoyo a la decisión:** las probabilidades, pérdidas esperadas y simulaciones son estimaciones estadísticas basadas en datos históricos observacionales; deben emplearse como apoyo cuantitativo y no como criterio único de concesión.
* **Tamaño de la muestra desplegada:** el repositorio incluye una muestra estructurada de `700` solicitudes (tasa base de impago del `6,86%`) para agilizar la reproducibilidad y el despliegue gratuito. El pipeline (`app/features.py` y `app/train_model.py`) está preparado para reentrenarse sin cambios sobre el dataset completo de Kaggle (~307.511 registros).
* **Omisión de scores externos en el formulario:** las variables `EXT_SOURCE_1/2/3` no se solicitan al usuario en la interfaz y se transfieren como valores ausentes (`NaN`) para que XGBoost las resuelva mediante su enrutamiento nativo de nulos.
* **Severidad fija (LGD):** el cálculo de la pérdida esperada utiliza una LGD constante del `60%` de carácter ilustrativo.

---

## Estructura del proyecto

```text
credit-risk-analytics-ml/
├── app/
│   ├── __init__.py
│   ├── app.py                   # Interfaz Dash, callbacks, escenarios y gráficos Plotly
│   ├── features.py              # Limpieza y generación compartida de las 26 variables
│   ├── train_model.py           # Entrenamiento de XGBoost y exportación del artefacto
│   ├── assets/
│   │   └── style.css            # Hoja de estilos corporativa (paleta azul y diseño vertical)
│   └── artifacts/
│       └── xgb_credit_risk.joblib  # Modelo y medianas de cartera (generado en el build)
├── data/
│   └── application_train.csv    # Dataset de entrenamiento utilizado por la aplicación
├── notebooks/
│   ├── 01_eda_credit_risk.ipynb         # Análisis exploratorio, limpieza y feature engineering
│   └── 02_modelos_y_comparativa.ipynb   # DT, Random Forest, XGBoost, SHAP y umbral óptimo
├── .gitignore
├── .python-version              # Fija Python 3.12 para el despliegue en Render
├── requirements.txt
└── README.md
```

---

## Instalación y ejecución local

1. **Clonar el repositorio:**
   ```bash
   git clone [https://github.com/XPelayo/credit-risk-analytics-ml.git](https://github.com/XPelayo/credit-risk-analytics-ml.git)
   cd credit-risk-analytics-ml
   ```

2. **Crear y activar un entorno virtual (recomendado):**
   ```bash
   python -m venv .venv
   # En Linux / macOS:
   source .venv/bin/activate
   # En Windows:
   .venv\Scripts\activate
   ```

3. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Entrenar y generar el modelo serializado (`app/artifacts/xgb_credit_risk.joblib`):**
   ```bash
   python -m app.train_model
   ```

5. **Ejecutar la aplicación:**
   * En modo desarrollo:
     ```bash
     python -m app.app
     ```
   * En modo producción local (con Gunicorn, idéntico a Render):
     ```bash
     python -m gunicorn app.app:server --bind 0.0.0.0:8050 --workers 1 --threads 2 --timeout 120
     ```

La aplicación quedará disponible en `http://127.0.0.1:8050`.

---

## Despliegue en Render

El despliegue en producción se realiza en **Render** (plan gratuito, región Frankfurt) usando **Python 3.12** (definido en `.python-version`) y **Gunicorn**:

* **Build Command:**
  ```bash
  pip install -r requirements.txt && python -m app.train_model
  ```
* **Start Command:**
  ```bash
  gunicorn app.app:server --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 120
  ```

Entrenar el modelo durante el *build* garantiza compatibilidad exacta de versiones entre `numpy`, `scikit-learn` y `xgboost`, y limitar Gunicorn a un solo *worker* mantiene el consumo de RAM por debajo de los 512 MB del plan gratuito.

---

## Tecnologías utilizadas

* **Lenguaje y datos:** Python 3.12, pandas, NumPy
* **Machine Learning:** scikit-learn, XGBoost, joblib *(y SHAP en la fase de análisis de notebooks)*
* **Visualización e interfaz web:** Dash, Dash Bootstrap Components (Flatly), Plotly, HTML/CSS
* **Despliegue y control de versiones:** Gunicorn, Render, Git y GitHub

---
